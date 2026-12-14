# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate changes for `PUT /v1/admin/engine`, as used by `code_swap` and
`perf_gate`.

A case name is `<target>_<variant>`. Targets:

| Key | Level | Target |
| --- | --- | --- |
| L0w | L0, worker | `compute_token_logprobs` (logprob path, outside graphs) |
| L0c | L0, engine core | `Scheduler._enqueue_waiting_request` |
| L0s | L0, worker | `Sampler.__call__` (every decode step) |
| L0x | L2 in fact | `Qwen3MLP.forward` (runs under graphs / compiled) |
| L1q | L1 | `_topk_log_softmax_kernel` (logprob path, outside graphs) |
| L1g | L1 | `_gumbel_sample_kernel` (every decode step) |
| L1n | L1 under graphs | Mamba `_chunk_scan_fwd_kernel` (Nemotron) |
| L1m | L1 under graphs | `fused_moe_kernel` (needs `--moe-backend triton`) |

Variants: `pass` (same result, new code), `slow` (`delay` seconds per call for L0,
`iters` extra dependent operations for L1), `wrong` (changes the result), `coldK`
(pass-through with a new literal, so Triton's disk cache misses).

`python -m live_engine_reconfig.experiments.cases check` verifies, without a GPU, that
every patch anchor occurs exactly once in this checkout's kernel sources.
"""

import json
import sys
from pathlib import Path

LOGPROB = "vllm.v1.worker.gpu.sample.logprob"
TARGETS = {
    "L0w": (f"{LOGPROB}:compute_token_logprobs", "worker"),
    "L0c": (
        "vllm.v1.core.sched.scheduler:Scheduler._enqueue_waiting_request",
        "engine_core",
    ),
    "L0s": ("vllm.v1.worker.gpu.sample.sampler:Sampler.__call__", "worker"),
    "L0x": ("vllm.model_executor.models.qwen3:Qwen3MLP.forward", "worker"),
    "L1q": (f"{LOGPROB}:_topk_log_softmax_kernel", "worker"),
    "L1g": ("vllm.v1.worker.gpu.sample.gumbel:_gumbel_sample_kernel", "worker"),
    "L1n": (
        "vllm.model_executor.layers.mamba.ops.ssd_chunk_scan:_chunk_scan_fwd_kernel",
        "worker",
    ),
    "L1m": (
        "vllm.model_executor.layers.fused_moe.fused_moe:fused_moe_kernel",
        "worker",
    ),
}

# ---- L1 text patches: (anchor, replacement builder) ------------------------
_TOPK_OUT = "o = logits - max_val - lse"
_TOPK_LSE = "    lse = tl.log(se)"
_GUMBEL = "    if HAS_BIAS:"
_SCAN = (
    "    out_ptr += chunk_seqlen_start * stride_out_seqlen + pid_h * stride_out_head"
)
_MOE = "        accumulator *= moe_weight[:, None]"

ANCHORS = {
    "L1q": [_TOPK_OUT, _TOPK_LSE],
    "L1g": [_GUMBEL],
    "L1n": [_SCAN],
    "L1m": [_MOE],
}


def _l1_patch(key: str, variant: str, iters: int, k: int) -> list[tuple[str, str]]:
    if key == "L1q":
        if variant == "slow":
            # `iters` extra passes over the logits row, folded into `se` as zero.
            loop = (
                f"    for _r in range({iters}):\n"
                "        for i in range(0, vocab_size, BLOCK_SIZE):\n"
                "            block = i + tl.arange(0, BLOCK_SIZE)\n"
                "            _x = tl.load(row_ptr + block, mask=block < vocab_size,"
                " other=0.0)\n"
                "            se += 0.0 * tl.sum(tl.minimum(tl.abs("
                "_x.to(tl.float32)), 1.0))\n"
            )
            return [(_TOPK_LSE, loop + _TOPK_LSE)]
        add = {"pass": "0.0", "wrong": "0.5"}.get(variant, f"0.0 * {k}.0")
        return [(_TOPK_OUT, f"{_TOPK_OUT} + {add}")]
    if key == "L1g":
        # A dependent chain of `iters` multiplies on a zero, added to the logits.
        n = iters if variant == "slow" else 0
        return [
            (
                _GUMBEL,
                "    _slow = tl.minimum(tl.abs(logits.to(tl.float32)), 1.0) * 0.0\n"
                f"    for _r in range({n}):\n"
                "        _slow = _slow * 1.0001\n"
                "    logits = logits + _slow.to(logits.dtype)\n" + _GUMBEL,
            )
        ]
    if key == "L1n":
        if variant == "slow":
            pre = (
                "    _s = acc * 0.0\n"
                f"    for _r in range({iters}):\n"
                "        _s = _s * 1.0001\n"
                "    acc = acc + _s\n"
            )
        else:
            # Additive: the gated RMSNorm after the scan hides a scale change.
            add = {"pass": "0.0", "wrong": "0.25"}.get(variant, f"0.0 * {k}.0")
            pre = f"    acc = acc + {add}\n"
        return [(_SCAN, pre + _SCAN)]
    if key == "L1m":
        mul = {"pass": "1.0", "wrong": "1.3"}.get(variant, f"(1.0 + 0.0 * {k}.0)")
        return [(_MOE, f"{_MOE}\n        accumulator = accumulator * {mul}")]
    raise ValueError(key)


# ---- candidate sources ------------------------------------------------------
_HDR = "import time\n\nfrom live_engine_reconfig import swap_helpers as sh\n\n"


def _source(key: str, variant: str, case: str, delay: float, iters: int, k: int):
    target, where = TARGETS[key]
    if key.startswith("L1"):
        patch = _l1_patch(key, variant, iters, k)
        return (
            _HDR + f"PATCH = {patch!r}\n\n\ndef apply(model):\n"
            f"    return sh.swap_triton_kernel({target!r}, PATCH, tag={case!r})\n"
        )
    d = delay if variant == "slow" else 0.0
    if key == "L0c":
        halve = variant == "wrong"
        return _HDR + (
            "def apply(core):\n"
            "    def make(old):\n"
            "        def new(self, request):\n"
            f"            sh.HITS[{case!r}] = sh.HITS.get({case!r}, 0) + 1\n"
            f"            if {d}:\n"
            f"                time.sleep({d})\n"
            f"            if {halve}:\n"
            "                request.max_tokens = max(1, request.max_tokens // 2)\n"
            "            return old(self, request)\n\n"
            "        return new\n\n"
            f"    return sh.replace_function({target!r}, make)\n"
        )
    post = "lambda out: out + 0.5" if variant == "wrong" else "None"
    return _HDR + (
        "def apply(model):\n"
        f"    return sh.replace_function({target!r}, lambda old: sh.counting(\n"
        f"        {case!r}, old, delay_s={d}, post={post}))\n"
    )


def body(
    case: str,
    delay: float = 0.05,
    iters: int | None = None,
    max_num_seqs: int = 64,
    **verify,
) -> dict:
    """The PUT body for a case. `baseline` is a no-change request through the same
    gate (stock against stock). `verify` options go into `verify`."""
    if case == "baseline":
        b: dict = {"scheduler": {"max_num_seqs": max_num_seqs}}
    else:
        key, variant = case.split("_", 1)
        k = int(variant[4:]) if variant.startswith("cold") else 0
        if iters is None:
            iters = {"L1q": 16, "L1g": 64, "L1n": 64}.get(key, 0)
        target, where = TARGETS[key]
        b = {
            "code": {
                "name": case,
                "target": target,
                "where": where,
                "source": _source(key, variant, case, delay, iters, k),
            }
        }
    if verify:
        b["verify"] = verify
    return b


CASE_SETS = {
    # Qwen3-0.6B: every L0/L1 target and variant
    "q06": [
        "L0c_pass",
        "L0c_slow",
        "L0c_wrong",
        "L0w_pass",
        "L0w_slow",
        "L0w_wrong",
        "L0x_pass",
        "L1q_cold1",
        "L1q_cold2",
        "L1q_cold3",
        "L1q_pass",
        "L1q_slow",
        "L1q_wrong",
        "baseline",
    ],
    # Nemotron: chunk-scan kernel under graphs
    "nemo": [
        "L1n_cold1",
        "L1n_cold2",
        "L1n_cold3",
        "L1n_pass",
        "L1n_slow",
        "L1n_wrong",
        "baseline",
    ],
    "nemo_load": ["L1n_pass", "L1n_wrong"],
    # L0 on every rank and core
    "ranks": ["L0w_pass", "L0w_wrong", "L0c_pass", "L0c_wrong", "baseline"],
    # L1 under graphs on every core (start the server with --moe-backend
    # triton, or the kernel is not on the path and the coverage gate refuses it)
    "moe": ["L1m_pass", "L1m_wrong"],
}


def check_anchors(repo: Path) -> list[str]:
    """Problems with the L1 patch anchors in `repo` (empty when all is well)."""
    bad = []
    for key, anchors in ANCHORS.items():
        mod = TARGETS[key][0].split(":")[0]
        src = (repo / (mod.replace(".", "/") + ".py")).read_text()
        for a in anchors:
            if src.count(a) != 1:
                bad.append(f"{key}: {a!r} occurs {src.count(a)} times in {mod}")
    return bad


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        problems = check_anchors(Path(__file__).resolve().parents[2])
        print("\n".join(problems) or "all patch anchors found exactly once")
        sys.exit(1 if problems else 0)
    elif cmd == "show":
        b = body(sys.argv[2])
        src = b.get("code", {}).pop("source", None)
        print(json.dumps(b, indent=1))
        print(src or "")
    else:
        sys.exit("usage: cases.py check | show CASE")
