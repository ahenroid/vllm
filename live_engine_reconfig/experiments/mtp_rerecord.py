# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graph re-record with MTP speculative decoding on.

Offline `LLM` with `CompileExtension`. After stock decode and teacher-forced
logprobs (twice, for the noise floor), `--recaptures` bare `recapture_graphs` RPCs
(no patch), each followed by the same decode and logprobs and by `draft_inventory`:
pointers of every draft and target parameter, the FlashInfer all-reduce workspace
and its control flags, the number of captured piecewise graphs.

The driver re-runs itself under a watchdog: when the log shows "No available
shared memory broadcast block" (a rank stuck in a collective) it waits 30 s, saves
`py-spy dump --native` of every process to `stacks.txt` and kills the group. A hang
is a result (`watchdog.json`).

The piecewise-graph clear before capture is always on in this prototype; the
runs without it are not reproducible from this branch.

Example runs:

    R="python -m live_engine_reconfig.experiments.mtp_rerecord"
    # Re-record matrix (one run each)
    $R --name m0 --nspec 0
    $R --name f1 --nspec 1
    $R --name f2_nofuse --nspec 2 \\
        --no-fuse-ar
    $R --name m2_fdo --nspec 2 \\
        --cudagraph-mode FULL_DECODE_ONLY
    # Repeated re-records: 2 tokens, fusion on, repeated; then with CUDA_LAUNCH_BLOCKING
    for i in 1 2 3 4; do $R \\
        --name r$i --nspec 2 --recaptures 3; done
    $R --name s1_inv2 --nspec 2 \\
        --recaptures 12
    $R --name d1_clb --nspec 2 \\
        --launch-blocking
"""

import argparse
import json
import os
import time

from live_engine_reconfig.experiments import common as K

HANG = "No available shared memory broadcast block"
ARM = r"mtp_rerecord .*: re-record \d+/"


def first(xs):
    """`collective_rpc` returns one reply per worker; rank 0's is enough here."""
    return xs[0] if isinstance(xs, list) and xs else xs


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--name", required=True)
    p.add_argument("--preset", default="nemo", choices=sorted(K.PRESETS))
    p.add_argument("--model")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--nspec", type=int, default=2)
    p.add_argument("--no-fuse-ar", action="store_true")
    p.add_argument("--compile", choices=["on", "off"], default="on")
    p.add_argument("--cudagraph-mode", default="FULL_AND_PIECEWISE")
    p.add_argument("--recaptures", type=int, default=2)
    p.add_argument("--launch-blocking", action="store_true")
    p.add_argument("--engine-json", default="{}", help="extra engine arguments")
    p.add_argument("--timeout", type=float, default=5400)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    out = K.run_dir("mtp_rerecord", a.name)
    if os.environ.get("LIVE_ENGINE_RECONFIG_WATCHED") != "1":
        K.require_free(a.gpus, a.force)
        K.save_json(out / "host.json", K.host_snapshot())
        env = K.run_env(
            out,
            a.gpus,
            extra={"CUDA_LAUNCH_BLOCKING": "1"} if a.launch_blocking else None,
        )
        os.environ.update(env)
        K.run_self_with_watchdog(
            out, a.timeout, native=True, hang_pattern=HANG, hang_after=ARM
        )

    from vllm import LLM

    kw = K.engine_kwargs(
        a.preset,
        a.model,
        compile=a.compile == "on",
        nspec=a.nspec,
        fuse_ar=not a.no_fuse_ar,
        **json.loads(a.engine_json),
    )
    cc = kw.setdefault("compilation_config", {})
    cc["cudagraph_mode"] = a.cudagraph_mode
    res: dict = {"args": vars(a), "engine": kw, "commit": K.git_rev(), "recaptures": []}
    t0 = time.time()
    llm = LLM(**K.offline_kwargs(kw), worker_extension_cls=K.COMPILE_EXT)
    res["boot_s"] = round(time.time() - t0, 1)
    K.log(f"mtp_rerecord {a.name}: engine up after {res['boot_s']} s")
    tok = llm.get_tokenizer()
    seqs = K.reference_seqs(llm, tok, n=8, plen=256, gen=128)
    ref = K.teacher_forced(llm, seqs)
    res["noise_floor"] = K.delta(ref, K.teacher_forced(llm, seqs))
    g0 = K.greedy(llm, seqs[:4])
    res["inventory0"] = first(llm.collective_rpc("draft_inventory"))
    K.save_json(out / "result.json", res)
    for i in range(a.recaptures):
        K.log(f"mtp_rerecord {a.name}: re-record {i + 1}/{a.recaptures}")
        t = time.time()
        rs = llm.collective_rpc("recapture_graphs")
        step = {"i": i, "recapture_s": rs, "wall_s": round(time.time() - t, 2)}
        step["greedy_match"] = [x == y for x, y in zip(g0, K.greedy(llm, seqs[:4]))]
        step["vs_stock"] = K.delta(ref, K.teacher_forced(llm, seqs))
        step["inventory"] = first(llm.collective_rpc("draft_inventory"))
        res["recaptures"].append(step)
        K.save_json(out / "result.json", res)
    inv = [res["inventory0"]] + [s["inventory"] for s in res["recaptures"]]

    def ws_ptr(x):
        w = x.get("fi_ws") or {}
        return (w.get("workspace_tensor_ptr"), w.get("ptr_digest"))

    fields = {
        k: (lambda x, k=k: x.get(k))
        for k in ("draft_ptr_digest", "target_ptr_digest", "spec_tensor_digest")
    }
    fields["fi_workspace"] = ws_ptr
    res["inventory_unchanged"] = {
        k: len({repr(f(x)) for x in inv}) == 1 for k, f in fields.items()
    }
    res["control_flags"] = [(x.get("fi_ws") or {}).get("control_flags") for x in inv]
    res["outcome"] = "ok"
    K.save_json(out / "result.json", res)
    K.log(
        f"mtp_rerecord {a.name}: ok, {a.recaptures} re-records, "
        f"unchanged {res['inventory_unchanged']}"
    )
    from live_engine_reconfig.experiments.summarize import mtp_table

    print(mtp_table([res]))


if __name__ == "__main__":
    main()
