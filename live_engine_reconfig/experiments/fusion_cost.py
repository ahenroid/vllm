# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What turning off the all-reduce + RMSNorm fusion pass costs.

Servers in the order on, off, on, off, ... (`--runs` of each), each with its own
compile cache root per setting (the first server of a setting compiles, so its
start is longer). Per server: a warm-up, then `--reps` repetitions of a closed
batch at each `--concurrency` (512-token salted prompts, 256 output tokens, greedy,
streaming) and `--reps` single-request prefills at each `--prefill` length
(max_tokens 1). Each cell is the per-server median; the summary gives the median
over servers and the min-max of the per-server medians (overlapping ranges mean no
measurable difference). Finished servers are skipped on a rerun.

Example (Nemotron TP=2, MTP 2 tokens, prebuilt FlashInfer cache):

    python -m live_engine_reconfig.experiments.fusion_cost --preset nemo --nspec 2 \\
        --gpus 0,1 --name nemo --engine-json '{"max_model_len": 16384}' \\
        --fi-cache /data/fi_fixed
"""

import argparse
import json

from live_engine_reconfig.experiments import common as K
from live_engine_reconfig.experiments import loadgen as G


def bench(port, name, tok, a) -> dict:
    G.batch(port, K.token_prompts(tok, 8, 512, salt=999), 32, name)  # warm-up
    out: dict = {"concurrency": {}, "prefill": {}}
    for c in a.concurrency:
        reps = [
            G.batch(port, K.token_prompts(tok, c, 512, salt=1000 * c + r), 256, name)
            for r in range(a.reps)
        ]
        out["concurrency"][c] = {
            k: K.median([x[k] for x in reps if x[k] is not None])
            for k in ("decode_tok_s", "total_tok_s", "ttft_median_s")
        } | {"failed": sum(x["n"] - x["ok"] for x in reps), "reps": reps}
    for n in a.prefill:
        reps = [
            G.batch(port, K.token_prompts(tok, 1, n, salt=7000 + r), 1, name)
            for r in range(a.reps)
        ]
        out["prefill"][n] = {
            "latency_s": K.median([x["latency_median_s"] for x in reps]),
            "reps": reps,
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--name", required=True)
    p.add_argument("--preset", default="nemo", choices=sorted(K.PRESETS))
    p.add_argument("--model")
    p.add_argument("--gpus", required=True)
    p.add_argument("--port", type=int, default=8143)
    p.add_argument("--nspec", type=int, default=0)
    p.add_argument("--engine-json", default="{}")
    p.add_argument("--fi-cache", help="fixed FlashInfer JIT cache path")
    p.add_argument("--runs", type=int, default=3, help="servers per setting")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument(
        "--concurrency",
        type=lambda s: [int(x) for x in s.split(",")],
        default=[1, 8, 32, 64],
    )
    p.add_argument(
        "--prefill", type=lambda s: [int(x) for x in s.split(",")], default=[3002, 8192]
    )
    p.add_argument("--boot-timeout", type=float, default=3600)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    base = K.run_dir("fusion_cost", a.name)
    order = [(s, i) for i in range(1, a.runs + 1) for s in ("on", "off")]
    for setting, i in order:
        out = base / "runs" / f"{setting}{i}"
        done = out / "result.json"
        if done.exists() and json.loads(done.read_text()).get("outcome") == "ok":
            continue
        kw = K.engine_kwargs(
            a.preset,
            a.model,
            nspec=a.nspec,
            fuse_ar=setting == "on",
            **json.loads(a.engine_json),
        )
        K.require_free(a.gpus, a.force)
        extra = {
            "VLLM_CACHE_ROOT": str(base / f"cache_{setting}" / "vllm"),
            "TORCHINDUCTOR_CACHE_DIR": str(base / f"cache_{setting}" / "inductor"),
            "TRITON_CACHE_DIR": str(base / f"cache_{setting}" / "triton"),
        }
        if a.fi_cache:
            extra["FLASHINFER_WORKSPACE_BASE"] = a.fi_cache
        res: dict = {
            "setting": setting,
            "run": i,
            "engine": kw,
            "commit": K.git_rev(),
            "host_at_launch": K.host_snapshot(),
        }
        env = K.run_env(out, a.gpus, extra=extra)
        srv = K.Server(
            out,
            K.serve_cmd(kw, a.port, a.preset),
            env,
            a.port,
            timeout=a.boot_timeout + 3 * 3600,
        ).start()
        try:
            boot = srv.wait_ready(a.boot_timeout)
            if boot is None:
                res["outcome"] = srv.outcome or "server exited"
                continue
            res["t_health_s"] = round(boot, 1)
            log = srv.log.read_text(errors="replace")
            res["fusions_line"] = next(
                (x for x in log.splitlines() if "Enabled custom fusions" in x), None
            )
            tok = K.tokenizer(kw["model"], bool(kw.get("trust_remote_code")))
            res["bench"] = bench(a.port, a.preset, tok, a)
            res["outcome"] = "ok"
        finally:
            srv.stop()
            K.save_json(done, res)
            K.wait_gpus_free(a.gpus)
        K.log(f"fusion_cost {a.name}: {setting}{i} done, /health {res['t_health_s']} s")
    from live_engine_reconfig.experiments.summarize import fusion_table

    print(fusion_table(base))


if __name__ == "__main__":
    main()
