# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""L0 and L1 swaps through `PUT /v1/admin/engine`.

Starts `vllm serve` with the admin extension, then for each case: apply, check
`GET`, undo (`{"revert": true}`), `--reps` times. Optionally:

- `--load`: each case once more under open-loop load (`--rate` requests/s for 75 s,
  the change at 15 s, the undo 12 s after it), plus a no-change control; reports
  failed requests and the longest output pause in the apply and undo windows.
- `--partial`: a change addressed to core 0 only, which the planner must refuse
  at validate (DP/EP cores step in lockstep, so a subset would hang the group).

Examples (see README.md for the full list):

    # Qwen3-0.6B, compile on, then off
    python -m live_engine_reconfig.experiments.code_swap --preset q06 --gpus 7 \\
        --name q06_on --cases q06 --load
    # Every rank: DP=2; DP=2 with EP and the Triton MoE backend
    python -m live_engine_reconfig.experiments.code_swap --preset q06dp2 --gpus 6,7 \\
        --name dp2 --cases ranks --reps 10
    python -m live_engine_reconfig.experiments.code_swap --preset q30dp2 --gpus 4,5 \\
        --name ep_triton --cases ranks,moe --moe-backend triton --partial \\
        --verify '{"require_hits": true}'
    # Nemotron chunk-scan swap under 2 requests/s, coverage gate on
    python -m live_engine_reconfig.experiments.code_swap --preset nemo --gpus 2,3 \\
        --name nemo_load --cases nemo_load --reps 0 --load --load-reps 3 \\
        --verify '{"require_hits": true}'
"""

import argparse
import asyncio
import json
import time

from live_engine_reconfig.experiments import cases as C
from live_engine_reconfig.experiments import common as K
from live_engine_reconfig.experiments import loadgen as G


def add_server_args(p: argparse.ArgumentParser, port: int) -> None:
    p.add_argument("--preset", required=True, choices=sorted(K.PRESETS))
    p.add_argument("--model", help="model path or id (default: the preset's)")
    p.add_argument("--gpus", required=True, help="CUDA_VISIBLE_DEVICES")
    p.add_argument("--port", type=int, default=port)
    p.add_argument("--name", required=True, help="run name (output directory)")
    p.add_argument("--compile", choices=["on", "off"], default="on")
    p.add_argument("--nspec", type=int, default=0, help="MTP speculative tokens")
    p.add_argument(
        "--no-fuse-ar",
        action="store_true",
        help="turn off the all-reduce + RMSNorm fusion pass",
    )
    p.add_argument("--moe-backend")
    p.add_argument(
        "--engine-json",
        default="{}",
        help="extra engine arguments as JSON, e.g. '{\"max_num_seqs\": 32}'",
    )
    p.add_argument("--force", action="store_true", help="start on busy GPUs")
    p.add_argument("--boot-timeout", type=float, default=3600)


def start_server(a, out, exp_env=None) -> tuple[K.Server, dict]:
    kw = K.engine_kwargs(
        a.preset,
        a.model,
        compile=a.compile == "on",
        nspec=a.nspec,
        fuse_ar=not a.no_fuse_ar,
        moe_backend=a.moe_backend,
        **json.loads(a.engine_json),
    )
    K.require_free(a.gpus, a.force)
    info = {
        "engine": kw,
        "gpus": a.gpus,
        "commit": K.git_rev(),
        "host_at_launch": K.host_snapshot(),
    }
    env = K.run_env(out, a.gpus, extra=exp_env)
    srv = K.Server(
        out,
        K.serve_cmd(kw, a.port, a.preset),
        env,
        a.port,
        timeout=a.boot_timeout + 6 * 3600,
    ).start()
    info["boot_s"] = srv.wait_ready(a.boot_timeout)
    if info["boot_s"] is None:
        srv.kill()
        K.save_json(out / "result.json", info)
        raise SystemExit(f"server did not start; see {out / 'server.log'}")
    K.log(f"{out.name}: server ready after {info['boot_s']:.0f} s")
    return srv, info


def row(case: str, rep, r: dict, undo: dict | None = None) -> dict:
    """One line of the summary table from a PUT (and its revert)."""
    b = r.get("body") or {}
    g = b.get("gate") or {}
    hits = g.get("hits") or {}
    cov = g.get("coverage") or {}
    return {
        "case": case,
        "rep": rep,
        "status": r.get("status"),
        "result": b.get("result") or ("refused" if "refused" in b else None),
        "refused": b.get("refused"),
        "level": b.get("level"),
        "e2e_s": r.get("e2e_s"),
        "timings": b.get("timings"),
        "gate_mean": g.get("per_core_mean_abs"),
        "gate_max": g.get("per_core_max_abs"),
        "greedy_match": (sum(g["greedy_match"]), len(g["greedy_match"]))
        if g.get("greedy_match")
        else None,
        "recapture_s": b.get("recapture_s"),
        "hits_per_rank": cov.get("hits_per_rank"),
        "hits": hits,
        "perf": b.get("perf"),
        "failed_phase": b.get("failed_phase"),
        "undo_e2e_s": (undo or {}).get("e2e_s"),
        "undo_timings": ((undo or {}).get("body") or {}).get("timings"),
        "undo_result": ((undo or {}).get("body") or {}).get("result"),
    }


def solo(adm: K.Admin, out, names, reps, opts, verify) -> list[dict]:
    rows = []
    for rep in range(reps):
        for case in names:
            r = adm.put(C.body(case, **opts, **verify))
            undo = None
            if (r.get("body") or {}).get("result") == "applied" and case != "baseline":
                time.sleep(1)
                undo = adm.revert()
            K.save_json(
                out / "cases" / f"{case}_r{rep}.json",
                {"put": r, "revert": undo, "get": adm.get()},
            )
            rows.append(row(case, rep, r, undo))
            K.log(
                f"{out.name}: {case} rep {rep}: {rows[-1]['result']} "
                f"{rows[-1]['e2e_s']} s gate {rows[-1]['gate_mean']}"
            )
    return rows


def partial(adm: K.Admin, out, names, opts) -> list[dict]:
    """Each change sent to core 0 only; with more than one engine core (DP) the
    planner must refuse it at validate. With one core (TP=1 or TP>1, no DP) core 0
    is the whole group and the change goes through like any other."""
    rows = []
    for case in names:
        if case == "baseline":
            continue
        r = adm.put({**C.body(case, **opts), "cores": [0]})
        undo = None
        if (r.get("body") or {}).get("result") == "applied":
            undo = adm.revert()
        K.save_json(out / "cases" / f"{case}_partial.json", {"put": r, "revert": undo})
        rows.append(row(case + "@core0", 0, r, undo))
    return rows


def under_load(adm, out, a, names, opts, verify, prompts, model) -> list[dict]:
    rows = []
    for rep in range(a.load_reps):
        for i, case in enumerate(["control", *names]):
            info: dict = {}

            async def hook(t0, case=case, info=info):
                await asyncio.sleep(a.t_change)
                if case == "control":
                    return
                loop = asyncio.get_running_loop()
                info["put"] = await loop.run_in_executor(
                    None, adm.put, C.body(case, **opts, **verify)
                )
                if (info["put"].get("body") or {}).get("result") == "applied":
                    await asyncio.sleep(a.t_undo)
                    info["revert"] = await loop.run_in_executor(None, adm.revert)

            t0, recs, _ = G.run_load(
                a.port,
                a.rate,
                a.load_dur,
                prompts,
                a.load_tokens,
                model,
                seed=100 * rep + i,
                hook=hook,
                logprobs=a.load_logprobs,
            )
            res = {
                "case": case,
                "rep": rep,
                "rate": a.rate,
                "n": len(recs),
                "failed": G.failures(recs, a.load_tokens),
                "before": G.summarize(recs, t0 + 1, t0 + a.t_change - 1),
            }
            for key in ("put", "revert"):
                if key in info and info[key].get("t1"):
                    lo, hi = info[key]["t0"], info[key]["t1"]
                    res[key] = {
                        "status": info[key]["status"],
                        "e2e_s": info[key].get("e2e_s"),
                        "result": (info[key].get("body") or {}).get("result"),
                        "window": G.summarize(recs, lo, hi),
                        "failed_in_window": sum(
                            1
                            for r in recs
                            if lo - 2 <= r["t_send"] <= hi + 2
                            and not G.ok(r, a.load_tokens)
                        ),
                        "output_pause_s": G.global_gap(recs, lo - 2, hi + 2),
                    }
            K.save_json(
                out / "cases" / f"{case}_load_r{rep}.json", {**res, "raw": info}
            )
            K.save_json(
                out / "cases" / f"{case}_load_r{rep}_requests.json", G.slim(recs, t0)
            )
            rows.append(res)
            K.log(
                f"{out.name}: load {case} rep {rep}: failed {res['failed']} pause "
                f"{(res.get('put') or {}).get('output_pause_s')}"
            )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_server_args(p, 8137)
    p.add_argument(
        "--cases",
        default="q06",
        help="comma-separated case sets or case names (cases.py)",
    )
    p.add_argument("--reps", type=int, default=3, help="solo repetitions")
    p.add_argument("--delay", type=float, default=0.05, help="L0 slow delay, s")
    p.add_argument("--iters", type=int, help="L1 slow extra operations")
    p.add_argument("--verify", default="{}", help="verify options, JSON")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--load", action="store_true")
    p.add_argument("--load-reps", type=int, default=1)
    p.add_argument("--rate", type=float, default=2.0)
    p.add_argument("--load-dur", type=float, default=75)
    p.add_argument("--load-tokens", type=int, default=512)
    p.add_argument("--load-logprobs", type=int, default=1)
    p.add_argument("--t-change", type=float, default=15)
    p.add_argument("--t-undo", type=float, default=12)
    a = p.parse_args()

    names = [n for s in a.cases.split(",") for n in C.CASE_SETS.get(s, [s])]
    out = K.run_dir("code_swap", a.name)
    srv, info = start_server(a, out)
    kw = info["engine"]
    opts = {
        "delay": a.delay,
        "iters": a.iters,
        "max_num_seqs": kw.get("max_num_seqs", 64),
    }
    verify = json.loads(a.verify)
    adm = K.Admin(a.port)
    res = {**info, "cases": names, "verify": verify, "first_get": adm.get()}
    try:
        res["solo"] = solo(adm, out, names, a.reps, opts, verify)
        K.save_json(out / "result.json", res)
        if a.partial:
            res["partial"] = partial(adm, out, names, opts)
            K.save_json(out / "result.json", res)
        if a.load:
            tok = K.tokenizer(kw["model"], bool(kw.get("trust_remote_code")))
            prompts = K.token_prompts(tok, 48, 512)
            res["load"] = under_load(
                adm, out, a, names, opts, verify, prompts, a.preset
            )
    finally:
        res["last_get"] = adm.get()
        K.save_json(out / "result.json", res)
        srv.stop()
        K.wait_gpus_free(a.gpus)
    from live_engine_reconfig.experiments.summarize import code_swap_table

    print(code_swap_table(res))


if __name__ == "__main__":
    main()
