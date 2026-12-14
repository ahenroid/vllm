# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The performance gate (`verify.perf`) of `PUT /v1/admin/engine`.

One server; stages run in this order, each optional:

1. `--noop N`: N no-change PUTs with the gate on, plus `--passthrough` cases (both
   count as unchanged: any rejection is a false positive).
2. `--calibrate`: for each `--variants` parameter, apply with the gate's threshold
   out of reach, so the gate measures the slowdown but never rejects; then undo.
   Gives the slowdown each parameter produces on this host.
3. `--variants`: each slowed variant `--reps` times with the gate on, for every
   `--modes` (blocked, interleaved) and `--workloads` (decode, logprobs, both).

`--background-rate R` keeps R requests/s of load running during all stages and
reports its failed requests and output pauses.

Example runs:

    # No-change PUTs, then L0 (Sampler.__call__ sleep) and L1 (sampler
    # kernel with a dependent loop) at several strengths
    python -m live_engine_reconfig.experiments.perf_gate --preset q06 --gpus 7 \\
        --name q06_gate --noop 10 --passthrough L0s_pass,L1g_pass --calibrate \\
        --variants 'L0s_slow:delay=0.0006,0.0008,0.0012;L1g_slow:iters=32,64,128'
    # Logprob-path slowdowns need the logprob workload; interleaved mode
    python -m live_engine_reconfig.experiments.perf_gate --preset q06 --gpus 2 \\
        --name q06_gate2 --variants 'L0w_slow:delay=0.05;L1q_slow:iters=16' \\
        --workloads decode,logprobs --modes blocked,interleaved
    # Under 2 requests/s of background load
    python -m live_engine_reconfig.experiments.perf_gate --preset q06 --gpus 2 \\
        --name q06_gate_load --noop 10 --variants 'L0s_slow:delay=0.0008' \\
        --background-rate 2
"""

import argparse
import json
import time

from live_engine_reconfig.experiments import cases as C
from live_engine_reconfig.experiments import common as K
from live_engine_reconfig.experiments import loadgen as G
from live_engine_reconfig.experiments.code_swap import add_server_args, start_server


def parse_variants(spec: str) -> list[tuple[str, dict]]:
    """'L0s_slow:delay=0.0006,0.0008;L1g_slow:iters=64' -> [(case, opts), ...]."""
    out = []
    for part in filter(None, spec.split(";")):
        case, _, params = part.partition(":")
        if not params:
            out.append((case, {}))
            continue
        key, _, vals = params.partition("=")
        cast = int if key == "iters" else float
        out += [(case, {key: cast(v)}) for v in vals.split(",")]
    return out


def gate_row(stage, case, opts, mode, workload, r) -> dict:
    b = r.get("body") or {}
    perf = b.get("perf") or {}
    t = b.get("timings") or {}
    metrics = {k: v for k, v in perf.items() if isinstance(v, dict) and "pass" in v}
    return {
        "stage": stage,
        "case": case,
        "opts": opts,
        "mode": perf.get("mode", mode),
        "workload": workload,
        "status": r.get("status"),
        "result": b.get("result"),
        "failed_phase": b.get("failed_phase"),
        "perf_pass": perf.get("pass"),
        "slowdown_pct": {k: v["slowdown_pct"] for k, v in metrics.items()},
        "threshold_pct": {k: v["threshold_pct"] for k, v in metrics.items()},
        "stock_spread_pct": {k: v["stock_spread_pct"] for k, v in metrics.items()},
        "gate_s": round(sum(t.get(k, 0) for k in ("perf_pre", "perf_post")), 3),
        "switch_s": t.get("perf_switch"),
        "e2e_s": r.get("e2e_s"),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_server_args(p, 8140)
    p.add_argument("--noop", type=int, default=0)
    p.add_argument("--passthrough", default="", help="pass-through cases")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--variants", default="")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--modes", default="blocked")
    p.add_argument("--workloads", default="decode")
    p.add_argument("--perf-reps", type=int, default=5)
    p.add_argument("--k", type=float, default=3.0)
    p.add_argument("--min-pct", type=float, default=1.0)
    p.add_argument("--tol", type=float, default=0.1, help="logprob gate tolerance")
    p.add_argument("--background-rate", type=float, default=0.0)
    a = p.parse_args()

    out = K.run_dir("perf_gate", a.name)
    srv, info = start_server(a, out)
    adm = K.Admin(a.port)
    adm.get()
    mns = info["engine"].get("max_num_seqs", 64)
    rows: list[dict] = []
    res = {**info, "args": vars(a), "rows": rows}

    def perf(mode, workload, threshold=None):
        return {
            "reps": a.perf_reps,
            "k": a.k,
            "min_pct": a.min_pct,
            "mode": mode,
            "workload": workload,
            "threshold_pct": threshold,
        }

    def put(stage, case, opts, mode, workload, threshold=None):
        b = C.body(
            case,
            max_num_seqs=mns,
            **opts,
            tol=a.tol,
            perf=perf(mode, workload, threshold),
        )
        t_lo = time.time()
        r = adm.put(b)
        t_hi = time.time()
        if (r.get("body") or {}).get("result") == "applied" and case != "baseline":
            r["revert"] = adm.revert()
        n = sum(1 for x in rows if x["case"] == case)
        K.save_json(out / "cases" / f"{stage}_{case}_{n}.json", r)
        rows.append(gate_row(stage, case, opts, mode, workload, r))
        rows[-1]["window"] = (t_lo, t_hi)
        K.save_json(out / "result.json", res)
        x = rows[-1]
        K.log(
            f"{a.name}: {stage} {case} {opts} {mode}/{workload}: {x['result']} "
            f"slowdown {x['slowdown_pct']} threshold {x['threshold_pct']}"
        )

    bg = None
    if a.background_rate:
        kw = info["engine"]
        tok = K.tokenizer(kw["model"], bool(kw.get("trust_remote_code")))
        bg = G.Background(
            a.port, a.background_rate, K.token_prompts(tok, 48, 512), 256, a.preset
        ).start()
    modes, workloads = a.modes.split(","), a.workloads.split(",")
    try:
        for mode in modes:
            for wl in workloads:
                for _ in range(a.noop):
                    put("noop", "baseline", {}, mode, wl)
                for case in filter(None, a.passthrough.split(",")):
                    put("passthrough", case, {}, mode, wl)
        variants = parse_variants(a.variants)
        if a.calibrate:
            for case, opts in variants:
                put("calibrate", case, opts, "blocked", workloads[0], threshold=1e9)
        for mode in modes:
            for wl in workloads:
                for _ in range(a.reps):
                    for case, opts in variants:
                        put("detect", case, opts, mode, wl)
    finally:
        if bg is not None:
            t0, recs, _ = bg.stop()
            t_end = max((r["t_end"] for r in recs), default=t0)
            res["background"] = {
                "rate": a.background_rate,
                "n": len(recs),
                "failed": G.failures(recs, 256),
                "summary": G.summarize(recs, t0, t_end, 256),
            }
            for x in rows:
                x["output_pause_s"] = G.global_gap(recs, *x["window"])
            K.save_json(out / "background_requests.json", G.slim(recs, t0))
        for x in rows:
            x["window"] = [round(t, 3) for t in x["window"]]
        res["last_get"] = adm.get()
        K.save_json(out / "result.json", res)
        srv.stop()
        K.wait_gpus_free(a.gpus)
    from live_engine_reconfig.experiments.summarize import perf_gate_table

    print(perf_gate_table(res))
    print(json.dumps(res.get("background", {}), indent=1, default=str))


if __name__ == "__main__":
    main()
