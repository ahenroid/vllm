# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Markdown tables from saved runs. Each driver prints its own table at the end;
this also works afterwards on any number of runs:

    python -m live_engine_reconfig.experiments.summarize code_swap q06_on q06_off
    python -m live_engine_reconfig.experiments.summarize startup nemo_cold nemo_warm
    python -m live_engine_reconfig.experiments.summarize fusion_cost nemo

Run names are directories under `$LIVE_ENGINE_RECONFIG_RUNS_DIR/<driver>/`
(globs allowed).
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from live_engine_reconfig.experiments import common as K


def _f(x, nd=2) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        if x and abs(x) < 0.1:
            return f"{x:.3g}"
        if abs(x) >= 1e6:
            return "off"  # a threshold set out of reach (calibration)
        return f"{x:.{nd}f}"
    return str(x)


def _rng(xs, nd=2) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    lo, hi = min(xs), max(xs)
    return _f(lo, nd) if lo == hi else f"{_f(lo, nd)}–{_f(hi, nd)}"


def _table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(_f(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _results(rows) -> str:
    c: dict[str, int] = defaultdict(int)
    for r in rows:
        c[str(r)] += 1
    return ", ".join(f"{k} x{v}" for k, v in c.items())


# ---- code_swap -------------------------------------------------------------
def _case_hits(hits, case: str) -> list[int]:
    """Calls of `case`'s code per rank, from the nested hit counters of a gate."""
    out: list[int] = []
    if isinstance(hits, dict):
        if isinstance(hits.get("hits"), dict):
            out.append(
                sum(
                    v
                    for k, v in hits["hits"].items()
                    if k == case or k.startswith(case + ":")
                )
            )
        else:
            for v in hits.values():
                out += _case_hits(v, case)
    elif isinstance(hits, list):
        for v in hits:
            out += _case_hits(v, case)
    return out


def code_swap_table(res: dict) -> str:
    by = defaultdict(list)
    for r in res.get("solo", []):
        by[r["case"]].append(r)
    rows = []
    for case, rs in by.items():
        t = [r.get("timings") or {} for r in rs]
        hits = rs[0].get("hits_per_rank") or _case_hits(rs[0].get("hits"), case)
        rows.append(
            [
                case,
                len(rs),
                _results(r["result"] for r in rs),
                _rng([r["e2e_s"] for r in rs]),
                _rng([x.get("rebuild") for x in t]),
                _rng([x.get("verify") for x in t]),
                _rng(
                    [
                        r["gate_mean"]
                        if not isinstance(r["gate_mean"], list)
                        else max(r["gate_mean"])
                        for r in rs
                    ],
                    3,
                ),
                _rng([r["undo_e2e_s"] for r in rs]),
                json.dumps(hits) if hits else "-",
            ]
        )
    out = [
        _table(
            [
                "case",
                "n",
                "results",
                "apply s",
                "rebuild s",
                "verify s",
                "gate mean abs nats",
                "undo s",
                "hits per rank (first rep)",
            ],
            rows,
        )
    ]
    if res.get("partial"):
        out.append(
            _table(
                ["partial change (core 0 only)", "status", "result", "refused"],
                [
                    [r["case"], r["status"], r["result"], r["refused"]]
                    for r in res["partial"]
                ],
            )
        )
    if res.get("load"):
        rows = []
        for r in res["load"]:
            put, rev = r.get("put") or {}, r.get("revert") or {}
            rows.append(
                [
                    r["case"],
                    r["rep"],
                    put.get("result", "-"),
                    f"{sum(r['failed'].values())} / {r['n']}",
                    put.get("failed_in_window"),
                    put.get("output_pause_s"),
                    put.get("e2e_s"),
                    rev.get("e2e_s"),
                    rev.get("output_pause_s"),
                ]
            )
        out.append(
            _table(
                [
                    "case under load",
                    "rep",
                    "result",
                    "failed / sent",
                    "failed in apply window",
                    "pause during apply s",
                    "apply s",
                    "undo s",
                    "pause during undo s",
                ],
                rows,
            )
        )
    return "\n\n".join(out)


# ---- perf_gate -------------------------------------------------------------
def perf_gate_table(res: dict) -> str:
    rows = []
    groups = defaultdict(list)
    for r in res["rows"]:
        groups[
            (
                r["stage"],
                r["case"],
                json.dumps(r["opts"]),
                r["mode"],
                ",".join(r["workload"])
                if isinstance(r["workload"], list)
                else r["workload"],
            )
        ].append(r)
    for (stage, case, opts, mode, wl), rs in groups.items():
        keys = sorted({k for r in rs for k in r["slowdown_pct"]})
        slow = "; ".join(
            f"{k} {_rng([r['slowdown_pct'].get(k) for r in rs], 1)}" for k in keys
        )
        thr = "; ".join(
            f"{k} {_rng([r['threshold_pct'].get(k) for r in rs], 1)}" for k in keys
        )
        rej = sum(r["result"] != "applied" for r in rs)
        pause = [r.get("output_pause_s") for r in rs]
        rows.append(
            [
                stage,
                case,
                opts if opts != "{}" else "",
                mode,
                wl,
                len(rs),
                f"{rej}/{len(rs)}",
                slow,
                thr,
                _rng([r["gate_s"] for r in rs], 1),
                _rng(pause, 2),
            ]
        )
    t = _table(
        [
            "stage",
            "case",
            "params",
            "mode",
            "workload",
            "n",
            "rejected",
            "slowdown % (range)",
            "threshold %",
            "gate time s",
            "output pause s",
        ],
        rows,
    )
    unchanged = [r for r in res["rows"] if r["stage"] in ("noop", "passthrough")]
    if unchanged:
        fp = sum(r["result"] != "applied" for r in unchanged)
        t += f"\n\nUnchanged or pass-through rejected: {fp} of {len(unchanged)}."
    return t


# ---- mtp_rerecord ----------------------------------------------------------
def mtp_table(results: list[dict]) -> str:
    rows = []
    for r in results:
        a = r["args"]
        steps = r.get("recaptures", [])
        rows.append(
            [
                a["name"],
                a["nspec"],
                a["cudagraph_mode"],
                "off" if a["no_fuse_ar"] else "on",
                a["launch_blocking"],
                a["recaptures"],
                len(steps),
                ", ".join(_f(s["wall_s"], 1) for s in steps),
                (r.get("noise_floor") or {}).get("mean_abs"),
                _rng([s["vs_stock"]["mean_abs"] for s in steps], 4),
                json.dumps(r.get("inventory_unchanged", {})),
                r.get("outcome") or r.get("watchdog", "incomplete"),
            ]
        )
    return _table(
        [
            "run",
            "spec tokens",
            "cudagraph_mode",
            "fusion",
            "launch blocking",
            "requested",
            "completed",
            "s per re-record",
            "noise floor nats",
            "after re-record nats",
            "inventory unchanged",
            "outcome",
        ],
        rows,
    )


# ---- compile_swap ----------------------------------------------------------
def compile_table(results: list[dict]) -> str:
    rows = []
    for r in results:
        for s in r.get("steps", []):
            sp = s.get("speed") or {}
            rows.append(
                [
                    r["args"]["name"],
                    s["step"],
                    s.get("total_s") or s.get("recapture_s"),
                    s.get("wall_s"),
                    s.get("from_disk") and all(s["from_disk"]),
                    s.get("counter_after_33_tokens"),
                    sp.get("decode_tok_s"),
                    sp.get("prefill_tok_s"),
                ]
            )
    return _table(
        [
            "run",
            "step",
            "rebuild s",
            "wall s",
            "from disk",
            "attention counter",
            "decode tok/s",
            "prefill tok/s",
        ],
        rows,
    )


# ---- startup ---------------------------------------------------------------
def startup_table(results: list[dict]) -> str:
    rows = []
    for r in results:
        rep = r.get("reported") or {}
        pc = (r.get("page_cache_at_launch") or {}).get("fraction")
        pr = r.get("probe") or {}
        rows.append(
            [
                r["args"]["name"],
                pc,
                r.get("t_health_s"),
                r.get("t_first_s"),
                rep.get("weights_s"),
                rep.get("init_engine_s"),
                rep.get("init_compile_s") or rep.get("torch_compile_s"),
                rep.get("graph_capture_s"),
                ",".join(rep.get("jit_modules", [])) or "none",
                pr.get("decode_tok_s"),
                pr.get("prefill_3002_s"),
                (r.get("host_at_launch") or {}).get("loadavg", ["-"])[0],
                r.get("outcome"),
            ]
        )
    t = _table(
        [
            "run",
            "page cache resident",
            "to /health s",
            "to first completion s",
            "weights s",
            "engine init s",
            "compile s",
            "graph capture s",
            "JIT modules built",
            "decode tok/s",
            "prefill 3002 s",
            "load avg",
            "outcome",
        ],
        rows,
    )
    names = list(dict.fromkeys(k for r in results for k in (r.get("phases") or {})))
    if names:
        t += "\n\n" + _table(
            ["phase s"] + [r["args"]["name"] for r in results],
            [[n] + [(r.get("phases") or {}).get(n) for r in results] for n in names],
        )
    return t


# ---- fusion_cost -----------------------------------------------------------
def fusion_table(base: Path) -> str:
    runs = {"on": [], "off": []}
    for f in sorted((base / "runs").glob("*/result.json")):
        r = json.loads(f.read_text())
        if r.get("outcome") == "ok":
            runs[r["setting"]].append(r)
    if not runs["on"] or not runs["off"]:
        return f"need finished on and off runs under {base / 'runs'}"
    med = statistics.median
    rows = []
    conc = sorted({int(c) for r in runs["on"] for c in r["bench"]["concurrency"]})
    for c in conc:
        for m in ("decode_tok_s", "total_tok_s", "ttft_median_s"):
            v = {
                s: [r["bench"]["concurrency"][str(c)][m] for r in rs]
                for s, rs in runs.items()
            }
            on, off = med(v["on"]), med(v["off"])
            rows.append(
                [
                    c,
                    m,
                    round(on, 3),
                    round(off, 3),
                    f"{100 * (off - on) / on:+.1f}%",
                    _rng(v["on"], 3),
                    _rng(v["off"], 3),
                ]
            )
    t = _table(
        [
            "concurrency",
            "metric",
            "fusion on",
            "fusion off",
            "off vs on",
            "on runs",
            "off runs",
        ],
        rows,
    )
    rows = []
    for n in sorted({int(k) for r in runs["on"] for k in r["bench"]["prefill"]}):
        v = {
            s: [r["bench"]["prefill"][str(n)]["latency_s"] for r in rs]
            for s, rs in runs.items()
        }
        on, off = med(v["on"]), med(v["off"])
        rows.append(
            [
                n,
                round(on, 3),
                round(off, 3),
                f"{100 * (off - on) / on:+.1f}%",
                _rng(v["on"], 3),
                _rng(v["off"], 3),
            ]
        )
    t += "\n\n" + _table(
        ["prefill tokens", "on s", "off s", "off vs on", "on runs", "off runs"], rows
    )
    rows = [
        [
            f"{r['setting']}{r['run']}",
            r.get("t_health_s"),
            (r.get("host_at_launch") or {}).get("loadavg"),
            r.get("fusions_line"),
        ]
        for rs in runs.values()
        for r in rs
    ]
    return t + "\n\n" + _table(["run", "to /health s", "load avg", "fusions"], rows)


# ---- restart_overlap -------------------------------------------------------
def overlap_table(results: list[dict]) -> str:
    rows = []
    for r in results:
        w = r.get("windows") or {}
        b, o = w.get("before") or {}, w.get("overlap") or {}
        so = r.get("streams_open_at_switch") or {}
        pk = r.get("peak_mib_since_change") or {}
        rows.append(
            [
                r["args"]["name"],
                r.get("b_start_to_ready_s"),
                r.get("overlap_s"),
                f"{sum((r.get('failed') or {}).values())} of {r.get('n_requests', 0)}",
                f"{so.get('completed', '-')} of {so.get('n', '-')}",
                r.get("output_pause_s"),
                f"{_f(b.get('ttft_p50'), 3)} / {_f(b.get('ttft_p99'), 3)}",
                f"{_f(o.get('ttft_p50'), 3)} / {_f(o.get('ttft_p99'), 3)}",
                f"{_f(o.get('itl_p50'), 3)} / {_f(o.get('itl_p99'), 3)}",
                _rng(list((pk.get("A") or {}).values()), 0),
                _rng(list((pk.get("B") or {}).values()), 0),
                r.get("cpu_busy_during_b_start"),
            ]
        )
    t = _table(
        [
            "run",
            "B start to ready s",
            "overlap s",
            "failed",
            "streams at switch completed",
            "longest output gap s",
            "TTFT p50/p99 before",
            "TTFT p50/p99 overlap",
            "ITL p50/p99 overlap",
            "peak MiB A GPUs",
            "peak MiB B GPUs",
            "CPU busy during B start",
        ],
        rows,
    )
    names = list(dict.fromkeys(k for r in results for k in (r.get("b_phases") or {})))
    if names:
        t += "\n\n" + _table(
            ["B start phase s"] + [r["args"]["name"] for r in results],
            [[n] + [(r.get("b_phases") or {}).get(n) for r in results] for n in names],
        )
    return t


def _load(driver: str, patterns: list[str]) -> list[dict]:
    out = []
    for pat in patterns:
        for d in sorted((K.RUNS / driver).glob(pat)):
            f = d / "result.json"
            if f.exists():
                r = json.loads(f.read_text())
                r.setdefault("args", {}).setdefault("name", d.name)
                w = d / "watchdog.json"
                if w.exists():
                    r["watchdog"] = json.loads(w.read_text())["outcome"]
                out.append(r)
    return out


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    driver, pats = sys.argv[1], sys.argv[2:]
    if driver == "fusion_cost":
        for p in pats:
            print(fusion_table(K.RUNS / "fusion_cost" / p))
        return
    results = _load(driver, pats)
    if not results:
        sys.exit(f"no result.json under {K.RUNS / driver} matching {pats}")
    one = {"code_swap": code_swap_table, "perf_gate": perf_gate_table}
    many = {
        "mtp_rerecord": mtp_table,
        "compile_swap": compile_table,
        "startup": startup_table,
        "restart_overlap": overlap_table,
    }
    if driver in one:
        for r in results:
            print(f"## {r['args'].get('name')}\n\n{one[driver](r)}\n")
    elif driver in many:
        print(many[driver](results))
    else:
        sys.exit(f"unknown driver {driver}")


if __name__ == "__main__":
    main()
