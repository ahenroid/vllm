# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Agent-facing CLI.

```
python -m live_engine_reconfig.cli submit --tier fast cand.py [--trace] [--note "..."]
python -m live_engine_reconfig.cli status
python -m live_engine_reconfig.cli result <job_id>
python -m live_engine_reconfig.cli leaderboard [-n 20]
python -m live_engine_reconfig.cli post "found X, trying Y"
python -m live_engine_reconfig.cli read [-n 50]
```
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from live_engine_reconfig import jobq as q


def _agent() -> str:
    default = f"{os.uname().nodename}:{os.getppid()}"
    return os.environ.get("LIVE_ENGINE_RECONFIG_AGENT", default)


def cmd_submit(a: argparse.Namespace) -> int:
    tier = q.Tier(a.root, a.tier)
    if tier.status().get("state") in ("absent", "stopped"):
        print(f"warning: tier {a.tier!r} has no running engine", file=sys.stderr)
    job_id = tier.submit(Path(a.file).read_text(), _agent(), a.note, a.trace)
    if a.no_wait:
        print(json.dumps({"id": job_id}))
        return 0
    deadline = time.time() + a.timeout
    while time.time() < deadline:
        res = tier.result(job_id)
        if res is not None:
            print(json.dumps(res, indent=1))
            return 0 if res.get("ok") else 1
        time.sleep(1.0)
    print(json.dumps({"id": job_id, "error": "timed out waiting; use `result`"}))
    return 2


def cmd_status(a: argparse.Namespace) -> int:
    root = Path(a.root)
    tiers = (
        sorted(p for p in root.iterdir() if (p / "pending").is_dir())
        if root.exists()
        else []
    )
    out = {}
    for d in tiers:
        st = q.Tier(a.root, d.name).status()
        if not a.verbose:
            st.pop("baseline", None)
        st["pending"] = len(list((d / "pending").glob("*.json")))
        st["age_s"] = round(time.time() - st.get("updated_at", time.time()), 1)
        out[d.name] = st
    print(json.dumps(out, indent=1))
    return 0


def cmd_result(a: argparse.Namespace) -> int:
    for d in Path(a.root).iterdir():
        p = d / "done" / f"{a.job_id}.json"
        if p.exists():
            print(p.read_text())
            return 0
    print(f"no result for {a.job_id} yet", file=sys.stderr)
    return 1


def cmd_leaderboard(a: argparse.Namespace) -> int:
    p = Path(a.root) / "leaderboard.jsonl"
    rows = (
        [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    )
    if a.best:
        rows = sorted(
            (r for r in rows if r.get("ok")),
            key=lambda r: r.get("decode_geomean", 0),
            reverse=True,
        )[: a.n]
    else:
        rows = rows[-a.n :]
    for r in rows:
        print(json.dumps(r))
    return 0


def cmd_post(a: argparse.Namespace) -> int:
    Path(a.root).mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%H:%M:%S")
    line = f"- [{stamp}] **{_agent()}**: {a.message}\n"
    q.append_locked(Path(a.root) / "board.md", line)
    return 0


def cmd_read(a: argparse.Namespace) -> int:
    p = Path(a.root) / "board.md"
    if p.exists():
        print("".join(p.read_text().splitlines(keepends=True)[-a.n :]), end="")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="live_engine_reconfig")
    p.add_argument("--root", default=q.DEFAULT_ROOT)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("submit")
    s.add_argument("file")
    s.add_argument("--tier", default="fast")
    s.add_argument("--note", default="")
    s.add_argument(
        "--trace", action="store_true", help="return a per-kernel decode profile"
    )
    s.add_argument("--no-wait", action="store_true")
    s.add_argument("--timeout", type=float, default=1800)
    s.set_defaults(fn=cmd_submit)

    s = sub.add_parser("status")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("result")
    s.add_argument("job_id")
    s.set_defaults(fn=cmd_result)

    s = sub.add_parser("leaderboard")
    s.add_argument("-n", type=int, default=20)
    s.add_argument("--best", action="store_true")
    s.set_defaults(fn=cmd_leaderboard)

    s = sub.add_parser("post")
    s.add_argument("message")
    s.set_defaults(fn=cmd_post)

    s = sub.add_parser("read")
    s.add_argument("-n", type=int, default=50)
    s.set_defaults(fn=cmd_read)

    a = p.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
