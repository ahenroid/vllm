# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""File-based job queue shared by engines (consumers) and agents (producers).

Layout under `<root>/<tier>/`: `pending/`, `running/` and `done/` hold one JSON
file per job, and `status.json` is the engine's heartbeat. All writes are
write-temp-then-rename, so a crash never leaves a half-written job behind.
`<root>/leaderboard.jsonl` and `<root>/board.md` are shared across tiers.
"""

import fcntl
import json
import os
import time
import uuid
from pathlib import Path

DEFAULT_ROOT = os.environ.get(
    "LIVE_ENGINE_RECONFIG_ROOT", os.path.expanduser("~/live_engine_reconfig_runs")
)

_SUMMARY_KEYS = ("id", "tier", "agent", "note", "ok", "stage", "token_match")


def _atomic_write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def append_locked(path: Path, text: str) -> None:
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(text)
        fcntl.flock(f, fcntl.LOCK_UN)


class Tier:
    def __init__(self, root: str, name: str):
        self.root = Path(root)
        self.name = name
        self.dir = self.root / name

    def ensure(self) -> None:
        for sub in ("pending", "running", "done"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)

    def list(self, state: str) -> list[dict]:
        out = []
        for p in sorted((self.dir / state).glob("*.json")):
            try:
                out.append(json.loads(p.read_text()))
            except (OSError, json.JSONDecodeError):
                continue
        return out

    def submit(
        self, source: str, agent: str, note: str = "", trace: bool = False
    ) -> str:
        self.ensure()
        job_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        job = {
            "id": job_id,
            "tier": self.name,
            "agent": agent,
            "note": note,
            "trace": trace,
            "submitted_at": time.time(),
            "source": source,
        }
        _atomic_write(self.dir / "pending" / f"{job_id}.json", job)
        return job_id

    def claim_next(self) -> dict | None:
        for p in sorted((self.dir / "pending").glob("*.json")):
            dst = self.dir / "running" / p.name
            try:
                os.replace(p, dst)
            except FileNotFoundError:
                continue
            return json.loads(dst.read_text())
        return None

    def finish(self, job: dict, result: dict) -> None:
        record = {
            "id": job["id"],
            "tier": self.name,
            "agent": job.get("agent"),
            "note": job.get("note"),
            "finished_at": time.time(),
            "wait_s": round(time.time() - job.get("submitted_at", time.time()), 1),
            **result,
        }
        _atomic_write(self.dir / "done" / f"{job['id']}.json", record)
        (self.dir / "running" / f"{job['id']}.json").unlink(missing_ok=True)
        summary = {k: record.get(k) for k in _SUMMARY_KEYS}
        summary["correctness"] = record.get("correctness")
        if record.get("speedup"):
            summary["decode_geomean"] = round(record["speedup"]["decode_geomean"], 4)
            summary["prefill"] = round(record["speedup"]["prefill"], 4)
            if "drift_pct" in record.get("baseline", {}):
                summary["drift_pct"] = round(record["baseline"]["drift_pct"], 2)
        append_locked(self.root / "leaderboard.jsonl", json.dumps(summary) + "\n")

    def result(self, job_id: str) -> dict | None:
        p = self.dir / "done" / f"{job_id}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def write_status(self, status: dict) -> None:
        self.ensure()
        _atomic_write(self.dir / "status.json", {**status, "updated_at": time.time()})

    def status(self) -> dict:
        p = self.dir / "status.json"
        return json.loads(p.read_text()) if p.exists() else {"state": "absent"}

    def stop_requested(self) -> bool:
        return (self.dir / "STOP").exists()
