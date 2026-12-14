# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal worker-side two-phase commit for a candidate swap, with fault injection.

Methods (all return an ack dict and never raise, so one failing rank does not hide
the others' answers):

- `prepare(rev, spec)`: load and validate the candidate next to the running model;
  the model is not touched. No collectives.
- `commit(rev)`: apply the prepared candidate to the model (local, no collectives).
- `rebuild(rev)`: re-record CUDA graphs. Collective across TP ranks, so every rank
  must call it.
- `abort(rev)`: drop a prepared candidate, or undo a committed one (local, no
  collectives; if graphs were re-recorded after commit the coordinator calls
  `rebuild` afterwards, on every rank, only when every undo succeeded).
- `revision()`: the rank's revision and state.

`spec` is `{"name", "src", "fault": {"phase", "rank", "kind", "hang_s"}}`. `phase` is
one of prepare, commit, undo; `kind` is raise or hang. A fault applies only on the
TP rank named in `rank`.
"""

import time
import traceback

from live_engine_reconfig.worker_ext import HotReloadExtension


class TwoPhaseExtension(HotReloadExtension):
    _rev: int = 0
    _state: str = "stable"  # stable | prepared | committed
    _pending_rev: int | None = None
    _spec: dict | None = None
    _mod = None
    _undo = None

    def _fault(self, phase: str) -> None:
        f = (self._spec or {}).get("fault")
        if not f or f.get("phase") != phase or f.get("rank") != self.rank:
            return
        if f.get("kind") == "hang":
            time.sleep(float(f.get("hang_s", 60)))
        else:
            raise RuntimeError(f"injected fault: {phase} on rank {self.rank}")

    def _ack(self, ok: bool, t0: float, **kw) -> dict:
        return {
            "ok": ok,
            "rank": self.rank,
            "rev": self._rev,
            "state": self._state,
            "s": round(time.perf_counter() - t0, 4),
            **kw,
        }

    def revision(self) -> dict:
        return {"rank": self.rank, "rev": self._rev, "state": self._state}

    def prepare(self, rev: int, spec: dict) -> dict:
        t0 = time.perf_counter()
        try:
            self._spec = spec
            self._fault("prepare")
            self._mod = self._load_candidate_module(spec["name"], spec["src"])
            if not (hasattr(self._mod, "apply") or hasattr(self._mod, "forward")):
                raise AttributeError("candidate defines neither forward() nor apply()")
            self._pending_rev, self._state = rev, "prepared"
            return self._ack(True, t0)
        except Exception:
            self._pending_rev, self._state, self._mod = None, "stable", None
            return self._ack(False, t0, error=traceback.format_exc(limit=3))

    def commit(self, rev: int) -> dict:
        t0 = time.perf_counter()
        try:
            if self._state != "prepared" or self._pending_rev != rev:
                raise RuntimeError(f"commit({rev}) in state {self._state}")
            self._fault("commit")
            model, mod = self.model_runner.model, self._mod
            if hasattr(mod, "apply"):
                self._undo = mod.apply(model)
            else:
                import types as _t

                model.forward = _t.MethodType(mod.forward, model)

                def _undo() -> None:
                    model.__dict__.pop("forward", None)

                self._undo = _undo
            self._rev, self._state = rev, "committed"
            return self._ack(True, t0)
        except Exception:
            return self._ack(False, t0, error=traceback.format_exc(limit=3))

    def rebuild(self, rev: int) -> dict:
        t0 = time.perf_counter()
        try:
            return self._ack(True, t0, recapture_s=self._recapture_cuda_graphs())
        except Exception:
            return self._ack(False, t0, error=traceback.format_exc(limit=3))

    def abort(self, rev: int) -> dict:
        t0 = time.perf_counter()
        try:
            if self._state == "committed":
                self._fault("undo")
                if self._undo is not None:
                    self._undo()
                self._rev = max(0, self._rev - 1)
            self._undo, self._mod, self._pending_rev = None, None, None
            self._state = "stable"
            return self._ack(True, t0)
        except Exception:
            # Undo failed: this rank is still on the new revision. Fatal for the
            # revision invariant; the coordinator must escalate.
            return self._ack(False, t0, fatal=True, error=traceback.format_exc(limit=3))
