# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker side of the `/v1/admin/engine` coordinator.

Every protocol method takes a leading `call_id` and echoes it in its ack, so the
coordinator can discard a reply that belongs to an earlier call (a worker that was
slow to answer a timed-out call otherwise answers the next one). Acks are dicts with
`ok`, `call_id`, `dp_rank`, `rank`, `rev` and `state`; nothing raises.

Faults are injected through the spec: `{"phase": prepare|commit|undo, "core": dp rank,
"rank": TP rank, "kind": raise|hang, "hang_s": s}`; a fault applies only on the named
engine core and rank.
"""

import time

from live_engine_reconfig.two_phase import TwoPhaseExtension


def _enum_on(x) -> bool:
    """True unless a compilation/CUDA-graph mode enum is NONE (may be a tuple)."""
    v = getattr(x, "value", x)
    v = max(v) if isinstance(v, tuple) else v
    return bool(int(v or 0) > 0)


class AdminExtension(TwoPhaseExtension):
    _prev_rev: int = 0

    def _dp(self) -> int:
        return int(self.vllm_config.parallel_config.data_parallel_rank)

    def _fault(self, phase: str) -> None:
        f = (self._spec or {}).get("fault")
        if not f or f.get("phase") != phase:
            return
        if f.get("rank", 0) != self.rank or f.get("core", 0) != self._dp():
            return
        self._do_fault(f, phase)

    def _do_fault(self, f: dict, phase: str) -> None:
        if f.get("kind") == "hang":
            time.sleep(float(f.get("hang_s", 60)))
        else:
            raise RuntimeError(f"injected fault: {phase} on core {self._dp()}")

    def _stamp(self, call_id: str, ack: dict) -> dict:
        ack["call_id"] = call_id
        ack["dp_rank"] = self._dp()
        return ack

    def a_state(self, call_id: str) -> dict:
        return self._stamp(
            call_id,
            {
                "ok": True,
                "rank": self.rank,
                "rev": self._rev,
                "state": self._state,
                "max_num_reqs": self.model_runner.max_num_reqs,
                "candidate": getattr(self, "_cand_name", None),
            },
        )

    def a_prepare(self, call_id: str, rev: int, spec: dict) -> dict:
        self._cand_pending = spec.get("name")
        return self._stamp(call_id, self.prepare(rev, spec))

    def a_commit(self, call_id: str, rev: int) -> dict:
        prev = self._rev
        ack = self.commit(rev)
        if ack.get("ok"):
            self._prev_rev = prev
            self._cand_name = self._cand_pending
        return self._stamp(call_id, ack)

    def a_rebuild(self, call_id: str, rev: int) -> dict:
        return self._stamp(call_id, self.rebuild(rev))

    def a_abort(self, call_id: str, rev: int) -> dict:
        was_committed = self._state == "committed"
        ack = self.abort(rev)
        if ack.get("ok") and was_committed:
            self._rev = self._prev_rev
            self._cand_name = None
            ack["rev"] = self._rev
        return self._stamp(call_id, ack)

    def a_inspect(self, call_id: str, target: str) -> dict:
        """What `module:qualname` is, for the planner: a Triton kernel (L1), a plain
        function (L0), and whether the function runs inside the compiled region."""
        from live_engine_reconfig import swap_helpers as sh

        try:
            _, _, obj = sh.resolve(target)
            kind = sh.classify_object(obj)
            # A Triton Autotuner/JITFunction reports its own class's module.
            mod = getattr(getattr(obj, "fn", obj), "__module__", "") or ""
            mode = self.vllm_config.compilation_config.mode
            compiled = bool(
                _enum_on(mode) and mod.startswith(("vllm.model_executor", "vllm.ir"))
            )
            cg = self.vllm_config.compilation_config.cudagraph_mode
            in_graph = bool(
                _enum_on(cg) and mod.startswith(("vllm.model_executor", "vllm.ir"))
            )
            info = {
                "ok": True,
                "kind": kind,
                "module": mod,
                "compiled_region": compiled and kind == "function",
                "in_graph": in_graph,
            }
            return self._stamp(call_id, info)
        except Exception as e:  # noqa: BLE001
            return self._stamp(call_id, {"ok": False, "error": repr(e)})

    def a_hits(self, call_id: str) -> dict:
        from live_engine_reconfig import swap_helpers as sh

        return self._stamp(call_id, {"ok": True, "rank": self.rank,
                                     "hits": dict(sh.HITS),
                                     "first_launch_s": dict(sh.FIRST_LAUNCH_S),
                                     "triton_timers": dict(sh.TIMERS)})  # fmt: skip
