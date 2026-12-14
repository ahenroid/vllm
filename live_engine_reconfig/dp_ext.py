# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Data-parallel aware worker extension for live engine reconfiguration.

Adds rank targeting on top of `HotReloadExtension`: a swap is applied only on
workers whose `data_parallel_rank` is in `target_dp_ranks`, and if `DP_EXT_LOG_DIR`
is set every call also appends a JSON record to
`$DP_EXT_LOG_DIR/rank<dp>_<rank>.jsonl`. Under DP the
engine client returns only engine 0's result from a collective_rpc, so the log
files are how the experiment sees what every engine core did.
"""

import json
import os
import time

from live_engine_reconfig.worker_ext import HotReloadExtension

_LOG_DIR = os.environ.get("DP_EXT_LOG_DIR")


class DPHotReloadExtension(HotReloadExtension):
    def _dp_rank(self) -> int:
        return int(self.vllm_config.parallel_config.data_parallel_rank)

    def _record(self, event: str, **fields) -> dict:
        rec = {
            "event": event,
            "t": time.time(),
            "pid": os.getpid(),
            "dp_rank": self._dp_rank(),
            "rank": self.rank,
            **fields,
        }
        if not _LOG_DIR:
            return rec
        os.makedirs(_LOG_DIR, exist_ok=True)
        path = os.path.join(_LOG_DIR, f"rank{rec['dp_rank']}_{self.rank}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    def dp_info(self) -> dict:
        pc = self.vllm_config.parallel_config
        return self._record(
            "dp_info",
            dp_size=pc.data_parallel_size,
            ep=pc.enable_expert_parallel,
            ep_size=pc.expert_parallel_size
            if hasattr(pc, "expert_parallel_size")
            else None,
            all2all=str(pc.all2all_backend),
            max_num_reqs=self.model_runner.max_num_reqs,
        )

    def hot_reload_targeted(
        self,
        name: str,
        src: str,
        target_dp_ranks: list[int] | None = None,
        recapture: bool = True,
    ) -> dict:
        """Apply a swap only if this worker's DP rank is targeted."""
        t0 = time.perf_counter()
        if target_dp_ranks is not None and self._dp_rank() not in target_dp_ranks:
            return self._record("swap_skipped", name=name)
        res = self.hot_reload_candidate(name, src, recapture=recapture)
        return self._record(
            "swap", name=name, wall_s=time.perf_counter() - t0, result=res
        )

    def teardown_targeted(
        self, target_dp_ranks: list[int] | None = None, recapture: bool = True
    ) -> dict:
        t0 = time.perf_counter()
        if target_dp_ranks is not None and self._dp_rank() not in target_dp_ranks:
            return self._record("teardown_skipped")
        res = self.teardown_candidate(recapture=recapture)
        return self._record("teardown", wall_s=time.perf_counter() - t0, result=res)
