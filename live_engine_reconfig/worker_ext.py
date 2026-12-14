# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side hot reload of candidate forward passes.

Loaded into every GPU worker through `worker_extension_cls`. The engine drives it
with `LLM.collective_rpc(...)` so every TP/EP rank swaps the same candidate in
lockstep.

A candidate is a Python source file that defines either:

- `forward(self, *args, **kwargs)`, bound onto the top-level model, or
- `apply(model) -> undo`, which patches any submodule and returns a callable that
  restores everything it changed.
"""

import gc
import os
import sys
import time
import traceback
import types
from collections.abc import Callable

import torch

from live_engine_reconfig import modfiles


class HotReloadExtension:
    _candidate_undo: Callable[[], None] | None = None
    _candidate_module: str | None = None
    _trace_profiler: torch.profiler.profile | None = None

    def _instance_tag(self) -> str:
        # Must be unique per worker process: under data parallelism every engine's
        # TP rank 0 shares the same `self.rank`, and a shared file is a write race.
        pc = self.vllm_config.parallel_config
        # Under DP every engine's workers can report data_parallel_rank 0, so the
        # pid is part of the tag.
        return f"dp{pc.data_parallel_rank}_rank{self.rank}_pid{os.getpid()}"

    def _load_candidate_module(self, name: str, src: str) -> types.ModuleType:
        return modfiles.load(name, src, self._instance_tag())[0]

    def _phase_probe(self, name: str) -> None:
        """Record device and allocator memory and mapped regions at a phase boundary."""
        log = getattr(self, "_phase_log", None)
        if log is None:
            return
        free, total = torch.accelerator.get_memory_info()
        with open("/proc/self/maps") as f:
            maps = sum(1 for _ in f)
        log.append(
            {
                "phase": name,
                "t": round(time.perf_counter(), 4),
                "used_mib": round((total - free) / 2**20, 2),
                "reserved_mib": round(torch.accelerator.memory_reserved() / 2**20, 2),
                "allocated_mib": round(torch.accelerator.memory_allocated() / 2**20, 2),
                "maps": maps,
            }
        )

    def phase_log_start(self) -> None:
        self._phase_log = []

    def phase_log_take(self) -> list:
        out, self._phase_log = getattr(self, "_phase_log", []), []
        return out

    def _reset_allreduce_registrations(self) -> dict:
        """Release the custom all-reduce's graph registrations (after graph release).

        Collective over the TP group. LIVE_ENGINE_RECONFIG_RESET_AR=0 turns it off.
        """
        if os.environ.get("LIVE_ENGINE_RECONFIG_RESET_AR", "1") == "0":
            return {"reset": False, "why": "disabled"}
        from vllm.distributed.parallel_state import get_tp_group

        ca = getattr(get_tp_group().device_communicator, "ca_comm", None)
        if ca is None or not hasattr(ca, "reset_graph_buffers"):
            return {"reset": False, "why": "no ca_comm"}
        start = time.perf_counter()
        ca.reset_graph_buffers()
        return {"reset": True, "s": round(time.perf_counter() - start, 4)}

    def _recapture_cuda_graphs(self) -> float:
        from vllm.v1.worker.workspace import unlock_workspace

        start = time.perf_counter()
        self._phase_probe("recapture_start")
        torch.accelerator.synchronize()
        runner = self.model_runner
        if runner.cudagraph_manager is not None:
            runner.cudagraph_manager.release_graphs()
            # A speculator captures its own graphs in capture_model() too.
            from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

            speculator = getattr(runner, "speculator", None)
            for value in vars(speculator).values() if speculator is not None else ():
                if isinstance(value, CudaGraphManager):
                    value.release_graphs()
            # PIECEWISE graphs live in the compiled modules' CUDAGraphWrapper
            # objects (the backbone and the speculator's head), not in the
            # runner's CudaGraphManager, so release_graphs() leaves them behind.
            from vllm.compilation.cuda_graph import CUDAGraphWrapper

            CUDAGraphWrapper.clear_all_graphs()
            # capture_model() re-locks the workspace when it finishes.
            unlock_workspace()
            gc.collect()
            torch.accelerator.empty_cache()
            if os.environ.get("LIVE_ENGINE_RECONFIG_HOST_EMPTY_CACHE") == "1":
                torch._C._host_emptyCache()
            self._phase_probe("graphs_released")
            # Registrations of the released graphs in the custom all-reduce.
            self._ar_reset = self._reset_allreduce_registrations()
            self._phase_probe("ar_reset")
            # A capture that failed to begin leaves its thread-local marker set,
            # and every later capture would then report itself as nested.
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

            BreakableCUDAGraphCapture._tls.active = None
            runner.capture_model()
            self._phase_probe("captured")
        torch.accelerator.synchronize()
        return time.perf_counter() - start

    def _cuda_healthy(self) -> bool:
        # Illegal memory accesses are sticky: every later CUDA call fails and only
        # a new process recovers.
        try:
            torch.accelerator.synchronize()
            x = torch.ones(1, device=torch.accelerator.current_device_index())
            return (x + 1).item() == 2.0
        except Exception:
            return False

    def hot_reload_candidate(self, name: str, src: str, recapture: bool = True) -> dict:
        """Swap in a candidate and recapture CUDA graphs.

        Never raises. On a recoverable failure the stock model is restored and the
        error returned; `fatal` means the CUDA context is dead and the engine must
        restart.
        """
        self.teardown_candidate(recapture=False)
        model = self.model_runner.model
        try:
            mod = self._load_candidate_module(name, src)
            if hasattr(mod, "apply"):
                undo = mod.apply(model)
                if not callable(undo):
                    raise TypeError("apply(model) must return an undo callable")
            elif hasattr(mod, "forward"):
                model.forward = types.MethodType(mod.forward, model)

                def undo() -> None:
                    model.__dict__.pop("forward", None)
            else:
                raise AttributeError("candidate defines neither forward() nor apply()")
            self._candidate_undo = undo
            self._candidate_module = name
            self._phase_probe("candidate_loaded")
            recapture_s = self._recapture_cuda_graphs() if recapture else 0.0
            return {"ok": True, "recapture_s": recapture_s}
        except Exception:
            err = traceback.format_exc(limit=20)
            if not self._cuda_healthy():
                return {"ok": False, "fatal": True, "error": err}
            try:
                self.teardown_candidate()
            except Exception:
                err += "\n[teardown after failure also failed]\n"
                err += traceback.format_exc(limit=5)
            return {"ok": False, "error": err}

    def ar_state(self) -> dict:
        from vllm.distributed.parallel_state import get_tp_group

        ca = getattr(get_tp_group().device_communicator, "ca_comm", None)
        return {
            "reset": getattr(self, "_ar_reset", None),
            "ptr": getattr(ca, "_ptr", None),
        }

    def draft_inventory(self) -> dict:
        """What a graph re-record leaves in place for the draft model
        and the FlashInfer fused all-reduce. Returns data pointers (parameters and
        buffers of the draft model), the FlashInfer all-reduce workspace pointers and
        its device-side control flags [read counter, non-lamport flag, lamport flag,
        triple-buffer offset, clear size], and the number of captured graphs."""
        import ctypes
        import hashlib

        def _digest(x) -> str:
            return hashlib.md5(repr(x).encode()).hexdigest()

        out: dict = {}
        torch.accelerator.synchronize()
        runner = self.model_runner
        spec = getattr(runner, "speculator", None)
        draft = getattr(spec, "model", None)
        if draft is not None:
            items = [(n, p.data_ptr()) for n, p in draft.named_parameters()]
            items += [("buf:" + n, b.data_ptr()) for n, b in draft.named_buffers()]
            out["draft_n_tensors"] = len(items)
            out["draft_ptr_digest"] = _digest(items)
            out["draft_ptrs_head"] = items[:3]
        tgt = getattr(runner, "model", None)
        if tgt is not None:
            items = [(n, p.data_ptr()) for n, p in tgt.named_parameters()]
            out["target_n_params"] = len(items)
            out["target_ptr_digest"] = _digest(items)
        # speculator's own persistent buffers (tensor attributes)
        if spec is not None:
            sp = sorted(
                (k, v.data_ptr())
                for k, v in vars(spec).items()
                if isinstance(v, torch.Tensor)
            )
            out["spec_tensor_attrs"] = len(sp)
            out["spec_tensor_digest"] = _digest(sp)
        try:
            from vllm.distributed.device_communicators import (
                flashinfer_all_reduce as far,
            )

            ws = far._fi_ar_workspace
            qws = far._fi_ar_quant_workspace
            for name, w in (("fi_ws", ws), ("fi_quant_ws", qws)):
                if w is None:
                    out[name] = None
                    continue
                d = {"id": id(w), "backend": getattr(w, "backend", None)}
                wt = getattr(w, "workspace_tensor", None)
                if wt is not None:
                    d["workspace_tensor_ptr"] = wt.data_ptr()
                    arr = wt.cpu().tolist()
                    d["n_ptrs"] = len(arr)
                    d["ptr_digest"] = _digest(arr)
                    flag_ptr = arr[-1]
                    buf = (ctypes.c_int32 * 5)()
                    from flashinfer.comm.cuda_ipc import cudart

                    cudart.cudaMemcpy(
                        ctypes.cast(buf, ctypes.c_void_p), ctypes.c_void_p(flag_ptr), 20
                    )
                    d["control_flags"] = list(buf)
                md = getattr(w, "metadata", None)
                if md:
                    d["max_token_num"] = md.get("max_token_num")
                    d["lamport_comm_size"] = md.get("lamport_comm_size")
                out[name] = d
        except Exception as e:
            out["fi_error"] = repr(e)[:300]
        try:
            from vllm.compilation.cuda_graph import CUDAGraphWrapper

            ws_ = list(CUDAGraphWrapper._all_instances)
            out["piecewise_wrappers"] = len(ws_)
            out["piecewise_graphs"] = sum(
                1
                for w in ws_
                for e in w.concrete_cudagraph_entries.values()
                if e.cudagraph is not None
            )
        except Exception as e:
            out["pw_error"] = repr(e)[:200]
        out["rank"] = int(os.environ.get("RANK", -1))
        return out

    def recapture_graphs(self) -> float:
        return self._recapture_cuda_graphs()

    def teardown_candidate(self, recapture: bool = True) -> dict:
        had_candidate = self._candidate_undo is not None
        self._phase_probe("teardown_start")
        if self._candidate_undo is not None:
            self._candidate_undo()
        self._candidate_undo = None
        if self._candidate_module is not None:
            sys.modules.pop(self._candidate_module, None)
        self._candidate_module = None
        self._phase_probe("undone")
        recapture_s = (
            self._recapture_cuda_graphs() if recapture and had_candidate else 0.0
        )
        return {"ok": True, "recapture_s": recapture_s}

    def start_kernel_trace(self) -> None:
        self._trace_profiler = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        )
        self._trace_profiler.start()

    def stop_kernel_trace(self, row_limit: int = 25) -> str:
        prof = self._trace_profiler
        if prof is None:
            return ""
        torch.accelerator.synchronize()
        prof.stop()
        self._trace_profiler = None
        return prof.key_averages().table(
            sort_by="self_device_time_total",
            row_limit=row_limit,
            max_name_column_width=90,
        )
