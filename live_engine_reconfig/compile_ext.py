# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental: hot reload with torch.compile on.

Route A (`attn_patch`): swap code behind an opaque custom-op boundary. The attention
op `vllm::unified_attention_with_output` looks up `layer.impl` at run time, so
replacing `impl.forward` needs only a graph re-record. A GPU-side counter inside the
patch proves the new code runs inside the replayed graphs.

Route B (`recompile`): change Python-level module code that Dynamo traced (for
example RMSNorm.forward) and invalidate the compiled callable of the model, then
compile again. `CS_TAG` is mixed into the AOT cache key so the new artifact does not
overwrite the stock one on disk.

Cold launches with the same change: set `CS_COLD_ATTN_SCALE=<float>` or
`CS_COLD_RMSNORM_UNFUSED=1` in the environment before the engine starts; the patch is
applied at import time, before the first compile.
"""

import gc
import os
import time

import torch

from live_engine_reconfig.worker_ext import HotReloadExtension

_SCALE = float(os.environ.get("CS_COLD_ATTN_SCALE", "0") or 0)


def _unfused(self, x, residual=None):
    if residual is not None:
        x = x + residual
        residual = x
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    out = (xf * torch.rsqrt(var + self.variance_epsilon)).to(x.dtype) * self.weight
    return out if residual is None else (out, residual)


_RMS_SCALE = float(os.environ.get("CS_COLD_RMSNORM_SCALE", "0") or 0)


def _scaled_factory(scale):
    def _scaled(self, x, residual=None):
        r = self.forward_native(x, residual)
        if residual is None:
            return r * scale
        return r[0] * scale, r[1]

    return _scaled


def _wrap_attn(orig, scale, counter):
    def fwd(self, layer, query, key, value, kv_cache, attn_metadata, output=None, **kw):
        out = orig(
            layer, query, key, value, kv_cache, attn_metadata, output=output, **kw
        )
        if counter is not None:
            counter.add_(1)
        if scale != 1.0:
            out.mul_(scale)
        return out

    return fwd


# ---- cold-launch variants: patch at import time -------------------------------
if os.environ.get("CS_COLD_RMSNORM_UNFUSED") == "1":
    from vllm.model_executor.layers.layernorm import RMSNorm

    RMSNorm.forward = _unfused  # type: ignore[method-assign]
if _RMS_SCALE:
    from vllm.model_executor.layers.layernorm import RMSNorm as _RN

    _RN.forward = _scaled_factory(_RMS_SCALE)  # type: ignore[method-assign]
    # The AOT cache key ignores in-memory patches; give the cold launch its own key so
    # it compiles the patched code instead of loading the stock artifact.
    import vllm.compilation.decorators as _dec

    _dec._orig_model_hash_key = _dec._model_hash_key
    _dec._model_hash_key = lambda fn: (
        _dec._orig_model_hash_key(fn) + os.environ.get("CS_COLD_TAG", "cold_rms_scale")
    )
if _SCALE:
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    _orig_fa = FlashAttentionImpl.forward

    def _cold_fwd(
        self, layer, query, key, value, kv_cache, attn_metadata, output=None, **kw
    ):
        out = _orig_fa(
            self, layer, query, key, value, kv_cache, attn_metadata, output=output, **kw
        )
        out.mul_(_SCALE)
        return out

    FlashAttentionImpl.forward = _cold_fwd  # type: ignore[method-assign]


def _plain(obj, depth=0):
    """JSON-safe copy of plain values; objects and large containers are summarised."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if depth > 4:
        return f"<{type(obj).__name__}>"
    if isinstance(obj, dict):
        if len(obj) > 64:
            return f"<dict of {len(obj)}>"
        return {str(k): _plain(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        if len(obj) > 200:
            return f"<{type(obj).__name__} of {len(obj)}>"
        return [_plain(v, depth + 1) for v in obj]
    if hasattr(obj, "__dict__") and type(obj).__module__.startswith("vllm.config"):
        return _plain(vars(obj), depth + 1)
    return f"<{type(obj).__name__}>"


class CompileExtension(HotReloadExtension):
    _attn_undo = None
    _counter = None
    _tag = ""

    def _compiled_modules(self):
        from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

        model = self.model_runner.model
        return [
            m for m in model.modules() if isinstance(m, TorchCompileWithNoGuardsWrapper)
        ]

    def compile_info(self) -> dict:
        mods = self._compiled_modules()
        return {
            "n_compiled_modules": len(mods),
            "aot_fn_set": [
                getattr(m, "aot_compiled_fn", None) is not None for m in mods
            ],
            "from_disk": [
                bool(getattr(m, "was_aot_compile_fn_loaded_from_disk", False))
                for m in mods
            ],
        }

    def config_dump(self) -> dict:
        """Effective compile configuration of this worker, for diffing two processes.
        Every field is read separately so one failure cannot lose the others."""

        def safe(fn):
            try:
                return fn()
            except Exception as e:  # noqa: BLE001
                return f"<error {e!r}>"[:200]

        cc = self.vllm_config.compilation_config
        rn = [
            m
            for m in self.model_runner.model.modules()
            if type(m).__name__ == "RMSNorm"
        ]
        return {
            "compilation_config": safe(lambda: _plain(vars(cc))),
            "pass_config": safe(lambda: _plain(vars(cc.pass_config))),
            "kernel_config": safe(
                lambda: _plain(vars(self.vllm_config.kernel_config.ir_op_priority))
            ),
            "n_rmsnorm": len(rn),
            "n_rmsnorm_instance_forward": sum("forward" in m.__dict__ for m in rn),
            "rmsnorm_class_forward": safe(lambda: repr(type(rn[0]).forward)),
            "rmsnorm_enabled": safe(lambda: [m.enabled() for m in rn[:1]]),
        }

    # ---- Route A -------------------------------------------------------------
    def attn_patch(self, scale: float = 1.0, recapture: bool = True) -> dict:
        fc = self.model_runner.compilation_config.static_forward_context
        counter = torch.zeros(1, dtype=torch.int64, device="cuda")
        self._counter = counter
        undo = []
        for layer in fc.values():
            impl = getattr(layer, "impl", None)
            if impl is None:
                continue
            orig = impl.forward
            impl.forward = _wrap_attn(orig, scale, counter).__get__(impl)
            undo.append(impl)
        self._attn_undo = undo
        t = self._recapture_cuda_graphs() if recapture else 0.0
        return {"ok": True, "patched": len(undo), "recapture_s": t}

    def attn_unpatch(self, recapture: bool = True) -> dict:
        for impl in self._attn_undo or []:
            impl.__dict__.pop("forward", None)
        self._attn_undo = None
        t = self._recapture_cuda_graphs() if recapture else 0.0
        return {"ok": True, "recapture_s": t}

    def counter_read(self) -> int:
        torch.accelerator.synchronize()
        return int(self._counter.item()) if self._counter is not None else -1

    # ---- Route B -------------------------------------------------------------
    def recompile(
        self,
        tag: str,
        apply_unfused: bool = True,
        undo: bool = False,
        kind: str = "scaled",
        profile_first: bool = False,
    ) -> dict:
        """Apply (or undo) the RMSNorm variant and rebuild the compiled model:
        invalidate the compiled callable, then re-run the compiler and re-record
        graphs."""
        from vllm.config import set_current_vllm_config

        with set_current_vllm_config(self.vllm_config):
            return self._recompile(tag, apply_unfused, undo, kind, profile_first)

    def _recompile(self, tag, apply_unfused, undo, kind, profile_first=False) -> dict:
        import vllm.compilation.decorators as dec
        from vllm.compilation.wrapper import reset_compile_wrapper
        from vllm.model_executor.layers.layernorm import RMSNorm

        t0 = time.perf_counter()
        phases = {}
        model = self.model_runner.model
        if undo:
            for m in model.modules():
                if isinstance(m, RMSNorm):
                    m.__dict__.pop("forward", None)
        elif apply_unfused:
            for m in model.modules():
                if isinstance(m, RMSNorm):
                    m.forward = (
                        _scaled_factory(1.02) if kind == "scaled" else _unfused
                    ).__get__(m)
        self._tag = tag
        if not hasattr(dec, "_orig_model_hash_key"):
            dec._orig_model_hash_key = dec._model_hash_key
        dec._model_hash_key = lambda fn: (
            dec._orig_model_hash_key(fn) + os.environ.get("CS_TAG", self._tag)
        )
        os.environ["CS_TAG"] = tag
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
        gc.collect()
        torch.accelerator.empty_cache()
        # Registrations of the released graphs in the custom all-reduce.
        self._ar_reset = self._reset_allreduce_registrations()
        phases["release_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        reset_compile_wrapper(model)
        # reset_compile_wrapper(model) resets only one wrapper; a second recompile
        # would hit decorators.py's `assert not self.compiled` on the others.
        for m in self._compiled_modules():
            reset_compile_wrapper(m)
            m.aot_compiled_fn = None
        phases["invalidate_s"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        from vllm.v1.worker.workspace import unlock_workspace

        unlock_workspace()
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        BreakableCUDAGraphCapture._tls.active = None
        if profile_first:
            # A cold start compiles inside the memory-profiling dummy run at
            # max_num_tokens, so Inductor sizes its kernels for that shape. Capture
            # would otherwise trigger the compile at the first capture size.
            runner._dummy_run(runner.max_num_tokens, skip_attn=True, is_profile=True)
            torch.accelerator.synchronize()
        runner.capture_model()
        torch.accelerator.synchronize()
        phases["compile_and_capture_s"] = time.perf_counter() - t2
        phases["total_s"] = time.perf_counter() - t0
        return {
            "ok": True,
            **{k: round(v, 3) for k, v in phases.items()},
            **self.compile_info(),
        }
