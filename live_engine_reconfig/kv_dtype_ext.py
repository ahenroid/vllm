# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental: change the KV cache dtype of an idle engine without restarting it.

`kv_dtype_change(dtype_str, keep_blocks)` runs on every worker (collective). It
  1. flips the dtype on every Attention layer and its impl,
  2. frees the old KV cache and releases the CUDA graphs that point into it,
  3. regenerates the KV cache config from the layers' new specs,
  4. re-runs `model_runner.initialize_kv_cache` (new spec -> new attention groups,
     metadata builders, block tables, graph manager, KV views),
  5. re-records the CUDA graphs.
The scheduler is not touched: with `keep_blocks=True` the block count stays the same
(the cache gets smaller), so the scheduler's block pool stays valid.
Returns a dict with what happened; never raises.
"""

import gc
import time
import traceback

import torch

from live_engine_reconfig.dp_ext import DPHotReloadExtension


class KVDtypeExtension(DPHotReloadExtension):
    def kv_state(self) -> dict:
        runner = self.model_runner
        fc = runner.compilation_config.static_forward_context
        layers = [m for m in fc.values() if hasattr(m, "kv_cache_dtype")]
        cache0 = runner.kv_caches[0] if runner.kv_caches else None
        return {
            "rank": self.rank,
            "cache_dtype": self.vllm_config.cache_config.cache_dtype,
            "layer_dtypes": sorted({m.kv_cache_dtype for m in layers}),
            "impl_dtypes": sorted({str(m.impl.kv_cache_dtype) for m in layers}),
            "kv0": None if cache0 is None else [str(cache0.dtype), list(cache0.shape)],
            "num_blocks": runner.kv_cache_config.num_blocks,
            "kv_bytes": sum(c.numel() * c.element_size() for c in runner.kv_caches),
            "mem_free": torch.accelerator.get_memory_info()[0],
        }

    def _flip_layers(self, dtype_str: str) -> dict:
        from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype

        runner = self.model_runner
        fc = runner.compilation_config.static_forward_context
        saved: dict = {}
        self._saved = saved  # visible to the error path if the loop fails midway
        torch_dtype = kv_cache_dtype_str_to_dtype(
            dtype_str, self.vllm_config.model_config
        )
        from vllm.config import set_current_vllm_config

        for name, m in fc.items():
            if not hasattr(m, "kv_cache_dtype"):
                continue
            saved[name] = (
                m.kv_cache_dtype,
                m.kv_cache_torch_dtype,
                m.impl.kv_cache_dtype,
                m.query_quant,
            )
            m.kv_cache_dtype = dtype_str
            m.kv_cache_torch_dtype = torch_dtype
            m.impl.kv_cache_dtype = dtype_str
            with set_current_vllm_config(self.vllm_config):
                m.query_quant = self._make_query_quant(m, dtype_str)
        saved["__cfg__"] = self.vllm_config.cache_config.cache_dtype
        self.vllm_config.cache_config.cache_dtype = dtype_str
        return saved

    @staticmethod
    def _make_query_quant(m, dtype_str):
        # Mirrors Attention.__init__: the fp8 path quantizes the query too.
        from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            GroupShape,
        )

        if not (m.impl.supports_quant_query_input and dtype_str.startswith("fp8")):
            return None
        if dtype_str.endswith("per_token_head"):
            return None
        per_head = hasattr(m, "q_scale") and m.q_scale.numel() == m.num_kv_heads
        block = m.head_size * m.num_heads // m.num_kv_heads
        return QuantFP8(
            static=True,
            group_shape=GroupShape(-1, block) if per_head else GroupShape.PER_TENSOR,
        )

    def _unflip_layers(self, saved: dict) -> None:
        fc = self.model_runner.compilation_config.static_forward_context
        for name, (d, td, idt, qq) in (
            (k, v) for k, v in saved.items() if k != "__cfg__"
        ):
            fc[name].kv_cache_dtype = d
            fc[name].kv_cache_torch_dtype = td
            fc[name].impl.kv_cache_dtype = idt
            fc[name].query_quant = qq
        self.vllm_config.cache_config.cache_dtype = saved["__cfg__"]

    def kv_dtype_change(self, dtype_str: str, keep_blocks: bool = True) -> dict:
        from vllm.v1.core.kv_cache_planning import (
            get_global_kv_cache_groups,
            plan_kv_cache,
        )

        t0 = time.perf_counter()
        runner = self.model_runner
        before = self.kv_state()
        old_cfg = runner.kv_cache_config
        saved = None
        stage = "flip"
        try:
            if runner.extensible_kv_cache is not None:
                raise RuntimeError("prototype handles the non-extensible cache only")
            saved = self._flip_layers(dtype_str)
            stage = "plan"
            layer_configs = [self.get_kv_cache_layer_configs()]
            groups = get_global_kv_cache_groups(self.vllm_config, layer_configs)
            # Memory for exactly the old block count at the new page size.
            avail = (
                before["kv_bytes"] * (self._ratio(before, dtype_str))
                if keep_blocks
                else before["kv_bytes"]
            )
            new_cfg = plan_kv_cache(
                self.vllm_config, layer_configs, [int(avail) + (1 << 20)], groups
            )[1][0]
            new_cfg.kv_cache_layout = old_cfg.kv_cache_layout
            new_cfg.hash_block_size = old_cfg.hash_block_size
            new_cfg.cache_hit_alignment_tokens = old_cfg.cache_hit_alignment_tokens
            new_cfg.pipeline_stages = old_cfg.pipeline_stages
            stage = "release"
            torch.accelerator.synchronize()
            if runner.cudagraph_manager is not None:
                runner.cudagraph_manager.release_graphs()
            fc = runner.compilation_config.static_forward_context
            for m in fc.values():
                if hasattr(m, "kv_cache"):
                    m.kv_cache = torch.tensor([])
            runner.kv_caches = []
            runner.kv_caches_by_layer = {}
            gc.collect()
            torch.accelerator.empty_cache()
            stage = "reinit"
            self.initialize_from_config(new_cfg)
            stage = "recapture"
            from vllm.v1.worker.workspace import unlock_workspace

            unlock_workspace()
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

            BreakableCUDAGraphCapture._tls.active = None
            runner.capture_model()
            torch.accelerator.synchronize()
            after = self.kv_state()
            return {
                "ok": True,
                "rank": self.rank,
                "s": round(time.perf_counter() - t0, 3),
                "before": before,
                "after": after,
                "old_blocks": old_cfg.num_blocks,
                "new_blocks": new_cfg.num_blocks,
            }
        except Exception as e:
            rolled_back = False
            if stage in ("flip", "plan") and getattr(self, "_saved", None):
                if "__cfg__" not in self._saved:
                    self._saved["__cfg__"] = self.vllm_config.cache_config.cache_dtype
                self._unflip_layers(self._saved)
                rolled_back = True
            return {
                "rolled_back": rolled_back,
                "ok": False,
                "rank": self.rank,
                "stage": stage,
                "error": repr(e),
                "tb": traceback.format_exc()[-3000:],
                "before": before,
                "flipped": saved is not None,
            }

    @staticmethod
    def _ratio(before: dict, dtype_str: str) -> float:
        old = 2.0 if "16" in (before["kv0"][0] if before["kv0"] else "") else 1.0
        new = 1.0 if dtype_str.startswith("fp8") else 2.0
        return new / old
