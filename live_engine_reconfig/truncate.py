# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a checkpoint containing only the first N decoder layers (fast tier).

vLLM's weight loaders reject weights for layers the model does not have, so a fast
tier cannot just override `num_hidden_layers`; it needs a real truncated
checkpoint. Layers `0..N-1` still see real activations, which keeps data-dependent
paths (MoE routing, sparse-attention top-k) realistic.

Handles nested language-model configs (`llm_config`, `text_config`), per-layer
type lists (`layer_types`, `layers_block_type`, hybrid patterns), and prunes
quantization entries that name dropped layers.

```
python -m live_engine_reconfig.truncate Qwen/Qwen3-0.6B 8 ~/ckpts/qwen3-0.6b-L8
```
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import regex as re
from safetensors import safe_open
from safetensors.torch import save_file

from vllm.transformers_utils.repo_utils import hf_api

# Decoder layers only: ".layers.<i>." under the model or backbone, not MTP heads
# (".mtp.layers.") or vision towers (".blocks.").
_LAYER_RE = re.compile(r"(?<!mtp)\.layers\.(\d+)(\.|$)")
_LAYER_COUNT_KEYS = ("num_hidden_layers", "n_layer", "num_layers")
_PER_LAYER_LIST_KEYS = ("layer_types", "layers_block_type")
_PATTERN_KEYS = ("hybrid_override_pattern",)
_LM_SUBCONFIGS = ("llm_config", "text_config", "language_config")


def _dropped(name: str, n: int) -> bool:
    m = _LAYER_RE.search(name)
    return m is not None and int(m.group(1)) >= n


def _patch_lm_config(c: dict, n: int) -> bool:
    patched = False
    for k in _LAYER_COUNT_KEYS:
        if k in c:
            c[k] = n
            patched = True
    for k in _PER_LAYER_LIST_KEYS + _PATTERN_KEYS:
        if isinstance(c.get(k), (list, str)) and len(c[k]) > n:
            c[k] = c[k][:n]
            patched = True
    for sub in _LM_SUBCONFIGS:
        if isinstance(c.get(sub), dict):
            patched |= _patch_lm_config(c[sub], n)
    return patched


def _prune_quant(obj: Any, n: int) -> Any:
    """Drop quantization targets and per-layer entries that name dropped layers."""
    if isinstance(obj, dict):
        return {k: _prune_quant(v, n) for k, v in obj.items() if not _dropped(k, n)}
    if isinstance(obj, list):
        return [
            _prune_quant(v, n)
            for v in obj
            if not (isinstance(v, str) and _dropped(v, n))
        ]
    return obj


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model", help="HF repo id or local checkpoint dir")
    p.add_argument("num_layers", type=int)
    p.add_argument("out_dir")
    a = p.parse_args()
    n = a.num_layers

    src = Path(a.model)
    if not src.is_dir():
        src = Path(hf_api().snapshot_download(repo_id=a.model))
    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    for f in src.iterdir():
        if f.suffix == ".safetensors" or f.name.endswith(".safetensors.index.json"):
            continue
        if f.is_file() and f.suffix != ".png":
            shutil.copy(f, out / f.name)

    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if not _patch_lm_config(cfg, n):
        raise SystemExit(
            "found no layer count or per-layer list to truncate in config.json"
        )
    if "quantization_config" in cfg:
        cfg["quantization_config"] = _prune_quant(cfg["quantization_config"], n)
    cfg_path.write_text(json.dumps(cfg, indent=2))
    hf_quant = out / "hf_quant_config.json"
    if hf_quant.exists():
        pruned = _prune_quant(json.loads(hf_quant.read_text()), n)
        hf_quant.write_text(json.dumps(pruned, indent=2))

    kept = dropped = 0
    weight_map: dict[str, str] = {}
    for shard in sorted(src.glob("*.safetensors")):
        tensors = {}
        with safe_open(shard, framework="pt") as f:
            for name in f.keys():  # noqa: SIM118
                if _dropped(name, n):
                    dropped += 1
                    continue
                tensors[name] = f.get_tensor(name)
                kept += 1
        if tensors:
            save_file(tensors, out / shard.name, metadata={"format": "pt"})
            weight_map.update({t: shard.name for t in tensors})
    if (src / "model.safetensors.index.json").exists():
        (out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2)
        )
    print(f"wrote {out}: kept {kept} tensors, dropped {dropped}")


if __name__ == "__main__":
    main()
