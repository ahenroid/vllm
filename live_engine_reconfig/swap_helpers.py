# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for L0 (host-side function) and L1 (Triton kernel) swaps.

Used by candidate modules loaded through the admin coordinator's `code` key, in
workers and in the engine-core process. Every swap returns an undo callable.
`HITS` counts calls of swapped-in code per process, so a test can show that the new
code ran on every rank.
"""

import importlib
import importlib.util
import inspect
import os
import sys
import time
from collections.abc import Callable

from live_engine_reconfig import modfiles

HITS: dict[str, int] = {}
FIRST_LAUNCH_S: dict[str, float] = {}
# Triton work done in this process since `install_triton_timers()`: compile calls
# (`JITFunction._do_compile`, which includes a disk-cache hit) and autotune
# benchmarking (`Autotuner._bench`, which includes the compiles it triggers).
TIMERS: dict[str, float] = {
    "compile_s": 0.0,
    "n_compile": 0,
    "bench_s": 0.0,
    "n_bench": 0,
}
_timers_installed = False


def install_triton_timers() -> None:
    global _timers_installed
    if _timers_installed:
        return
    from triton.runtime.autotuner import Autotuner
    from triton.runtime.jit import JITFunction

    def timed(cls, name: str, ks: str, kn: str) -> None:
        orig = getattr(cls, name)

        def w(*a, **kw):
            t0 = time.perf_counter()
            try:
                return orig(*a, **kw)
            finally:
                TIMERS[ks] += time.perf_counter() - t0
                TIMERS[kn] += 1

        setattr(cls, name, w)

    timed(JITFunction, "_do_compile", "compile_s", "n_compile")
    timed(Autotuner, "_bench", "bench_s", "n_bench")
    _timers_installed = True


def resolve(target: str):
    """`module:qualname` -> (module, attr name, object)."""
    mod_name, qual = target.split(":")
    mod = importlib.import_module(mod_name)
    obj = mod
    parent = None
    for part in qual.split("."):
        parent, obj = obj, getattr(obj, part)
    return parent, qual.split(".")[-1], obj


def classify_object(obj) -> str:
    if type(obj).__name__ in ("JITFunction", "Autotuner", "Heuristics"):
        return "triton"
    if inspect.isfunction(obj) or inspect.ismethod(obj):
        return "function"
    return "other"


def replace_function(target: str, make_new: Callable[[Callable], Callable]) -> Callable:
    """Replace `target` with `make_new(old)`; rebinds every module that imported it.

    A name bound with `from x import f` in another module is a separate reference, so
    swapping only `x.f` leaves those callers on the old function.
    """
    parent, name, old = resolve(target)
    new = make_new(old)
    rebound: list[tuple[object, str]] = []
    holders = [parent]
    if inspect.ismodule(parent):
        holders += [
            m for m in list(sys.modules.values())
            if m is not None and m is not parent and hasattr(m, "__dict__")
        ]  # fmt: skip
    for h in holders:
        for k, v in list(vars(h).items()):
            if v is old:
                setattr(h, k, new)
                rebound.append((h, k))

    def undo() -> None:
        for h, k in rebound:
            setattr(h, k, old)

    names = [f"{getattr(h, '__name__', h)}.{k}" for h, k in rebound]
    undo.rebound = names  # type: ignore[attr-defined]
    return undo


def counting(key: str, fn: Callable, delay_s: float = 0.0, post=None) -> Callable:
    """Wrap `fn`: count calls, sleep `delay_s`, optionally post-process the result."""

    def wrapper(*a, **kw):
        HITS[key] = HITS.get(key, 0) + 1
        if delay_s:
            time.sleep(delay_s)
        out = fn(*a, **kw)
        return post(out) if post else out

    wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
    return wrapper


def clear_kernel_caches(kernel) -> dict:
    """Drop a Triton kernel's compiled binaries and autotune results (in memory).

    Also clears the entries of `triton_helpers._autotuned_configs` keyed by it. The
    on-disk Triton cache is left alone, so a recompile is a disk-cache hit unless the
    source changed.
    """
    n_bin = 0
    inner = getattr(kernel, "fn", kernel)  # Autotuner wraps a JITFunction
    for k in {id(kernel): kernel, id(inner): inner}.values():
        dc = getattr(k, "device_caches", None)
        if dc is not None:
            for d in dc.values():
                n_bin += len(d[0]) if d else 0
            dc.clear()
    for attr in ("cache", "configs_timings"):
        c = getattr(kernel, attr, None)
        if isinstance(c, dict):
            c.clear()
    n_cfg = 0
    try:
        from vllm.model_executor.layers.mamba.ops import triton_helpers as th

        for key in [k for k in th._autotuned_configs if k[0] is kernel]:
            del th._autotuned_configs[key]
            n_cfg += 1
    except Exception:  # noqa: BLE001
        pass
    return {"binaries": n_bin, "autotuned_configs": n_cfg}


class _KernelProxy:
    """Delegates to a Triton kernel; counts launches and times the first one.

    The first launch of a fresh kernel includes Triton compile (and autotune).
    """

    def __init__(self, kernel, key: str):
        object.__setattr__(self, "_k", kernel)
        object.__setattr__(self, "_key", key)

    def __getattr__(self, name):
        if name == "fn" and hasattr(self._k, "fn"):
            # `launch_autotuned` launches `kernel.fn[grid]` once a config is cached.
            return _KernelProxy(self._k.fn, self._key)
        return getattr(self._k, name)

    def __getitem__(self, grid):
        launcher = self._k[grid]
        key = self._key

        def run(*a, **kw):
            HITS[key] = HITS.get(key, 0) + 1
            if key not in FIRST_LAUNCH_S:
                import torch

                t0 = time.perf_counter()
                out = launcher(*a, **kw)
                torch.accelerator.synchronize()
                FIRST_LAUNCH_S[key] = time.perf_counter() - t0
                return out
            return launcher(*a, **kw)

        return run


def swap_triton_kernel(
    target: str,
    patch: list[tuple[str, str]] | None,
    tag: str,
    clear_original_on_undo: bool = True,
) -> Callable:
    """Recompile `target` (a `@triton.jit` kernel) from edited source.

    Copies the kernel's whole module to a new file with `patch` (old, new) text edits
    applied, imports it under a new name (so the kernel has a new source hash and
    empty in-memory caches), and rebinds the kernel name in the original module and
    every importer to a counting proxy of the new kernel. Undo restores the original
    kernel; with `clear_original_on_undo` its binaries and autotune results are
    cleared first, so the restore pays a (disk-cache) recompile.
    """
    install_triton_timers()
    for k in TIMERS:
        TIMERS[k] = 0
    parent, name, old = resolve(target)
    mod_name = target.split(":")[0]
    src_path = inspect.getsourcefile(importlib.import_module(mod_name))
    assert src_path
    with open(src_path) as f:
        src = f.read()
    for a, b in patch or []:
        if src.count(a) != 1:
            raise ValueError(
                f"patch text must occur exactly once: {a!r} ({src.count(a)}x)"
            )
        src = src.replace(a, b)
    new_mod_name = f"_swap_{tag}_{mod_name.rsplit('.', 1)[-1]}"
    path = modfiles.write(new_mod_name, src, str(os.getpid()))
    spec = importlib.util.spec_from_file_location(new_mod_name, path)
    assert spec is not None and spec.loader is not None
    new_mod = importlib.util.module_from_spec(spec)
    sys.modules[new_mod_name] = new_mod
    # The module copy is executed again. Custom-op registrations at module level
    # (direct_register_custom_op, as in fused_moe.py) would fail as duplicates and
    # the copy's ops would not be used anyway: the original module's ops stay
    # registered and call the rebound kernel.
    from vllm.utils import torch_utils as _tu

    real_reg = _tu.direct_register_custom_op
    _tu.direct_register_custom_op = lambda *a, **k: None
    try:
        spec.loader.exec_module(new_mod)
    finally:
        _tu.direct_register_custom_op = real_reg
    new_kernel = getattr(new_mod, name)
    proxy = _KernelProxy(new_kernel, f"{tag}:{name}")
    undo_rebind = replace_function(target, lambda _old: proxy)

    def undo() -> None:
        undo_rebind()
        sys.modules.pop(new_mod_name, None)
        if clear_original_on_undo:
            undo.cleared = clear_kernel_caches(old)  # type: ignore[attr-defined]

    undo.new_source_path = path  # type: ignore[attr-defined]
    undo.rebound = undo_rebind.rebound  # type: ignore[attr-defined]
    return undo
