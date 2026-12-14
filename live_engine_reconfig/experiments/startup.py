# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Timed `vllm serve` starts: startup phases, FlashInfer JIT, cold page cache.

`run` launches a server and measures, from `Popen`, the time to a 200 on `/health`
and to the first successful 16-token completion. Server log lines are time-stamped
as they arrive, and phases are cut at the first line matching each marker in
`MARKERS` (sorted by time; the phases sum to the total). Numbers the server reports
(weight loading, engine init and its compile part, graph capture) and the FlashInfer
JIT modules built are parsed from the log.

Cache conditions: `--caches empty` gives every cache (and HOME, TMPDIR) a fresh
root under the run directory; `--caches warm` uses the shared
`LIVE_ENGINE_RECONFIG_CACHE_ROOT`. `--fi-cache PATH` points FlashInfer at a
fixed, prebuilt JIT cache (the cache embeds absolute paths, so it must stay at
the path it was built at).

Page cache: `evict PATH` drops the checkpoint files under PATH from the page cache
(`posix_fadvise(DONTNEED)`; only takes effect on files you own, so use a private
copy of the checkpoint), `check PATH` reports the resident fraction (`mincore`).
`run --evict` evicts the checkpoint before launching and records both fractions.

Example runs:

    # Startup phases, Nemotron: cold page cache and empty caches; then warm caches
    # (the first warm run fills LIVE_ENGINE_RECONFIG_CACHE_ROOT)
    M=/data/ckpts/nemotron-copy
    python -m live_engine_reconfig.experiments.startup run --preset nemo --model $M \\
        --nspec 2 --gpus 0,1 --name nemo_cold --caches empty --evict
    python -m live_engine_reconfig.experiments.startup run --preset nemo --model $M \\
        --nspec 2 --gpus 0,1 --name nemo_warm_fill --caches warm
    python -m live_engine_reconfig.experiments.startup run --preset nemo --model $M \\
        --nspec 2 --gpus 0,1 --name nemo_warm --caches warm
    # FlashInfer JIT: fusion off; prebuilt FlashInfer cache (first run builds it)
    python -m live_engine_reconfig.experiments.startup run --preset nemo --model $M \\
        --nspec 2 --gpus 0,1 --name nemo_nofuse --caches empty --no-fuse-ar --probe
    python -m live_engine_reconfig.experiments.startup run --preset nemo --model $M \\
        --nspec 2 --gpus 0,1 --name nemo_fi --caches empty --fi-cache /data/fi_fixed \\
        --probe
    # Cold page cache: prebuilt FlashInfer cache and a cold page cache
    python -m live_engine_reconfig.experiments.startup run --preset nemo --model $M \\
        --nspec 2 --gpus 0,1 --name nemo_cold_fi --caches empty \\
        --fi-cache /data/fi_fixed --evict --engine-json '{"max_model_len": 16384}'
"""

import argparse
import ctypes
import json
import mmap
import os
import threading
import time
from pathlib import Path

import regex as re

from live_engine_reconfig.experiments import common as K
from live_engine_reconfig.experiments import loadgen as G

MARKERS = [
    ("config resolution, engine-core spawn", r"Initializing a V1 LLM engine"),
    ("worker start, distributed and device init", r"Starting to load model"),
    ("weight loading", r"Loading weights took|Model loading took"),
    ("torch.compile (or cache load), JIT, profiling run", r"Available KV cache memory"),
    ("KV cache allocation, kernel warmup", r"Capturing CUDA graphs|Graph capturing"),
    ("CUDA graph capture", r"Graph capturing finished"),
    ("end of engine init", r"init engine \(profile"),
    ("API server startup", r"Application startup complete"),
]
REPORTED = {
    "weights_s": r"Loading weights took ([\d.]+) s",
    "model_load_s": r"Model loading took [\d.]+ \w+ and ([\d.]+) s",
    "torch_compile_s": r"torch\.compile take?s? ([\d.]+) s",
    "graph_capture_s": r"Graph capturing finished in ([\d.]+) s",
    "init_engine_s": r"init engine \(profile.*?took ([\d.]+) s",
    "init_compile_s": r"init engine \(profile.*?compilation:? ([\d.]+) s",
}
JIT = re.compile(r"Building JIT module ([\w.-]+)")


# ---- page cache ------------------------------------------------------------
def _weight_files(path: Path) -> list[Path]:
    exts = (".safetensors", ".bin", ".pt", ".gguf")
    return sorted(f for f in path.rglob("*") if f.is_file() and f.suffix in exts)


def resolve_model(model: str) -> Path | None:
    p = Path(model).expanduser()
    if p.is_dir():
        return p
    try:
        from vllm.transformers_utils.repo_utils import hf_api

        return Path(hf_api().snapshot_download(model, local_files_only=True))
    except Exception:  # noqa: BLE001
        return None


def evict(path: Path) -> None:
    for f in _weight_files(path):
        fd = os.open(f.resolve(), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def resident(path: Path) -> dict:
    """Pages of the weight files in the page cache (`mincore`)."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    page = mmap.PAGESIZE
    total = res = 0
    for f in _weight_files(path):
        size = f.stat().st_size
        if not size:
            continue
        fd = os.open(f.resolve(), os.O_RDONLY)
        try:
            addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            if addr in (None, ctypes.c_void_p(-1).value):
                raise OSError(ctypes.get_errno(), f"mmap {f}")
            n = (size + page - 1) // page
            vec = (ctypes.c_ubyte * n)()
            if libc.mincore(addr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), f"mincore {f}")
            libc.munmap(addr, size)
        finally:
            os.close(fd)
        total += n
        res += sum(b & 1 for b in vec)
    return {
        "pages": total,
        "resident": res,
        "fraction": round(res / total, 5) if total else None,
    }


# ---- log timing ------------------------------------------------------------
class LogTimer:
    """Follows a log file in a thread and records when each line appeared."""

    def __init__(self, path: Path):
        self.path, self.lines = path, []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.path.exists() and not self._stop.is_set():
            time.sleep(0.05)
        buf = ""
        with open(self.path, errors="replace") as f:
            while True:
                chunk = f.read()
                if chunk:
                    now = time.time()
                    buf += chunk
                    *done, buf = buf.split("\n")
                    self.lines += [(now, line) for line in done]
                elif self._stop.is_set():
                    break
                else:
                    time.sleep(0.1)

    def start(self) -> "LogTimer":
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._t.join()


def phases(lines, t_start, t_health, t_first) -> dict:
    """Seconds per phase; each phase ends at the first line matching its marker.
    Markers missing from the log merge their phase into the next one."""
    cuts = [("process start to first log line", lines[0][0])] if lines else []
    for name, pat in MARKERS:
        rx = re.compile(pat)
        hit = next((t for t, line in lines if rx.search(line)), None)
        if hit is not None and hit <= t_health:
            cuts.append((name, hit))
    cuts.sort(key=lambda c: c[1])
    out, prev = {}, t_start
    for name, t in cuts + [("last marker to /health", t_health)]:
        out[name] = round(t - prev, 1)
        prev = t
    out["/health to first completion"] = round(t_first - t_health, 2)
    out["total"] = round(t_first - t_start, 1)
    return out


def reported(text: str) -> dict:
    out: dict = {}
    for k, pat in REPORTED.items():
        vals = [float(v) for v in re.findall(pat, text)]
        if vals:
            out[k] = max(vals)  # max over ranks
    out["jit_modules"] = sorted(set(JIT.findall(text)))
    return out


def first_completion(port: int, name: str, timeout: float = 600) -> float | None:
    import requests

    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.post(
                f"http://127.0.0.1:{port}/v1/completions",
                timeout=60,
                json={
                    "model": name,
                    "prompt": "Hello, my name is",
                    "max_tokens": 16,
                    "temperature": 0,
                },
            )
            if r.status_code == 200:
                return time.time()
        except requests.RequestException:
            pass
        time.sleep(0.2)
    return None


def probe(port: int, name: str, tok) -> dict:
    """Single request: 5 decodes of 256 tokens, 5 prefills of 3,002 tokens."""
    dec = [
        G.batch(port, K.token_prompts(tok, 1, 64, salt=i), 256, name) for i in range(5)
    ]
    pre = [
        G.batch(port, K.token_prompts(tok, 1, 3002, salt=100 + i), 1, name)
        for i in range(5)
    ]
    return {
        "decode_tok_s": K.median([d["decode_tok_s"] for d in dec]),
        "prefill_3002_s": K.median([p["latency_median_s"] for p in pre]),
    }


def run(a) -> None:
    out = K.run_dir("startup", a.name)
    kw = K.engine_kwargs(
        a.preset,
        a.model,
        compile=a.compile == "on",
        nspec=a.nspec,
        fuse_ar=not a.no_fuse_ar,
        **json.loads(a.engine_json),
    )
    K.require_free(a.gpus, a.force)
    res: dict = {"args": vars(a), "engine": kw, "commit": K.git_rev()}
    ckpt = resolve_model(kw["model"])
    if a.evict:
        if ckpt is None:
            raise SystemExit(f"cannot find local files for {kw['model']}")
        res["page_cache_before_evict"] = resident(ckpt)
        evict(ckpt)
    if ckpt is not None:
        res["page_cache_at_launch"] = resident(ckpt)
    extra = {"PYTHONUNBUFFERED": "1"}
    if a.fi_cache:
        extra["FLASHINFER_WORKSPACE_BASE"] = str(Path(a.fi_cache).expanduser())
        Path(extra["FLASHINFER_WORKSPACE_BASE"]).mkdir(parents=True, exist_ok=True)
    env = K.run_env(out, a.gpus, fresh_caches=a.caches == "empty", extra=extra)
    if a.caches == "empty":
        res["cache_bytes_at_launch"] = K.dir_bytes(out / "root")
    res["host_at_launch"] = K.host_snapshot()
    srv = K.Server(
        out, K.serve_cmd(kw, a.port, a.preset), env, a.port, timeout=a.timeout
    )
    lt = LogTimer(srv.log)
    srv.start()
    lt.start()
    try:
        boot = srv.wait_ready(a.timeout)
        if boot is None:
            res["outcome"] = srv.outcome or "server exited"
            return
        t_health = srv.t_start + boot
        t_first = first_completion(a.port, a.preset)
        res["t_health_s"] = round(boot, 1)
        res["t_first_s"] = round(t_first - srv.t_start, 1) if t_first else None
        time.sleep(1)
        res["phases"] = phases(lt.lines, srv.t_start, t_health, t_first or t_health)
        res["reported"] = reported(srv.log.read_text(errors="replace"))
        if a.probe:
            tok = K.tokenizer(kw["model"], bool(kw.get("trust_remote_code")))
            res["probe"] = probe(a.port, a.preset, tok)
        res["outcome"] = "ok"
    finally:
        srv.stop()
        lt.stop()
        if a.caches == "empty":
            res["cache_bytes_after"] = K.dir_bytes(out / "root")
        K.save_json(out / "result.json", res)
        K.wait_gpus_free(a.gpus)
    K.log(
        f"startup {a.name}: /health {res.get('t_health_s')} s, first completion "
        f"{res.get('t_first_s')} s, JIT {res['reported']['jit_modules']}"
    )
    from live_engine_reconfig.experiments.summarize import startup_table

    print(startup_table([res]))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("evict", "check"):
        s = sub.add_parser(cmd)
        s.add_argument("path")
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--preset", default="nemo", choices=sorted(K.PRESETS))
    r.add_argument("--model")
    r.add_argument("--gpus", required=True)
    r.add_argument("--port", type=int, default=8136)
    r.add_argument("--nspec", type=int, default=0)
    r.add_argument("--no-fuse-ar", action="store_true")
    r.add_argument("--compile", choices=["on", "off"], default="on")
    r.add_argument("--engine-json", default="{}")
    r.add_argument("--caches", choices=["empty", "warm"], default="empty")
    r.add_argument("--fi-cache", help="fixed FlashInfer JIT cache path")
    r.add_argument("--evict", action="store_true")
    r.add_argument("--probe", action="store_true")
    r.add_argument("--timeout", type=float, default=3600)
    r.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.cmd == "run":
        run(a)
        return
    path = resolve_model(a.path)
    if path is None:
        raise SystemExit(f"no local files for {a.path}")
    if a.cmd == "evict":
        evict(path)
    print(json.dumps({"path": str(path), **resident(path)}))


if __name__ == "__main__":
    main()
