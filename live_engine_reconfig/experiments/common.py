# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared pieces of the experiment drivers: model presets, environments, a server
launcher with a watchdog, host snapshots, the admin client, prompts and scoring.

Environment:
- `LIVE_ENGINE_RECONFIG_RUNS_DIR`: where runs are written (default
  `./experiment_runs`).
- `LIVE_ENGINE_RECONFIG_CACHE_ROOT`: shared compile/JIT cache root (default
  `$LIVE_ENGINE_RECONFIG_RUNS_DIR/.cache`).
- `LIVE_ENGINE_RECONFIG_PROMPTS`: JSONL file of `{"prompt": ...}` lines. Defaults
  to a generated set; the original measurements used a private prompt file, so
  absolute numbers can differ slightly while the comparisons (stock against
  candidate) hold.
"""

import contextlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import regex as re

REPO = Path(__file__).resolve().parents[2]
RUNS = Path(
    os.environ.get("LIVE_ENGINE_RECONFIG_RUNS_DIR", Path.cwd() / "experiment_runs")
).resolve()
CACHE = Path(
    os.environ.get("LIVE_ENGINE_RECONFIG_CACHE_ROOT", RUNS / ".cache")
).resolve()
PROMPTS = Path(
    os.environ.get("LIVE_ENGINE_RECONFIG_PROMPTS", RUNS / "prompts.jsonl")
).resolve()
ADMIN_EXT = "live_engine_reconfig.admin_ext.AdminExtension"
COMPILE_EXT = "live_engine_reconfig.compile_ext.CompileExtension"

# Engine settings per model, as used in the experiments. Keys are engine
# arguments; `cli_args` turns them into `vllm serve` flags.
PRESETS: dict[str, dict[str, Any]] = {
    "q06": dict(
        model="Qwen/Qwen3-0.6B",
        max_model_len=4096,
        max_num_seqs=64,
        gpu_memory_utilization=0.5,
    ),
    "q06tp2": dict(
        model="Qwen/Qwen3-0.6B",
        max_model_len=4096,
        max_num_seqs=64,
        gpu_memory_utilization=0.5,
        tensor_parallel_size=2,
    ),
    "q06dp2": dict(
        model="Qwen/Qwen3-0.6B",
        max_model_len=4096,
        max_num_seqs=64,
        gpu_memory_utilization=0.5,
        data_parallel_size=2,
        api_server_count=1,
    ),
    "q30dp2": dict(
        model="Qwen/Qwen3-30B-A3B-FP8",
        max_model_len=8192,
        max_num_seqs=64,
        gpu_memory_utilization=0.85,
        data_parallel_size=2,
        enable_expert_parallel=True,
        api_server_count=1,
    ),
    "q30dp4": dict(
        model="Qwen/Qwen3-30B-A3B-FP8",
        max_model_len=8192,
        max_num_seqs=64,
        gpu_memory_utilization=0.85,
        data_parallel_size=4,
        enable_expert_parallel=True,
        api_server_count=1,
    ),
    "q235": dict(
        model="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
        tensor_parallel_size=4,
        max_model_len=8192,
        max_num_seqs=64,
    ),
    "nemo": dict(
        model="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
        tensor_parallel_size=2,
        trust_remote_code=True,
        mamba_ssm_cache_dtype="float16",
        limit_mm_per_prompt={"image": 0, "video": 0},
        max_model_len=4096,
        max_num_seqs=64,
        gpu_memory_utilization=0.85,
    ),
}
SERVE_ONLY = {"api_server_count"}


def engine_kwargs(
    preset: str,
    model: str | None = None,
    compile: bool = True,
    nspec: int = 0,
    fuse_ar: bool = True,
    moe_backend: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Engine arguments for a preset. `compile=False` is mode 0 with decode-only
    graphs; `nspec` turns on MTP with that many speculative tokens; `fuse_ar=False`
    turns off the all-reduce + RMSNorm fusion pass."""
    kw = dict(PRESETS[preset])
    if model:
        kw["model"] = model
    cc: dict[str, Any] = {}
    if not compile:
        cc.update(mode=0, cudagraph_mode="FULL_DECODE_ONLY")
    if not fuse_ar:
        cc["pass_config"] = {"fuse_allreduce_rms": False}
    if cc:
        kw["compilation_config"] = cc
    if nspec:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": nspec}
    if moe_backend:
        kw["moe_backend"] = moe_backend
    kw.setdefault("seed", 0)
    kw.update(extra)
    return kw


def offline_kwargs(kw: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in kw.items() if k not in SERVE_ONLY}


def cli_args(kw: dict[str, Any]) -> list[str]:
    """`vllm serve` arguments for engine arguments (model first)."""
    args = [str(kw["model"])]
    for k, v in kw.items():
        if k == "model" or v is None or v is False:
            continue
        flag = "--" + k.replace("_", "-")
        if v is True:
            args.append(flag)
        elif isinstance(v, dict | list):
            args += [flag, json.dumps(v)]
        else:
            args += [flag, str(v)]
    return args


def serve_cmd(kw: dict[str, Any], port: int, name: str, ext: str = ADMIN_EXT):
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        *cli_args(kw),
        "--port",
        str(port),
        "--served-model-name",
        name,
        "--worker-extension-cls",
        ext,
    ]


# ---- environment -----------------------------------------------------------
def run_env(
    outdir: Path,
    gpus: str | None = None,
    fresh_caches: bool = False,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Environment for a server or offline engine. Caches are shared under
    `LIVE_ENGINE_RECONFIG_CACHE_ROOT` unless `fresh_caches`, which puts every
    cache (and HOME and TMPDIR) under `outdir/root`, so "empty" means empty."""
    e = dict(os.environ)
    e["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO), e.get("PYTHONPATH")) if p)
    e.setdefault("VLLM_SERVER_DEV_MODE", "1")
    e.setdefault("VLLM_ALLREDUCE_USE_FLASHINFER", "0")
    e.setdefault("VLLM_ENGINE_READY_TIMEOUT_S", "3600")
    e["ADMIN_GATE_PROMPTS"] = str(ensure_prompts())
    e["LIVE_ENGINE_RECONFIG_MOD_DIR"] = str(outdir / "mods")
    e["DP_EXT_LOG_DIR"] = str(outdir / "extlog")
    if gpus is not None:
        e["CUDA_VISIBLE_DEVICES"] = gpus
    if fresh_caches:
        root = outdir / "root"
        e.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
        dirs = {
            "HOME": root / "home",
            "TMPDIR": root / "tmp",
            "XDG_CACHE_HOME": root / "xdg",
            "VLLM_CACHE_ROOT": root / "vllm",
            "TRITON_CACHE_DIR": root / "triton",
            "TORCHINDUCTOR_CACHE_DIR": root / "inductor",
            "FLASHINFER_WORKSPACE_BASE": root / "flashinfer",
            "HF_MODULES_CACHE": root / "hf_modules",
        }
    else:
        dirs = {
            "VLLM_CACHE_ROOT": CACHE / "vllm",
            "TRITON_CACHE_DIR": CACHE / "triton",
            "TORCHINDUCTOR_CACHE_DIR": CACHE / "inductor",
            "FLASHINFER_WORKSPACE_BASE": CACHE / "flashinfer",
        }
    for k, d in dirs.items():
        d.mkdir(parents=True, exist_ok=True)
        e[k] = str(d)
    e.update(extra or {})
    return e


def dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


# ---- host and GPUs ---------------------------------------------------------
def _smi(*q: str) -> list[list[str]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", *q, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines()]


def gpu_processes() -> list[dict]:
    """Compute processes on every GPU, with the owning user."""
    idx = {u: i for i, u in _smi("--query-gpu=index,uuid")}
    out = []
    for uuid, pid, mib in _smi("--query-compute-apps=gpu_uuid,pid,used_memory"):
        user = subprocess.run(
            ["ps", "-o", "user=", "-p", pid], capture_output=True, text=True
        ).stdout.strip()
        out.append(
            {"gpu": idx.get(uuid), "pid": int(pid), "mib": int(mib), "user": user}
        )
    return out


def host_snapshot() -> dict:
    """Load average, free memory and GPU use, recorded before timed work: the
    host is usually shared and a busy neighbour slows a start by 45% or more."""
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":")
            if k in ("MemTotal", "MemAvailable"):
                mem[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return {
        "t": time.time(),
        "loadavg": os.getloadavg(),
        "mem_mib": mem,
        "gpu_used_mib": {i: int(m) for i, m in _smi("--query-gpu=index,memory.used")},
        "gpu_processes": gpu_processes(),
    }


def busy_gpus(gpus: str) -> list[dict]:
    want = {g.strip() for g in gpus.split(",")}
    return [p for p in gpu_processes() if str(p["gpu"]) in want]


def require_free(gpus: str, force: bool = False) -> None:
    busy = busy_gpus(gpus)
    if busy and not force:
        sys.exit(f"GPUs {gpus} are in use: {busy} (pass --force to ignore)")


def wait_gpus_free(gpus: str, timeout: float = 120, max_mib: int = 500) -> bool:
    want = {g.strip() for g in gpus.split(",")}
    t0 = time.time()
    while time.time() - t0 < timeout:
        used = [int(m) for i, m in _smi("--query-gpu=index,memory.used") if i in want]
        if used and max(used) <= max_mib:
            return True
        time.sleep(2)
    return False


class GpuMemSampler:
    """Samples per-GPU used memory once a second in a thread."""

    def __init__(self, period: float = 1.0):
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._period = period
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            used = {int(i): int(m) for i, m in _smi("--query-gpu=index,memory.used")}
            self.samples.append({"t": time.time(), **used})
            time.sleep(self._period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def peak(self, gpu: int, since: float = 0.0) -> int | None:
        return max(
            (s[gpu] for s in self.samples if s["t"] >= since and gpu in s), default=None
        )


# ---- server launcher -------------------------------------------------------
def _py_spy(pid: str, native: bool) -> str:
    """`py-spy dump` of one process; retried through `sudo -n` when ptrace is
    restricted (kernel.yama.ptrace_scope >= 1)."""
    exe = shutil.which("py-spy") or str(Path(sys.executable).with_name("py-spy"))
    args = [exe, "dump", "--pid", pid] + (["--native"] if native else [])
    out = ""
    for prefix in ([], ["sudo", "-n"]):
        try:
            r = subprocess.run(
                prefix + args, capture_output=True, text=True, timeout=120
            )
            out = r.stdout + r.stderr
        except (OSError, subprocess.TimeoutExpired) as e:
            out = f"py-spy failed: {e!r}\n"
        if "Permission Denied" not in out:
            break
    return out


class Server:
    """A process in its own process group with a hard timeout. On a timeout, or 30 s
    after a log line matching `hang_pattern`, it dumps `py-spy` stacks of every
    process in the group to `stacks.txt` and kills the group. A hang is a result.
    With `hang_after`, the pattern only counts after a line matching it (vLLM logs
    the same warning when a start is merely slow)."""

    def __init__(
        self,
        outdir: Path,
        cmd: list[str],
        env: dict[str, str],
        port: int | None = None,
        timeout: float = 3600,
        hang_pattern: str | None = None,
        native: bool = False,
        log_name: str = "server.log",
        hang_after: str | None = None,
    ):
        self.outdir, self.cmd, self.env, self.port = outdir, cmd, env, port
        self.timeout, self.native = timeout, native
        self.hang = re.compile(hang_pattern) if hang_pattern else None
        self.hang_after = re.compile(hang_after) if hang_after else None
        self.log = outdir / log_name
        self.proc: subprocess.Popen | None = None
        self.t_start = 0.0
        self.outcome: str | None = None

    def start(self) -> "Server":
        self.outdir.mkdir(parents=True, exist_ok=True)
        (self.outdir / "cmd.json").write_text(json.dumps(self.cmd, indent=1))
        keep = (
            "VLLM",
            "CUDA",
            "HF_",
            "LIVE_ENGINE_RECONFIG",
            "FLASHINFER",
            "TRITON",
            "TORCH",
            "ADMIN",
            "DP_EXT",
            "CS_",
            "NCCL",
            "OMP",
        )
        (self.outdir / "env.txt").write_text(
            "".join(
                f"{k}={v}\n" for k, v in sorted(self.env.items()) if k.startswith(keep)
            )
        )
        self.t_start = time.time()
        with open(self.log, "w") as log:
            self.proc = subprocess.Popen(
                self.cmd,
                env=self.env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        threading.Thread(target=self._watchdog, daemon=True).start()
        return self

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _watchdog(self) -> None:
        pos = 0
        armed = self.hang_after is None
        while self.alive():
            if time.time() - self.t_start > self.timeout:
                self._hung(f"timeout {self.timeout:.0f} s")
                return
            if self.hang is not None:
                with open(self.log, errors="replace") as f:
                    f.seek(pos)
                    chunk = f.read()
                    pos = f.tell()
                if not armed:
                    assert self.hang_after is not None
                    armed = bool(self.hang_after.search(chunk))
                elif self.hang.search(chunk):
                    time.sleep(30)
                    if self.alive():
                        self._hung(f"log matched {self.hang.pattern!r}")
                        return
            time.sleep(1)

    def _hung(self, why: str) -> None:
        self.outcome = f"hung: {why}"
        self.dump_stacks(why)
        self.kill()

    def dump_stacks(self, why: str) -> None:
        assert self.proc is not None
        pids = subprocess.run(
            ["pgrep", "-g", str(self.proc.pid)], capture_output=True, text=True
        ).stdout.split()
        with open(self.outdir / "stacks.txt", "a") as f:
            f.write(f"=== {time.strftime('%F %T')} {why}\n")
            for p in pids:
                f.write(f"--- pid {p}\n")
                f.flush()
                f.write(_py_spy(p, self.native))

    def wait_ready(self, timeout: float = 3600) -> float | None:
        """Seconds from start to a 200 on /health, or None if the process died."""
        import requests

        t0 = time.time()
        while time.time() - t0 < timeout and self.alive():
            try:
                url = f"http://127.0.0.1:{self.port}/health"
                if requests.get(url, timeout=2).status_code == 200:
                    return time.time() - self.t_start
            except requests.RequestException:
                pass
            time.sleep(0.5)
        return None

    def wait(self) -> int | None:
        return self.proc.wait() if self.proc else None

    def stop(self, grace: float = 60) -> None:
        if not self.alive():
            return
        assert self.proc is not None
        os.killpg(self.proc.pid, signal.SIGTERM)
        try:
            self.proc.wait(grace)
        except subprocess.TimeoutExpired:
            self.kill()

    def kill(self) -> None:
        if self.proc is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()


def run_self_with_watchdog(
    outdir: Path,
    timeout: float,
    native: bool = True,
    hang_pattern: str | None = None,
    hang_after: str | None = None,
) -> None:
    """Re-run the current driver in its own process group under a `Server`
    watchdog, then exit with its status. The child sees
    `LIVE_ENGINE_RECONFIG_WATCHED=1`."""
    if os.environ.get("LIVE_ENGINE_RECONFIG_WATCHED") == "1":
        return
    env = dict(os.environ, LIVE_ENGINE_RECONFIG_WATCHED="1")
    s = Server(
        outdir,
        [sys.executable, *sys.argv],
        env,
        timeout=timeout,
        hang_pattern=hang_pattern,
        native=native,
        log_name="driver.log",
        hang_after=hang_after,
    )
    s.start()
    rc = s.wait()
    time.sleep(1)
    if s.outcome:
        save_json(outdir / "watchdog.json", {"outcome": s.outcome})
        print(f"{outdir}: {s.outcome}; stacks in stacks.txt")
    sys.exit(rc or (1 if s.outcome else 0))


# ---- admin endpoint --------------------------------------------------------
class Admin:
    def __init__(self, port: int):
        self.base = f"http://127.0.0.1:{port}"

    def put(self, body: dict, timeout: float = 900) -> dict:
        import requests

        t0 = time.time()
        try:
            r = requests.put(f"{self.base}/v1/admin/engine", json=body, timeout=timeout)
            try:
                payload = r.json()
            except ValueError:
                payload = {"text": r.text[:500]}
            return {
                "status": r.status_code,
                "body": payload,
                "t0": t0,
                "t1": time.time(),
                "e2e_s": round(time.time() - t0, 3),
            }
        except requests.RequestException as e:
            return {"status": None, "error": repr(e), "t0": t0, "t1": time.time()}

    def revert(self) -> dict:
        return self.put({"revert": True})

    def get(self) -> dict:
        import requests

        try:
            return requests.get(f"{self.base}/v1/admin/engine", timeout=60).json()
        except (requests.RequestException, ValueError) as e:
            return {"error": repr(e)}


# ---- prompts ---------------------------------------------------------------
_TOPICS = [
    "the water cycle",
    "how compilers optimize loops",
    "the history of the printing press",
    "photosynthesis in desert plants",
    "how vaccines train the immune system",
    "the causes of the 1929 stock market crash",
    "plate tectonics",
    "how public-key cryptography works",
    "the rules of chess openings",
    "bread fermentation",
    "the life cycle of stars",
    "how a bill becomes law",
    "urban heat islands",
    "the design of suspension bridges",
    "migratory birds",
    "how GPUs schedule warps",
    "coral reef ecology",
    "the Silk Road",
    "error-correcting codes",
    "volcanic eruptions",
    "the economics of tariffs",
    "how noise-cancelling headphones work",
    "ancient Roman aqueducts",
    "the physics of sailing",
]
_TASKS = [
    (
        "Write a detailed explanation of {t} for a curious high-school student. "
        "Cover the key ideas, give two concrete examples, and end with a short "
        "summary."
    ),
    (
        "You are preparing lecture notes on {t}. Write an outline with sections and "
        "then expand each section into a few paragraphs, including common "
        "misconceptions and how to correct them."
    ),
]


def ensure_prompts() -> Path:
    """The prompt file: `LIVE_ENGINE_RECONFIG_PROMPTS` if set, else a generated
    set of 48."""
    if not PROMPTS.exists():
        PROMPTS.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"prompt": task.format(t=t)} for task in _TASKS for t in _TOPICS]
        PROMPTS.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return PROMPTS


def prompt_texts(n: int | None = None) -> list[str]:
    lines = ensure_prompts().read_text().splitlines()
    texts = [json.loads(line)["prompt"] for line in lines if line.strip()]
    return texts[:n] if n else texts


def token_prompts(tok, n: int, plen: int, salt: int | None = None) -> list[list[int]]:
    """`n` prompts of exactly `plen` tokens (text repeated as needed). With `salt`,
    the first token is changed so the prefix cache cannot serve the prompt."""
    texts = prompt_texts()
    out = []
    for i in range(n):
        ids = tok.encode(texts[i % len(texts)])
        while len(ids) < plen:
            ids = ids + ids
        ids = ids[:plen]
        if salt is not None:
            ids[0] = 1000 + (salt * 7919 + i * 131) % 4000
        out.append(ids)
    return out


def tokenizer(model: str, trust_remote_code: bool = False):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)


# ---- scoring (offline engines) ---------------------------------------------
def reference_seqs(llm, tok, n: int = 8, plen: int = 256, gen: int = 64):
    """Fixed sequences generated once from stock: prompt plus `gen` greedy tokens."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    prompts = [tok.encode(t)[:plen] for t in prompt_texts(n)]
    sp = SamplingParams(temperature=0, max_tokens=gen, ignore_eos=True)
    outs = llm.generate(
        [TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False
    )
    return [(p, list(o.outputs[0].token_ids)) for p, o in zip(prompts, outs)]


def teacher_forced(llm, seqs) -> list[list[float]]:
    """Logprob of every forced token of each sequence."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    llm.reset_prefix_cache()
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0)
    outs = llm.generate(
        [TokensPrompt(prompt_token_ids=p + c) for p, c in seqs], sp, use_tqdm=False
    )
    return [
        [o.prompt_logprobs[i][t].logprob for i, t in enumerate(p + c) if i >= len(p)]
        for (p, c), o in zip(seqs, outs)
    ]


def greedy(llm, seqs, n: int = 32) -> list[list[int]]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    sp = SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)
    return [
        list(
            llm.generate([TokensPrompt(prompt_token_ids=p)], sp, use_tqdm=False)[0]
            .outputs[0]
            .token_ids
        )
        for p, _ in seqs
    ]


def delta(a: list[list[float]], b: list[list[float]]) -> dict:
    xs = [abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)]
    return {
        "mean_abs": round(statistics.fmean(xs), 5),
        "max_abs": round(max(xs), 4),
        "n": len(xs),
    }


# ---- small utilities -------------------------------------------------------
def run_dir(exp: str, name: str) -> Path:
    d = RUNS / exp / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def log(msg: str) -> None:
    """One line in `$LIVE_ENGINE_RECONFIG_RUNS_DIR/progress.log`, Pacific time."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    RUNS.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    line = f"{now:%F %R %Z} {msg}"
    print(line, flush=True)
    with open(RUNS / "progress.log", "a") as f:
        f.write(line + "\n")


def median(xs: list[float]) -> float:
    return statistics.median(xs)


def spread_pct(xs: list[float]) -> float:
    """Range over median, in percent (the run-to-run noise of a measurement)."""
    return 100.0 * (max(xs) - min(xs)) / statistics.median(xs)


def git_rev() -> str:
    r = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    dirty = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return r.stdout.strip() + ("-dirty" if dirty else "")
