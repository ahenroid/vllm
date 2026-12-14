# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overlapping warm restart onto spare GPUs.

Engine A serves through `live_engine_reconfig/switch_proxy.py` under open-loop load
(`--rate` requests/s, `--ntok` output tokens, streaming). At `--b-start` s engine
B starts on other GPUs, either attached to its own preload daemon (`--b-mode
daemon`, the standby case) or loading weights itself (`--b-mode cold`). When B is
ready the proxy switches new requests to B, waits until A has no stream left, then
SIGTERM goes to A. With `--rate 0` there is no traffic (the control: B's start next
to an idle A).

Reports, for requests sent before the change, during the overlap (B start to A
exit) and after: failures, TTFT and inter-token latency, the longest time with no
token from any stream (change - 2 s to A exit + 10 s), peak GPU memory per GPU
since the change, B's start phases (cut as in `startup.py`) and whole-host CPU busy
fraction during B's start.

Examples (Qwen3-235B FP8, TP=4 each side):

    E=live_engine_reconfig.experiments.restart_overlap
    python -m $E --name case1_b_daemon --a-daemon --b-mode daemon \\
        --a-json '{"kv_cache_memory_bytes": 4294967296}' \\
        --b-json '{"kv_cache_memory_bytes": 8589934592}'
    python -m $E --name case2_b_cold --a-daemon --b-mode cold \\
        --a-json '{"kv_cache_memory_bytes": 4294967296}' \\
        --b-json '{"gpu_memory_utilization": 0.85}'
    python -m $E --name ctl_b_cold_a_idle --a-daemon --b-mode cold --rate 0 \\
        --a-json '{"kv_cache_memory_bytes": 4294967296}' \\
        --b-json '{"gpu_memory_utilization": 0.85}'
"""

import argparse
import asyncio
import json
import sys
import threading
import time

from live_engine_reconfig.experiments import common as K
from live_engine_reconfig.experiments import loadgen as G
from live_engine_reconfig.experiments.startup import LogTimer, phases


class CpuSampler:
    """Whole-host busy fraction from /proc/stat every `period` s."""

    def __init__(self, period: float = 2.0):
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._period = period
        self._t = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _read():
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        return sum(v), v[3] + v[4]

    def _run(self) -> None:
        try:
            prev = self._read()
        except OSError:
            return
        while not self._stop.wait(self._period):
            cur = self._read()
            tot, idle = cur[0] - prev[0], cur[1] - prev[1]
            self.samples.append((time.time(), 1 - idle / tot if tot else 0.0))
            prev = cur

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def mean(self, lo: float, hi: float) -> float | None:
        xs = [b for t, b in self.samples if lo <= t <= hi]
        return round(sum(xs) / len(xs), 3) if xs else None


def wait_http(url: str, timeout: float, alive=lambda: True) -> float | None:
    import requests

    t0 = time.time()
    while time.time() - t0 < timeout and alive():
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return time.time() - t0
        except requests.RequestException:
            pass
        time.sleep(1)
    return None


def post(url: str, body: dict, timeout: float = 900) -> dict:
    import requests

    return requests.post(url, json=body, timeout=timeout).json()


def daemon(out, side, kw, gpus, health_port, a) -> tuple[K.Server, str]:
    sock = out / f"sock_{side}"
    sock.mkdir(parents=True, exist_ok=True)
    dkw = {
        k: v
        for k, v in {**kw, **json.loads(a.daemon_json)}.items()
        if k not in K.SERVE_ONLY | {"shutdown_timeout"}
    }
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "preload",
        *K.cli_args(dkw),
        "--weight-cache-socket-dir",
        str(sock),
        "--weight-cache-health-port",
        str(health_port),
    ]
    srv = K.Server(
        out,
        cmd,
        K.run_env(out, gpus),
        health_port,
        timeout=1e9,
        log_name=f"daemon_{side}.log",
    ).start()
    return srv, str(sock)


def attach(kw: dict, sock: str | None) -> dict:
    if sock is None:
        return kw
    return {
        **kw,
        "load_format": "ipc_cache",
        "model_loader_extra_config": {"fallback": False, "socket_dir": sock},
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--name", required=True)
    p.add_argument("--preset", default="q235", choices=sorted(K.PRESETS))
    p.add_argument("--model")
    p.add_argument("--a-gpus", default="0,1,2,3")
    p.add_argument("--b-gpus", default="4,5,6,7")
    p.add_argument("--a-daemon", action="store_true", help="A attaches to a daemon")
    p.add_argument("--b-mode", choices=["daemon", "cold"], default="cold")
    p.add_argument("--a-json", default="{}", help="extra engine args for A")
    p.add_argument("--b-json", default="{}", help="extra engine args for B")
    p.add_argument("--daemon-json", default='{"gpu_memory_utilization": 0.72}')
    p.add_argument("--rate", type=float, default=2.0)
    p.add_argument("--ntok", type=int, default=128)
    p.add_argument("--b-start", type=float, default=60)
    p.add_argument("--duration", type=float, default=330)
    p.add_argument("--port", type=int, default=8200, help="proxy; A, B use +1, +2")
    p.add_argument("--boot-timeout", type=float, default=3600)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    out = K.run_dir("restart_overlap", a.name)
    K.require_free(f"{a.a_gpus},{a.b_gpus}", a.force)
    base = K.engine_kwargs(a.preset, a.model, shutdown_timeout=120)
    pa, pb = a.port + 1, a.port + 2
    res: dict = {
        "args": vars(a),
        "commit": K.git_rev(),
        "host_at_launch": K.host_snapshot(),
    }
    procs: list[K.Server] = []
    try:
        socks = {}
        for side, gpus, want in (
            ("A", a.a_gpus, a.a_daemon),
            ("B", a.b_gpus, a.b_mode == "daemon"),
        ):
            if want:
                srv, socks[side] = daemon(
                    out, side, base, gpus, a.port + 10 + len(procs), a
                )
                procs.append(srv)
        for d in procs:
            t = wait_http(f"http://127.0.0.1:{d.port}/health", a.boot_timeout, d.alive)
            if t is None:
                raise SystemExit(f"daemon did not come up; see {d.log}")
            res.setdefault("daemon_ready_s", []).append(round(t, 1))
        kwa = attach({**base, **json.loads(a.a_json)}, socks.get("A"))
        kwb = attach({**base, **json.loads(a.b_json)}, socks.get("B"))
        res["engine_a"], res["engine_b"] = kwa, kwb
        A = K.Server(
            out,
            K.serve_cmd(kwa, pa, a.preset),
            K.run_env(out, a.a_gpus),
            pa,
            timeout=1e9,
            log_name="eng_a.log",
        ).start()
        procs.append(A)
        res["a_ready_s"] = A.wait_ready(a.boot_timeout)
        if res["a_ready_s"] is None:
            raise SystemExit(f"engine A did not start; see {A.log}")
        proxy = K.Server(
            out,
            [
                sys.executable,
                str(K.REPO / "live_engine_reconfig" / "switch_proxy.py"),
                str(a.port),
                f"A=http://127.0.0.1:{pa}",
            ],
            K.run_env(out),
            log_name="proxy.log",
        ).start()
        procs.append(proxy)
        wait_http(f"http://127.0.0.1:{a.port}/admin/state", 60)
        B = K.Server(
            out,
            K.serve_cmd(kwb, pb, a.preset),
            K.run_env(out, a.b_gpus, extra={"PYTHONUNBUFFERED": "1"}),
            pb,
            timeout=1e9,
            log_name="eng_b.log",
        )
        ev: dict = {}
        lt = LogTimer(B.log)

        def change() -> None:
            ev["b_start"] = time.time()
            B.start()
            procs.append(B)
            lt.start()
            boot = B.wait_ready(a.boot_timeout)
            ev["b_ready"] = time.time()
            if boot is None:
                ev["error"] = f"engine B did not start; see {B.log}"
                return
            adm = f"http://127.0.0.1:{a.port}/admin"
            post(f"{adm}/backends", {"name": "B", "url": f"http://127.0.0.1:{pb}"})
            ev["switch"] = post(f"{adm}/switch", {"backend": "B"})
            ev["t_switch"] = time.time()
            ev["wait_idle"] = post(f"{adm}/wait_idle", {"backend": "A", "timeout": 600})
            ev["t_sigterm"] = time.time()
            A.stop(grace=180)
            ev["a_exit"] = time.time()

        with K.GpuMemSampler() as mem, CpuSampler() as cpu:
            if a.rate > 0:
                tok = K.tokenizer(base["model"], bool(base.get("trust_remote_code")))
                prompts = K.token_prompts(tok, 48, 512)

                async def hook(t0):
                    await asyncio.sleep(a.b_start)
                    await asyncio.get_running_loop().run_in_executor(None, change)

                t0, recs, _ = G.run_load(
                    a.port,
                    a.rate,
                    a.duration,
                    prompts,
                    a.ntok,
                    a.preset,
                    seed=33,
                    hook=hook,
                )
            else:
                t0, recs = time.time(), []
                time.sleep(a.b_start)
                change()
        lt.stop()
        res["events"] = {
            k: (round(v - t0, 2) if isinstance(v, float) else v) for k, v in ev.items()
        }
        if "error" in ev:
            raise SystemExit(ev["error"])
        res["b_start_to_ready_s"] = round(ev["b_ready"] - ev["b_start"], 1)
        res["overlap_s"] = round(ev["a_exit"] - ev["b_start"], 1)
        res["b_phases"] = phases(lt.lines, ev["b_start"], ev["b_ready"], ev["b_ready"])
        res["cpu_busy_during_b_start"] = cpu.mean(ev["b_start"], ev["b_ready"])
        res["cpu_busy_before"] = cpu.mean(t0, ev["b_start"])
        gpus = {
            "A": [int(g) for g in a.a_gpus.split(",")],
            "B": [int(g) for g in a.b_gpus.split(",")],
        }
        res["peak_mib_since_change"] = {
            side: {g: mem.peak(g, ev["b_start"]) for g in gs}
            for side, gs in gpus.items()
        }
        if recs:
            end = t0 + a.duration
            res["n_requests"] = len(recs)
            res["failed"] = G.failures(recs, a.ntok)
            res["windows"] = {
                "before": G.summarize(recs, t0 + 20, ev["b_start"], a.ntok),
                "overlap": G.summarize(recs, ev["b_start"], ev["a_exit"], a.ntok),
                "after": G.summarize(recs, ev["a_exit"] + 10, end, a.ntok),
            }
            res["output_pause_s"] = G.global_gap(
                recs, ev["b_start"] - 2, ev["a_exit"] + 10
            )
            sw = ev["t_switch"]
            on_a = [r for r in recs if r["t_send"] < sw < r["t_end"]]
            res["streams_open_at_switch"] = {
                "n": len(on_a),
                "completed": sum(G.ok(r, a.ntok) for r in on_a),
            }
            K.save_json(out / "requests.json", G.slim(recs, t0))
        import requests

        res["proxy_state"] = requests.get(
            f"http://127.0.0.1:{a.port}/admin/state", timeout=30
        ).json()
        res["gpu_mem"] = mem.samples
        res["outcome"] = "ok"
    finally:
        for s in reversed(procs):
            s.stop()
        K.save_json(out / "result.json", res)
    from live_engine_reconfig.experiments.summarize import overlap_table

    print(overlap_table([res]))


if __name__ == "__main__":
    main()
