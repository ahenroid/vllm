# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Open-loop streaming load with per-token timestamps.

`run_load(port, rate, duration, prompts, ...)` sends Poisson arrivals at `rate`
requests/s for `duration` s and runs an optional `hook(t0)` coroutine alongside it
(the change under test). `summarize`, `global_gap` and `failures` reduce the request
records for a time window.
"""

import asyncio
import json
import random
import threading
import time

import aiohttp


async def _one(sess, port, pid, ids, ntok, recs, model, logprobs):
    r = {
        "pid": pid,
        "t_send": time.time(),
        "tok_t": [],
        "ids": [],
        "status": None,
        "err": None,
    }
    body = {
        "model": model,
        "prompt": ids,
        "max_tokens": ntok,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
    }
    if logprobs:
        body["logprobs"] = logprobs
    try:
        async with sess.post(
            f"http://127.0.0.1:{port}/v1/completions",
            json=body,
            timeout=aiohttp.ClientTimeout(total=900),
        ) as resp:
            r["status"] = resp.status
            if resp.status != 200:
                r["err"] = (await resp.text())[:200]
            else:
                async for line in resp.content:
                    line = line.strip()
                    if not line.startswith(b"data:") or line == b"data: [DONE]":
                        continue
                    ch = json.loads(line[5:])["choices"][0]
                    now = time.time()
                    for t in ch.get("token_ids") or []:
                        r["tok_t"].append(now)
                        r["ids"].append(t)
    except Exception as e:  # noqa: BLE001
        r["err"] = repr(e)[:200]
    r["t_end"] = time.time()
    recs.append(r)


async def run_load_async(
    port,
    rate,
    duration,
    prompts,
    ntok=128,
    model="m",
    seed=1,
    hook=None,
    logprobs=0,
    stop=None,
):
    """`stop`, a `threading.Event`, ends the arrivals early."""
    rng = random.Random(seed)
    recs: list[dict] = []
    tasks = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as sess:
        t0 = time.time()
        hook_task = asyncio.create_task(hook(t0)) if hook else None
        while time.time() - t0 < duration and not (stop and stop.is_set()):
            pid = rng.randrange(len(prompts))
            tasks.append(
                asyncio.create_task(
                    _one(sess, port, pid, prompts[pid], ntok, recs, model, logprobs)
                )
            )
            await asyncio.sleep(rng.expovariate(rate))
        await asyncio.gather(*tasks)
        hres = await hook_task if hook_task else None
    return t0, recs, hres


def run_load(*args, **kwargs):
    return asyncio.run(run_load_async(*args, **kwargs))


async def _batch(port, prompts, ntok, model):
    recs: list[dict] = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as sess:
        t0 = time.time()
        await asyncio.gather(
            *(
                _one(sess, port, i, p, ntok, recs, model, 0)
                for i, p in enumerate(prompts)
            )
        )
    return recs, time.time() - t0


def batch(port, prompts, ntok, model="m") -> dict:
    """All `prompts` at once (closed loop), `ntok` output tokens each. Decode rate
    per request excludes the first token; `decode_tok_s` is their sum."""
    recs, wall = asyncio.run(_batch(port, prompts, ntok, model))
    good = [r for r in recs if ok(r, ntok)]
    dec = [
        (len(r["tok_t"]) - 1) / (r["tok_t"][-1] - r["tok_t"][0])
        for r in good
        if len(r["tok_t"]) > 1 and r["tok_t"][-1] > r["tok_t"][0]
    ]
    ttft = sorted(r["tok_t"][0] - r["t_send"] for r in good)
    return {
        "n": len(prompts),
        "ok": len(good),
        "wall_s": wall,
        "decode_tok_s": sum(dec),
        "total_tok_s": len(good) * ntok / wall,
        "ttft_median_s": ttft[len(ttft) // 2] if ttft else None,
        "latency_median_s": pct([r["t_end"] - r["t_send"] for r in good], 50),
    }


class Background:
    """Load in a thread until `stop()`; then `result` is `(t0, recs, None)`."""

    def __init__(self, port, rate, prompts, ntok=256, model="m", seed=7):
        self._stop = threading.Event()
        self.result = None
        self._t = threading.Thread(
            target=self._run, daemon=True, args=(port, rate, prompts, ntok, model, seed)
        )

    def _run(self, port, rate, prompts, ntok, model, seed):
        self.result = run_load(
            port, rate, 1e9, prompts, ntok, model, seed, stop=self._stop
        )

    def start(self) -> "Background":
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join()
        return self.result


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def ok(r, ntok=None) -> bool:
    return (
        r["status"] == 200
        and not r["err"]
        and bool(r["tok_t"])
        and (ntok is None or len(r["ids"]) == ntok)
    )


def summarize(recs, t_lo, t_hi, ntok=None) -> dict:
    """Requests sent in [t_lo, t_hi), and inter-token latency of tokens emitted in
    that window."""
    sel = [r for r in recs if t_lo <= r["t_send"] < t_hi]
    good = [r for r in sel if ok(r, ntok)]
    ttft = [r["tok_t"][0] - r["t_send"] for r in good]
    itl = [
        b - a
        for r in recs
        for a, b in zip(r["tok_t"], r["tok_t"][1:])
        if t_lo <= b < t_hi
    ]
    toks = sum(1 for r in recs for t in r["tok_t"] if t_lo <= t < t_hi)
    return {
        "sent": len(sel),
        "ok": len(good),
        "failed": len(sel) - len(good),
        "ttft_p50": pct(ttft, 50),
        "ttft_p99": pct(ttft, 99),
        "ttft_max": max(ttft, default=None),
        "itl_p50": pct(itl, 50),
        "itl_p99": pct(itl, 99),
        "max_itl": max(itl, default=None),
        "tok_per_s": toks / max(t_hi - t_lo, 1e-9),
    }


def global_gap(recs, t_lo, t_hi) -> float:
    """Longest interval in [t_lo, t_hi] with no token from any request: the output
    pause seen by clients."""
    ts = sorted(t for r in recs for t in r["tok_t"] if t_lo <= t <= t_hi)
    if len(ts) < 2:
        return t_hi - t_lo
    return max([b - a for a, b in zip(ts, ts[1:])] + [ts[0] - t_lo, t_hi - ts[-1]])


def failures(recs, ntok=None) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in recs:
        if not ok(r, ntok):
            k = (
                f"HTTP {r['status']}"
                if r["status"] not in (None, 200)
                else (r["err"] or "truncated")[:60]
            )
            out[k] = out.get(k, 0) + 1
    return out


def slim(recs, t0) -> list[dict]:
    """Request records relative to `t0`, for saving."""
    return [
        {
            "pid": r["pid"],
            "t_send": r["t_send"] - t0,
            "t_end": r["t_end"] - t0,
            "status": r["status"],
            "err": r["err"],
            "n": len(r["ids"]),
            "tok_t": [round(t - t0, 4) for t in r["tok_t"]],
        }
        for r in recs
    ]
