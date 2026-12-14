# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental coordinator for `PUT /v1/admin/engine` (dev mode).

Runs in the API-server process and calls every engine core separately (under data
parallelism one engine core per DP rank), because `collective_rpc` through the API
server returns only the first core's result.

Spec: `{"revision": int|null, "max_level": "L0".."L6", "dry_run": bool,
"forward": {"candidate": name} | {"name", "source"},
"code": {"name", "target", "where", "source", "graphs"}, "revert": bool,
"scheduler": {"max_num_seqs"}, "kv": {"num_blocks"}, "cores": [int],
"verify": {"tol", "greedy", "require_hits", "perf"}, "timeouts": {...},
"fault": {...}}`. `live_engine_reconfig/README.md` documents each field. Changes that
classify as L5 or L6 are refused: this prototype does not restart engines.

Optional performance gate, `verify.perf = {"reps": 5, "threshold_pct": null,
"k": 3.0, "min_pct": 1.0}`: while requests are held, measure decode throughput and
time to first token on the stock model (`reps` repetitions) before the change and on the
candidate after it. The gate fails (and the change rolls back) when the candidate is
slower than stock by more than `threshold_pct`, or, when that is null, by more than
`max(min_pct, k * spread)` percent, where `spread` is the range of the stock
repetitions over their median (the stock-vs-stock noise).

Flow: classify, quiesce, prepare, commit, rebuild, verify, resume or roll back.
A timeout, a fatal abort ack or revisions that differ across cores stop admission and
return `escalate: L5`.
"""

import asyncio
import json
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any

import aiohttp

from vllm.logger import init_logger

logger = init_logger(__name__)

LEVELS = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]
EXAMPLES = Path(__file__).resolve().parents[5] / "live_engine_reconfig" / "examples"
# JSONL of {"prompt": ...} lines for the gates; the first 8 are used.
PROMPTS = os.environ.get("ADMIN_GATE_PROMPTS")
DEFAULT_PROMPTS = [
    (
        "Explain how a hash map handles collisions, and compare open addressing with "
        "separate chaining in terms of memory use and cache behavior."
    ),
    (
        "Write a short story about a lighthouse keeper who finds a message in a bottle "
        "that appears to be written in her own handwriting."
    ),
    (
        "Summarize the causes and consequences of the 1929 stock market crash for a "
        "high-school history class."
    ),
    (
        "Translate into French and then explain the grammar: 'The children who were "
        "playing in the garden had already eaten when their parents came home.'"
    ),
    (
        "def merge_intervals(intervals):\n    # Merge overlapping intervals and return "
        "the result sorted by start.\n"
    ),
    (
        "A train leaves at 9:40 and travels 210 km at 84 km/h. A second train leaves "
        "the same station at 10:05 at 105 km/h. When does the second catch up? Show "
        "your work."
    ),
    (
        "List the main differences between TCP and UDP, and give two applications for "
        "which each protocol is the better choice."
    ),
    (
        "Describe the process of photosynthesis, including the light-dependent "
        "reactions and the Calvin cycle, in about three paragraphs."
    ),
]
T_PREPARE, T_COMMIT, T_REBUILD, T_ABORT = 20.0, 20.0, 90.0, 20.0


class Escalate(Exception):
    pass


class Coordinator:
    def __init__(self, app, port: int, model: str):
        self.app = app
        self.port = port
        self.model = model
        self.revision = 0
        self.history: list[dict] = []
        self.spec: dict = {"forward": None, "scheduler": {}, "kv": {}}
        self.state = "serving"  # serving | changing | needs_restart
        self.gate = asyncio.Event()
        self.gate.set()
        self.stopped = False  # admission refused (503) after an escalation
        # The gate's own requests pass a held admission gate with this header.
        self.internal_token = secrets.token_urlsafe(32)
        self.auth: str | None = None
        self.lock = asyncio.Lock()
        self.seqs: list[tuple[list[int], list[int]]] | None = None
        self.stale_acks = 0
        self._code_pre: tuple[Any, Any] | None = None
        self._n = 0

    # ---- plumbing -----------------------------------------------------------
    @property
    def core(self) -> Any:
        return self.app.state.engine_client.engine_core

    def engines(self) -> list:
        c = self.core
        return list(getattr(c, "core_engines", [c.core_engine]))

    def _call_id(self, phase: str) -> str:
        self._n += 1
        return f"{self.revision + 1}:{phase}:{self._n}:{uuid.uuid4().hex[:6]}"

    async def core_util(self, i: int, method: str, *args, timeout: float) -> Any:
        return await asyncio.wait_for(
            self.core._call_utility_async(method, *args, engine=self.engines()[i]),
            timeout,
        )

    async def workers(self, i: int, method: str, *args, timeout: float) -> list[dict]:
        """Call a worker-extension method on every rank of core i. The first argument
        is a call id; acks whose id differs are discarded and counted."""
        cid = self._call_id(method)
        res = await self.core_util(
            i, "collective_rpc", method, timeout, (cid, *args), {}, timeout=timeout + 5
        )
        out = []
        for ack in res:
            if not isinstance(ack, dict) or ack.get("call_id") != cid:
                self.stale_acks += 1
                logger.warning("admin: discarded stale ack %s (want %s)", ack, cid)
                out.append(
                    {"ok": False, "error": "stale or missing call_id", "stale": True}
                )
            else:
                out.append(ack)
        return out

    async def all_cores(self, method: str, *args, timeout: float) -> list[Any]:
        """Same worker call on every core at once. Returns per-core list of acks, or a
        per-core `{"ok": False, "timeout": True}` marker on a timeout."""

        async def one(i: int):
            try:
                return await self.workers(i, method, *args, timeout=timeout)
            except TimeoutError:
                return [{"ok": False, "timeout": True, "error": f"timeout {timeout}s"}]
            except Exception as e:  # noqa: BLE001
                return [{"ok": False, "error": repr(e), "dead": True}]

        return await asyncio.gather(*[one(i) for i in range(len(self.engines()))])

    @staticmethod
    def all_ok(per_core: list[list[dict]]) -> bool:
        return all(a.get("ok") for acks in per_core for a in acks)

    @staticmethod
    def any_timeout(per_core: list[list[dict]]) -> bool:
        return any(a.get("timeout") or a.get("dead") for acks in per_core for a in acks)

    # ---- state --------------------------------------------------------------
    async def core_states(self) -> list[dict]:
        n = len(self.engines())
        out = []
        for i in range(n):
            st = await self.core_util(i, "admin_state", timeout=10)
            w = await self.workers(i, "a_state", timeout=10)
            st["workers"] = [
                {k: a.get(k) for k in ("rank", "rev", "state", "candidate")} for a in w
            ]
            st["max_num_reqs"] = [a.get("max_num_reqs") for a in w]
            out.append(st)
        return out

    async def get(self) -> dict:
        try:
            cores = await self.core_states() if self.state != "needs_restart" else None
        except Exception as e:  # noqa: BLE001
            cores = [{"error": repr(e)}]
        return {
            "revision": self.revision,
            "state": self.state,
            "spec": self.spec,
            "per_core": cores,
            "history": self.history,
            "stale_acks_discarded": self.stale_acks,
        }

    # ---- classify -----------------------------------------------------------
    async def classify(self, body: dict) -> dict:
        diff: dict = {}
        parts: dict = {}
        level = "L0"

        def raise_to(lv: str):
            nonlocal level
            if LEVELS.index(lv) > LEVELS.index(level):
                level = lv

        known = {
            "revision", "max_level", "dry_run", "forward", "scheduler", "kv",
            "verify", "fault", "timeouts", "code", "revert", "cores",
        }  # fmt: skip
        for k in body:
            if k not in known:
                parts[k] = {"level": "L5", "scope": "restart",
                            "why": "startup-only or unknown setting"}  # fmt: skip
                raise_to("L5")
        if body.get("forward"):
            parts["forward"] = {"level": "L2", "scope": "group-wide"}
            diff["forward"] = body["forward"].get("candidate") or body["forward"].get(
                "name"
            )
            raise_to("L2")
        if body.get("code"):
            code = body["code"]
            where = code.get("where", "worker")
            tgt = code["target"]
            if where == "engine_core":
                info = await self.core_util(0, "admin_inspect", tgt, timeout=10)
            else:
                info = (await self.workers(0, "a_inspect", tgt, timeout=10))[0]
            if not info.get("ok"):
                why = f"cannot resolve target: {info.get('error')}"
                parts["code"] = {"level": "L5", "scope": "restart", "why": why}
                raise_to("L5")
            else:
                lv = "L1" if info["kind"] == "triton" else "L0"
                if info.get("compiled_region"):
                    lv = "L2"
                parts["code"] = {
                    "level": lv,
                    "scope": where,
                    "kind": info["kind"],
                    "in_graph": info.get("in_graph"),
                    "compiled_region": info.get("compiled_region"),
                }
                diff["code"] = {"name": code.get("name"), "target": tgt, "where": where}
                raise_to(lv)
        refused = None
        states = await self.core_states() if self.state == "serving" else []
        if body.get("scheduler"):
            parts["scheduler"] = {"level": "L4", "scope": "per-core"}
            diff["scheduler"] = body["scheduler"]
            raise_to("L4")
            cap = min(
                [s["startup_max_num_seqs"] for s in states]
                + [m for s in states for m in s["max_num_reqs"] if m],
                default=None,
            )
            v = body["scheduler"].get("max_num_seqs")
            if v is not None and cap is not None and int(v) > cap:
                refused = f"max_num_seqs {v} exceeds the workers' startup sizing {cap}"
        if body.get("kv"):
            parts["kv"] = {"level": "L4", "scope": "per-core"}
            diff["kv"] = body["kv"]
            raise_to("L4")
            if states and not all(s["extensible_kv"] for s in states):
                refused = "KV resize needs the extensible KV cache"
        if body.get("cores") is not None and refused is None:
            # A change addressed to some engine cores only. Code and forward changes
            # (and anything that re-records graphs) are group-wide: DP and EP cores
            # step in lockstep, so a subset would hang the others. Refuse it here,
            # before quiesce.
            n_cores = len(self.engines())
            target = sorted({int(c) for c in body["cores"]})
            if target != list(range(n_cores)):
                wide_levels = ("L1", "L2", "L3")
                group_wide = [
                    k
                    for k, v in parts.items()
                    if k in ("forward", "code") or v.get("level") in wide_levels
                ]
                if group_wide:
                    names = "+".join(group_wide)
                    refused = (
                        f"{names} is a group-wide change: it cannot be applied "
                        f"to cores {target} of {n_cores}"
                    )
                else:
                    refused = "per-core targeting of settings is not implemented"
            diff["cores"] = target
        return {"level": level, "parts": parts, "diff": diff, "refused": refused}

    # ---- teacher-forced gate -------------------------------------------------
    async def _post(self, sess, body, rank=None):
        h = {"x-admin-internal": self.internal_token}
        if self.auth:
            h["Authorization"] = self.auth
        if rank is not None:
            h["X-data-parallel-rank"] = str(rank)
        async with sess.post(
            f"http://127.0.0.1:{self.port}/v1/completions",
            json=body,
            headers=h,
            timeout=aiohttp.ClientTimeout(total=300),
        ) as r:
            return await r.json()

    async def _ensure_seqs(self, sess) -> None:
        if self.seqs is not None:
            return
        if PROMPTS:
            with open(PROMPTS) as f:
                texts = [json.loads(line)["prompt"] for line in f][:8]
        else:
            texts = DEFAULT_PROMPTS
        seqs = []
        for t in texts:
            r = await self._post(
                sess,
                {"model": self.model, "prompt": t[:3000], "max_tokens": 64,
                 "temperature": 0, "ignore_eos": True, "return_token_ids": True},
                rank=0,
            )  # fmt: skip
            ch = r["choices"][0]
            seqs.append((ch["prompt_token_ids"], ch["token_ids"]))
        self.seqs = seqs

    async def score(self) -> list[list[list[float]]]:
        """Teacher-forced logprobs of the fixed sequences on every core."""
        async with aiohttp.ClientSession() as sess:
            await self._ensure_seqs(sess)
            assert self.seqs is not None
            await self._post_reset(sess)

            async def one(core: int, p: list[int], c: list[int]):
                r = await self._post(
                    sess,
                    {"model": self.model, "prompt": p + c, "max_tokens": 1,
                     "temperature": 0, "prompt_logprobs": 0},
                    rank=core,
                )  # fmt: skip
                pl = r["choices"][0]["prompt_logprobs"]
                return [pl[i][str(t)]["logprob"] for i, t in enumerate(p + c)
                        if i >= len(p)]  # fmt: skip

            n = len(self.engines())
            res = await asyncio.gather(
                *[one(i, p, c) for i in range(n) for (p, c) in self.seqs]
            )
        k = len(self.seqs)
        return [res[i * k : (i + 1) * k] for i in range(n)]

    async def outputs(self) -> list[list[int]]:
        """Seeded greedy outputs of the fixed prompts, on every core (the gate for
        changes that cannot move logprobs)."""
        async with aiohttp.ClientSession() as sess:
            await self._ensure_seqs(sess)
            assert self.seqs is not None
            await self._post_reset(sess)

            async def one(core: int, p: list[int]):
                r = await self._post(
                    sess,
                    {"model": self.model, "prompt": p, "max_tokens": 32,
                     "temperature": 0, "seed": 1, "ignore_eos": True,
                     "return_token_ids": True},
                    rank=core,
                )  # fmt: skip
                return r["choices"][0]["token_ids"]

            n = len(self.engines())

            seqs = self.seqs

            async def per_core(i: int):
                # One request at a time: batch composition changes greedy output.
                return [await one(i, p) for (p, _c) in seqs]

            res = await asyncio.gather(*[per_core(i) for i in range(n)])
        return [o for per in res for o in per]

    async def hits(self, code: dict) -> dict:
        """Hit counters of swapped-in code, per core and rank."""
        if code.get("where") == "engine_core":
            return {"engine_core": [
                (await self.core_util(i, "admin_hits", timeout=10)).get("hits")
                for i in range(len(self.engines()))]}  # fmt: skip
        out = []
        for i in range(len(self.engines())):
            acks = await self.workers(i, "a_hits", timeout=10)
            out.append(
                [
                    {
                        "rank": a.get("rank"),
                        "hits": a.get("hits"),
                        "first_launch_s": a.get("first_launch_s"),
                        "triton_timers": a.get("triton_timers"),
                    }
                    for a in acks
                ]
            )
        return {"workers": out}

    async def _post_reset(self, sess) -> None:
        async with sess.post(
            f"http://127.0.0.1:{self.port}/reset_prefix_cache",
            headers={"x-admin-internal": self.internal_token},
        ) as r:
            await r.read()

    async def _perf_rep(
        self, sess, salt: int, workload: str = "decode"
    ) -> tuple[float, float]:
        """One repetition: aggregate decode tokens/s over 8 concurrent requests of 128
        tokens, and the median time to first token (1 output token) over 3 prompts
        whose first token is changed so that the prefix cache cannot serve them."""
        assert self.seqs is not None
        # The "logprobs" workload asks for logprobs, so the code that computes them
        # runs: a slowdown there is invisible to the plain decode workload.
        extra = {"logprobs": 1} if workload == "logprobs" else {}
        t0 = time.perf_counter()
        rs = await asyncio.gather(*[
            self._post(sess, {"model": self.model, "prompt": p, "max_tokens": 128,
                              "temperature": 0, "ignore_eos": True, **extra})
            for p, _ in self.seqs
        ])  # fmt: skip
        dt = time.perf_counter() - t0
        toks = sum(r["usage"]["completion_tokens"] for r in rs)
        ttfts = []
        for j in range(3):
            p = list(self.seqs[j][0])
            p[0] = 1000 + (salt * 7 + j * 131) % 4000
            t0 = time.perf_counter()
            await self._post(sess, {"model": self.model, "prompt": p, "max_tokens": 1,
                                    "temperature": 0, **extra})  # fmt: skip
            ttfts.append(time.perf_counter() - t0)
        return toks / dt, sorted(ttfts)[1]

    @staticmethod
    def _workloads(spec: dict) -> list[str]:
        w = spec.get("workload", "decode")
        if w == "both":
            return ["decode", "logprobs"]
        return [w] if isinstance(w, str) else list(w)

    @staticmethod
    def _perf_keys(workload: str) -> tuple[str, str]:
        if workload == "logprobs":
            return "lp_decode_tok_s", "lp_ttft_s"
        return "decode_tok_s", "ttft_s"

    async def perf(
        self, reps: int, salt0: int, workloads: list[str] | None = None,
        warm: bool = True,
    ) -> dict[str, list[float]]:  # fmt: skip
        async with aiohttp.ClientSession() as sess:
            await self._ensure_seqs(sess)
            out: dict[str, list[float]] = {}
            for w in workloads or ["decode"]:
                kd, kt = self._perf_keys(w)
                out[kd], out[kt] = [], []
                if warm:
                    await self._perf_rep(sess, salt0, w)  # warm-up, not recorded
                for i in range(reps):
                    d, t = await self._perf_rep(sess, salt0 + 1 + i, w)
                    out[kd].append(d)
                    out[kt].append(t)
            return out

    async def _perf_interleaved(
        self, reps: int, workloads: list[str], rev: int, prep_spec: dict
    ) -> tuple[dict, dict, float]:  # fmt: skip
        """Measure stock and candidate alternately (stock, candidate, stock, ...) by
        undoing and re-applying a worker code change between repetitions. Starts and
        ends with the candidate applied. Returns (stock, candidate, switch seconds)."""
        stock: dict[str, list[float]] = {}
        cand: dict[str, list[float]] = {}
        sw = 0.0
        await self.perf(1, 3000, workloads)  # warm-up on the candidate, not recorded
        for i in range(reps):
            t0 = time.perf_counter()
            ab = await self.all_cores("a_abort", rev, timeout=T_ABORT)
            if not self.all_ok(ab):
                raise Escalate("undo failed during interleaved measurement")
            sw += time.perf_counter() - t0
            m = await self.perf(1, 4000 + 10 * i, workloads, warm=False)
            for k, v in m.items():
                stock.setdefault(k, []).extend(v)
            t0 = time.perf_counter()
            acks = await self.all_cores("a_prepare", rev, prep_spec, timeout=T_PREPARE)
            if self.all_ok(acks):
                acks = await self.all_cores("a_commit", rev, timeout=T_COMMIT)
            if not self.all_ok(acks):
                raise Escalate("re-apply failed during interleaved measurement")
            sw += time.perf_counter() - t0
            m = await self.perf(1, 5000 + 10 * i, workloads, warm=False)
            for k, v in m.items():
                cand.setdefault(k, []).extend(v)
        return stock, cand, sw

    @staticmethod
    def perf_verdict(pre: dict, post: dict, spec: dict) -> dict:
        def med(x: list[float]) -> float:
            return sorted(x)[len(x) // 2]

        fixed = spec.get("threshold_pct")
        out: dict[str, Any] = {"pre": pre, "post": post, "pass": True}
        keys = [k for k in ("decode_tok_s", "ttft_s", "lp_decode_tok_s", "lp_ttft_s")
                if k in pre]  # fmt: skip
        for key in keys:
            sign = -1.0 if key.endswith("ttft_s") else 1.0
            m0, m1 = med(pre[key]), med(post[key])
            spread = 100.0 * (max(pre[key]) - min(pre[key])) / m0
            thr = (
                float(fixed)
                if fixed is not None
                else max(float(spec.get("min_pct", 1.0)),
                         float(spec.get("k", 3.0)) * spread)
            )  # fmt: skip
            slow = sign * 100.0 * (m0 - m1) / m0  # percent slower than stock
            ok = slow <= thr
            out[key] = {
                "stock_median": round(m0, 4),
                "candidate_median": round(m1, 4),
                "slowdown_pct": round(slow, 2),
                "stock_spread_pct": round(spread, 2),
                "threshold_pct": round(thr, 2),
                "pass": ok,
            }
            out["pass"] = out["pass"] and ok
        return out

    @staticmethod
    def delta_max(a: list[list[float]], b: list[list[float]]) -> float:
        return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))

    @staticmethod
    def delta(a: list[list[float]], b: list[list[float]]) -> float:
        xs = [abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)]
        return sum(xs) / len(xs)

    # ---- the change ---------------------------------------------------------
    async def put(self, body: dict) -> tuple[int, dict]:
        if self.lock.locked():
            return 409, {"error": "another change is in progress"}
        async with self.lock:
            return await self._put(body)

    async def _wait_idle(self, timeout: float = 60.0) -> float:
        """With admission held, wait for every core's running batch to finish: the
        greedy-output gate is only deterministic when it runs alone."""
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            running = [
                (await self.core_util(i, "admin_state", timeout=10))["num_running"]
                for i in range(len(self.engines()))
            ]
            if max(running) == 0:
                break
            await asyncio.sleep(0.05)
        return time.perf_counter() - t0

    async def _revert(self) -> tuple[int, dict]:
        """Undo the applied `code` change (workers and engine cores), re-record graphs
        if the change did, and check the result against the pre-change reference."""
        T: dict[str, float] = {}
        t_start = time.perf_counter()
        sp = self.spec.get("code")
        if not sp:
            return 409, {"error": "no code change is applied"}
        self.state = "changing"
        self.t_prepare, self.t_abort = T_PREPARE, T_ABORT
        res: dict = {"revert": True, "from_revision": self.revision}
        try:
            self.gate.clear()
            T["drain"] = await self._wait_idle()
            t0 = time.perf_counter()
            if sp["where"] == "engine_core":
                acks = await asyncio.gather(*[
                    self.core_util(i, "admin_code_undo", timeout=20)
                    for i in range(len(self.engines()))])  # fmt: skip
                ok = all(a.get("ok") for a in acks)
            else:
                ab = await self.all_cores("a_abort", self.revision, timeout=T_ABORT)
                ok = self.all_ok(ab) and not any(a.get("fatal") for p in ab for a in p)
            T["undo"] = time.perf_counter() - t0
            if not ok:
                raise Escalate("undo failed")
            if sp.get("rebuilt"):
                t0 = time.perf_counter()
                acks2 = await self.all_cores("a_rebuild", self.revision - 1,
                                             timeout=T_REBUILD)  # fmt: skip
                T["rebuild"] = time.perf_counter() - t0
                res["recapture_s"] = [[round(a.get("recapture_s", 0), 2) for a in per]
                                      for per in acks2]  # fmt: skip
                if not self.all_ok(acks2):
                    raise Escalate("re-record after undo failed")
            self.revision -= 1
            for i in range(len(self.engines())):
                await self.core_util(i, "admin_set_rev", self.revision, timeout=10)
            t0 = time.perf_counter()
            assert self._code_pre is not None
            pre, pre_out = self._code_pre
            post = await self.score()
            post_out = await self.outputs()
            T["verify"] = time.perf_counter() - t0
            res["gate"] = {
                "per_core_mean_abs": [round(self.delta(a, b), 5)
                                      for a, b in zip(pre, post)],
                "per_core_max_abs": [round(self.delta_max(a, b), 5)
                                     for a, b in zip(pre, post)],
                "greedy_match": [a == b for a, b in zip(pre_out, post_out)],
            }  # fmt: skip
            res["hits"] = await self.hits(sp)
            self.spec["code"] = None
            self.gate.set()
            self.state = "serving"
            T["total"] = time.perf_counter() - t_start
            res["timings"] = {k: round(v, 3) for k, v in T.items()}
            res["result"] = "reverted"
            self._record(res, {})
            return 200, res
        except Escalate as e:
            return await self._escalate(res, T, str(e), t_start)

    @staticmethod
    def _check_names(body: dict) -> str | None:
        """Candidate names become module and file names in every process."""
        fwd = body.get("forward") or {}
        code = body.get("code") or {}
        fwd_name = fwd.get("candidate") or fwd.get("name")
        for what, name in (("forward", fwd_name), ("code", code.get("name"))):
            ok = isinstance(name, str) and name.isidentifier()
            if name is not None and not ok:
                return f"{what} name must be a Python identifier: {name!r}"
        if (
            fwd
            and not fwd.get("source")
            and not (EXAMPLES / f"{fwd_name}.py").is_file()
        ):
            return f"no example candidate named {fwd_name!r}"
        return None

    async def _put(self, body: dict) -> tuple[int, dict]:
        T: dict[str, float] = {}
        t_start = time.perf_counter()
        if body.get("revert") and self.state == "serving":
            return await self._revert()
        if self.state == "needs_restart":
            return 503, {"escalate": "L5", "error": "engine needs a restart"}
        want = body.get("revision")
        if want is not None and int(want) != self.revision:
            return 409, {"error": f"revision is {self.revision}, request had {want}"}
        bad = self._check_names(body)
        if bad:
            return 400, {"error": bad}
        cl = await self.classify(body)
        T["classify"] = time.perf_counter() - t_start
        maxl = body.get("max_level", "L6")
        info = {"level": cl["level"], "parts": cl["parts"], "diff": cl["diff"]}
        if cl["refused"]:
            return 422, {"refused": cl["refused"], **info, "timings": T}
        if LEVELS.index(cl["level"]) > LEVELS.index(maxl):
            return 422, {
                "refused": f"change needs {cl['level']}, above max_level {maxl}",
                **info,
                "timings": T,
            }
        if body.get("dry_run"):
            return 200, {"dry_run": True, **info, "revision": self.revision,
                         "timings": T}  # fmt: skip
        if LEVELS.index(cl["level"]) >= LEVELS.index("L5"):
            return 422, {
                "refused": f"change needs {cl['level']} (a restart), which this "
                "endpoint does not perform",
                **info,
                "timings": T,
            }
        rev = self.revision + 1
        fwd = body.get("forward")
        code: dict = body.get("code") or {}
        core_code = bool(code) and code.get("where") == "engine_core"
        if code and not core_code:
            fwd = {"name": code["name"], "source": code["source"]}
        # Re-record graphs after a forward change, or a worker code change whose
        # target the planner found inside the CUDA graphs (or the request forces).
        in_graph = bool((cl["parts"].get("code") or {}).get("in_graph"))
        rebuild = bool(body.get("forward")) or (
            bool(fwd) and bool(code) and bool(code.get("graphs", in_graph))
        )
        res_rebuilt = rebuild
        n = len(self.engines())
        tol = float((body.get("verify") or {}).get("tol", 0.1))
        tmo = body.get("timeouts") or {}
        self.t_prepare = float(tmo.get("prepare", T_PREPARE))
        self.t_abort = float(tmo.get("abort", T_ABORT))
        fault = body.get("fault")
        undo: dict = {}
        res: dict = {"revision": rev, **info, "rebuilt": res_rebuilt}
        self.state = "changing"
        try:
            # quiesce: hold new requests, take the pre-change reference per core
            t0 = time.perf_counter()
            self.gate.clear()
            if code:
                T["drain"] = await self._wait_idle()
                t0 = time.perf_counter()
            pre = await self.score()
            pre_out = await self.outputs() if (code or body.get("scheduler")) else None
            self._code_pre = (pre, pre_out)
            T["quiesce"] = time.perf_counter() - t0
            perf_spec = (body.get("verify") or {}).get("perf")
            perf_wl = self._workloads(perf_spec) if perf_spec else []
            # Interleaving needs a cheap undo: a worker code change that does not
            # re-record graphs. Otherwise the repetitions stay blocked.
            perf_inter = bool(
                perf_spec
                and perf_spec.get("mode") == "interleaved"
                and code
                and not core_code
                and not rebuild
            )
            if perf_spec and not perf_inter:
                t0 = time.perf_counter()
                perf_pre = await self.perf(int(perf_spec.get("reps", 5)), 0, perf_wl)
                T["perf_pre"] = time.perf_counter() - t0
            # prepare (forward changes only)
            if fwd:
                name = fwd.get("candidate") or fwd.get("name")
                src = fwd.get("source") or (EXAMPLES / f"{name}.py").read_text()
                spec = {"name": f"{name}_r{rev}", "src": src}
                prep_spec = dict(spec)
                if fault:
                    spec["fault"] = fault
                t0 = time.perf_counter()
                acks = await self.all_cores(
                    "a_prepare", rev, spec, timeout=self.t_prepare
                )
                T["prepare"] = time.perf_counter() - t0
                if not self.all_ok(acks):
                    return await self._fail(res, T, "prepare", acks, rev, False)
                t0 = time.perf_counter()
                acks = await self.all_cores("a_commit", rev, timeout=T_COMMIT)
                T["commit"] = time.perf_counter() - t0
                if not self.all_ok(acks):
                    return await self._fail(res, T, "commit", acks, rev, False)
            if core_code:
                t0 = time.perf_counter()
                acks = await asyncio.gather(
                    *[
                        self.core_util(
                            i,
                            "admin_code_apply",
                            code["name"],
                            code["source"],
                            timeout=self.t_prepare,
                        )
                        for i in range(n)
                    ]
                )
                T["commit"] = time.perf_counter() - t0
                undo["code_core"] = True
                if not all(a.get("ok") for a in acks):
                    return await self._fail(res, T, "commit", [list(acks)], rev, False,
                                            undo=undo)  # fmt: skip
            # L4 parts, per core
            t0 = time.perf_counter()
            l4 = await self._apply_l4(body, undo)
            T["commit"] = T.get("commit", 0.0) + time.perf_counter() - t0
            if "drain_wait_s" in undo:
                res["drain_wait_s"] = undo.pop("drain_wait_s")
            if l4 is not None:
                return await self._fail(res, T, "commit", l4, rev, bool(fwd), undo=undo)
            # rebuild derived state: re-record graphs on every core together
            if rebuild:
                t0 = time.perf_counter()
                acks = await self.all_cores("a_rebuild", rev, timeout=T_REBUILD)
                T["rebuild"] = time.perf_counter() - t0
                res["recapture_s"] = [
                    [round(a.get("recapture_s", 0), 2) for a in per] for per in acks
                ]
                if not self.all_ok(acks):
                    return await self._fail(res, T, "rebuild", acks, rev, True,
                                            undo=undo)  # fmt: skip
            for i in range(n):
                await self.core_util(i, "admin_set_rev", rev, timeout=10)
            # verify: teacher-forced gate per core
            t0 = time.perf_counter()
            post = await self.score()
            deltas = [self.delta(a, b) for a, b in zip(pre, post)]
            T["verify"] = time.perf_counter() - t0
            gate: dict[str, Any] = {
                "tol": tol,
                "per_core_mean_abs": [round(d, 5) for d in deltas],
                "per_core_max_abs": [
                    round(self.delta_max(a, b), 5) for a, b in zip(pre, post)
                ],
                "pass": all(d <= tol for d in deltas),
            }
            res["gate"] = gate
            if code or body.get("scheduler"):
                post_out = await self.outputs()
                match = [a == b for a, b in zip(pre_out or [], post_out)]
                gate["greedy_match"] = [m for m in match]
                # Greedy equality is required only where logprobs cannot move
                # (engine-core changes); a re-tuned kernel may reorder a reduction.
                need = bool((body.get("verify") or {}).get("greedy", core_code))
                gate["greedy_required"] = need
                gate["pass"] = gate["pass"] and (all(match) or not need)
                gate["hits"] = await self.hits(code)
                if (body.get("verify") or {}).get("require_hits"):
                    # Coverage gate: the new code must have run on every rank and core.
                    h = gate["hits"]
                    per = (
                        [[(x or {}) for x in h["engine_core"]]]
                        if "engine_core" in h
                        else [[a.get("hits") or {} for a in c] for c in h["workers"]]
                    )
                    flat = [sum(x.values()) if x else 0 for c in per for x in c]
                    gate["coverage"] = {
                        "hits_per_rank": flat,
                        "pass": all(v > 0 for v in flat),
                    }
                    gate["pass"] = gate["pass"] and gate["coverage"]["pass"]
                T["verify"] = time.perf_counter() - t0
            if not gate["pass"]:
                return await self._fail(res, T, "verify", None, rev, bool(fwd),
                                        undo=undo)  # fmt: skip
            if perf_spec:
                t0 = time.perf_counter()
                if perf_inter:
                    perf_pre, perf_post, sw = await self._perf_interleaved(
                        int(perf_spec.get("reps", 5)), perf_wl, rev, prep_spec
                    )
                    T["perf_switch"] = sw
                else:
                    perf_post = await self.perf(
                        int(perf_spec.get("reps", 5)), 1000, perf_wl
                    )
                T["perf_post"] = time.perf_counter() - t0
                res["perf"] = self.perf_verdict(perf_pre, perf_post, perf_spec)
                res["perf"]["mode"] = "interleaved" if perf_inter else "blocked"
                res["perf"]["workload"] = perf_wl
                if not res["perf"]["pass"]:
                    return await self._fail(res, T, "perf", None, rev, bool(fwd),
                                            undo=undo)  # fmt: skip
            # consistency across cores before resuming
            states = await self.core_states()
            res["per_core"] = states
            if (
                len({s["core_rev"] for s in states}) != 1
                or len({w["rev"] for s in states for w in s["workers"]}) != 1
            ):
                raise Escalate("revisions differ across cores after commit")
            # resume
            self.revision = rev
            if code:
                self.spec["code"] = {"name": code.get("name"), "target": code["target"],
                                     "where": code.get("where", "worker"),
                                     "rebuilt": rebuild}  # fmt: skip
            elif fwd:
                self.spec["forward"] = {"candidate": fwd.get("candidate")
                                        or fwd.get("name")}  # fmt: skip
            for k in ("scheduler", "kv"):
                if body.get(k):
                    self.spec[k] = {**self.spec.get(k, {}), **body[k]}
            T["resume"] = 0.0
            t0 = time.perf_counter()
            self.gate.set()
            self.state = "serving"
            T["resume"] = time.perf_counter() - t0
            T["total"] = time.perf_counter() - t_start
            res["timings"] = {k: round(v, 3) for k, v in T.items()}
            res["result"] = "applied"
            self._record(res, body)
            return 200, res
        except Escalate as e:
            return await self._escalate(res, T, str(e), t_start)
        except Exception as e:  # noqa: BLE001
            logger.exception("admin change failed")
            return await self._escalate(res, T, f"unexpected: {e!r}", t_start)

    async def _apply_l4(self, body: dict, undo: dict) -> list | None:
        """Scheduler and KV changes on every core. Returns None on success or a
        per-core ack list describing the failure (undo information goes in `undo`)."""
        n = len(self.engines())
        results: list[Any] = [{"ok": True}] * n
        if body.get("scheduler", {}).get("max_num_seqs") is not None:
            v = int(body["scheduler"]["max_num_seqs"])
            # Lowering the limit needs every core's running batch at or below it: new
            # requests are held by the gate, so wait for the running ones to finish.
            deadline = time.perf_counter() + 60
            while True:
                running = [
                    (await self.core_util(i, "admin_state", timeout=10))["num_running"]
                    for i in range(n)
                ]
                if max(running) <= v or time.perf_counter() > deadline:
                    break
                await asyncio.sleep(0.2)
            undo["drain_wait_s"] = round(time.perf_counter() - (deadline - 60), 3)
            results = await asyncio.gather(
                *[self.core_util(i, "set_scheduler_limits", v, timeout=20)
                  for i in range(n)], return_exceptions=True)  # fmt: skip
            undo["scheduler"] = [
                r["previous"]["max_num_running_reqs"] if isinstance(r, dict)
                and r.get("ok") else None for r in results]  # fmt: skip
            bad = [r for r in results if not (isinstance(r, dict) and r.get("ok"))]
            if bad:
                return [{"ok": False, "error": repr(r)} for r in bad]
        if body.get("kv", {}).get("num_blocks") is not None:
            nb = int(body["kv"]["num_blocks"])
            prev = [
                (await self.core_util(i, "admin_state", timeout=10))["num_blocks"]
                for i in range(n)
            ]
            results = await asyncio.gather(
                *[self.core_util(i, "live_resize_kv_inflight", nb, timeout=60)
                  for i in range(n)], return_exceptions=True)  # fmt: skip
            undo["kv"] = prev
            bad = [r for r in results if not (isinstance(r, dict) and r.get("ok"))]
            if bad:
                return [{"ok": False, "error": repr(r)} for r in bad]
        return None

    async def _undo_l4(self, undo: dict) -> bool:
        ok = True
        n = len(self.engines())
        for i in range(n):
            try:
                if undo.get("scheduler") and undo["scheduler"][i] is not None:
                    await self.core_util(
                        i, "set_scheduler_limits", undo["scheduler"][i], timeout=20
                    )
                if undo.get("kv"):
                    await self.core_util(
                        i, "live_resize_kv_inflight", undo["kv"][i], timeout=60
                    )
            except Exception:  # noqa: BLE001
                ok = False
        return ok

    async def _fail(self, res, T, phase, acks, rev, committed, undo=None):
        """Abort or roll back everywhere. Escalates on a timeout, a fatal abort ack or
        a revision mismatch."""
        t_start = time.perf_counter()
        res["failed_phase"] = phase
        res["failure"] = acks
        if acks is not None and self.any_timeout(acks):
            raise Escalate(f"timeout or dead core during {phase}")
        if undo:
            await self._undo_l4(undo)
            if undo.get("code_core"):
                for i in range(len(self.engines())):
                    await self.core_util(i, "admin_code_undo", timeout=20)
        t0 = time.perf_counter()
        ab = await self.all_cores("a_abort", rev, timeout=self.t_abort)
        T["rollback"] = time.perf_counter() - t0
        res["abort_acks"] = ab
        if self.any_timeout(ab) or any(a.get("fatal") for p in ab for a in p):
            raise Escalate(f"abort failed or timed out after {phase} failure")
        if committed and self.all_ok(ab) and res.get("rebuilt", True):
            # graphs were re-recorded (or may have been) with the candidate: re-record
            # again on the restored model, on every core together
            fwd_touched = phase in ("rebuild", "verify", "perf")
            if fwd_touched:
                acks2 = await self.all_cores("a_rebuild", rev - 1, timeout=T_REBUILD)
                T["rollback"] += time.perf_counter() - t0
                if not self.all_ok(acks2):
                    raise Escalate("re-record after rollback failed")
        for i in range(len(self.engines())):
            await self.core_util(i, "admin_set_rev", self.revision, timeout=10)
        states = await self.core_states()
        res["per_core"] = states
        if len({w["rev"] for s in states for w in s["workers"]}) != 1:
            raise Escalate("revisions differ across cores after rollback")
        self.gate.set()
        self.state = "serving"
        T["total"] = (
            time.perf_counter()
            - t_start
            + sum(v for k, v in T.items() if k != "total" and k != "rollback")
        )
        res["timings"] = {k: round(v, 3) for k, v in T.items()}
        res["result"] = "rolled_back"
        self._record(res, {})
        return 409, res

    async def _escalate(self, res, T, why, t_start):
        self.state = "needs_restart"
        self.stopped = True
        self.gate.set()  # release queued requests so they get the 503
        res["escalate"] = "L5"
        res["stale_acks_discarded"] = self.stale_acks
        res["reason"] = why
        res["result"] = "escalated"
        T["total"] = time.perf_counter() - t_start
        res["timings"] = {k: round(v, 3) for k, v in T.items()}
        res.pop("per_core", None)
        self._record(res, {})
        logger.error("admin: escalating to L5: %s", why)
        return 503, res

    def _record(self, res: dict, body: dict) -> None:
        keep = {k: res.get(k) for k in ("revision", "level", "diff", "result",
                                        "failed_phase", "escalate", "reason",
                                        "timings", "gate", "perf")}  # fmt: skip
        keep["t"] = time.time()
        self.history.append(keep)
