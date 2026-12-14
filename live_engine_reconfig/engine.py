# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Job server for one measurement tier of live engine reconfiguration.

Starts vLLM once, measures the stock forward pass, then loops over a file queue:
hot-reload candidate, correctness gate, prefill/decode timing, teardown. Run under
`live_engine_reconfig/run_tier.sh` so crashes (illegal memory access, hangs) restart
the engine; the job that was running is reported as crashed.

```
python -m live_engine_reconfig.engine --tier fast --model /path/to/truncated-ckpt
```
"""

import argparse
import faulthandler
import json
import os
import random
import statistics
import sys
import threading
import time
import traceback

from live_engine_reconfig import jobq as q

EXIT_CRASH = 2
EXIT_TIMEOUT = 3

TokenScores = list[list[tuple[float, int]]]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tier", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--queue-dir", default=q.DEFAULT_ROOT)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--cudagraph-mode", default="FULL_DECODE_ONLY")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument(
        "--engine-args",
        default="{}",
        help="Extra vllm.LLM kwargs as JSON, e.g. "
        '\'{"mamba_ssm_cache_dtype": "float16"}\'',
    )
    p.add_argument(
        "--prompts-file",
        help="JSONL with {'prompt_token_ids': [...]} or {'prompt': str} per line, "
        "sampled from real traffic. Defaults to seeded synthetic tokens.",
    )
    p.add_argument("--prompt-len", type=int, default=1024)
    p.add_argument("--decode-batch-sizes", default="1,8,32,128")
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--prefill-batch-size", type=int, default=16)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--check-prompts", type=int, default=16)
    p.add_argument("--check-tokens", type=int, default=32)
    p.add_argument(
        "--max-top1-drop",
        type=float,
        default=0.03,
        help="Gate: with stock greedy continuations teacher-forced through the "
        "candidate, the fraction of positions where the stock token is still "
        "top-1 may drop at most this much below stock's own fraction.",
    )
    p.add_argument(
        "--max-logprob-delta",
        type=float,
        default=0.1,
        help="Gate: mean |logprob change| (nats) of the teacher-forced stock "
        "tokens; the effective limit is max(this, 3x the stock noise floor).",
    )
    p.add_argument("--job-timeout", type=float, default=600.0)
    p.add_argument(
        "--unpaired",
        action="store_true",
        help="Compare against the startup baseline instead of measuring stock "
        "before and after every candidate (faster, but drifts by a few percent).",
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class Watchdog:
    """Kills the process if a job hangs; the supervisor restarts the engine."""

    def __init__(self, on_timeout):
        self._deadline: float | None = None
        self._on_timeout = on_timeout
        threading.Thread(target=self._run, daemon=True).start()

    def arm(self, seconds: float) -> None:
        self._deadline = time.monotonic() + seconds

    def disarm(self) -> None:
        self._deadline = None

    def _run(self) -> None:
        while True:
            time.sleep(1.0)
            if self._deadline is not None and time.monotonic() > self._deadline:
                self._on_timeout()
                os._exit(EXIT_TIMEOUT)


class Bench:
    def __init__(self, args: argparse.Namespace):
        from vllm import LLM

        self.args = args
        self.llm = LLM(
            model=args.model,
            tensor_parallel_size=args.tp,
            dtype=args.dtype,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            enable_prefix_caching=True,
            seed=args.seed,
            trust_remote_code=args.trust_remote_code,
            worker_extension_cls="live_engine_reconfig.worker_ext.HotReloadExtension",
            compilation_config={"mode": 0, "cudagraph_mode": args.cudagraph_mode},
            **json.loads(args.engine_args),
        )
        self.decode_bs = [int(x) for x in args.decode_batch_sizes.split(",")]
        n_prompts = max(
            max(self.decode_bs), args.prefill_batch_size, args.check_prompts
        )
        self.prompts = self._load_prompts(n_prompts)

    def _load_prompts(self, n: int) -> list[dict]:
        args = self.args
        tok = self.llm.get_tokenizer()
        prompts: list[list[int]] = []
        if args.prompts_file:
            limit = args.max_model_len - args.decode_tokens - 8
            with open(args.prompts_file) as f:
                for line in f:
                    rec = json.loads(line)
                    ids = rec.get("prompt_token_ids") or tok.encode(rec["prompt"])
                    prompts.append(ids[:limit])
                    if len(prompts) == n:
                        break
            while len(prompts) < n:
                prompts.append(prompts[len(prompts) % max(1, len(prompts))])
        else:
            rng = random.Random(args.seed)
            vocab = min(tok.vocab_size, 32000)
            for _ in range(n):
                prompts.append(
                    [rng.randrange(100, vocab) for _ in range(args.prompt_len)]
                )
        return [{"prompt_token_ids": p} for p in prompts]

    def _gen(self, prompts, max_tokens: int, ignore_eos: bool = True):
        from vllm import SamplingParams

        sp = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            ignore_eos=ignore_eos,
            detokenize=False,
        )
        return self.llm.generate(prompts, sp, use_tqdm=False)

    def greedy_tokens(self) -> list[list[int]]:
        # Fresh KV so the candidate computes every cache entry it reads.
        self.llm.reset_prefix_cache()
        prompts = self.prompts[: self.args.check_prompts]
        outs = self._gen(prompts, self.args.check_tokens)
        return [list(o.outputs[0].token_ids) for o in outs]

    def teacher_forced(self, conts: list[list[int]]) -> TokenScores:
        """`(logprob, rank)` of each continuation token given the stock prefix.

        Unlike free-running greedy decoding, one near-tie flip does not change
        every later position, so this tolerates nondeterministic kernels.
        """
        from vllm import SamplingParams

        topk = int(os.environ.get("LIVE_ENGINE_RECONFIG_TF_TOPK", "0"))
        sp = SamplingParams(
            max_tokens=1, temperature=0.0, prompt_logprobs=topk, detokenize=False
        )
        prompts = [
            {"prompt_token_ids": list(p["prompt_token_ids"]) + c}
            for p, c in zip(self.prompts, conts)
        ]
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        res = []
        for o, c in zip(outs, conts):
            plp = o.prompt_logprobs[len(o.prompt_logprobs) - len(c) :]
            res.append([(pos[t].logprob, pos[t].rank) for pos, t in zip(plp, c)])
        self.last_topk = (
            [
                [
                    {tok: lp.logprob for tok, lp in pos.items() if lp.rank <= topk}
                    for pos in o.prompt_logprobs[len(o.prompt_logprobs) - len(c) :]
                ]
                for o, c in zip(outs, conts)
            ]
            if topk
            else None
        )
        return res

    def dump(self, name: str, tf: "TokenScores") -> None:
        d = os.environ.get("LIVE_ENGINE_RECONFIG_DUMP_DIR")
        if not d:
            return
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name + ".json"), "w") as f:
            json.dump({"tf": tf, "topk": self.last_topk, "t": time.time()}, f)

    def measure(self) -> dict:
        a = self.args
        res: dict = {"decode_tok_s": {}, "decode_cv_pct": {}}

        # Prefill: cold cache every repeat, one output token.
        pf = self.prompts[: a.prefill_batch_size]
        n_pf_tokens = sum(len(p["prompt_token_ids"]) for p in pf)
        times = []
        for _ in range(a.repeats):
            self.llm.reset_prefix_cache()
            t0 = time.perf_counter()
            self._gen(pf, 1)
            times.append(time.perf_counter() - t0)
        res["prefill_tok_s"] = n_pf_tokens / statistics.median(times)
        res["prefill_cv_pct"] = _cv(times)

        # Decode: prompts are prefix-cached once, so each timed run is (almost)
        # pure decode and measurements stay separate from prefill.
        for bs in self.decode_bs:
            batch = self.prompts[:bs]
            self.llm.reset_prefix_cache()
            self._gen(batch, 1)
            times = []
            for _ in range(a.repeats):
                t0 = time.perf_counter()
                self._gen(batch, a.decode_tokens)
                times.append(time.perf_counter() - t0)
            tok_s = bs * a.decode_tokens / statistics.median(times)
            res["decode_tok_s"][str(bs)] = tok_s
            res["decode_cv_pct"][str(bs)] = _cv(times)
        self.llm.reset_prefix_cache()
        return res

    def trace_decode(self) -> str:
        bs = self.decode_bs[len(self.decode_bs) // 2]
        batch = self.prompts[:bs]
        self.llm.reset_prefix_cache()
        self._gen(batch, 1)
        self.llm.collective_rpc("start_kernel_trace")
        self._gen(batch, min(32, self.args.decode_tokens))
        tables = self.llm.collective_rpc("stop_kernel_trace")
        self.llm.reset_prefix_cache()
        return f"decode trace, batch size {bs}, rank 0:\n{tables[0]}"


def _cv(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    return 100.0 * statistics.stdev(xs) / statistics.mean(xs)


def _geomean(xs: list[float]) -> float:
    return float(statistics.geometric_mean(xs)) if xs else 0.0


def token_match(ref: list[list[int]], got: list[list[int]]) -> float:
    fracs = []
    for r, g in zip(ref, got):
        n = 0
        for x, y in zip(r, g):
            if x != y:
                break
            n += 1
        fracs.append(n / max(1, len(r)))
    return sum(fracs) / max(1, len(fracs))


def _flat(tf: TokenScores) -> list[tuple[float, int]]:
    return [x for seq in tf for x in seq]


def top1_frac(tf: TokenScores) -> float:
    xs = _flat(tf)
    return sum(rank == 1 for _, rank in xs) / max(1, len(xs))


def signed_stats(ref: TokenScores, got: TokenScores) -> dict:
    """Mean change in the reference tokens' logprobs, with a z-score."""
    d = [g[0] - r[0] for r, g in zip(_flat(ref), _flat(got))]
    se = statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0.0
    mean = statistics.fmean(d) if d else 0.0
    return {
        "signed_mean": round(mean, 5),
        "signed_z": round(mean / se, 2) if se else 0.0,
    }


def excess_stats(ref: TokenScores, noise: TokenScores, got: TokenScores) -> dict:
    """Per-token |got - ref| minus |noise - ref|: deviation beyond stock's own."""
    d = [
        abs(g[0] - r[0]) - abs(n[0] - r[0])
        for r, n, g in zip(_flat(ref), _flat(noise), _flat(got))
    ]
    se = statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0.0
    mean = statistics.fmean(d) if d else 0.0
    return {
        "excess_mean": round(mean, 5),
        "excess_z": round(mean / se, 2) if se else 0.0,
    }


def logprob_delta(a: TokenScores, b: TokenScores) -> float:
    pairs = list(zip(_flat(a), _flat(b)))
    return sum(abs(x[0] - y[0]) for x, y in pairs) / max(1, len(pairs))


def mean_metrics(a: dict, b: dict) -> dict:
    dec_a, dec_b = a["decode_tok_s"], b["decode_tok_s"]
    return {
        "prefill_tok_s": (a["prefill_tok_s"] + b["prefill_tok_s"]) / 2,
        "prefill_cv_pct": max(a["prefill_cv_pct"], b["prefill_cv_pct"]),
        "decode_tok_s": {k: (dec_a[k] + dec_b[k]) / 2 for k in dec_a},
        "decode_cv_pct": {
            k: max(a["decode_cv_pct"][k], b["decode_cv_pct"][k])
            for k in a["decode_cv_pct"]
        },
        # Stock drift across the job; a speedup smaller than this is noise.
        "drift_pct": 100 * max(abs(dec_a[k] / dec_b[k] - 1) for k in dec_a),
    }


def speedups(base: dict, cand: dict) -> dict:
    dec = {
        bs: cand["decode_tok_s"][bs] / base["decode_tok_s"][bs]
        for bs in base["decode_tok_s"]
    }
    return {
        "prefill": cand["prefill_tok_s"] / base["prefill_tok_s"],
        "decode": dec,
        "decode_geomean": _geomean(list(dec.values())),
    }


def main() -> None:
    args = parse_args()
    faulthandler.enable()
    tier = q.Tier(args.queue_dir, args.tier)
    tier.ensure()
    log = f"[live_engine_reconfig:{args.tier}]"

    # A job left in running/ means the previous engine died on it.
    for job in tier.list("running"):
        tier.finish(
            job,
            {
                "ok": False,
                "stage": "crash",
                "error": "engine process died while running this job (likely "
                "illegal memory access, hang, or OOM); engine restarted",
            },
        )

    tier.write_status({"state": "starting", "pid": os.getpid(), "model": args.model})
    t_start = time.perf_counter()
    bench = Bench(args)
    if os.environ.get("LIVE_ENGINE_RECONFIG_RECAPTURE_AT_START") == "1":
        bench.llm.collective_rpc("recapture_graphs")
    startup_s = time.perf_counter() - t_start

    ref_tokens = bench.greedy_tokens()
    ref_tf = bench.teacher_forced(ref_tokens)
    bench.dump("start_ref", ref_tf)
    noise = {
        "greedy_token_match": round(token_match(ref_tokens, bench.greedy_tokens()), 4),
        "top1": round(top1_frac(ref_tf), 4),
        "logprob_delta": round(
            logprob_delta(ref_tf, noise_tf := bench.teacher_forced(ref_tokens)), 5
        ),
    }
    bench.dump("start_noise0", noise_tf)
    for i in range(int(os.environ.get("LIVE_ENGINE_RECONFIG_NOISE_PASSES", "0"))):
        bench.dump(f"start_noise{i + 1}", bench.teacher_forced(ref_tokens))
    noise.update(signed_stats(ref_tf, noise_tf))
    noise["n_tokens"] = len(_flat(ref_tf))
    max_lp_delta = max(args.max_logprob_delta, 3 * noise["logprob_delta"])
    baseline = bench.measure()
    job_times: list[float] = []
    current: dict = {}

    def on_timeout() -> None:
        if current.get("job") is not None:
            tier.finish(
                current["job"],
                {
                    "ok": False,
                    "stage": current.get("stage", "?"),
                    "error": f"job exceeded {args.job_timeout}s timeout; "
                    "engine restarted",
                },
            )

    watchdog = Watchdog(on_timeout)

    def status(state: str) -> None:
        job = current.get("job")
        tier.write_status(
            {
                "state": state,
                "pid": os.getpid(),
                "model": args.model,
                "startup_s": round(startup_s, 1),
                "queue_depth": len(tier.list("pending")),
                "median_job_s": (
                    round(statistics.median(job_times), 1) if job_times else None
                ),
                "jobs_done": len(job_times),
                "baseline": baseline,
                "stock_noise": noise,
                "current_job": job["id"] if job else None,
            }
        )

    status("idle")
    print(f"{log} ready after {startup_s:.0f}s; baseline={baseline}", flush=True)

    while True:
        if tier.stop_requested():
            status("stopped")
            return
        job = tier.claim_next()
        if job is None:
            time.sleep(0.5)
            continue

        current["job"] = job
        t_job = time.perf_counter()
        result: dict = {"ok": False, "tier": args.tier}
        watchdog.arm(args.job_timeout)
        status("running")
        try:
            cand = None
            base_before = None
            if not args.unpaired:
                current["stage"] = "baseline_before"
                base_before = bench.measure()

            tag = f"{job['id']}_{job.get('note') or ''}"
            if os.environ.get("LIVE_ENGINE_RECONFIG_DUMP_DIR"):
                current["stage"] = "pre_check"
                bench.llm.reset_prefix_cache()
                bench.dump(tag + "_pre", bench.teacher_forced(ref_tokens))

            current["stage"] = "hot_reload"
            name = "candidate_" + job["id"].replace("-", "_")
            reloads = bench.llm.collective_rpc(
                "hot_reload_candidate", args=(name, job["source"])
            )
            bad = [r for r in reloads if not r["ok"]]
            if any(r.get("fatal") for r in bad):
                result.update(
                    stage="crash",
                    error="candidate corrupted the CUDA context; engine "
                    "restarting\n" + bad[0]["error"],
                )
                tier.finish(job, result)
                print(f"{log} job {job['id']} killed CUDA context", flush=True)
                os._exit(EXIT_CRASH)
            if bad:
                result.update(stage="hot_reload", error=bad[0]["error"])
            else:
                result["recapture_s"] = round(max(r["recapture_s"] for r in reloads), 2)

                current["stage"] = "correctness"
                result["token_match"] = round(
                    token_match(ref_tokens, bench.greedy_tokens()), 4
                )
                tf = bench.teacher_forced(ref_tokens)
                bench.dump(tag + "_cand", tf)
                top1, lp_delta = top1_frac(tf), logprob_delta(ref_tf, tf)
                result["correctness"] = {
                    "top1": round(top1, 4),
                    "stock_top1": noise["top1"],
                    "logprob_delta": round(lp_delta, 5),
                    "max_logprob_delta": round(max_lp_delta, 5),
                    **signed_stats(ref_tf, tf),
                    **excess_stats(ref_tf, noise_tf, tf),
                }
                if top1 < noise["top1"] - args.max_top1_drop or lp_delta > max_lp_delta:
                    result.update(
                        stage="correctness",
                        error=f"diverges from stock: top1={top1:.3f} (stock "
                        f"{noise['top1']:.3f}), logprob_delta={lp_delta:.4f} "
                        f"(limit {max_lp_delta:.4f})",
                    )
                else:
                    current["stage"] = "measure"
                    cand = bench.measure()
                    if job.get("trace"):
                        current["stage"] = "trace"
                        result["trace"] = bench.trace_decode()

            current["stage"] = "teardown"
            bench.llm.collective_rpc("teardown_candidate")
            bench.llm.reset_prefix_cache()

            if cand is not None:
                ref = baseline
                if base_before is not None:
                    current["stage"] = "baseline_after"
                    ref = mean_metrics(base_before, bench.measure())
                    baseline = ref
                result.update(
                    ok=True,
                    stage="done",
                    metrics=cand,
                    baseline=ref,
                    speedup=speedups(ref, cand),
                )
        except Exception as e:
            # The engine is likely dead; let the supervisor restart it.
            result.update(
                stage=current.get("stage"), error=traceback.format_exc(limit=20)
            )
            tier.finish(job, result)
            print(f"{log} fatal during job {job['id']}: {e}", flush=True)
            sys.stdout.flush()
            os._exit(EXIT_CRASH)
        finally:
            watchdog.disarm()

        result["job_s"] = round(time.perf_counter() - t_job, 1)
        job_times.append(result["job_s"])
        tier.finish(job, result)
        current.clear()
        status("idle")
        print(
            f"{log} job {job['id']} ok={result['ok']} "
            f"stage={result.get('stage')} speedup={result.get('speedup')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
