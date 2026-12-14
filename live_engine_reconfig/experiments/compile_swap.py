# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hot reload with torch.compile on.

Offline `LLM` with `CompileExtension`. Every run scores teacher-forced logprobs of
fixed reference sequences after each step and saves them as `tf_<step>.json`, so
`compare` can diff any two steps of any two runs (processes). Runs of one series
share `--series`: one vLLM compile cache (so a run can load another's artifact by
tag) and one reference file, written by the first stock run.

Routes:
- `A`: patch attention (`attn_patch`, x`--scale`), re-record graphs only; a GPU
  counter must read layers x generated tokens. Then undo.
- `B`: patch every RMSNorm (x1.02) and recompile under `--tag`; undo (stock key,
  from disk); apply again (from disk); undo. `--profile-first` compiles at the
  profiling shape, as a cold start does.
- `noop`: recompile with no change under `--tag`, twice (the control).
- `cold`: no hot step; start with the change applied at import
  (`--cold-rms-scale` or `--cold-attn-scale`), cache key `--cold-tag`.
- `stock`: no change; writes the series' reference sequences if missing.

Example runs:

    C="python -m live_engine_reconfig.experiments.compile_swap"
    # Hot recompile against cold launches, Qwen3-0.6B
    S="--preset q06 --gpus 2 --series hotcold"
    $C $S --name stock --route stock
    $C $S --name cold1 --route cold \\
        --cold-rms-scale 1.02 --cold-tag c35
    $C $S --name hot1 --route B \\
        --tag h35
    $C $S --name hot2 --route B \\
        --tag c35                               # loads cold1's artifact
    $C $S --name cold2 --route cold \\
        --cold-rms-scale 1.02 --cold-tag h35    # loads hot1's artifact
    $C $S --name ctl --route noop \\
        --tag n35
    $C $S --name hot3 --route B \\
        --tag p35 --profile-first
    $C compare --series hotcold \\
        hot1:apply cold1:stock0 hot3:apply cold1:stock0 ctl:apply ctl:stock0
    # Routes A and B, Nemotron TP=2, MTP off
    S="--preset nemo --gpus 0,1 --series nemo"
    $C $S --name stock \\
        --route stock --gen 128 --speed
    $C $S --name routeA --route A \\
        --scale 1.05 --gen 128 --speed
    $C $S --name routeB --route B \\
        --tag hb --profile-first --gen 128 --speed
    $C $S --name coldA --route cold \\
        --cold-attn-scale 1.05 --gen 128
"""

import argparse
import json
import os
import sys
import time

from live_engine_reconfig.experiments import common as K


def series_dir(series: str):
    return K.RUNS / "compile_swap" / f"series_{series}"


def speed(llm, tok) -> dict:
    """Decode 32 x 128 tokens and prefill 16 x 2,048 tokens, mean of 3."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    out = {}
    for name, n, plen, gen in (("decode", 32, 64, 128), ("prefill", 16, 2048, 1)):
        rates = []
        for rep in range(3):
            ps = [
                TokensPrompt(prompt_token_ids=p)
                for p in K.token_prompts(tok, n, plen, salt=rep + 17)
            ]
            sp = SamplingParams(temperature=0, max_tokens=gen, ignore_eos=True)
            t = time.perf_counter()
            llm.generate(ps, sp, use_tqdm=False)
            dt = time.perf_counter() - t
            rates.append((n * gen if name == "decode" else n * plen) / dt)
        out[f"{name}_tok_s"] = round(sum(rates) / len(rates), 1)
    return out


def run(a) -> None:
    out = K.run_dir("compile_swap", a.name)
    sdir = series_dir(a.series)
    if os.environ.get("LIVE_ENGINE_RECONFIG_WATCHED") != "1":
        K.require_free(a.gpus, a.force)
        K.save_json(out / "host.json", K.host_snapshot())
        extra = {
            "VLLM_CACHE_ROOT": str(sdir / "vllm"),
            "TORCHINDUCTOR_CACHE_DIR": str(out / "inductor"),
        }
        if a.route == "cold":
            if a.cold_rms_scale:
                extra["CS_COLD_RMSNORM_SCALE"] = str(a.cold_rms_scale)
            if a.cold_attn_scale:
                extra["CS_COLD_ATTN_SCALE"] = str(a.cold_attn_scale)
            extra["CS_COLD_TAG"] = a.cold_tag
        os.environ.update(K.run_env(out, a.gpus, extra=extra))
        K.run_self_with_watchdog(out, a.timeout, native=False)

    from vllm import LLM, SamplingParams

    kw = K.engine_kwargs(a.preset, a.model, nspec=a.nspec, **json.loads(a.engine_json))
    res: dict = {"args": vars(a), "engine": kw, "commit": K.git_rev(), "steps": []}
    t0 = time.time()
    llm = LLM(**K.offline_kwargs(kw), worker_extension_cls=K.COMPILE_EXT)
    res["boot_s"] = round(time.time() - t0, 1)
    tok = llm.get_tokenizer()
    ref_file = sdir / f"seqs_gen{a.gen}.json"
    if not ref_file.exists():
        if a.route not in ("stock", "A", "B", "noop"):
            sys.exit(f"{ref_file} missing: run a stock run of the series first")
        K.save_json(ref_file, K.reference_seqs(llm, tok, n=8, plen=256, gen=a.gen))
    seqs = [tuple(s) for s in json.loads(ref_file.read_text())]
    res["config_dump0"] = llm.collective_rpc("config_dump")[0]
    res["compile_info0"] = llm.collective_rpc("compile_info")[0]

    def step(name: str, **info) -> None:
        lp = K.teacher_forced(llm, seqs)
        K.save_json(out / f"tf_{name}.json", lp)
        s = {"step": name, **info}
        if a.speed:
            s["speed"] = speed(llm, tok)
        res["steps"].append(s)
        K.save_json(out / "result.json", res)
        K.log(f"compile_swap {a.name}: {name} {info}")

    step("stock0")
    step("stock1")

    def recompile(**kw) -> dict:
        t = time.perf_counter()
        r = llm.collective_rpc("recompile", kwargs=kw)[0]
        return {**r, "wall_s": round(time.perf_counter() - t, 2)}

    if a.route == "A":
        r = llm.collective_rpc("attn_patch", kwargs={"scale": a.scale})[0]
        # The re-record's warm-up forwards also count; take the generation's share.
        before = llm.collective_rpc("counter_read")[0]
        sp = SamplingParams(temperature=0, max_tokens=33, ignore_eos=True)
        llm.generate([K.prompt_texts(1)[0]], sp, use_tqdm=False)
        count = llm.collective_rpc("counter_read")[0] - before
        step("apply", **r, counter_after_33_tokens=count)
        step("undo", **llm.collective_rpc("attn_unpatch")[0])
    elif a.route == "B":
        pf = a.profile_first
        step("apply", **recompile(tag=a.tag, profile_first=pf))
        step("undo", **recompile(tag="", undo=True, profile_first=pf))
        step("reapply", **recompile(tag=a.tag, profile_first=pf))
        step("undo2", **recompile(tag="", undo=True, profile_first=pf))
        res["config_dump_after"] = llm.collective_rpc("config_dump")[0]
    elif a.route == "noop":
        pf = a.profile_first
        step("apply", **recompile(tag=a.tag, apply_unfused=False, profile_first=pf))
        step("reapply", **recompile(tag=a.tag, apply_unfused=False, profile_first=pf))
        res["config_dump_after"] = llm.collective_rpc("config_dump")[0]
    res["outcome"] = "ok"
    K.save_json(out / "result.json", res)


def compare(a) -> None:
    """`compare RUN:STEP RUN:STEP [RUN:STEP RUN:STEP ...]`: teacher-forced deltas."""
    if len(a.pairs) % 2:
        sys.exit("give RUN:STEP arguments in pairs")
    root = K.RUNS / "compile_swap"

    def load(spec):
        run, step = spec.split(":")
        return json.loads((root / run / f"tf_{step}.json").read_text())

    rows = []
    for x, y in zip(a.pairs[::2], a.pairs[1::2]):
        d = K.delta(load(x), load(y))
        rows.append({"a": x, "b": y, **d})
        print(
            f"{x:>24} vs {y:<24} mean {d['mean_abs']:.5f}  max {d['max_abs']:.4f}"
            f"  n {d['n']}"
        )
    K.save_json(series_dir(a.series) / "compare.json", rows)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        p.add_argument("cmd")
        p.add_argument("--series", required=True)
        p.add_argument("pairs", nargs="+")
        compare(p.parse_args())
        return
    p.add_argument("--name", required=True)
    p.add_argument("--series", required=True)
    p.add_argument(
        "--route", required=True, choices=["stock", "A", "B", "noop", "cold"]
    )
    p.add_argument("--preset", default="q06", choices=sorted(K.PRESETS))
    p.add_argument("--model")
    p.add_argument("--gpus", required=True)
    p.add_argument("--nspec", type=int, default=0)
    p.add_argument("--scale", type=float, default=1.05, help="route A")
    p.add_argument("--tag", default="hot", help="compile cache tag, route B/noop")
    p.add_argument("--profile-first", action="store_true")
    p.add_argument("--cold-rms-scale", type=float)
    p.add_argument("--cold-attn-scale", type=float)
    p.add_argument("--cold-tag", default="cold")
    p.add_argument("--gen", type=int, default=64, help="forced tokens per sequence")
    p.add_argument("--speed", action="store_true")
    p.add_argument("--engine-json", default="{}", help="extra engine arguments")
    p.add_argument("--timeout", type=float, default=7200)
    p.add_argument("--force", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
