# Reproduction harness for the live-reconfiguration experiments

Drivers that reproduce the measurements behind the RFC's claims against this
branch. Each driver starts what it needs (a `vllm serve` with the admin extension,
or an offline `LLM`), runs one experiment, writes everything to
`$LIVE_ENGINE_RECONFIG_RUNS_DIR/<driver>/<name>/` and prints a markdown table. `summarize.py`
rebuilds the tables from saved runs.

These are prototype tools for trusted operators on a dedicated host. They use the
dev-mode admin endpoint (`VLLM_SERVER_DEV_MODE=1`), which loads and runs arbitrary
Python sent in a request; never expose such a server to untrusted clients.

To run them on your own models, see
[Running on your own model](../README.md#running-on-your-own-model).

## Files

| File | What it is |
| --- | --- |
| `common.py` | model presets, environments and caches, server launcher with a hang watchdog (`py-spy` stacks, then kill), host snapshot, admin client, prompts, teacher-forced scoring |
| `loadgen.py` | open-loop Poisson streaming load with per-token timestamps; closed batches; window summaries and the longest output pause |
| `cases.py` | the L0/L1 swap cases (pass-through, slow, wrong, compile-cold) as `PUT /v1/admin/engine` bodies; `check` verifies the kernel patch anchors |
| `code_swap.py` | L0/L1 swaps: solo, under load, partial-core refusal |
| `perf_gate.py` | the `verify.perf` gate: false positives, calibration, detection, modes, workloads |
| `mtp_rerecord.py` | bare graph re-records with MTP, numerics and the draft-model inventory |
| `compile_swap.py` | torch.compile routes A (re-record) and B (recompile), cold launches, cross-run comparisons |
| `startup.py` | timed starts with phase cuts; page-cache evict and check |
| `fusion_cost.py` | throughput with the all-reduce + RMSNorm fusion on and off |
| `restart_overlap.py` | overlapping warm restart onto spare GPUs through the switch proxy |
| `summarize.py` | tables from saved runs |

## Setup

Install the branch as described in [Setup](../README.md#setup) (this includes
`nvcc`, `py-spy`, `aiohttp` and `requests`). Then:

```bash
export LIVE_ENGINE_RECONFIG_RUNS_DIR=~/experiment_runs              # output root (default ./experiment_runs)
export LIVE_ENGINE_RECONFIG_CACHE_ROOT=$LIVE_ENGINE_RECONFIG_RUNS_DIR/.cache  # shared compile and JIT caches for warm runs
E="python -m live_engine_reconfig.experiments"
$E.cases check                            # every L1 patch anchor found exactly once
```

- `LIVE_ENGINE_RECONFIG_PROMPTS`: JSONL of `{"prompt": ...}` lines used by the gate, the load
  generator and the reference sequences. Default: 48 generated prompts.
- `--model` overrides a preset's model id with a local path or another id;
  `--engine-json` adds or overrides engine arguments (every driver has it;
  `restart_overlap` has `--a-json` and `--b-json`).
- The Nemotron rows use a local copy of the checkpoint, set as `M` below:
  `startup --evict` drops it from the page cache, which only works on files you
  own.

  ```bash
  hf download nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 \
    --local-dir ~/ckpts/nemotron-3.5-super-vl-nvfp4
  M=~/ckpts/nemotron-3.5-super-vl-nvfp4
  ```

- GPU indices in the examples are placeholders. Every driver refuses to start on
  GPUs that have compute processes unless given `--force`, and records the host's
  load and other users' GPU processes at launch (a busy neighbour slowed a start by
  45% in one of the warm-restart runs).

## Quick start

On one GPU with Qwen3-0.6B, this checks the whole path (server, admin endpoint,
gates, rollback) in about 2 minutes:

```bash
$E.code_swap --preset q06 --gpus 0 --name smoke \
  --cases L0w_pass,L0w_wrong,L1q_pass,L1q_wrong,baseline
```

The `*_pass` cases and `baseline` should end `applied`, and the `*_wrong` cases
`rolled_back`.
Then continue with the Qwen3-0.6B rows of the table, which need one or two GPUs
and a few minutes each, before the Nemotron rows.

## RFC claims and how to reproduce them

GPUs and times are from 8x H100 runs of these drivers, with warm caches unless the
row says otherwise. Each driver's `--help` lists all options; its module docstring
has more examples.

| Claim | GPUs | Time | Command |
| --- | --- | --- | --- |
| L0/L1 swaps through `PUT /v1/admin/engine`, with and without compile, under load | 1 (Qwen); 2 (Nemotron) | 1–20 min; 12 min | `$E.code_swap --preset q06 --gpus 0 --name q06_on --cases q06 --load`; `--compile off`; `$E.code_swap --preset nemo --model $M --gpus 0,1 --name nemo_on --cases nemo` |
| L0 swaps on every rank, TP=2 and DP=2 | 2 | 1–2 min | `$E.code_swap --preset q06tp2 --gpus 0,1 --name tp2 --cases ranks`; `--preset q06dp2 --reps 10` |
| Swaps across ranks with EP; partial-core changes refused; L1 MoE kernel needs the coverage gate | 2 | not rerun | `$E.code_swap --preset q30dp2 --gpus 0,1 --name ep --cases ranks --partial`; `--moe-backend triton --cases moe --verify '{"require_hits": true}'` |
| Chunk-scan swap under 2 requests/s: 0 failed, pause 12–20 s | 2 | 12 min | `$E.code_swap --preset nemo --model $M --gpus 0,1 --name nemo_load --cases nemo_load --reps 0 --load --load-reps 3 --verify '{"require_hits": true}'` |
| Perf gate: no false positives on unchanged code, detection floor | 1 (Qwen); 2 (Nemotron) | 5 min; 32 min | `$E.perf_gate --preset q06 --gpus 0 --name gate --noop 10 --passthrough L0s_pass,L1g_pass --calibrate --variants 'L0s_slow:delay=0.0006,0.0008,0.0012;L1g_slow:iters=32,64,128'`; `$E.perf_gate --preset nemo --model $M --gpus 0,1 --nspec 1 --name nemo_gate --noop 5 --passthrough L1n_pass --calibrate --variants 'L0s_slow:delay=0.0008,0.0016' --reps 2` |
| Perf gate, logprob workload and interleaved mode; under load | 1 | 1–5 min | `$E.perf_gate --preset q06 --gpus 0 --name gate_modes --variants 'L0w_slow:delay=0.05;L1q_slow:iters=16' --workloads decode,logprobs --modes blocked,interleaved`; `--background-rate 2` |
| MTP re-record works once piecewise graphs are cleared | 2 | 3 min per run | `$E.mtp_rerecord --model $M --name f1 --nspec 1`; `--nspec 2 --no-fuse-ar`; `--cudagraph-mode FULL_DECODE_ONLY`; MTP-on swap: `$E.code_swap --preset nemo --model $M --gpus 0,1 --name nemo_mtp1 --nspec 1 --cases nemo_load --reps 3` |
| MTP 2 tokens, fusion on: 28 of 28 re-records, inventory stable | 2 | 3–4 min per run; 12 min swap | `$E.mtp_rerecord --model $M --name r1 --nspec 2 --recaptures 3` (repeat), `--recaptures 12`, `--launch-blocking`; swap: `$E.code_swap --preset nemo --model $M --gpus 0,1 --name nemo_mtp2 --nspec 2 --cases nemo_load --reps 3` |
| Compile on, Route A: re-record 4.4 s, counter = layers x tokens | 2 | 26 min stock (cold caches), then 10 min | `S="--preset nemo --model $M --gpus 0,1 --series nemo --gen 128"`; `$E.compile_swap $S --name n_stock --route stock`; `$E.compile_swap $S --name n_routeA --route A` |
| Compile on, Route B: recompile 25–30 s, 9 s from disk | 2 | 5 min | `$E.compile_swap $S --name n_routeB --route B --tag hb --profile-first` |
| Hot recompile = cold launch once compiled at the profiling shape | 1 | 30 s per step | the `compile_swap` sequence in its docstring (`stock`, `cold1`, `hot1`, `hot2`, `cold2`, `ctl`, `hot3`), then `compile_swap compare` |
| Nemotron start: 540 s cold, 127 s warm, phases | 2 | 7 min cold; 2–6 min warm | `T="$E.startup run --preset nemo --model $M --nspec 2 --gpus 0,1"`; `$T --name nemo_cold --caches empty --evict`; `$T --name nemo_warm_fill --caches warm` (fills `LIVE_ENGINE_RECONFIG_CACHE_ROOT`), then `$T --name nemo_warm --caches warm` |
| FlashInfer JIT is 265 s of an empty-cache start; prebuilt cache gives 225 s | 2 | 4–6 min per run | `$T --name nemo_jit --caches empty --probe`; `--name nemo_nofuse --no-fuse-ar`; `--name nemo_fi --fi-cache ~/fi_fixed` (the first run builds the cache; run it twice) |
| Cold page cache with prebuilt kernels: 275 s | 2 | 4 min | `$T --name nemo_cold_fi --caches empty --fi-cache ~/fi_fixed --evict --engine-json '{"max_model_len": 16384}'` |
| Fusion off costs 2.8% decode at concurrency 1, nothing at 32–64 | 2 | 14 min | `$E.fusion_cost --preset nemo --model $M --nspec 2 --gpus 0,1 --name nemo --engine-json '{"max_model_len": 16384}' --fi-cache ~/fi_fixed` |
| Spare-GPU warm restart: overlap 104 s with a standby daemon, 126–128 s cold, no failed request | 8 (Qwen3-235B FP8, TP=4 each side) | not rerun | see [Warm restart](#warm-restart) |

### Warm restart

Engine A serves on GPUs 0–3 through the switch proxy while engine B starts on GPUs
4–7, either attached to its own preload daemon or loading weights itself. Each run
lasts about `--duration` (330 s) after both engines are up.

```bash
R="$E.restart_overlap --preset q235 --a-daemon"
A_KV='{"kv_cache_memory_bytes": 4294967296}'
# B attached to a standby daemon
$R --name daemon --b-mode daemon --a-json "$A_KV" \
  --b-json '{"kv_cache_memory_bytes": 8589934592}'
# B loads weights itself
$R --name cold --b-mode cold --a-json "$A_KV" --b-json '{"gpu_memory_utilization": 0.85}'
# Control: B's cold start next to an idle A
$R --name ctl --b-mode cold --rate 0 --a-json "$A_KV" \
  --b-json '{"gpu_memory_utilization": 0.85}'
```

The daemons hold a copy of the weights, so A and B use explicit KV sizes that fit
next to them. On fewer GPUs, `--preset q06 --a-gpus 0 --b-gpus 1` (without
`--a-daemon`, `--b-mode cold`) checks the mechanics in about 3 minutes.

## Differences from the original runs

- Prompts are generated (`LIVE_ENGINE_RECONFIG_PROMPTS` to use your own). The original runs used a
  private prompt file, so absolute numbers (gate deltas, token rates) can differ
  slightly; every claim is a comparison within one run (stock against candidate,
  on against off), which carries over.
- The drivers are rewritten from the experiment logs, not the original scripts.
  They have been run on 8x H100 with Qwen3-0.6B (every driver; `restart_overlap`
  in cold mode only, where 281 requests under 2 requests/s finished with none
  failed) and Nemotron 3.5 Super VL NVFP4 at TP=2 (`code_swap`, `perf_gate`,
  `mtp_rerecord`, `compile_swap`, `startup`, `fusion_cost`). They reproduced the
  claims above with one difference: on that host, fusion off cost 1.3–1.4% decode
  at concurrency 32–64. Absolute times were shorter than in the table on that host.
  The EP rows (Qwen3-30B-A3B) and the daemon warm restart (Qwen3-235B) have not
  been rerun with these drivers.
- The MTP re-record runs without the piecewise-graph clear cannot be reproduced on
  this branch: the clear is always on.
- Not covered: L3 kernel-package swaps (kernel packages are not on this branch;
  see [#68243](https://github.com/vllm-project/vllm/pull/68243)), and the
  warm-restart teacher-forced comparison of engine B (attached to a daemon)
  against a cold launch.
