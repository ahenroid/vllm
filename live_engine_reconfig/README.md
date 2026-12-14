# Persistent engine

A long-running vLLM engine that hot-reloads candidate forward passes, so testing a
kernel or model-code change takes seconds instead of a full engine restart.

Each tier is one engine process that:

1. Loads the model once and measures the stock forward pass.
2. Pulls candidate files from a file queue and, for each one:
   - swaps the candidate into every TP rank and recaptures CUDA graphs;
   - runs a teacher-forced correctness gate against stock;
   - measures prefill and decode throughput, with stock measured before and after
     for a paired comparison;
   - restores the stock model.
3. Is restarted by `run_tier.sh` if a candidate crashes the CUDA context or hangs.

Two tiers are typically run side by side:

| Tier | Model | Use |
| --- | --- | --- |
| `fast` | Truncated checkpoint (first N decoder layers) | Quick screening |
| `slow` | Full checkpoint | Confirming candidates that pass `fast` |

Engine settings (`--tp`, `--max-num-seqs`, `--max-model-len`, ...) are fixed per
tier. Candidates change code, not engine configuration.

## Setup

Use `uv` and the repo's `.venv`, as described in the top-level `AGENTS.md`:

```bash
uv venv --python 3.12 .venv
VLLM_USE_PRECOMPILED=1 uv pip install --python .venv/bin/python -e .
```

Download the models into the Hugging Face cache before starting a tier.
`run_tier.sh` sets `HF_HUB_OFFLINE=1`, and other JIT caches go under
`$LIVE_ENGINE_RECONFIG_ROOT/cache`.

Pick free GPUs with `nvidia-smi` and set `CUDA_VISIBLE_DEVICES` accordingly.

## Candidates

A candidate is one Python file that defines either:

- `forward(self, *args, **kwargs)`, which replaces the top-level model's forward, or
- `apply(model) -> undo`, which patches any submodule (layers, attention, MLP,
  norms, ...) and returns a callable that restores everything it changed.

Candidates can define Triton kernels or load custom ops. `examples/` contains the
test candidates used below:

| Example | What it checks | Expected result |
| --- | --- | --- |
| `noop.py` | Measurement noise | Passes, about 1.00x |
| `unfused_rmsnorm.py` | Slower but numerically close code | Passes on Qwen at about 0.90x; fails the gate on Nemotron NVFP4 |
| `skip_last_layer.py` | Correctness gate | Fails at `correctness` |
| `graph_unsafe.py` | Host sync during CUDA graph capture | Fails at `hot_reload`; engine keeps serving |
| `illegal_access.py` | Out-of-bounds store that kills the CUDA context | `crash`; supervisor restarts the engine |

## Qwen3-0.6B

Build an 8-layer fast-tier checkpoint:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m live_engine_reconfig.truncate \
  Qwen/Qwen3-0.6B 8 ~/ckpts/qwen3-0.6b-L8
```

Start both tiers (each one blocks, so use separate terminals, `tmux`, or `nohup`):

```bash
export LIVE_ENGINE_RECONFIG_ROOT=~/live_engine_reconfig_runs_qwen
CUDA_VISIBLE_DEVICES=0 live_engine_reconfig/run_tier.sh fast --model ~/ckpts/qwen3-0.6b-L8
CUDA_VISIBLE_DEVICES=1 live_engine_reconfig/run_tier.sh slow --model Qwen/Qwen3-0.6B
```

Wait until the tiers report `"state": "idle"`, which takes about 20 s:

```bash
.venv/bin/python -m live_engine_reconfig.cli status
```

Then run the examples against each tier:

```bash
export LIVE_ENGINE_RECONFIG_ROOT=~/live_engine_reconfig_runs_qwen
for tier in fast slow; do
  for c in noop unfused_rmsnorm skip_last_layer graph_unsafe illegal_access; do
    .venv/bin/python -m live_engine_reconfig.cli submit --tier $tier \
      --note $c live_engine_reconfig/examples/$c.py > /dev/null
  done
done
.venv/bin/python -m live_engine_reconfig.cli leaderboard
```

Each job takes about 10 to 20 s on the fast tier. On Qwen, stock runs are
deterministic: the stock noise floor is 0 and greedy self-match is 1.0.

## Nemotron 3.5 Super VL (NVFP4)

The model is `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, a hybrid
Mamba/attention MoE model with a vision tower. Each tier uses TP=2; it was tested
on H100 GPUs.

Build an 18-layer fast-tier checkpoint. `truncate.py` patches the hybrid layer
pattern, the nested language-model config, and the NVFP4 quantization config:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m live_engine_reconfig.truncate \
  nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 18 ~/ckpts/nemotron-super-vl-L18
```

Start both tiers. Nemotron needs `--trust-remote-code`, a float16 Mamba state cache,
and multimodal inputs disabled:

```bash
export LIVE_ENGINE_RECONFIG_ROOT=~/live_engine_reconfig_runs_nemotron
NEMOTRON_ARGS=(
  --tp 2 --trust-remote-code
  --max-num-seqs 64 --decode-batch-sizes 1,8,32 --decode-tokens 64
  --engine-args '{"mamba_ssm_cache_dtype": "float16",
                  "limit_mm_per_prompt": {"image": 0, "video": 0}}'
)
CUDA_VISIBLE_DEVICES=0,1 live_engine_reconfig/run_tier.sh fast \
  --model ~/ckpts/nemotron-super-vl-L18 "${NEMOTRON_ARGS[@]}"
CUDA_VISIBLE_DEVICES=2,3 live_engine_reconfig/run_tier.sh slow \
  --model nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 "${NEMOTRON_ARGS[@]}"
```

Startup takes about 9 minutes when the JIT caches are cold. With warm caches it
takes about 1 minute for `fast` and 1.5 minutes for `slow`. Submit the examples
with the same loop as for Qwen, using
`LIVE_ENGINE_RECONFIG_ROOT=~/live_engine_reconfig_runs_nemotron`.

Expected behavior:

- Jobs take about 28 s on `fast` and 100 s on `slow` when fully measured, and
  about 11 s and 38 s when rejected by the correctness gate.
- Nemotron's kernels are nondeterministic. Stock greedy decoding matches itself
  only about 36% (`fast`) or 67% (`slow`) of the time. This is why the gate uses
  teacher-forced top-1 agreement and mean logprob change rather than exact tokens;
  `token_match` is informational only.
- `unfused_rmsnorm.py` fails the gate here (logprob delta about 0.12 to 0.15
  against a 0.10 limit), because the NVFP4 model is more sensitive to norm
  precision. The other examples behave as described in the table above.
- A paired `drift_pct` above a few percent means the stock measurements moved
  during the job, so treat small speedups as noise.

## Reading results

`cli submit` waits for and prints the full job record. `cli result <id>` fetches it
later, and `cli leaderboard [--best]` lists one summary line per job.

| Field | Meaning |
| --- | --- |
| `ok` | Passed correctness and was measured |
| `stage` | Where the job ended: `done`, `correctness`, `hot_reload`, or `crash` |
| `correctness` | Candidate and stock top-1 agreement, mean logprob change, effective limit |
| `speedup.decode_geomean` | Geometric mean decode speedup over the measured batch sizes |
| `speedup.prefill` | Prefill throughput speedup |
| `baseline.drift_pct` | How much stock decode throughput moved during the job |
| `recapture_s` | Time to swap the candidate in and recapture CUDA graphs |

The correctness gate rejects a candidate when top-1 agreement drops more than
`--max-top1-drop` (0.03) below stock, or when the mean logprob change exceeds
`max(--max-logprob-delta, 3 x stock noise)`. The default for
`--max-logprob-delta` is 0.1.

Pass `--trace` to `cli submit` to also get a per-kernel decode profile.

## Stopping

```bash
touch $LIVE_ENGINE_RECONFIG_ROOT/{fast,slow}/STOP
```

The engine exits once the current job finishes, and the supervisor does not restart
it. Logs are in `$LIVE_ENGINE_RECONFIG_ROOT/<tier>/engine.log`.
