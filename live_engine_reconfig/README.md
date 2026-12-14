# Live engine reconfiguration: prototype

> [!WARNING]
> **Reference prototype for [RFC #73184](https://github.com/vllm-project/vllm/issues/73184).
> Not for merging, and not for production.**
>
> `PUT /v1/admin/engine` loads and runs arbitrary Python sent in the request body,
> in the API server, the engine cores and every GPU worker. So does the dev-mode
> `/collective_rpc` route it builds on. Run it only on a
> dedicated host, for trusted operators. Never make the server reachable by
> tenants or by any untrusted network.

This branch is the proof of concept behind the RFC. It shows that a running vLLM
engine can take code changes (reload levels L0–L2) and some setting changes (L4)
in place, behind correctness and performance gates, with rollback. It also shows
how to overlap a warm restart (L5) with serving. The RFC's measurements can be
reproduced with the drivers in [`experiments/`](experiments/README.md).

| Part | Where | What it does |
| --- | --- | --- |
| Admin endpoint | `vllm/entrypoints/serve/dev/admin/` | `GET`/`PUT /v1/admin/engine`: classify, quiesce, two-phase commit across engine cores, gates, rollback, revert |
| Worker extensions | `admin_ext.py`, `two_phase.py`, `worker_ext.py`, `dp_ext.py` | Worker side of the commit protocol; candidate loading; CUDA graph re-record |
| Engine-core hooks | `vllm/v1/engine/core.py` (`admin_*`, `set_scheduler_limits`, `live_resize_kv*`, `kv_info`) | Engine-core code changes; L4 settings |
| Swap helpers | `swap_helpers.py` | L0 function swap and L1 Triton kernel swap, each with an undo; hit counters |
| torch.compile | `compile_ext.py` | Re-record only (route A) or recompile with a cache tag (route B) |
| KV dtype | `kv_dtype_ext.py` | Change the KV cache dtype in place (idle engine only) |
| Switch proxy | `switch_proxy.py` | Streaming proxy that moves new requests to a second engine while open streams finish |
| Candidate tier | `engine.py`, `cli.py`, `jobq.py`, `run_tier.sh` | Offline engine that screens candidate forward passes from a queue ([below](#candidate-tier)) |
| Experiments | `experiments/` | Drivers and tables for the RFC's claims |

To try it on your own models, start with [Setup](#setup), then
[Running on your own model](#running-on-your-own-model).

## Setup

Everything here (the endpoint, the candidate tier and the experiment drivers)
runs from an editable install of this branch, with the checkout on `PYTHONPATH`
so that the engine core and the workers can import `live_engine_reconfig`:

```bash
git clone -b live-engine-reconfig-rfc https://github.com/ahenroid/vllm.git vllm-live-reconfig && cd vllm-live-reconfig
uv venv --python 3.12 --seed .venv && . .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
uv pip install py-spy aiohttp requests nvidia-cuda-nvcc
export CUDA_HOME=$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13
ln -sfn lib $CUDA_HOME/lib64 && ln -sf libcudart.so.13 $CUDA_HOME/lib/libcudart.so
export PATH=$CUDA_HOME/bin:$PATH
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
python -c "import vllm, torch; print(vllm.__version__, torch.version.cuda)"
```

- `VLLM_USE_PRECOMPILED=1` installs vLLM's compiled kernels from the nightly
  wheel of the nearest upstream commit instead of building them. The branch
  changes no compiled code, so this is enough.
- FlashInfer builds kernels at startup and needs `nvcc`. The `nvidia-cuda-nvcc`
  wheel provides one without a system CUDA toolkit; pick the version that matches
  `torch.version.cuda` (`cu13` above is for CUDA 13), or point `CUDA_HOME` at a
  matching system toolkit instead. FlashInfer links against
  `$CUDA_HOME/lib64/libcudart.so`, which the wheels don't ship; the two links
  provide it.
- `py-spy` is used by the experiment drivers to save stacks when an engine hangs.
- `pytest live_engine_reconfig/tests` runs the prototype's CPU-only tests (candidate
  files, the endpoint's request checks, the switch proxy's access control).

## The admin endpoint

### Enabling it

The endpoint and the RPC routes are registered only in dev mode, and the workers
need the admin extension. With the environment from [Setup](#setup):

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-0.6B \
  --worker-extension-cls live_engine_reconfig.admin_ext.AdminExtension \
  --host 127.0.0.1 --api-key "$ADMIN_KEY"
```

- **Access.** `--api-key` protects `/v1/admin/engine`, but not `/collective_rpc`,
  which is outside `/v1`. Bind to `127.0.0.1` or a private interface either way.
- **Torch.compile.** Use `live_engine_reconfig.compile_ext.CompileExtension` instead
  for the torch.compile routes.
- **Data parallelism.** Use `--api-server-count 1`. The coordinator lives in the
  API server process, so with several API servers each one would run its own
  coordinator.
- **KV resize.** `kv.num_blocks` needs `--enable-extensible-kv-cache`.
- **Gate prompts.** The gates use 8 fixed prompts. Set `ADMIN_GATE_PROMPTS` to a
  JSONL file of `{"prompt": ...}` lines to use your own.
- **Candidate modules.** Candidate source is written to a private temporary
  directory per process before import. `LIVE_ENGINE_RECONFIG_MOD_DIR` overrides it;
  that directory must be owned by the server's user and not writable by group or
  others. Candidate names must be Python identifiers and cannot shadow a module
  that is already imported. Engine cores are usually killed at shutdown, so their
  directories are removed by the next server instead.

### Flow

A `PUT` is classified first. If it isn't refused, the endpoint:

1. Holds new `/v1/completions` and `/v1/chat/completions` requests and waits for
   running ones to finish.
2. Records the pre-change reference on every engine core: teacher-forced logprobs
   and seeded greedy outputs of the gate prompts.
3. Prepares the change on every rank of every core. Only after every rank acks
   does it commit, then re-record CUDA graphs if the change needs it.
4. Runs the gates. If any gate fails, it rolls back everywhere and re-records
   again.
5. Checks that every core and rank reports the same revision, then releases the
   held requests.

A timeout, a failed undo, or revisions that differ across cores escalate. The
endpoint returns `503` with `"escalate": "L5"`, and from then on refuses inference
requests with `503` until the engine is restarted.

### Request fields

| Field | Meaning |
| --- | --- |
| `revision` | Optional. The revision you expect. A mismatch returns `409`. |
| `max_level` | Refuse (`422`) a change that classifies above this level. Default `L6`. |
| `dry_run` | Classify only, and return the level and the parts. |
| `code` | `{"name", "target": "module:Qual.name", "where": "worker" \| "engine_core", "source", "graphs"}`. Classified L0 (Python function), L1 (Triton kernel) or L2 (inside a compiled region). `source` defines `apply(model) -> undo` (worker) or `apply(core) -> undo` (engine core). `graphs` forces or skips the graph re-record that the classifier picks. |
| `forward` | `{"candidate": name}` (a file in `examples/`) or `{"name", "source"}`. Replaces the model's forward or patches modules (L2), then re-records graphs. |
| `revert` | `true`: undo the applied `code` change and check the result against the pre-change reference. |
| `scheduler` | `{"max_num_seqs"}` (L4). Refused above what the workers were sized for at startup. Lowering it waits for the running batch to shrink. |
| `kv` | `{"num_blocks"}` (L4). Resize the extensible KV cache, with requests in flight. |
| `cores` | Apply to these engine cores only. Refused for code and forward changes, which must reach every core (DP and EP cores step in lockstep). Per-core settings are not implemented. |
| `verify` | Gates, below. |
| `timeouts` | `{"prepare", "abort"}` in seconds. Defaults are 20 s. |
| `fault` | Fault injection for testing: `{"phase": "prepare" \| "commit" \| "undo", "core", "rank", "kind": "raise" \| "hang", "hang_s"}`. |

Any other key is treated as a startup-only setting (L5). L5 and L6 changes are
refused with `422`, because this prototype doesn't restart engines. `dry_run`
still reports how a change would be classified.

### Gates (`verify`)

| Option | Default | Meaning |
| --- | --- | --- |
| `tol` | `0.1` | Maximum mean absolute change, in nats, of the teacher-forced logprobs on each core. |
| `greedy` | on for engine-core code | Require identical seeded greedy outputs. Off for worker code, because a re-tuned kernel may reorder a reduction. |
| `require_hits` | off | Coverage gate: the new code must have run on every rank of every core. Without it, a change to code that isn't on the serving path passes trivially. |
| `perf` | off | `{"reps": 5, "threshold_pct": null, "k": 3.0, "min_pct": 1.0, "workload": "decode" \| "logprobs" \| "both", "mode": "blocked" \| "interleaved"}` |

The performance gate measures decode throughput and time to first token on stock
before the change and on the candidate after it. It fails when the candidate is
slower by more than `threshold_pct`. When `threshold_pct` is null, the limit is
`max(min_pct, k x spread)`, where `spread` is the range of the stock repetitions
over their median. Use the `logprobs` workload for code on the logprob path, since
plain decode doesn't run it. `interleaved` alternates stock and candidate, which
cancels slow drift. It needs a worker code change that doesn't re-record graphs.
The gate's power depends on a quiet host: on a heavily loaded machine the stock
spread, and with it the threshold, can reach tens of percent.

### Responses

| Status | `result` | Meaning |
| --- | --- | --- |
| `200` | `applied` / `reverted` | Includes `revision`, `level`, `parts`, `gate`, `perf`, `recapture_s` and per-phase `timings` |
| `400` | - | A candidate name is not a Python identifier, or names no example candidate |
| `409` | `rolled_back` | A gate or phase failed; `failed_phase` says which, and everything is back on the previous revision |
| `409` | - | Revision mismatch, another change in progress, or nothing to revert |
| `422` | - | `refused`: above `max_level`, L5 or higher, over startup sizing, or a partial group-wide change |
| `503` | `escalated` | The engine needs a restart; inference requests get `503` until then |

`GET /v1/admin/engine` returns the revision, state, applied spec, per-core state
and the history of changes.

### Examples

A change to `Sampler.__call__` on every worker that counts its calls, with the
coverage gate:

```bash
python - <<'PY' > body.json
import json
src = '''
from live_engine_reconfig import swap_helpers as sh

def apply(model):
    return sh.replace_function(
        "vllm.v1.worker.gpu.sample.sampler:Sampler.__call__",
        lambda old: sh.counting("sampler", old),
    )
'''
print(json.dumps({"code": {
    "name": "count_sampler",
    "target": "vllm.v1.worker.gpu.sample.sampler:Sampler.__call__",
    "where": "worker", "source": src},
    "verify": {"require_hits": True}}))
PY
curl -s -X PUT localhost:8000/v1/admin/engine -H "Authorization: Bearer $ADMIN_KEY" \
  -H 'Content-Type: application/json' -d @body.json
curl -s -X PUT localhost:8000/v1/admin/engine -H "Authorization: Bearer $ADMIN_KEY" \
  -H 'Content-Type: application/json' -d '{"revert": true}'
```

`python -m live_engine_reconfig.experiments.cases show L1q_pass` prints a complete
Triton kernel change (`sh.swap_triton_kernel`). `experiments/cases.py` lists all
the L0 and L1 cases used for the RFC.

An in-place scheduler limit:

```bash
curl -s -X PUT localhost:8000/v1/admin/engine -H "Authorization: Bearer $ADMIN_KEY" \
  -H 'Content-Type: application/json' -d '{"scheduler": {"max_num_seqs": 32}}'
```

### Known limits

- **Hardware and models.** Tested on H100 only, with:
    - Qwen3-0.6B (TP=1, TP=2, DP=2)
    - Qwen3-30B-A3B with DP=2 and EP
    - Qwen3-235B FP8 (TP=4, warm restart)
    - Nemotron 3.5 Super VL NVFP4 (TP=2, with and without MTP)

  Nothing has been measured on B200, B300 or GB300, or with Kimi or DeepSeek
  models.
- **EP.** Only the `allgather_reducescatter` all-to-all backend has been tested.
  DeepEP and pplx have not.
- **One change at a time.** One code change can be applied at a time, and
  `revert` undoes only that one. The revision history lives in memory and is lost
  on restart.
- **No restarts.** L5 and L6 are not performed. The endpoint refuses them, or
  escalates and stops admission. `switch_proxy.py` with the preload daemon shows
  how an outside supervisor can overlap a warm restart (see
  `experiments/restart_overlap.py`). The proxy listens on `127.0.0.1` unless
  `SWITCH_PROXY_HOST` says otherwise, which also requires
  `SWITCH_PROXY_ADMIN_TOKEN` for its admin API.
- **Kernel packages (L3).** Not on this branch. FlashInfer kernel packages are
  proposed separately in
  [#68243](https://github.com/vllm-project/vllm/pull/68243); the endpoint has no
  L3 path.
- **KV dtype.** Changing the KV cache dtype (`kv_dtype_ext.py`) needs an idle
  engine and the non-extensible KV cache. It isn't wired into the endpoint.
- **Admission.** Only `/v1/completions` and `/v1/chat/completions` are held
  during a change.
- **MTP.** Graph re-records with MTP work once piecewise graphs are cleared, which
  this branch always does. One re-record hang in the original runs was never
  explained or reproduced; later runs completed every re-record.
- **Determinism.** The greedy gate assumes deterministic stock decoding. Models
  whose stock outputs don't match themselves (Nemotron NVFP4) need the logprob
  gate only.

## Candidate tier

A long-running offline engine that hot-reloads candidate forward passes, so
testing a kernel or model-code change takes seconds instead of a full engine
restart.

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

### Setup

Install as in [Setup](#setup); `run_tier.sh` uses the checkout's `.venv` and
sets `PYTHONPATH` itself. Download the models into the Hugging Face cache before starting a tier.
`run_tier.sh` sets `HF_HUB_OFFLINE=1`, and other JIT caches go under
`$LIVE_ENGINE_RECONFIG_ROOT/cache`.

Pick free GPUs with `nvidia-smi` and set `CUDA_VISIBLE_DEVICES` accordingly.

### Candidates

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

### Qwen3-0.6B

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

### Nemotron 3.5 Super VL (NVFP4)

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

### Reading results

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

### Stopping

```bash
touch $LIVE_ENGINE_RECONFIG_ROOT/{fast,slow}/STOP
```

The engine exits once the current job finishes, and the supervisor does not restart
it. Logs are in `$LIVE_ENGINE_RECONFIG_ROOT/<tier>/engine.log`.

## Running on your own model

Nothing in the endpoint is specific to a model, but the experiment presets, some
swap cases and the gate thresholds were set up for the models listed under
[Known limits](#known-limits). Work through these steps in order; each one relies
on what the one before showed.

### 1. Run the model-independent swaps

`code_swap` starts a server with the admin extension and runs a list of cases
through `PUT /v1/admin/engine`. Pick the preset whose parallel layout is closest
to yours, then set the model and override the rest with `--engine-json`, which is
merged into the preset (keys are `vllm serve` arguments in snake case):

```bash
E="python -m live_engine_reconfig.experiments"
$E.code_swap --preset q235 --model <your model> --gpus 0,1,2,3,4,5,6,7 \
  --name mine_ranks --cases ranks,L1q_pass,L1q_wrong,L1g_pass,L1g_wrong --reps 3 \
  --engine-json '{"tensor_parallel_size": 8, "max_model_len": 8192}'
```

For a layout no preset has (for example DP with EP and a different all-to-all
backend), add an entry to `PRESETS` in `experiments/common.py`; it is a dict of
engine arguments. Every driver takes `--preset`, `--model` and `--engine-json`
(`restart_overlap` takes `--a-json` and `--b-json`).

These cases run on any model: `L0w` (logprob computation), `L0c` (the engine-core
scheduler), `L0s` (sampler), `L1q` (top-k log-softmax kernel) and `L1g` (Gumbel
sampling kernel). Each `*_pass` case should be `applied`, each `*_wrong` case
`rolled_back`, and `baseline` (a no-op change through the same gates) `applied`.
With DP or EP, the `ranks` set also checks that every engine core and rank moved
to the new revision.

### 2. Calibrate the gates

The gate values printed per case are the mean absolute change in teacher-forced
logprobs on each engine core. On `baseline` and the `*_pass` cases they are the
model's stock noise floor: 0 on Qwen3-0.6B at TP=1, about 0.003 under DP=2. The
default `tol` of 0.1 assumes a floor well below it.

- If the floor is above about 0.03, set `verify.tol` to roughly 3x the largest
  value you saw, and check that `L0w_wrong` and `L1q_wrong` (about 0.5) still
  fail.
- `greedy_match` is reported for every change but required only for engine-core
  changes. If it isn't all `true` on `baseline`, the model's stock decoding is not
  deterministic (as with Nemotron NVFP4), and `L0c_pass` will roll back. Pass
  `"greedy": false` in `verify` for engine-core changes on such a model.
- Before relying on the performance gate, run
  `$E.perf_gate ... --noop 10 --calibrate` with the same model and engine
  arguments. It reports how much stock throughput moves between repetitions on
  your host, and therefore the smallest slowdown the gate can detect.
- The gates use 8 built-in prompts (the drivers use 48 generated ones). Set
  `ADMIN_GATE_PROMPTS` (endpoint) and `LIVE_ENGINE_RECONFIG_PROMPTS` (drivers) to a JSONL file of
  `{"prompt": ...}` lines from your own traffic. The gate sends them to
  `/v1/completions` as they are, so apply the chat template to them first for
  chat models.

### 3. Swap code on your model's own path

The remaining cases target code that only some models run: `L0x` patches
`Qwen3MLP.forward`, `L1n` Mamba's chunk-scan kernel, and `L1m` the Triton fused
MoE kernel (with `--moe-backend triton`). For your model, choose a function or
Triton kernel that it runs while serving, for example its MLP or attention
forward, an MoE kernel, or a quantization kernel. Then:

1. Send it with `"dry_run": true` to see the level it classifies as (L0, L1, or
   L2 inside a compiled region) and whether it runs inside the CUDA graphs.
2. Apply it with `"verify": {"require_hits": true}`. The coverage gate refuses a
   change whose code never ran on some rank, which is how you find out a target
   isn't on your model's path.
3. `python -m live_engine_reconfig.experiments.cases show L1q_pass` prints a complete
   Triton kernel change to start from. To add your target to the drivers, add it
   to `TARGETS`, its patch anchors to `ANCHORS` and a case set to `CASE_SETS` in
   `experiments/cases.py`; `cases check` then confirms each anchor occurs exactly
   once in your checkout.

The torch.compile routes in `compile_swap` are model-independent: route A wraps
every attention layer's implementation, whatever the backend, and route B patches
vLLM's `RMSNorm`. Only `--cold-attn-scale` assumes the FlashAttention backend.
The example candidates in `examples/` also work on any model that uses vLLM's
`RMSNorm` and a `layers` decoder stack.

### 4. Check the configurations nobody has tested

These are where the prototype is most likely to break, and are worth trying
first:

| Configuration | What could break | How to check |
| --- | --- | --- |
| B200, B300, GB300 | FlashInfer JIT and fused all-reduce on new hardware; graph re-record | `code_swap` with `--cases ranks`; `mtp_rerecord` if you use MTP |
| DeepEP or pplx all-to-all | The two-phase commit and re-record across EP ranks | `code_swap --cases ranks --partial` with your EP settings |
| MLA attention (DeepSeek, Kimi) | Graph re-record; route A's attention wrapper | `code_swap --cases ranks`; `compile_swap --route A` |
| DeepSeek MTP | Draft-model graphs after a re-record | `mtp_rerecord --nspec 1` and `--nspec 2` |
| More than one node | Never run: the coordinator, candidate files and hit counters have only been used within one host | `code_swap --cases ranks` across nodes |
| Candidate tier on your model | `truncate.py` has only been used on Qwen3 and Nemotron configs | Truncate, start a `fast` tier, submit `noop.py` |

## What to send back

Each driver run writes one directory, `$LIVE_ENGINE_RECONFIG_RUNS_DIR/<driver>/<name>/`:

| File | Contents |
| --- | --- |
| `result.json` | The measurements, the arguments, the git commit, and a snapshot of the host at launch (load, other users' GPU processes) |
| `cmd.json`, `env.txt` | The exact server command and environment |
| `server.log` (or `eng_*.log`, `daemon_*.log`) | The engine's own logs |
| `cases/` | One record per case and repetition (`code_swap`, `perf_gate`) |
| `stacks.txt`, `watchdog.json` | Only after a hang: `py-spy` stacks of every process, and the outcome |

To share results, send the run directories without the caches, plus the tables:

```bash
tar czf experiment_runs.tgz --exclude='.cache*' --exclude=mods -C "$LIVE_ENGINE_RECONFIG_RUNS_DIR" .
python -m live_engine_reconfig.experiments.summarize code_swap '*' > tables.md
```

For a failure, the run directory is usually enough. Also include the output of
`nvidia-smi`, `pip list | grep -E 'vllm|torch|flashinfer'`, and, for an endpoint
failure, `GET /v1/admin/engine` from the server that failed: it holds the
per-core state and the history of changes.
