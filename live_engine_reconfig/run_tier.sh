#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Supervise one live-engine-reconfig tier: restart it whenever it crashes or hangs.
#
#   CUDA_VISIBLE_DEVICES=0 live_engine_reconfig/run_tier.sh fast --model ~/ckpts/qwen3-0.6b-L8
#   CUDA_VISIBLE_DEVICES=1 live_engine_reconfig/run_tier.sh slow --model Qwen/Qwen3-0.6B
#
# Stop cleanly with: touch ~/live_engine_reconfig_runs/<tier>/STOP
set -u
tier="$1"; shift
repo="$(cd "$(dirname "$0")/.." && pwd)"
root="${LIVE_ENGINE_RECONFIG_ROOT:-$HOME/live_engine_reconfig_runs}"
mkdir -p "$root/$tier"
rm -f "$root/$tier/STOP"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export LIVE_ENGINE_RECONFIG_MOD_DIR="${LIVE_ENGINE_RECONFIG_MOD_DIR:-$root/$tier/mods}"
# Kernel binaries are reused across candidates; keep every JIT cache writable and
# shared between tiers. The HF cache is only read (models are pre-fetched).
cache="$root/cache"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_MODULES_CACHE="$cache/hf_modules"
export XDG_CACHE_HOME="$cache"
export VLLM_CACHE_ROOT="$cache/vllm"
export TRITON_CACHE_DIR="$cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export FLASHINFER_WORKSPACE_BASE="$cache/flashinfer_base"
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"

while true; do
  echo "[run_tier:$tier] $(date) starting engine" | tee -a "$root/$tier/engine.log"
  # Own process group so a crash cannot leave orphaned workers holding the GPU.
  setsid "$repo/.venv/bin/python" -m live_engine_reconfig.engine --tier "$tier" \
    --queue-dir "$root" "$@" >>"$root/$tier/engine.log" 2>&1 &
  pid=$!
  wait "$pid"
  code=$?
  kill -9 -- "-$pid" 2>/dev/null
  sleep 2
  echo "[run_tier:$tier] $(date) engine exited with $code" | tee -a "$root/$tier/engine.log"
  if [[ -e "$root/$tier/STOP" ]]; then
    break
  fi
  sleep 3
done
