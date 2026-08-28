#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

export DS4_METAL_ENABLE_STREAMING_PREFILL_CACHE_SEED=1
export DS4_METAL_STREAMING_PREFILL_CACHE_SEED_K=8
export DS4_METAL_ENABLE_STREAMING_EXPERT_PER_LAYER_QUOTA=1
export DS4_METAL_ENABLE_STREAMING_EXPERT_QUOTA_BORROW=1
export DS4_METAL_DISABLE_STREAMING_EXPERT_HOTLIST=1
export DS4_METAL_STREAMING_EXPERT_PREAD_THREADS=18

exec "$ROOT/ds4" \
    -m "$ROOT/ds4flash.gguf" \
    --ssd-streaming \
    --ssd-streaming-cache-experts 28GB \
    --nothink \
    "$@"
