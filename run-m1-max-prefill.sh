#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

# Keep only the minimal decode cache so Metal has maximum bandwidth for
# layer-major prefill. Use run-m1-max.sh for normal generation workloads.
export DS4_METAL_ENABLE_STREAMING_PREFILL_LAYER_PAGEIN=1
export DS4_METAL_STREAMING_PREFILL_LAYER_PREPARE_THREADS=8
export DS4_METAL_STREAMING_PREFILL_LAYER_PREPARE_AHEAD=2

exec "$ROOT/ds4" \
    -m "$ROOT/ds4flash.gguf" \
    --ssd-streaming \
    --ssd-streaming-cache-experts 1 \
    --prefill-chunk 8192 \
    --nothink \
    "$@"
