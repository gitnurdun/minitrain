#!/usr/bin/env bash
# Run from the project directory with exactly two visible CUDA devices.
set -euo pipefail

python_bin=${PYTHON_BIN:-python}
data=${1:-data/gutenberg}
run=${2:-runs/gutenberg-ddp}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONDONTWRITEBYTECODE=1

updates_per_epoch=$("$python_bin" -c 'import json, sys; count = json.load(open(sys.argv[1]))["splits"]["train"]["tokens"]; print((count - 1) // (64 * 256))' "$data/manifest.json")
if (( updates_per_epoch < 2 )); then
    echo 'The training split is too small for the Gutenberg preset.' >&2
    exit 1
fi
steps=$((8 * updates_per_epoch))
warmup=$((steps / 20))

exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=2 --max-restarts=1 -m minitrain.train \
    --data "$data" --output "$run" --parallel ddp --precision fp16 --resume auto \
    --steps "$steps" --warmup "$warmup" --wall-minutes 75 \
    --eval-every "$updates_per_epoch" --checkpoint-every "$updates_per_epoch"
