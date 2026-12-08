#!/usr/bin/env bash
# Run training and, if it dies (e.g. CUDA out of memory on a 12 GB card), resume from the newest checkpoint.
# usage: training/run_with_retries.sh <train_lora.py args...>   (--resume is always added; with no checkpoint it just starts fresh)
cd "$(dirname "$0")/.." || exit 1
export USE_HUB_KERNELS=0 PYTHONIOENCODING=utf-8 PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.6
PY=".venv-train/Scripts/python"; [ -x "$PY" ] || PY=python
for attempt in $(seq 1 40); do
  extra="--resume"  # no checkpoint yet means a fresh start
  echo "=== attempt $attempt $(date +%T) ===" >&2
  "$PY" training/train_lora.py "$@" $extra && exit 0
  sleep 10
done
exit 1
