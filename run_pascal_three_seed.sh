#!/usr/bin/env bash
set -Eeuo pipefail

# The dataset is intentionally expected at a mounted/virtual location. This
# script has no download step and will fail clearly if the path is unavailable.
VIRTUAL_DATA_ROOT=/datasets/PASCAL-Context
DATA_ROOT=${1:-$VIRTUAL_DATA_ROOT}
OUTPUT_ROOT=${2:-./runs_pascal_context_three_seed_100ep}

if [ ! -d "$DATA_ROOT" ]; then
  echo "PASCAL-Context root is unavailable: $DATA_ROOT" >&2
  echo "Mount the existing benchmark data there or pass another pre-existing path." >&2
  echo "No dataset download or local data creation was attempted." >&2
  exit 2
fi

exec env \
  DATASET=pascal_context \
  bash "$(dirname "$0")/run_nvidia_three_seed.sh" \
  "$DATA_ROOT" "$OUTPUT_ROOT"
