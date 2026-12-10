#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Finetune the context-aware reranker.
#
# The trainer and the recipe both live in NeMo AutoModel, not here. This repo supplies the
# DATA and this launcher; it deliberately keeps no copy of the recipe, because a duplicated
# yaml silently drifts from the upstream one and then nobody knows which is authoritative.
#
#   git clone https://github.com/NVIDIA-NeMo/Automodel.git
#   export ACAR_AUTOMODEL=/path/to/Automodel
#   training/scripts/run_training.sh                 # uses the mix from dataset/
#   training/scripts/run_training.sh --sample        # uses the 15-row synthetic fixture
#
# The reranker recipe merged into NVIDIA-NeMo/Automodel main in PR #3786 (commit 03429168);
# use main directly (only older checkouts pre-merge fail with "recipe not found").
#
# The recipe's own data_dir_list is a placeholder pointing at the AgentIR release. Rather
# than editing the upstream file, both dataset blocks are overridden on the command line, so
# the checkout stays pristine and the run is reproducible from this repo alone.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAINING="$(dirname "$HERE")"
REPO="$(dirname "$TRAINING")"

USE_SAMPLE=0
[ "${1:-}" = "--sample" ] && { USE_SAMPLE=1; shift; }

: "${ACAR_AUTOMODEL:?set ACAR_AUTOMODEL to a NeMo AutoModel checkout}"
[ -d "$ACAR_AUTOMODEL/nemo_automodel" ] || {
    echo "ACAR_AUTOMODEL=$ACAR_AUTOMODEL does not look like an AutoModel checkout"; exit 1; }

RECIPE="${ACAR_RECIPE:-$ACAR_AUTOMODEL/examples/retrieval/cross_encoder/qwen3_4b_reranker_agentir.yaml}"
[ -f "$RECIPE" ] || { echo "recipe not found: $RECIPE
  the reranker recipe ships with AutoModel; if it is missing, the checkout predates PR 3786"; exit 1; }

# Where the data comes from: the mix dataset/ produces, or the committed smoke sample.
if [ "$USE_SAMPLE" = 1 ]; then
    DATA="$TRAINING/data/sample_mix.jsonl"
else
    DATA="${ACAR_DATA_FILE:-$(PYTHONPATH="$REPO/dataset/src" python3 -c 'from acar_dataset import paths; print(paths.DATA / "mix.jsonl")')}"
fi
[ -f "$DATA" ] || { echo "training data not found: $DATA
  build it with dataset/scripts/make_mix.sh (see dataset/README.md),
  or pass --sample to smoke-test against the 15-row synthetic fixture"; exit 1; }
ROWS=$(wc -l < "$DATA")

PY="${ACAR_PY:-$ACAR_AUTOMODEL/.venv/bin/python}"
[ -x "$PY" ] || { echo "no interpreter at $PY (set ACAR_PY)"; exit 1; }
NPROC="${ACAR_NPROC:-8}"

for env_file in "${ACAR_ENV:-}" "$ACAR_AUTOMODEL/.env"; do
    [ -n "$env_file" ] && [ -f "$env_file" ] && { set -a; . "$env_file"; set +a; break; }
done
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

cd "$ACAR_AUTOMODEL"
echo "[launcher] code   : $ACAR_AUTOMODEL ($(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?') @ $(git rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "[launcher] recipe : $RECIPE"
echo "[launcher] data   : $DATA ($ROWS rows)"
[ "$ROWS" -lt 320 ] && echo "[launcher] NOTE   : fewer than 10 steps at global_batch_size 32 -- a smoke, not a training run"

# Both blocks: the recipe carves validation out of the same file via validation_fraction.
exec "$PY" -m nemo_automodel.cli.app "$RECIPE" --nproc-per-node "$NPROC" \
    "--dataset.data_dir_list=$DATA" \
    "--validation_dataset.data_dir_list=$DATA" "$@"
