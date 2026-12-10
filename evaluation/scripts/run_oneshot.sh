#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Step 2a — one-shot retrieval: retrieve top-k once, optionally rerank, score.
#
#   evaluation/scripts/run_oneshot.sh bright/pony bm25 off
#   evaluation/scripts/run_oneshot.sh bright/pony nemotron_embed_8b finetuned_ctxboth
#
# Arguments are keys into configs/example.yaml, not model ids, so an arm is described in
# one place and the command line stays short.
#
# The non-agentic baseline: one query in, one ranked list out. There is no agent, so there is
# no reasoning trace or originating question and context_mode is necessarily `none`.
#
# This measures the selected checkpoint's ranking without context conditioning.
# See ../README.md for reported research results, their setup, and per-dataset exceptions.
#
# Nor is it the cheap path -- a dense retriever encodes every query and the reranker scores
# rerank_depth passages per query, both on GPU. Only bm25 + no reranker runs on CPU.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/common.sh"

DATASET="${1:?usage: run_oneshot.sh <dataset> [retriever-key] [reranker-key]}"
RETRIEVER="${2:-bm25}"
RERANKER="${3:-off}"
CONFIG="${ACAR_EVAL_CONFIG:-$(dirname "$HERE")/configs/example.yaml}"
OUT_ROOT="${ACAR_EVAL_OUT:-$(dirname "$HERE")/results}"

SAFE_DATASET="${DATASET//\//_}"
LABEL="oneshot__${SAFE_DATASET}__${RETRIEVER}__${RERANKER}"
OUT="$OUT_ROOT/$LABEL"
mkdir -p "$OUT"

# Captured then eval'd, not `eval "$(...)"`: command substitution inside eval discards the
# exit status, so an unknown key would print its real error and then die further down
# with a confusing unbound-variable message.
CFG_VARS="$("$RB_PY" - "$CONFIG" "$RETRIEVER" "$RERANKER" <<'EOF'
import json, shlex, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
if cfg.get("schema_version") != 1:
    raise SystemExit(f"unsupported schema_version {cfg.get('schema_version')!r}; this script speaks 1")
# `is None`, not truthiness: an arm defined as an empty mapping is a config error worth
# reporting as such, not an unknown key.
r = cfg["retrievers"].get(sys.argv[2])
if r is None:
    raise SystemExit(f"unknown retriever {sys.argv[2]!r}; have {sorted(cfg['retrievers'])}")
k = cfg["rerankers"].get(sys.argv[3])
if k is None:
    raise SystemExit(f"unknown reranker {sys.argv[3]!r}; have {sorted(cfg['rerankers'])}")
e = cfg["evaluation"]
out = {
    "BACKEND": r["backend"], "RDEVICE": r.get("device", "cuda:0"),
    "RLABEL": r.get("label") or sys.argv[2], "KLABEL": k.get("label") or sys.argv[3],
    "RARGS": json.dumps(r.get("pipeline_args", {}), sort_keys=True),
    "K_ENABLED": "1" if k.get("enabled") else "",
    "K_BACKEND": k.get("backend") or "", "K_DEVICE": k.get("device") or "",
    "K_ARGS": json.dumps(k.get("args", {}), sort_keys=True),
    "TOP_K": str(e["top_k"]), "RERANK_DEPTH": str(e["rerank_depth"]),
    "SPLIT": e["split"], "LANGUAGE": e["language"],
    "ADAPTER": e["backend_adapter"], "ANN": e["ann_backend"], "SEED": str(e["seed"]),
}
for key, value in out.items():
    print(f"{key}={shlex.quote(str(value))}")
EOF
)" || exit 1
eval "$CFG_VARS"

CMD=(evaluate dense-retrieval
    --dataset-name "$DATASET" --backend "$BACKEND"
    --split "$SPLIT" --language "$LANGUAGE"
    --top-k "$TOP_K" --seed "$SEED"
    --pipeline-args "$RARGS" --retriever-device "$RDEVICE"
    --backend-adapter "$ADAPTER" --ann-backend "$ANN"
    --output-file "$OUT/results.json"
    --trace-run-name "$LABEL" --traces-dir "$OUT/traces"
    --trec-output)

# --num-queries samples a subset; leave it unset for a full run. A fixed --seed makes the
# sample reproducible, so two arms compared at the same N see the same queries.
[ -n "${NUM_QUERIES:-}" ] && CMD+=(--num-queries "$NUM_QUERIES")

# `evaluate dense-retrieval` has NO context or instruction parameters -- no
# --reranker-context-mode, no --reranker-context-instruction. The reranker always gets the
# stock Instruct line and a bare {query} body. So a `context_mode:` or `instruction:` key on
# a reranker in the config is inert here; it is read only by run_agentic.sh.
if [ -n "$K_ENABLED" ]; then
    CMD+=(--reranker-backend "$K_BACKEND" --rerank-depth "$RERANK_DEPTH"
          --reranker-device "$K_DEVICE" --reranker-args "$K_ARGS")
fi

echo "[oneshot] $LABEL"
echo "[oneshot] $RLABEL | reranker: $KLABEL"
echo "[oneshot] out -> $OUT"
rb "${CMD[@]}"

echo; echo "[oneshot] metrics"
rb_report "$OUT/results.json"
