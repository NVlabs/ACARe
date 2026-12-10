#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Step 2b — agentic retrieval: an LLM agent issues its own sub-queries, retrieving and
# reranking repeatedly until it settles on a final ranked list.
#
#   evaluation/scripts/run_agentic.sh bright/pony bm25 off
#   evaluation/scripts/run_agentic.sh bright/pony nemotron_embed_8b finetuned_ctxboth
#
# Only here does a sub-query have a reasoning trace and an originating question attached,
# which is what `context_mode` feeds to the reranker -- so this is the only path on which
# context conditioning can contribute. Run both paths to compare the selected checkpoint;
# see ../README.md for reported research results and their scope.
#
# Needs an LLM endpoint. The agent is many sequential LLM calls per query, so wall clock is
# dominated by the endpoint, not the GPU.
#
# CREDENTIALS: the CLI path reads the key from OPENAI_API_KEY and offers no flag to change
# that -- the default `os.environ/OPENAI_API_KEY` is baked into the pipeline, whatever the
# provider. So an NVIDIA NIM model still reads OPENAI_API_KEY, and a run with only
# NVIDIA_API_KEY set dies with KeyError: 'OPENAI_API_KEY' after the agent has started.
# Aliased below rather than left as a trap.
#
# ENDPOINT: same story for the base URL, read from OPENAI_BASE_URL. Leave it unset and the
# provider is called with base_url=None, which fails preflight with a bare
# "404 page not found" that looks like a bad model name rather than a missing endpoint.
# Set ACAR_LLM_BASE_URL (or OPENAI_BASE_URL) to your provider, e.g.
#   export ACAR_LLM_BASE_URL=https://your-endpoint.example/v1
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/common.sh"

DATASET="${1:?usage: run_agentic.sh <dataset> [retriever-key] [reranker-key]}"
RETRIEVER="${2:-bm25}"
RERANKER="${3:-off}"
CONFIG="${ACAR_EVAL_CONFIG:-$(dirname "$HERE")/configs/example.yaml}"
OUT_ROOT="${ACAR_EVAL_OUT:-$(dirname "$HERE")/results}"

if [ -z "${OPENAI_API_KEY:-}" ] && [ -n "${NVIDIA_API_KEY:-}" ]; then
    export OPENAI_API_KEY="$NVIDIA_API_KEY"
fi
[ -n "${OPENAI_API_KEY:-}" ] || {
    echo "no LLM credentials: set OPENAI_API_KEY (or NVIDIA_API_KEY, which is aliased to it)" >&2
    exit 1; }
[ -n "${ACAR_LLM_BASE_URL:-}" ] && export OPENAI_BASE_URL="$ACAR_LLM_BASE_URL"
[ -n "${OPENAI_BASE_URL:-}" ] || {
    echo "no LLM endpoint: set ACAR_LLM_BASE_URL (or OPENAI_BASE_URL), e.g." >&2
    echo "  export ACAR_LLM_BASE_URL=https://your-endpoint.example/v1" >&2
    exit 1; }

SAFE_DATASET="${DATASET//\//_}"
LABEL="agentic__${SAFE_DATASET}__${RETRIEVER}__${RERANKER}"
OUT="$OUT_ROOT/$LABEL"
mkdir -p "$OUT"

# Captured then eval'd, not `eval "$(...)"`: command substitution inside eval discards the
# exit status, so an unknown key would print its real error and then die further down
# with a confusing unbound-variable message.
CFG_VARS="$(ACAR_DATASET="$DATASET" "$RB_PY" - "$CONFIG" "$RETRIEVER" "$RERANKER" <<'EOF'
import json, os, shlex, sys, yaml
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
e, a = cfg["evaluation"], cfg["agent"]
if not isinstance(a.get("llm_model"), str) or not a["llm_model"].strip():
    raise SystemExit("set agent.llm_model in your evaluation config to your endpoint's LiteLLM model ID")
out = {
    "BACKEND": r["backend"], "RDEVICE": r.get("device", "cuda:0"),
    "RLABEL": r.get("label") or sys.argv[2], "KLABEL": k.get("label") or sys.argv[3],
    "RARGS": json.dumps(r.get("pipeline_args", {}), sort_keys=True),
    "R_CTX": r.get("context_mode", "none"),
    "K_ENABLED": "1" if k.get("enabled") else "",
    "K_BACKEND": k.get("backend") or "", "K_DEVICE": k.get("device") or "",
    "K_ARGS": json.dumps(k.get("args", {}), sort_keys=True),
    "K_CTX": k.get("context_mode", "none"),
    "K_INSTR": k.get("instruction") or "",
    "SPLIT": e["split"], "LANGUAGE": e["language"], "SEED": str(e["seed"]),
    "ADAPTER": e["backend_adapter"], "ANN": e["ann_backend"],
    "RERANK_DEPTH": str(e["rerank_depth"]),
    "LLM": a["llm_model"], "EFFORT": a["reasoning_effort"],
    "CONCURRENT": str(a["num_concurrent"]),
    "TARGET_TOP_K": str(a["target_top_k"]), "RETRIEVER_TOP_K": str(a["retriever_top_k"]),
    "NO_THINK": "1" if a.get("disable_think") else "",
}
# Per-dataset overrides: exact dataset name first, then the group prefix before '/', so
# `bright/pony` picks up a `bright:` entry.
ds_all = cfg.get("datasets") or {}
name = os.environ.get("ACAR_DATASET", "")
ds = ds_all.get(name) or ds_all.get(name.split("/")[0]) or {}
mpt = ds.get("max_passage_tokens", a.get("max_passage_tokens"))
out["MAX_PASSAGE_TOKENS"] = "" if mpt is None else str(mpt)
for key, value in out.items():
    print(f"{key}={shlex.quote(str(value))}")
EOF
)" || exit 1
eval "$CFG_VARS"

CMD=(evaluate agentic-retrieval
    --dataset-name "$DATASET" --backend "$BACKEND"
    --split "$SPLIT" --language "$LANGUAGE" --seed "$SEED"
    --llm-model "$LLM" --reasoning-effort "$EFFORT" --num-concurrent "$CONCURRENT"
    --target-top-k "$TARGET_TOP_K" --retriever-top-k "$RETRIEVER_TOP_K"
    --pipeline-args "$RARGS" --retriever-device "$RDEVICE"
    --backend-adapter "$ADAPTER" --ann-backend "$ANN"
    --retriever-context-mode "$R_CTX" --reranker-context-mode "$K_CTX"
    --output-file "$OUT/results.json"
    --trace-run-name "$LABEL" --traces-dir "$OUT/traces"
    --trec-output)

[ -n "$NO_THINK" ] && CMD+=(--disable-think) || CMD+=(--enable-think)
[ -n "${NUM_QUERIES:-}" ] && CMD+=(--num-queries "$NUM_QUERIES")

# How much of each passage the agent sees. Unset means whole passages, which is right for
# BRIGHT and TRQA but not for BrowseComp-Plus, whose docs are scraped web pages -- see the
# datasets: block in the config.
[ -n "$MAX_PASSAGE_TOKENS" ] && CMD+=(--max-passage-tokens "$MAX_PASSAGE_TOKENS")

# BM25 is a keyword backend: the agent gets a keyword-search tool wired to it. Dense
# backends must disable that tool explicitly, or the agent is offered a search it cannot run.
if [ "$BACKEND" = "bm25" ]; then
    CMD+=(--enable-keyword-search --keyword-search-args "$RARGS")
else
    CMD+=(--disable-keyword-search)
fi

# retrieval-bench already picks a default Instruct line per context_mode, and those
# defaults are what the model was trained with. Only override it if you also override
# the body template -- the Instruct line must describe the fields actually in the body.
if [ -n "$K_ENABLED" ]; then
    [ -n "$K_INSTR" ] && CMD+=(--reranker-context-instruction "$K_INSTR")
    CMD+=(--reranker-backend "$K_BACKEND" --rerank-depth "$RERANK_DEPTH"
          --reranker-device "$K_DEVICE" --reranker-args "$K_ARGS")
fi

echo "[agentic] $LABEL"
echo "[agentic] $RLABEL | reranker: $KLABEL"
echo "[agentic] agent $LLM | retriever ctx=$R_CTX | reranker ctx=$K_CTX"
echo "[agentic] out -> $OUT"
rb "${CMD[@]}"

echo; echo "[agentic] metrics"
rb_report "$OUT/results.json"
