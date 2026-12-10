#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# SMOKE: one WebShaper question, end to end, through AgentIR's real agent stack.
#
# What this proves, and why each piece is the real one:
#   * FaissSearcher over the REAL Nemotron-3-Embed index and the REAL 6.4GB corpus, so
#     retrieval behaviour and the memory profile are the production ones.
#   * Tongyi-DeepResearch served locally and driven under its NATIVE <tool_call> protocol
#     via MultiTurnReactAgent + SearchToolHandler. Under a generic ReAct scaffold the model
#     fabricates its own tool responses, so "did the agent really call the retriever" is the
#     question this run exists to answer.
#   * The oracle reranker, in one of two modes:
#       default        a STUB on CPU returning the identity permutation. Every bring-up
#                      failure so far has been client-side and none needed a real reranker,
#                      so this exercises the whole path without a second 8-GPU allocation.
#                      Trajectories from a stub run verify plumbing ONLY -- never train on them.
#       ORACLE_RDV=dir the REAL model, served by scripts/serve_oracle.sh as a SEPARATE job
#                      that publishes its endpoint into that rendezvous directory. Use this
#                      to validate the oracle prompt and the served-endpoint plumbing, which
#                      the stub cannot.
#
# GPU layout: Tongyi on GPUs 0-1, retriever on GPU 2. Tongyi needs TP=2 not because the
# weights demand it but because of CONTEXT: AgentIR's MultiTurnReactAgent asks for
# max_tokens=10000 per call and truncates its history at 108k tokens, so the engine has to be
# served at --max-model-len 131072. The KV cache for that does not fit alongside a 30B-A3B
# MoE on one 80GB card -- a single-GPU 32k engine rejects the agent's very first call with
#   'max_tokens' is too large: 10000 ... request has 23538 input tokens
# These are the values production served with.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd -- "$SCRIPT_DIR/../.." && pwd)
# .env is shell configuration: its assignments override inherited variables.
if [ -f "$REPO/.env" ]; then
    set -a
    source "$REPO/.env"
    set +a
fi
DATA_ROOT="${ACAR_DATA:-$REPO/dataset/data}"
INPUT_ROOT="${ACAR_INPUTS:-$REPO/dataset/inputs}"
FORK="${ACAR_AGENTIR:-${FORK:-$REPO/external/AgentIR}}"
PKG="$REPO/dataset/src"
OUT="${ACAR_SMOKE_OUT:-${OUT:-$DATA_ROOT/smoke_acar_rollout}}"

PY="${ACAR_PY:-python3}"
SERVE_PY="${ACAR_SERVE_PY:-${SERVE_PY:-$PY}}"
# The original research environment used vLLM 0.11.0 with Transformers 4.57.6.
# Its notes record that vLLM 0.11.0 failed with Transformers 5.14.1 because that
# version removed Tokenizer.all_special_tokens_extended, which vLLM called while
# caching the tokenizer. They also record that an environment with FlashInfer
# attempted to compile sampling kernels and required nvcc. Keep the serving
# environment explicit through ACAR_SERVE_PY until these constraints are retested.

export PYTHONPATH="$FORK:$PKG:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# Keep both caches under the run-specific output: vLLM's compile cache defaults to a shared
# ~/.cache/vllm while the inductor artifacts it points at default to node-local /tmp, so an
# entry written on one node cannot resolve on another and startup fails.
export VLLM_CACHE_ROOT="$OUT/vllm_cache" TORCHINDUCTOR_CACHE_DIR="$OUT/inductor_cache"
# High-core-count nodes: cap the BLAS pools or FAISS CPU search can trip the OpenBLAS
# region-table limit and segfault (an allocator limit, not a shortage of RAM).
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16
export LOCAL_VLLM_KEY="${ACAR_VLLM_API_KEY:-local}"

TRIPLETS="${ACAR_TRIPLETS:-$DATA_ROOT/webshaper_triplets.jsonl}"
INDEX="${ACAR_INDEX:-$INPUT_ROOT/faiss_nemotron3_embed_8b/index.*.pkl}"
CORPUS="${ACAR_CORPUS:-$INPUT_ROOT/agentir-corpus.jsonl}"
RETRIEVER="${ACAR_RETRIEVER_MODEL:-nvidia/Nemotron-3-Embed-8B-BF16}"
AGENT_MODEL="${ACAR_AGENT_MODEL:-Alibaba-NLP/Tongyi-DeepResearch-30B-A3B}"
AGENT_PORT=${ACAR_AGENT_PORT:-8200}
STUB_PORT=${ACAR_STUB_PORT:-8300}
AGENT_REVISION_ARGS=()
if [ -n "${ACAR_AGENT_REVISION:-}" ]; then
    AGENT_REVISION_ARGS+=(--revision "$ACAR_AGENT_REVISION")
fi
if [ "${ACAR_TRUST_REMOTE_CODE:-0}" = "1" ]; then
    [[ "${ACAR_AGENT_REVISION:-}" =~ ^[0-9a-fA-F]{40}$ ]] || {
        echo "ACAR_TRUST_REMOTE_CODE=1 requires ACAR_AGENT_REVISION to be a full commit SHA" >&2; exit 1;
    }
    AGENT_REVISION_ARGS+=(--trust-remote-code)
fi

[ ! -e "$OUT" ] || { echo "output exists; set ACAR_SMOKE_OUT to a new path: $OUT" >&2; exit 1; }
mkdir -p "$OUT"
echo "[smoke] out -> $OUT"; nvidia-smi --query-gpu=index,memory.total --format=csv,noheader

echo; echo "===== preflight ====="
[ -s "$TRIPLETS" ] || { echo "  missing triplets"; exit 1; }
compgen -G "$INDEX" >/dev/null || { echo "  missing index"; exit 1; }
[ -f "$CORPUS" ] || { echo "  missing corpus"; exit 1; }
head -n 1 "$TRIPLETS" > "$OUT/one_question.jsonl"
"$PY" - "$OUT/one_question.jsonl" <<'EOF'
import json, sys
with open(sys.argv[1]) as f:
    r = json.load(f)
print("  question:", r["question"][:100])
print("  answer:", r["answer"])
print("  gold docids:", len(r.get("global_positive_docids") or []))
EOF
echo "  AgentIR checkout: $FORK"
"$PY" -m acar_dataset.rollout.agentir_preflight

echo; echo "===== serve Tongyi (GPUs 0-1, TP=2, 131072 ctx) ====="
# Unset VLLM_API_KEY for the loopback server so an inherited key does not break
# the unauthenticated /v1/models readiness probe.
(
    unset VLLM_API_KEY
    CUDA_VISIBLE_DEVICES="${ACAR_AGENT_GPUS:-0,1}" "$SERVE_PY" -m vllm.entrypoints.openai.api_server \
        --model "$AGENT_MODEL" --served-model-name "$AGENT_MODEL" \
        --tensor-parallel-size "${ACAR_AGENT_TP:-2}" --gpu-memory-utilization 0.90 \
        --max-model-len "${ACAR_AGENT_CTX:-131072}" --enforce-eager "${AGENT_REVISION_ARGS[@]}" \
        --host 127.0.0.1 --port "$AGENT_PORT"
) > "$OUT/tongyi.log" 2>&1 &
TONGYI_PID=$!
CURL_AUTH_CFG=""
trap 'rm -f "${CURL_AUTH_CFG:-}"; kill $TONGYI_PID ${STUB_PID:-} 2>/dev/null || true' EXIT

ORACLE_CURL_AUTH=()
if [ -n "${ACAR_VLLM_API_KEY:-}" ]; then
    CURL_AUTH_CFG="$OUT/curl_auth.cfg"
    _esc_key=${ACAR_VLLM_API_KEY//\\/\\\\}
    _esc_key=${_esc_key//\"/\\\"}
    rm -f "$CURL_AUTH_CFG"
    (
        umask 077
        printf 'header = "Authorization: Bearer %s"\n' "$_esc_key" > "$CURL_AUTH_CFG"
    )
    chmod 600 "$CURL_AUTH_CFG"
    ORACLE_CURL_AUTH=(-K "$CURL_AUTH_CFG")
fi

if [ -n "${ORACLE_RDV:-}" ]; then
    # The oracle is a separate job. Heartbeat files on shared storage provide liveness in
    # both directions without relying on scheduler tools on compute nodes.
    mkdir -p "$ORACLE_RDV"
    echo "${SLURM_JOB_ID:-}" > "$ORACLE_RDV/agent.jobid"
    ( while true; do touch "$ORACLE_RDV/agent.heartbeat"; sleep 30; done ) &
    HEARTBEAT_PID=$!
    # STOP releases the oracle's 8 GPUs the moment this side finishes, however it finishes.
    trap 'rm -f "${CURL_AUTH_CFG:-}"; kill $TONGYI_PID ${STUB_PID:-} ${HEARTBEAT_PID:-} 2>/dev/null || true; touch "$ORACLE_RDV/STOP"' EXIT
    echo "===== waiting for the real oracle endpoint ====="
    for i in $(seq 1 360); do
        if [ -f "$ORACLE_RDV/glm46.endpoint" ] && \
           curl -sf "${ORACLE_CURL_AUTH[@]}" "$(cat "$ORACLE_RDV/glm46.endpoint")/models" >/dev/null 2>&1; then break; fi
        if [ -f "$ORACLE_RDV/oracle.heartbeat" ]; then
            AGE=$(( $(date +%s) - $(stat -c %Y "$ORACLE_RDV/oracle.heartbeat" 2>/dev/null || date +%s) ))
            [ "$AGE" -gt "${STALE_SECS:-300}" ] && { echo "  oracle heartbeat stale (${AGE}s)"; exit 1; }
        fi
        sleep 10
    done
    [ -f "$ORACLE_RDV/glm46.endpoint" ] || { echo "  oracle endpoint never appeared"; exit 1; }
    RERANK_URL=$(cat "$ORACLE_RDV/glm46.endpoint")
    curl -sf "${ORACLE_CURL_AUTH[@]}" "$RERANK_URL/models" >/dev/null || { echo "  oracle unreachable: $RERANK_URL"; exit 1; }
    RERANK_MODEL="${ORACLE_SERVED_NAME:-glm-4.6}"
    echo "  real oracle at $RERANK_URL (model $RERANK_MODEL)"
else
    echo "===== stub oracle reranker (CPU) ====="
    "$PY" "$REPO/dataset/scripts/stub_reranker.py" "$STUB_PORT" \
        > "$OUT/stub_reranker.log" 2>&1 &
    STUB_PID=$!
    RERANK_URL="http://localhost:$STUB_PORT/v1"
    RERANK_MODEL=stub
fi

for i in $(seq 1 120); do
    curl -sf "http://localhost:$AGENT_PORT/v1/models" >/dev/null 2>&1 && { echo "  tongyi UP after ~$((i*10))s"; break; }
    kill -0 $TONGYI_PID 2>/dev/null || { echo "  tongyi DIED -- tail:"; tail -25 "$OUT/tongyi.log"; exit 1; }
    sleep 10
done
[ -n "${ORACLE_RDV:-}" ] || curl -sf "http://localhost:$STUB_PORT/v1/models" >/dev/null || { echo "  stub reranker down"; exit 1; }

echo; echo "===== rollout: 1 question (retriever on GPU 2) ====="
cd "$REPO"
CUDA_VISIBLE_DEVICES="${ACAR_RETRIEVER_GPUS:-2}" "$PY" -m acar_dataset.rollout.agent_rollout \
    --triplets "$OUT/one_question.jsonl" \
    --output-dir "$OUT/trajectories" \
    --index-path "$INDEX" \
    --corpus "$CORPUS" \
    --retriever-model "$RETRIEVER" \
    --retriever-pooling mean \
    --retriever-task-prefix 'query: ' \
    --retriever-max-length 8192 \
    --reranker-url "$RERANK_URL" \
    --reranker-model "$RERANK_MODEL" \
    --reranker-api-var LOCAL_VLLM_KEY \
    --prompt-template rank_gpt_oracle \
    --agent-model "$AGENT_MODEL" \
    --agent-port "$AGENT_PORT" \
    --k 50 --reranker-top 5 --snippet-max-tokens 512 \
    --limit 1 --concurrency 1 --log-level INFO

echo; echo "===== verdict ====="
"$PY" - "$OUT/trajectories" <<'EOF'
import glob, json, sys
files = glob.glob(f"{sys.argv[1]}/*.json")
if not files:
    print("  FAIL: no trajectory written"); raise SystemExit(1)
t = json.load(open(files[0]))
turns = t.get("turns") or []
searched = [x for x in turns if x.get("sub_query")]
print(f"  trajectory: {files[0].split('/')[-1]}")
print(f"  termination: {t.get('termination')}")
print(f"  turns: {len(turns)}   with a real sub-query: {len(searched)}")
if turns:
    x = turns[0]
    print(f"  turn0 sub_query: {str(x.get('sub_query'))[:80]}")
    print(f"  turn0 retrieved/pre_rerank/reranked: "
          f"{len(x.get('retrieved_docids') or [])}/{len(x.get('pre_rerank_docids') or [])}/"
          f"{len(x.get('reranked_docids') or [])}")
print(f"  prediction: {str(t.get('prediction'))[:120]}")
ok = bool(searched) and any((x.get('reranked_docids') or []) for x in turns)
print("\n  SMOKE PASSED" if ok else "\n  SMOKE FAILED: agent never issued a retrieved+reranked search")
raise SystemExit(0 if ok else 1)
EOF
