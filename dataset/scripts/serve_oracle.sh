#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Serve GLM-4.6-FP8 as a long-lived OpenAI-compatible endpoint for OTHER jobs to use:
# the AgentIR oracle reranker (--reranker-model-url) and the answer judge.
#
# Usage: dataset/scripts/serve_oracle.sh <rendezvous_dir>
#
# WHY A RENDEZVOUS FILE: GLM-4.6-FP8 needs a whole 8-GPU node (337GB of weights at TP=8),
# so it cannot share a node with the Tongyi agent. The client therefore has to reach it
# across the network, and SLURM does not tell the client which node it landed on. This
# writes "http://<host>:<port>/v1" to <rendezvous_dir>/glm46.endpoint once the server
# answers /v1/models, and deletes it on exit so a stale endpoint is never left behind.
#
# The server stays up until <rendezvous_dir>/STOP appears or the allocation ends.
#
# The following timings document one research run, not a general benchmark.
# NO --enforce-eager. Measured A/B on one node, identical 50-passage rank_gpt_oracle
# workload (~20.5k prompt tokens, 201 completion tokens, concurrency 2):
#   CUDA graphs  median 4.9s per rerank, 41 tok/s/req, served after 1931s
#   enforce-eager median 27.4s per rerank, 6-8 tok/s/req, served after 1742s
# 5.6x faster decode for ~189s of extra graph capture. Oracle decode sits in the
# critical path of EVERY agent turn (~40 per question), so this is the single
# largest lever on rollout wall-clock.
# --max-model-len 40960: 51 passages x 512-token snippets is ~26k; the 131072 default only
# wastes KV cache. Judge calls are far shorter, so this bounds both uses.
# A network-accessible bind requires ACAR_ALLOW_REMOTE_BIND=1 and
# ACAR_VLLM_API_KEY. Restrict access to intended clients with a firewall.
# The endpoint uses plain HTTP: the key and request/response data are not encrypted.
# Direct HTTP is for controlled, trusted cluster networks only. Traffic crossing
# untrusted networks requires separately configured TLS or an encrypted tunnel;
# this launcher does not set up either.
set -euo pipefail
RDV=${1:?usage: dataset/scripts/serve_oracle.sh <rendezvous_dir>}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd -- "$SCRIPT_DIR/../.." && pwd)
# Match the smoke launcher's configuration order: .env assignments take precedence.
if [ -f "$REPO/.env" ]; then
    set -a
    source "$REPO/.env"
    set +a
fi
SERVE_PY=${ACAR_SERVE_PY:-${SERVE_PY:-python3}}
PORT=${PORT:-8100}
STALE_SECS=${STALE_SECS:-300}   # heartbeat older than this means the other side is gone
BIND_HOST=${ACAR_BIND_HOST:-0.0.0.0}
WORK="$RDV/glm46"
mkdir -p "$WORK"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT="$WORK/vllm_cache" TORCHINDUCTOR_CACHE_DIR="$WORK/inductor_cache"

case "$BIND_HOST" in
    127.0.0.1|localhost|::1) ;;
    *)
        [ "${ACAR_ALLOW_REMOTE_BIND:-0}" = "1" ] || {
            echo "remote bind requires ACAR_ALLOW_REMOTE_BIND=1" >&2; exit 1;
        }
        [ -n "${ACAR_VLLM_API_KEY:-}" ] || {
            echo "remote bind requires ACAR_VLLM_API_KEY" >&2; exit 1;
        }
        ;;
esac
READINESS_HOST="$BIND_HOST"
case "$READINESS_HOST" in
    0.0.0.0) READINESS_HOST=127.0.0.1 ;;
    ::) READINESS_HOST=::1 ;;
esac
# IPv6 literals need brackets in URLs, but not in the server's --host argument.
[[ "$READINESS_HOST" != *:* ]] || READINESS_HOST="[$READINESS_HOST]"
READINESS_URL="http://$READINESS_HOST:$PORT/v1/models"
CURL_AUTH=()
CURL_AUTH_CFG=""
if [ -n "${ACAR_VLLM_API_KEY:-}" ]; then
    export VLLM_API_KEY="$ACAR_VLLM_API_KEY"
    CURL_AUTH_CFG="$WORK/curl_auth.cfg"
    trap 'rm -f "${CURL_AUTH_CFG:-}"' EXIT
    _esc_key=${VLLM_API_KEY//\\/\\\\}
    _esc_key=${_esc_key//\"/\\\"}
    rm -f "$CURL_AUTH_CFG"
    (
        umask 077
        printf 'header = "Authorization: Bearer %s"\n' "$_esc_key" > "$CURL_AUTH_CFG"
    )
    chmod 600 "$CURL_AUTH_CFG"
    CURL_AUTH=(-K "$CURL_AUTH_CFG")
fi
REVISION_ARGS=()
if [ -n "${ACAR_ORACLE_REVISION:-}" ]; then
    REVISION_ARGS+=(--revision "$ACAR_ORACLE_REVISION")
fi
if [ "${ACAR_TRUST_REMOTE_CODE:-0}" = "1" ]; then
    [[ "${ACAR_ORACLE_REVISION:-}" =~ ^[0-9a-fA-F]{40}$ ]] || {
        echo "ACAR_TRUST_REMOTE_CODE=1 requires ACAR_ORACLE_REVISION to be a full commit SHA" >&2; exit 1;
    }
    REVISION_ARGS+=(--trust-remote-code)
fi

# Publish our job id so the AGENT can tell whether we are still alive. The coupling used
# to be one-directional: agent death -> STOP -> oracle exits, but oracle death told the
# agent nothing, so it sat in a 60-minute endpoint wait for a server that was gone.
echo "${SLURM_JOB_ID:-}" > "$RDV/oracle.jobid"
HOST=${ACAR_PUBLISH_HOST:-$(hostname -f)}
# Job preemption can kill this job with SIGKILL, so the EXIT trap below cannot run and the
# endpoint file survives into the next chunk pointing at a node that is gone. Clear it
# before serving; it is rewritten only once /v1/models answers.
# Clear stale rendezvous state from a PREVIOUS attempt before doing anything expensive.
# A STOP left behind by an agent job that gave up waiting would otherwise be read the
# instant this server becomes ready, releasing 8 GPUs right after a ~25-minute weight load.
rm -f "$RDV/glm46.endpoint" "$RDV/STOP" "$RDV/agent.heartbeat"
echo "[$(date)] GLM-4.6 endpoint job on $HOST:$PORT -> $RDV/glm46.endpoint"
trap 'rm -f "$RDV/glm46.endpoint" "${CURL_AUTH_CFG:-}"; [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null || true' EXIT

"$SERVE_PY" -m vllm.entrypoints.openai.api_server \
    --model "${ORACLE_MODEL:-zai-org/GLM-4.6-FP8}" --served-model-name "${ORACLE_SERVED_NAME:-glm-4.6}" \
    --tensor-parallel-size "${ORACLE_TP:-8}" --max-model-len "${ORACLE_CTX:-40960}" \
    --gpu-memory-utilization 0.90 --max-num-seqs 16 \
    "${REVISION_ARGS[@]}" --host "$BIND_HOST" --port "$PORT" > "$WORK/vllm.log" 2>&1 &
SERVER_PID=$!

for i in $(seq 1 360); do
    curl -sf "${CURL_AUTH[@]}" "$READINESS_URL" >/dev/null 2>&1 && break
    kill -0 $SERVER_PID 2>/dev/null || { echo "  SERVER DIED:"; tail -40 "$WORK/vllm.log"; exit 1; }
    sleep 10
done
curl -sf "${CURL_AUTH[@]}" "$READINESS_URL" >/dev/null 2>&1 || {
    echo "  never became ready:"; tail -40 "$WORK/vllm.log"; exit 1; }

echo "http://${HOST}:${PORT}/v1" > "$RDV/glm46.endpoint"
echo "[$(date)] READY -> $(cat "$RDV/glm46.endpoint")"

# Hold the allocation open for clients, then release it the moment the agent side is done.
# Two independent exit conditions, because this job holds 8 GPUs and must never outlive its
# only consumer:
#   1. $RDV/STOP  -- written by the agent job's EXIT trap, covering normal exit and crashes.
#   2. stale agent heartbeat -- covers SIGKILL/node failure, where no trap can run. Only
#      checked once $RDV/agent.heartbeat exists, so this does not fire before the agent starts.
# Separate jobs rather than one 2-node allocation: GLM-4.6 needs a full 8-GPU node, the
# agent side needs 3, and --nodes 2 --gpu 8 would allocate 8 on BOTH and strand 5.
while [ ! -f "$RDV/STOP" ]; do
    kill -0 $SERVER_PID 2>/dev/null || { echo "[$(date)] server exited"; tail -20 "$WORK/vllm.log"; exit 1; }
    # Use heartbeat files on shared storage rather than scheduler CLI tools such as squeue,
    # which are often unavailable on compute nodes. Staleness means the peer is gone.
    touch "$RDV/oracle.heartbeat"
    if [ -f "$RDV/agent.heartbeat" ]; then
        AGE=$(( $(date +%s) - $(stat -c %Y "$RDV/agent.heartbeat" 2>/dev/null || date +%s) ))
        if [ "$AGE" -gt "$STALE_SECS" ]; then
            echo "[$(date)] agent heartbeat stale (${AGE}s) -- releasing 8 GPUs"; break
        fi
    fi
    sleep 30
done
echo "[$(date)] shutting down"
