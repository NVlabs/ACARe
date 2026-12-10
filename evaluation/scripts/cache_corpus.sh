#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Step 1 — embed a corpus and persist the cache, without evaluating anything.
#
# Separated from evaluation on purpose. Embedding a corpus is the expensive, one-off part;
# every later arm over the same dataset and retriever reuses the cache, so a failed
# evaluation never costs the embeddings again.
#
#   evaluation/scripts/cache_corpus.sh bright/pony nemotron_embed_8b
#
# SHARDING. A large corpus can be split across GPUs or jobs. Each rank embeds the chunks
# where (chunk_index % world_size == rank) and writes them separately; ranks above 0 then
# EXIT, and rank 0 waits for every chunk to appear and consolidates them into the final
# cache. So rank 0 must be started and must outlive the others -- launching only ranks 1..N
# leaves the shards on disk with nothing to assemble them.
#
#   SHARDS=4 evaluation/scripts/cache_corpus.sh bright/pony nemotron_embed_8b   # runs rank 0..3
#   SHARDS=4 RANK=2 evaluation/scripts/cache_corpus.sh ...                      # one rank only
#
# With SHARDS unset the corpus is embedded in a single process, which is the right choice
# for anything that fits in a reasonable wall clock.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/common.sh"

DATASET="${1:?usage: cache_corpus.sh <dataset> [retriever-key]}"
RETRIEVER="${2:-nemotron_embed_8b}"
CONFIG="${ACAR_EVAL_CONFIG:-$(dirname "$HERE")/configs/example.yaml}"

# Split, language, adapter and ANN backend come from the config's `evaluation:` block, the
# same source run_oneshot.sh and run_agentic.sh read. They used to be read from environment
# variables with their own defaults, so editing `split:` in a config changed the evaluation
# but not the caching -- the eval then failed to find the cache and silently re-embedded the
# whole corpus, which is the expensive thing this script exists to avoid.
#
# Assigned via eval rather than `read` so a failure in the emitter aborts the script: with
# `eval "$(...)"` the command substitution's status is discarded, so a bad key would surface
# later as a confusing unbound-variable error instead of the real message.
CFG_VARS="$("$RB_PY" - "$CONFIG" "$RETRIEVER" <<'EOF'
import json, shlex, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
if cfg.get("schema_version") != 1:
    raise SystemExit(f"unsupported schema_version {cfg.get('schema_version')!r}; this script speaks 1")
r = cfg["retrievers"].get(sys.argv[2])
if r is None:
    raise SystemExit(f"unknown retriever {sys.argv[2]!r}; have {sorted(cfg['retrievers'])}")
e = cfg["evaluation"]
out = {
    "BACKEND": r["backend"], "DEVICE": r.get("device", "cuda:0"),
    "RLABEL": r.get("label") or sys.argv[2],
    "ARGS": json.dumps(r.get("pipeline_args", {}), sort_keys=True),
    "SPLIT": e["split"], "LANGUAGE": e["language"],
    "ADAPTER": e["backend_adapter"], "ANN": e["ann_backend"],
}
for key, value in out.items():
    print(f"{key}={shlex.quote(str(value))}")
EOF
)" || exit 1
eval "$CFG_VARS"

run_rank() {
    local rank="$1" world="$2"
    local args="$ARGS"
    # When this process fans out every rank itself, give each one its own GPU by asking for
    # it directly. The obvious alternative -- CUDA_VISIBLE_DEVICES=$rank -- renumbers devices
    # inside the process, so every rank would then have to be told `cuda:0` and a config
    # asking for `cuda:1` would break outright.
    #
    # Only in that fan-out mode. With an explicit RANK= the caller is running one rank per
    # job, very likely on a single-GPU allocation where the only valid device is the
    # configured one; remapping RANK=2 to cuda:2 there would just fail to find a device.
    local device="$DEVICE"
    if [ "$FANOUT" = "1" ] && [ "${DEVICE#cuda:}" != "$DEVICE" ]; then
        device="cuda:$rank"
    fi
    if [ "$world" -gt 1 ]; then
        args=$("$RB_PY" -c '
import json, sys
a = json.loads(sys.argv[1]); a["embedding_rank"] = int(sys.argv[2]); a["embedding_world_size"] = int(sys.argv[3])
print(json.dumps(a, sort_keys=True))' "$ARGS" "$rank" "$world")
    fi
    echo "[cache] $DATASET | $RLABEL ($BACKEND) | $device | rank $rank/$world"
    rb evaluate cache-corpus \
        --dataset-name "$DATASET" \
        --backend "$BACKEND" \
        --split "$SPLIT" --language "$LANGUAGE" \
        --pipeline-args "$args" \
        --retriever-device "$device" \
        --backend-adapter "$ADAPTER" \
        --ann-backend "$ANN"
}

WORLD="${SHARDS:-1}"
FANOUT=0
if [ -n "${RANK:-}" ]; then
    run_rank "$RANK" "$WORLD"                      # one rank in this process, device as configured
elif [ "$WORLD" -gt 1 ]; then
    FANOUT=1
    # Ranks 1..N-1 in the background, rank 0 in the foreground: it is the one that
    # consolidates, so the script must not exit before it finishes.
    # `wait` with no arguments returns 0 even when a child failed, so each rank's PID is
    # waited on individually and the worst status wins. Without this a partial cache is
    # reported as "[cache] done".
    pids=()
    cleanup_fanout() {
        local sig="$1"
        trap - INT TERM
        if [ "${#pids[@]}" -gt 0 ]; then
            kill "${pids[@]}" 2>/dev/null || true
            wait "${pids[@]}" 2>/dev/null || true
        fi
        [ "$sig" = "INT" ] && exit 130 || exit 143
    }
    trap 'cleanup_fanout INT' INT
    trap 'cleanup_fanout TERM' TERM
    for r in $(seq 1 $((WORLD - 1))); do
        run_rank "$r" "$WORLD" &
        pids+=("$!")
    done
    rc=0
    run_rank 0 "$WORLD" || rc=$?
    for pid in "${pids[@]}"; do
        wait "$pid" || rc=$?
    done
    trap - INT TERM
    if [ "$rc" -ne 0 ]; then
        echo "[cache] FAILED: at least one rank exited non-zero; the cache is incomplete" >&2
        exit "$rc"
    fi
else
    run_rank 0 1
fi
echo "[cache] done"
