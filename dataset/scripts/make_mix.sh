#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build the r1+r2+r3 training mix from the mined per-rollout files.
#
# This is the last mile only. It assumes the three mined files already exist, because
# producing them needs GPUs and hours:
#
#   r1  acar_dataset.build.r1_agentir_inline   convert the released AgentIR data
#   r2  embedding.index -> embedding.retrieve -> build.url_to_docid -> build.r2_oracle_pool
#       -> oracle.rerank -> build.r2_mine_rows
#   r3  build.url_to_docid -> build.r3_triplets -> rollout.agent_rollout -> judge.answer
#       -> rollout.classify_reasoning -> build.mine_rows
#
# See dataset/README.md for those. What this does is the part that must be reproducible on
# demand: exclude the matching domain, merge, and verify the result is loadable by the
# training recipe before anyone burns a node discovering otherwise.
#
# Usage:
#   make_mix.sh                       # r1+r2+r3, default domain excluded -> $ACAR_DATA/mix.jsonl
#   ROLLOUTS=1,3 make_mix.sh          # a subset
#   SKIP_FILTER=1 make_mix.sh         # sources are already filtered; still merge the *$SUFFIX files
#   RAW=1 make_mix.sh                 # merge the UNFILTERED sources (nothing excluded)
#   PATTERN=bbc\.co\.uk make_mix.sh    # exclude a different domain (regex, default nytimes)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET="$(dirname "$HERE")"
PY="${PY:-python3}"
export PYTHONPATH="$DATASET/src:${PYTHONPATH:-}"

ROLLOUTS="${ROLLOUTS:-1,2,3}"
PATTERN="${PATTERN:-nytimes}"
SUFFIX="${SUFFIX:-_filtered}"
SKIP_FILTER="${SKIP_FILTER:-0}"
RAW="${RAW:-0}"

echo "===== paths ====="
"$PY" -c "from acar_dataset import paths; print(paths.describe())"
DATA=$("$PY" -c "from acar_dataset import paths; print(paths.DATA)")
OUT="${OUT:-$DATA/mix.jsonl}"

if [ "$SKIP_FILTER" != "1" ] && [ "$RAW" != "1" ]; then
    echo; echo "===== 1. exclude documents whose url matches '$PATTERN' ====="
    # r1 loses whole rows (no ranking to repair from); r2/r3 keep the row and backfill the
    # dropped negative from further up the oracle ranking.
    "$PY" -m acar_dataset.build.filter_domain --rollouts "$ROLLOUTS" --pattern "$PATTERN" --suffix "$SUFFIX"
else
    echo; echo "===== 1. filter skipped ====="
fi

echo; echo "===== 2. merge into the training mix ====="
MIX_ARGS=(--suffix "$SUFFIX")
[ "$RAW" = "1" ] && MIX_ARGS+=(--raw)
"$PY" -m acar_dataset.build.mix --rollouts "$ROLLOUTS" -o "$OUT" "${MIX_ARGS[@]}"

echo; echo "===== 3. verify the recipe can load it ====="
# Checks the contract the collator relies on, not just that a file appeared. Cheap here,
# expensive to discover at training step 0.
"$PY" - "$OUT" <<'EOF'
import json, sys
from collections import Counter

path = sys.argv[1]
need = {"query_id", "global_qid", "rollout_id", "query", "reasoning", "global_query",
        "pos_doc", "neg_doc"}
n, gids, per, empty = 0, set(), Counter(), 0
n_neg = None
ids = set()
for lineno, line in enumerate(open(path), 1):
    r = json.loads(line)
    missing = need - set(r)
    if missing:
        raise SystemExit(f"  FAIL {path}:{lineno}: missing column(s) {sorted(missing)}")
    if r["query_id"] in ids:
        raise SystemExit(f"  FAIL {path}:{lineno}: duplicate query_id {r['query_id']}")
    ids.add(r["query_id"])
    if not str(r["global_qid"]).strip():
        raise SystemExit(f"  FAIL {path}:{lineno}: blank global_qid")
    if len(r["pos_doc"]) != 1:
        raise SystemExit(f"  FAIL {path}:{lineno}: {len(r['pos_doc'])} positives, expected 1")
    if n_neg is None:
        n_neg = len(r["neg_doc"])
    elif len(r["neg_doc"]) != n_neg:
        raise SystemExit(f"  FAIL {path}:{lineno}: {len(r['neg_doc'])} negatives, "
                         f"but earlier rows had {n_neg}; n_passages must be uniform")
    for d in r["pos_doc"] + r["neg_doc"]:
        if not str(d.get("text", "")).strip():
            raise SystemExit(f"  FAIL {path}:{lineno}: empty passage text for docid {d.get('docid')}")
    n += 1
    gids.add(r["global_qid"])
    per[r["rollout_id"]] += 1
    empty += r["reasoning"] == "Empty"

if n == 0 or n_neg is None:
    raise SystemExit(f"  FAIL: mix is empty ({path})")

print(f"  rows {n:,}   questions {len(gids):,}   n_passages {n_neg + 1}")
print(f"  reasoning == 'Empty': {empty:,} ({100 * empty / max(1, n):.1f}%)")
for k, v in per.most_common():
    print(f"    {k:38s} {v:8,}")
print(f"\n  set in the recipe yaml:")
print(f"    dataset.data_dir_list: {path}")
print(f"    dataset.n_passages:    {n_neg + 1}")
print(f"    dataset.validation_group_key: global_qid")
print("\n  OK")
EOF
