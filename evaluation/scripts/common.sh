#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared environment for every retrieval-bench invocation. Source it; do not run it.
#
# retrieval-bench is a separate repository. Point ACAR_RETRIEVAL_BENCH at a checkout:
#
#   export ACAR_RETRIEVAL_BENCH=/path/to/nemo-retriever/retrieval-bench
#
# WHY EACH VARIABLE IS SET, because getting one wrong fails late and confusingly:
#
#   PYTHONPATH=<repo>/src   the package is not pip-installed into its own venv;
#                           without this, `python -m retrieval_bench.cli.main` reports
#                           "No module named 'retrieval_bench'" from inside the venv.
#   HF_*_OFFLINE            evaluation must never silently re-download a model or dataset
#                           mid-run; an offline miss is a loud failure, a download is a
#                           slow, unreproducible success.
#   TOKENIZERS_PARALLELISM  suppresses the fork warning storm once dataloader workers start.
#   LD_LIBRARY_PATH         the venv ships its own CUDA libs under
#                           lib/pythonX.Y/site-packages/nvidia/<pkg>/lib. Torch finds these
#                           through its own RPATH, so this is belt-and-braces for anything
#                           that dlopen()s a CUDA library without that help.
#
# cwd is the retrieval-bench checkout, because relative cache paths in --pipeline-args
# (for example cache/bm25s) resolve against it.

# This file is sourced, so it sets no shell options and calls no `exit` -- both would act on
# the caller, and `exit` would close an interactive shell that sourced it. Guards `return`
# instead: a non-zero return makes the caller's `source` fail, which its own `set -e` catches.
# The one exception is the `${VAR:?}` below, which by design ends a non-interactive shell
# (and only prints in an interactive one).
: "${ACAR_RETRIEVAL_BENCH:?set ACAR_RETRIEVAL_BENCH to a retrieval-bench checkout}"
RB="$ACAR_RETRIEVAL_BENCH"
[ -d "$RB/src/retrieval_bench" ] || {
    echo "ACAR_RETRIEVAL_BENCH=$RB does not look like a retrieval-bench checkout" >&2; return 1; }

RB_PY="${ACAR_RB_PY:-$RB/.venv/bin/python}"
[ -x "$RB_PY" ] || { echo "no interpreter at $RB_PY (set ACAR_RB_PY)" >&2; return 1; }

# No trailing colon: an empty PYTHONPATH entry is resolved as the cwd, and rb() cd's into
# the checkout, which would silently put the repo root on sys.path.
export PYTHONPATH="$RB/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

# The venv's bundled CUDA runtime libraries, if present.
# Joined with ':' rather than given a trailing one: an empty LD_LIBRARY_PATH entry means the
# current directory, the same trap as PYTHONPATH above.
#
# The depth limit must clear lib/pythonX.Y/site-packages/nvidia/<pkg>/lib, which is five
# components below .venv/lib. It was 4, which cannot match that layout, so this block never
# ran and the variable was never set.
_rb_lib="$(dirname "$(dirname "$RB_PY")")/lib"
_cuda_dirs=""
if [ -d "$_rb_lib" ]; then
    _cuda_dirs=$(find "$_rb_lib" -maxdepth 6 -type d -path "*/nvidia/*/lib" 2>/dev/null | sort | paste -sd: - || true)
fi
if [ -z "$_cuda_dirs" ] && [ "$_rb_lib" != "$RB/.venv/lib" ] && [ -d "$RB/.venv/lib" ]; then
    _cuda_dirs=$(find "$RB/.venv/lib" -maxdepth 6 -type d -path "*/nvidia/*/lib" 2>/dev/null | sort | paste -sd: - || true)
fi
[ -n "$_cuda_dirs" ] && export LD_LIBRARY_PATH="${_cuda_dirs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset _rb_lib _cuda_dirs

rb() { ( cd "$RB" && "$RB_PY" -m retrieval_bench.cli.main "$@" ); }

# Print the headline metrics from a results.json. They live under aggregated_metrics, in one
# of two shapes depending on the dataset -- see the function body.
rb_report() {
    "$RB_PY" - "$1" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
am = d.get("aggregated_metrics") or {}

# Two shapes. Most datasets put the numbers in aggregated_metrics.overall. BrowseComp-Plus is
# scored against more than one qrels set, so it has aggregated_metrics.by_qrels.<variant>.overall
# and NO top-level `overall`. Reading only `overall` raises KeyError on every BCP run.
if "overall" in am:
    sections = [(None, am["overall"])]
elif isinstance(am.get("by_qrels"), dict):
    sections = [(v, (b or {}).get("overall") or {}) for v, b in sorted(am["by_qrels"].items())]
else:
    sections = []

t = am.get("timing", {})
print(f"  dataset        : {d.get('dataset','?')}  ({d.get('split','?')})")
print(f"  pipeline       : {d.get('pipeline_label','?')}")
# `reranker` is a dict for any arm that has one ({'backend': ..., 'model_id': ...}), and
# absent/None when the arm is unreranked. Printing it raw dumps the whole checkpoint path
# and every vLLM arg onto one line, so summarise it.
rr = d.get("reranker")
if isinstance(rr, dict):
    backend = rr.get("backend") or "?"
    model = str(rr.get("model_id") or "")
    # Only elide when something is actually dropped -- a hub id like Qwen/Qwen3-Reranker-4B
    # is short, and a leading ".../" would imply a truncation that did not happen.
    parts = model.rstrip("/").split("/")
    if len(parts) > 3:
        model = ".../" + "/".join(parts[-3:])
    rr = f"{backend}  {model}".strip()
print(f"  reranker       : {rr if rr else 'off'}")
# num_queries_loaded_from_trace is worth printing: it says how much of this run was restored
# from a cached trace rather than recomputed.
print(f"  queries        : {t.get('num_queries', '?')}"
      f"   (from trace: {t.get('num_queries_loaded_from_trace', '?')})")

if not sections:
    print("  (no metrics: neither aggregated_metrics.overall nor .by_qrels is present)")
for variant, o in sections:
    if variant is not None:
        print(f"  -- qrels: {variant}")
    for k in ("ndcg_cut_10", "recall_10", "recall_100"):
        if k in o:
            print(f"  {k:<15}: {o[k]:.4f}")
EOF
}
