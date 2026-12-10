---
name: evaluate-reranker
description: Score a reranker on BRIGHT, BrowseComp-Plus or TRQA through retrieval-bench - one-shot and agentic runs, corpus embedding including sharded, reading metrics out of results.json. Use when asked to evaluate a checkpoint, compare reranker arms, benchmark a retriever, or debug an eval that failed or produced suspicious numbers.
---

# Evaluating the reranker

Full reference: `evaluation/README.md`. This is the operational path, driving
[`NVIDIA/NeMo-Retriever/retrieval-bench`](https://github.com/NVIDIA/NeMo-Retriever/tree/main/retrieval-bench).

> **Compatibility note:** The reranker, context-mode, `cache-corpus`, and
> BrowseComp-Plus/TRQA CLI options invoked by these launchers live in open
> [NVIDIA/NeMo-Retriever#2889](https://github.com/NVIDIA/NeMo-Retriever/pull/2889). Until it
> merges into `main`, fetch `origin pull/2889/head`.

## What each path measures

Run both paths when comparing a fine-tuned checkpoint with the off-the-shelf baseline.

Only the agentic path supplies a reasoning trace and an originating question, so only there
can `context_mode` be anything but `none`. One-shot isolates the ranking gain; agentic adds
context conditioning on top.

See `evaluation/README.md` for the reported research results, experimental setup, and
caveats. Those observations do not guarantee gains for the checkpoint being evaluated.

Valid `context_mode`: reranker takes `none`, `reasoning`, `global_query`, `both`; the
retriever takes only `none` or `reasoning`.

## Setup

Until [NVIDIA/NeMo-Retriever#2889](https://github.com/NVIDIA/NeMo-Retriever/pull/2889) merges
into `main`, check out `pull/2889/head`:

```bash
git clone https://github.com/NVIDIA/NeMo-Retriever.git
git -C NeMo-Retriever fetch origin pull/2889/head:retrieval-bench-acare
git -C NeMo-Retriever checkout retrieval-bench-acare
export ACAR_RETRIEVAL_BENCH="$PWD/NeMo-Retriever/retrieval-bench"
export OPENAI_API_KEY=...                                     # agentic only
export ACAR_LLM_BASE_URL=https://your-endpoint.example/v1    # agentic only
```

Set `agent.llm_model` in the evaluation config to the LiteLLM model ID served by that
endpoint. It has no default; preserve the model used by the experiment being reproduced.

## Run

```bash
NUM_QUERIES=2 evaluation/scripts/run_oneshot.sh bright/pony bm25 off   # cheap check; CPU
                                                                      # only because bm25+off
evaluation/scripts/run_agentic.sh <dataset> <retriever-key> <reranker-key>
evaluation/scripts/cache_corpus.sh <dataset> <retriever-key>           # dense only, first
```

Retriever and reranker are keys into `configs/example.yaml`. Add an arm there rather than
passing model ids on the command line.

Dataset-level settings live in a `datasets:` block, keyed by dataset name or group prefix.
The one that matters: `max_passage_tokens: 512` for `browsecomp_plus`, matching the paper —
BCP passages are whole scraped web pages. BRIGHT and TRQA are uncapped. Only agentic runs
read it.

## Failures that cost time

* **`No module named 'retrieval_bench'`** — the package is not installed into its own venv.
  `common.sh` sets `PYTHONPATH=<repo>/src`; anything bypassing it hits this.
* **`KeyError: 'OPENAI_API_KEY'`** — the CLI reads credentials from that variable whatever
  the provider, and offers no flag. `NVIDIA_API_KEY` is aliased to it by the launcher.
* **`404 page not found` at LLM preflight** — a missing base URL, not a bad model name.
  Set `ACAR_LLM_BASE_URL`.
* **Sharded embedding that never finishes** — ranks above 0 exit after writing their chunks;
  **rank 0 consolidates**. Launch rank 0 and let it outlive the others, or the shards sit on
  disk with nothing to assemble them.
* **Suspiciously good or identical numbers** — check `num_queries_loaded_from_trace`. Non-zero
  means those queries came from a cached trace. Reuse is config-hash guarded so it is normally
  legitimate; to force recomputation point `ACAR_EVAL_OUT` at a fresh directory.
* **`KeyError: 'overall'` reading a BrowseComp-Plus results.json** — BCP is scored against
  two qrels sets and has no top-level `overall`; its metrics live under
  `aggregated_metrics.by_qrels.{gold,evidence}.overall`. Quote which variant you mean.
* **A `context_mode` that appears to do nothing one-shot** — it is inert there by design.
  `evaluate dense-retrieval` has no context parameters at all; only `agentic-retrieval` does.
* **A dense retriever returning near-noise** — `pooling` and the query/doc prefixes must
  match whatever embedded the corpus. A mismatch is silent: queries land in a different
  space from the index.

## Comparing arms honestly

Change one thing. The retrievers and rerankers are separate keys precisely so an arm differs
in exactly one dimension. Two arms compared at a reduced `NUM_QUERIES` must share the config
`seed`, or they are scored on different queries.

Reranking cannot change recall at a depth beyond `rerank_depth` — it reorders, it does not
retrieve. If `recall_100` moves between two arms that differ only in reranker, something
other than the reranker changed.

## Scope

These scripts produce a single measurement. They do not handle replicates, frozen query sets,
config hashing, or cross-run aggregation. If asked for a reproducible multi-run experiment,
build that around these scripts rather than inside them, and keep results under a run-scoped
path so a retry cannot overwrite an earlier run.
