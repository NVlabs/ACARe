# Evaluation

Scores a reranker on retrieval benchmarks — BRIGHT, BrowseComp-Plus, TRQA — through
**retrieval-bench**
([`NVIDIA/NeMo-Retriever/retrieval-bench`](https://github.com/NVIDIA/NeMo-Retriever/tree/main/retrieval-bench)),
which lives in its own repository. This directory holds thin launchers and one example
config; it deliberately keeps no copy of the benchmark.

> **Compatibility note:** The reranker, context-mode, `cache-corpus`, and
> BrowseComp-Plus/TRQA CLI options invoked by these launchers are provided by open
> [NVIDIA/NeMo-Retriever PR #2889](https://github.com/NVIDIA/NeMo-Retriever/pull/2889)
> and are not yet on `NVIDIA/NeMo-Retriever` `main`. Until PR #2889 merges, check out
> `pull/2889/head` as shown under [Setup](#setup).

Two paths, and the distinction matters for this project:

| | what it measures |
|---|---|
| **one-shot** | retrieve top-k once, optionally rerank, score. The classic setup. |
| **agentic** | an LLM agent issues its own sub-queries, retrieving and reranking repeatedly until it settles on a ranked list. |

Run both paths. The existing research notes report the following results from
the paper one-shot matrix (BCP / BRIGHT / TRQA, up to 200 queries per dataset, seed 42, mean
of 5 runs), using the fine-tuned checkpoint from those experiments with `context_mode: none`
— the stock prompt — against off-the-shelf Qwen3-Reranker-4B, ndcg@10:

| retriever | mean gain, aggregated per benchmark |
|---|---|
| bm25 | +0.017 |
| qwen3_4b | +0.031 |
| agentir_4b | +0.028 |
| nemotron_embed_8b | +0.044 |

These figures correspond to Paper Table 1 (`+0.044` for `nemotron_embed_8b` reflects
unrounded differences, vs `34.0 - 29.5 = 4.5 pp` from rounded table entries). BrowseComp-Plus
BM25 paper runs used `k1: 16, b: 1`, whereas BRIGHT and TRQA used `k1: 0.9, b: 0.4`.

BrowseComp-Plus is scored against two qrels sets, `gold` and `evidence`; the BCP contribution
above pools them. Both are positive on their own and close to each other — for
`nemotron_embed_8b`, +0.0736 gold and +0.0779 evidence — so pooling does not manufacture the
result, but the figure is a pooled one.

Aggregated to the three benchmarks, the checkpoint wins all 12 benchmark-by-retriever cells
(+0.013 to +0.076). Broken out per dataset it wins **55 of 64** — the 9 losses are all BRIGHT subtasks
and all small, the worst being `stackoverflow`/bm25 at −0.0144. So the gain is consistent
rather than universal, and a single BRIGHT subtask can go the other way.

Either way one-shot is a real result, not a null. The training data is in-domain, and that
transfers with the context fields empty.

These reported results describe those one-shot experiments, not a guarantee for other
checkpoints, datasets, or agentic runs. Per-run result artifacts are not bundled in this
repository; the example config defaults `finetuned_ctxboth` to the released Hugging Face
checkpoint `nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B` (or point it at your own
checkpoint) and still requires experiment-specific settings.

What is specific to the agentic path is the **context conditioning**: a sub-query carries a
reasoning trace and an originating question only when an agent produced it, so only there can
`context_mode` be anything but `none`. One-shot measures the ranking gain alone; agentic
measures ranking plus context.

Neither path is cheap. One-shot still encodes every query and runs the reranker over
`rerank_depth` passages, so it needs a GPU for any arm but BM25-with-no-reranker.

## Setup

Until [PR #2889](https://github.com/NVIDIA/NeMo-Retriever/pull/2889) merges into
`NVIDIA/NeMo-Retriever` `main`, fetch and check out `pull/2889/head` (which stays current
across follow-up PR commits):

```bash
git clone https://github.com/NVIDIA/NeMo-Retriever.git
git -C NeMo-Retriever fetch origin pull/2889/head:retrieval-bench-acare
git -C NeMo-Retriever checkout retrieval-bench-acare
export ACAR_RETRIEVAL_BENCH="$PWD/NeMo-Retriever/retrieval-bench"
```

Once PR #2889 merges, `main` can be used directly.

The launchers use that checkout's `.venv` and set `PYTHONPATH=<repo>/src` — the package is
not pip-installed into its own venv, so without it every command reports
`No module named 'retrieval_bench'`. Override the interpreter with `ACAR_RB_PY`.

For the agentic path you also need an LLM endpoint:

```bash
export OPENAI_API_KEY=...                                    # or NVIDIA_API_KEY, aliased
export ACAR_LLM_BASE_URL=https://your-endpoint.example/v1
```

Replace the example URL with your endpoint and set `agent.llm_model` in your config to
its LiteLLM model ID. The example leaves the model unset; no model is substituted for the
one used in your experiment.

Both credentials and the URL are read from `OPENAI_*` variables regardless of provider,
and neither has a CLI flag.
Missing either one fails *after* the agent starts, with an error that does not name the cause
— a missing base URL surfaces as a bare `404 page not found` that reads like a bad model
name. The launcher checks both up front instead.

## Running

Arms are `(dataset, retriever, reranker)` triples. Retriever and reranker are **keys into
`configs/example.yaml`**, so model ids, devices and args are written once:

```bash
# smallest possible check: 2 queries. CPU only because BM25 is lexical AND the
# reranker is off; any other arm needs a GPU.
NUM_QUERIES=2 evaluation/scripts/run_oneshot.sh bright/pony bm25 off

# the comparison that matters
evaluation/scripts/run_agentic.sh browsecomp_plus nemotron_embed_8b qwen3_4b_oob
evaluation/scripts/run_agentic.sh browsecomp_plus nemotron_embed_8b finetuned_ctxboth
```

Copy `configs/example.yaml`, edit it, and point `ACAR_EVAL_CONFIG` at your copy. Results go
to `evaluation/results/<label>/` (override with `ACAR_EVAL_OUT`), each containing
`results.json`, a TREC run and qrels, and traces.

`NUM_QUERIES` samples a subset for a quick check; leave it unset for a full run. The fixed
`seed` in the config makes that sample reproducible, so two arms compared at the same N see
the same queries.

`evaluate utils list-datasets` prints the 27 available dataset names.

### Per-dataset settings

Some settings are properties of the dataset, not the arm, so they live in a `datasets:` block
keyed by dataset name or by the group before the `/`:

```yaml
datasets:
  browsecomp_plus:
    max_passage_tokens: 512
```

`max_passage_tokens` caps each retrieved passage in agentic runs — in `retrieval-bench`,
`--max-passage-tokens` truncates passages before reranking when a reranker is enabled, so
both the reranker and the agent see the 512-token BrowseComp-Plus cap (matching Paper
Appendix B). It matters because BrowseComp-Plus passages are scraped web pages, while BRIGHT
and TRQA are left uncapped. Leaving it unset is not a neutral default for BCP — both the
reranker and the agent then receive whole pages, which changes token cost and behaviour, and
makes the run non-comparable with the published numbers.

## Embedding a corpus first

A dense retriever must embed the corpus before it can retrieve. That is the expensive,
one-off part, so it is a separate step — every later arm over the same dataset and retriever
reuses the cache, and a failed evaluation never costs the embeddings again:

```bash
evaluation/scripts/cache_corpus.sh browsecomp_plus nemotron_embed_8b
```

BM25 needs no such step; it indexes in seconds.

### Sharding

For a large corpus, split the work:

```bash
SHARDS=4 evaluation/scripts/cache_corpus.sh browsecomp_plus nemotron_embed_8b
SHARDS=4 RANK=2 evaluation/scripts/cache_corpus.sh browsecomp_plus nemotron_embed_8b  # one rank
```

Each rank embeds the chunks where `chunk_index % world_size == rank`. **Ranks above 0 exit
when done; rank 0 waits for every chunk and consolidates them into the final cache.** So rank
0 must be started and must outlive the others — launching only ranks 1..N leaves shards on
disk with nothing to assemble them. The script's default mode runs rank 0 in the foreground
for exactly this reason, and waits on each background rank's PID individually — a bare `wait`
returns success even when a child failed, which would report a partial cache as complete.

The two forms differ in device assignment. `SHARDS=N` fans out locally and gives rank *i*
`cuda:i`, so it wants an N-GPU node. `SHARDS=N RANK=i` runs a single rank on the device the
config names, which is what you want when each rank is its own single-GPU job.

## Reading results

Each run prints its headline metrics, and `rb_report` in `scripts/common.sh` re-prints them
from any `results.json`:

```
  dataset        : bright/pony  (test)
  pipeline       : agentic-retrieval/bm25
  reranker       : off
  queries        : 1   (from trace: 0)
  ndcg_cut_10    : 0.2201
  recall_10      : 0.0476
  recall_100     : 0.0476
```

Metrics live under `aggregated_metrics.overall`, not at the top level; `overall` also carries
`map`, `recip_rank`, `P_*` and other cutoffs if you need them.

**BrowseComp-Plus is shaped differently.** It is scored against more than one qrels set, so it
has no top-level `overall` at all — the numbers sit under
`aggregated_metrics.by_qrels.<variant>.overall`, with `gold` and `evidence` variants. Anything
reading only `overall` raises `KeyError` on every BCP run. `rb_report` prints each variant
separately:

```
  -- qrels: evidence
  ndcg_cut_10    : 0.4469
  -- qrels: gold
  ndcg_cut_10    : 0.4440
```

Two variants also means "the BCP number" is ambiguous — say which one you mean.

**Watch `from trace`.** A non-zero `num_queries_loaded_from_trace` means those queries were
restored from a cached trace rather than recomputed. This is guarded: a trace is only reused
when its per-query config hash matches — dataset, pipeline, reranker and agent settings all
participate — so reuse across an otherwise identical run is legitimate, and it is how a
resumed run avoids repeating work. Note that `num_queries` and `seed` are *not* part of that
hash, which is exactly why they need not be: the queries themselves are keyed by id.

Worth watching anyway, because it tells you how much of a "fresh" number was actually
recomputed. To force real computation, point `ACAR_EVAL_OUT` somewhere new.

## Scope

This is a template for a **single measurement**, not an experiment harness. It deliberately
does not do frozen query sets, replicate and attempt indices, resolved-config hashing,
preflight checks, result validation, or cross-run aggregation.

If you need reproducible replicates — several runs of the same arm, aggregated with a spread
— treat these scripts as the inner loop and build that around them. The pieces that matter
are: freeze the query set once and reuse it across replicates, keep results under a
run-scoped path so a retry cannot overwrite a previous run, and record which run and attempt
produced each number.
