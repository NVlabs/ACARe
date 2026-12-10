---
name: dataset-prep
description: Build or extend the context-aware reranker training mix - agent rollouts, oracle reranking, negative mining, publisher filtering, and the final r1/r2/r3 merge. Use when asked to regenerate the training data, add a rollout, change the mining retriever, exclude a publisher, or debug a rollout that produced no retrievals.
---

# Dataset preparation

Full reference: `dataset/README.md`. This is the operational path.

## Before anything

```bash
python -c "from acar_dataset import paths; print(paths.describe())"
```

Everything resolves through `acar_dataset.paths` and every value is env-overridable
(`ACAR_DATA` for produced artifacts, `ACAR_INPUTS` for the shared corpus and index). If a
path looks wrong, fix the env var — never hardcode into a module.

## The mix

Three rollouts. r1 is the released AgentIR data; r2 is **r1's own sub-queries and traces**
re-mined from a Nemotron pool; r3 is a new agent rollout. r1 and r2 differ in exactly one
variable — the mining retriever — so do not "improve" r2's query-side fields. They are
copied from r1 deliberately, and changing them destroys the comparison.

## Regenerating the mix from existing mined files

```bash
dataset/scripts/make_mix.sh                  # r1+r2+r3, default domain excluded
ROLLOUTS=1,3 dataset/scripts/make_mix.sh     # a subset
RAW=1 dataset/scripts/make_mix.sh            # nothing excluded
PATTERN='bbc\.co\.uk' dataset/scripts/make_mix.sh   # exclude a different domain
```

Stage 3 verifies the collator's contract and prints the yaml values to set. Read them; do
not assume the defaults still match the recipe.

## Changing the rollout

`rollout/agent_rollout.py` uses AgentIR's real `FaissSearcher`, `SearchToolHandler` and
`MultiTurnReactAgent` from the `external/AgentIR` submodule. It is not a reimplementation,
and it must not become one — an earlier standalone copy of the agent loop was buggy and
produced trajectories that were quietly wrong.

**Always smoke a configuration change before a full rollout:**

```bash
dataset/scripts/smoke_rollout.sh
```

One question, real index, real corpus, stub reranker. It asserts the agent issued a real
sub-query and got retrieved + reranked docids back. The failure it exists to catch is the
agent answering from parametric memory without ever calling the tool, which looks like a
successful run in every other respect.

## Gotchas that have actually cost time

* **`global_qid` is the split key.** A row missing it cannot be grouped with the rest of its
  trajectory, and the validation split leaks. `mix.py` rejects blanks at build time.
* **The stub reranker returns the identity permutation.** Trajectories from a smoke run
  verify plumbing only. Never mine training rows from them.
* **Domain filtering is asymmetric.** r1 loses whole rows because it has no ranking to
  repair from; r2/r3 backfill the dropped negative from further up the oracle ranking. A
  uniform "drop the row" policy silently throws away ~2.5% of r2 and r3 for no reason.
  The excluded domain is `--pattern` (default `nytimes`), never hardcoded -- if you need to
  exclude something else, pass it, do not edit the module.
* **`reasoning == "Empty"` is intentional**, not missing data. It marks a trace an LLM judged
  to be tool chatter rather than search intent. Preserved as the literal sentinel `"Empty"`
  matching DR-Synth (truthy to `reasoning.strip()`), so the row trains with
  `#Reasoning Trace: Empty` unless dropped by `reasoning_drop_prob`, rather than being
  stripped to base mode.

## Verifying a port or refactor

The paper training mix is the reference. A change to the builders should reproduce it exactly:

```bash
python -m acar_dataset.build.mix --rollouts 1,2,3 --r1 ... --r2 ... --r3 ... -o /tmp/check.jsonl
```

then compare `(query_id, global_qid, query, positive, negatives)` tuples against the known
good file. "It runs" is not evidence; "it reproduces 16,601 identical rows" is.
