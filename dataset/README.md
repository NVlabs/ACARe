# Dataset curation

Produces the training mix for the context-aware reranker: one row per agent sub-query,
carrying the query, the reasoning trace that motivated it, the originating question, one
positive passage and seven hard negatives.

The mix is built from **three rollouts**. They are not three datasets — they are three ways
of labelling agent sub-queries, chosen so the pair r1/r2 isolates one variable.

| id | name | traces and sub-queries | candidate pool the labels came from |
|----|------|------------------------|-------------------------------------|
| r1 | `qwen3_rollout__qwen3_mined` | the released AgentIR DR-Synth data | as released |
| r2 | `qwen3_rollout__nemotron3_mined` | **same as r1, verbatim** | re-mined from Nemotron-3-Embed |
| r3 | `nemotron3_rollout__nemotron3_mined` | a new agent rollout over WebShaper seeds | Nemotron-3-Embed |

r1 and r2 differ in exactly one thing — the retriever that supplied the pool — so any
difference in a model trained on them is attributable to the mining retriever and nothing
else. r3 contributes new trajectories.

## Output schema

One JSON object per line. This is what `ContextAwareRetrievalDatasetConfig` loads and
`Qwen3ContextAwareRerankerCollator` reads:

```
query_id      {global_qid}_turn_{i}_rollout_{n}   unique across the merged mix
global_qid    the seed-question id                the validation split groups on this
rollout_id    which of the three produced the row
query         the agent's sub-query
reasoning     the trace that motivated it, or "Empty" if it was tool chatter
global_query  the originating question
pos_doc       [{docid, text}]                     exactly one
neg_doc       [{docid, text}] x 7                 exactly n_passages - 1
```

`global_qid` is shared across every turn of a trajectory **and** across all three rollouts of
the same question, so the group-aware split keeps a question's entire footprint on one side
of the train/validation boundary. A row that lost it would leak.

`reasoning == "Empty"` marks a trace an LLM classifier judged to be about the agent fighting
its tooling rather than about the search. The literal string `"Empty"` is preserved as a
sentinel matching DR-Synth — because `"Empty"` is truthy to `reasoning.strip()`, the row
survives and trains with `#Reasoning Trace: Empty` unless dropped by `reasoning_drop_prob`,
rather than being stripped to base mode; the sub-query is never dropped. Expect roughly
13–16% of rows.

## Layout

```
src/acar_dataset/
  paths.py        every filesystem location, all env-overridable
  embedding/      corpus encoding, FAISS index build, retrieval
  oracle/         listwise oracle reranking and its prompts
  judge/          answer-correctness judging
  rollout/        the agent rollout, trace classification, trajectory flattening
  build/          the per-rollout builders and the final mix
scripts/          SLURM launchers and the end-to-end wrapper
```

## Running it

For rollouts, retrieval, and serving, follow the [locked environment setup](../README.md#getting-started).
The rollout environment includes the dataset package. Activate it to run the commands below:

```bash
source dataset/rollout/.venv/bin/activate
```

For a standalone installation of the dataset utilities, run from the repository root:

```bash
pip install -e dataset/
```

Paths resolve through `acar_dataset.paths`. Generated artifacts default to `dataset/data`,
and large inputs default to the ignored `dataset/inputs` directory. Override either root
without changing code:

```bash
export ACAR_DATA=/scratch/me/acar-data     # what the pipeline produces
export ACAR_INPUTS=/shared/corpora         # the corpus and FAISS index it consumes
python -c "from acar_dataset import paths; print(paths.describe())"
```

See [`inputs/README.md`](inputs/README.md) for the expected local layout.

For model-calling stages, see [`INFERENCE.md`](INFERENCE.md) for the required model,
endpoint, and credential configuration.

### The last mile

If the three mined files already exist, one command produces the mix and verifies it:

```bash
dataset/scripts/make_mix.sh
```

It excludes the matching domain, merges, and checks the contract the collator depends on —
uniform `n_passages`, exactly one positive, no positive among the negatives, no blank
`global_qid`, no empty passage text — then prints the three yaml values to set. Failing here
costs seconds; failing at training step 0 costs a node.

### Producing the mined files

The commands below identify pipeline stages, not a complete reproduction recipe.
Use each module's `--help` for required arguments. For r2, configure matching index
and query encoders; the defaults select AgentIR and Qwen3, respectively.

**r1** — convert the released data:

```bash
python -m acar_dataset.build.r1_agentir_inline
```

**r2** — re-mine r1's sub-queries from a Nemotron pool. Needs GPUs for the first two stages:

```bash
python -m acar_dataset.embedding.index        # encode the corpus, write FAISS shards
python -m acar_dataset.embedding.retrieve     # deep (k=500) retrieval per sub-query
python -m acar_dataset.build.url_to_docid     # map WebShaper citations to docids
python -m acar_dataset.build.r2_oracle_pool   # retrieved top-50 + prepended global positives
python -m acar_dataset.oracle.rerank          # listwise oracle over each pool
python -m acar_dataset.build.r2_mine_rows     # rank-1 positive, bottom-7 negatives
```

**r3** — a new rollout. The agent is AgentIR's, from the `external/AgentIR` submodule:

```bash
python -m acar_dataset.build.r3_triplets          # WebShaper seeds -> question/answer/golds
python -m acar_dataset.rollout.agent_rollout      # trajectories (see scripts/, needs GPUs)
python -m acar_dataset.judge.answer               # did the agent answer the global question?
python -m acar_dataset.rollout.classify_reasoning # tool chatter -> "Empty"
python -m acar_dataset.build.mine_rows            # rank-1 positive, bottom-7 negatives
```

Only trajectories the judge marked correct contribute rows. `build.mine_rows` writes
`webshaper_{strict|inclusive}_top1_bottom7.jsonl`, whereas downstream `filter_domain.py`
and `mix.py` expect `r3_rollout_mined.jsonl`, so copy or rename the chosen variant to
`r3_rollout_mined.jsonl` before running `make_mix.sh`.
See [`JUDGING.md`](JUDGING.md) for the current input formats and the judge/miner
compatibility limitation before connecting these stages.

## How the rollout uses AgentIR

`rollout/agent_rollout.py` constructs AgentIR's own `FaissSearcher`, `SearchToolHandler` and
`MultiTurnReactAgent` from the pinned submodule. It drives Tongyi-DeepResearch under its
**native `<tool_call>` protocol**; under a generic ReAct scaffold the model fabricates its own
tool responses, which silently produces trajectories where no retrieval ever happened.

Tongyi tool-format compatibility still requires a real-run check; see
[outstanding Tongyi validation](../patches/agentir/README.md#outstanding-tongyi-validation).
Before trusting a rollout configuration, run the single-question smoke:

```bash
dataset/scripts/smoke_rollout.sh
```

The launcher retains the research workflow's model parameters and GPU layout. It honors
`ACAR_DATA` and `ACAR_INPUTS`; individual overrides are `ACAR_AGENTIR`, `ACAR_TRIPLETS`,
`ACAR_INDEX`, `ACAR_CORPUS`, `ACAR_PY`, and `ACAR_SERVE_PY`.
`ACAR_SERVE_PY` selects the serving interpreter in both launchers, with legacy
`SERVE_PY` accepted as a fallback.

Both launchers load the checkout's optional `.env` file before resolving configuration.
Assignments in that file override inherited environment variables. Use shell default-value
assignments there, such as `ACAR_PY=${ACAR_PY:-/path/to/python}`, if caller exports should
take precedence. Only source an environment file you trust.

`ACAR_SMOKE_OUT` selects a fresh run directory containing logs, the single-question input,
compilation caches, and output trajectories. It defaults to `$ACAR_DATA/smoke_acar_rollout`.
Set it to a path that does not exist; the launcher does not delete or overwrite prior output.

It uses the real index and the real corpus but a **stub oracle reranker**, so the whole agent
path can be exercised without a second multi-GPU allocation. It asserts the agent issued a
real sub-query and got back retrieved and reranked docids. Trajectories from a stub run
verify plumbing only — never use them as training data.

For the separate real-oracle mode, run `serve_oracle.sh <rendezvous_dir>` and set the same
path in `ORACLE_RDV` for the rollout launcher. Network access requires
`ACAR_ALLOW_REMOTE_BIND=1` and `ACAR_VLLM_API_KEY`.

The launcher serves and publishes a plain HTTP endpoint. `ACAR_VLLM_API_KEY`
authenticates requests; it does not encrypt the key, prompts, or responses.
Use direct HTTP only within a controlled, trusted cluster network, and restrict
access to the intended clients with a firewall. Do not expose this endpoint directly
to public or untrusted networks. Traffic crossing those networks requires TLS or an
encrypted tunnel, configured separately; this launcher does not set up either.

Set `ACAR_TRUST_REMOTE_CODE=1` only with
an inspected `ACAR_ORACLE_REVISION` or `ACAR_AGENT_REVISION`, respectively. That opt-in
requires a full 40-character commit SHA; branch names such as `main` are rejected.
The launchers check the revision format; reviewing the model code remains your responsibility.

## Excluding a domain

`build.filter_domain` removes documents whose corpus url matches `--pattern`, a
case-insensitive regex. It defaults to `nytimes` because that is what the paper training pool
excluded, but nothing in the module is specific to that publisher. Outputs are written beside
their inputs with `--suffix` (default `_filtered`) appended, so excluding a different domain
does not overwrite an existing run.

The policy differs per rollout because only some have a ranking to repair from:

* **r1** has no oracle ranking, so a dropped negative cannot be replaced — any row with a
  matching positive *or* negative is dropped.
* **r2 and r3** drop the row only when the *positive* matches. A matching negative is
  replaced by walking up the oracle ranking from just above the bottom-7 window, taking the
  first candidate that does not match, is not the row's own positive, and is not already
  among its negatives. Every row still carries exactly seven.
