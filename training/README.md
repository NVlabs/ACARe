# Training

Finetunes `Qwen3-Reranker-4B` on the curated mix: one softmax per sub-query group over
1 positive and 7 hard negatives — a listwise objective, not pointwise.

**The trainer and the recipe both live upstream**, in
[NVIDIA-NeMo/Automodel](https://github.com/NVIDIA-NeMo/Automodel). This repo deliberately
keeps no copy of either. A duplicated recipe drifts from the upstream one within a release or
two and then nobody can say which is authoritative. What lives here is the *data* and a
launcher that points the upstream recipe at it.

Assumes the mix already exists. If it does not, build it first — see
[`../dataset/README.md`](../dataset/README.md).

## Setup

```bash
git clone https://github.com/NVIDIA-NeMo/Automodel.git
export ACAR_AUTOMODEL=/path/to/Automodel
```

The reranker merged into `NVIDIA-NeMo/Automodel` `main` in
[PR #3786](https://github.com/NVIDIA-NeMo/Automodel/pull/3786) (commit `03429168`), so use
`main` directly. That PR supplies `Qwen3RerankerForCausalReranking`, the context-aware
collator, the group-aware validation split, and the recipe below — only older checkouts
predating the merge fail at launch with `recipe not found`.

## Run

```bash
training/scripts/run_training.sh              # the mix from dataset/
training/scripts/run_training.sh --sample     # the 15-row synthetic fixture shipped here
```

The launcher resolves the checkout, the recipe and the data, and fails on any of them before
a model is loaded — a missing data file should cost a second, not a node-hour. It prints what
it resolved:

```
[launcher] code   : /path/to/Automodel (main @ 03429168)
[launcher] recipe : .../examples/retrieval/cross_encoder/qwen3_4b_reranker_agentir.yaml
[launcher] data   : .../data/mix.jsonl (16601 rows)
```

**The upstream recipe is never edited.** Its `data_dir_list` is a placeholder pointing at the
AgentIR release; the launcher overrides both dataset blocks on the command line
(`--dataset.data_dir_list=…`, `--validation_dataset.data_dir_list=…`), so the checkout stays
pristine and the run is reproducible from this repo alone.

Knobs: `ACAR_RECIPE` (a different recipe), `ACAR_DATA_FILE` (a specific mix), `ACAR_PY`
(interpreter, defaults to `$ACAR_AUTOMODEL/.venv/bin/python`), `ACAR_NPROC` (GPUs, default 8),
`ACAR_ENV` (a file holding `WANDB_API_KEY`; falls back to `$ACAR_AUTOMODEL/.env`).

Any recipe field can be overridden the same way, so a sweep needs no new files:

```bash
ACAR_NPROC=8 training/scripts/run_training.sh --temperature=0.5 --optimizer.lr=3e-6
```

**Reproducing the Paper Table 6 checkpoint**
(`nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B`): upstream
`qwen3_4b_reranker_agentir.yaml` defaults to `temperature: 0.3` and
`validation_fraction: 0.1`. ACARe-4B used `--temperature=0.5` and trained the final
checkpoint on the full 16,601-row pool without a validation holdout (note also that the
example sweep above uses `--optimizer.lr=3e-6`, whereas Paper Table 6 uses the recipe default
`5e-6`).

## The data

`data/sample_mix.jsonl` contains 15 synthetic rows over two fictional questions, with
all three rollout identifiers represented. It exercises the schema and launcher without
redistributing source corpus or trajectory text. It is **not a training set** and its short
passages do not represent production sequence lengths or model quality. At
`global_batch_size: 32` it is under one step, and the launcher says so.

The existing sampler can select a small local fixture from a full mix without changing
its original interface:

```bash
python dataset/scripts/make_sample.py <full-mix.jsonl> -o <sample-output.jsonl> -n 2
```

Do not redistribute a generated sample unless the underlying data license permits it.

## What the upstream defaults mean

Reading the recipe is worthwhile; three settings are easy to get wrong.

**Temperature is a training-objective knob, not a model one.** It divides the listwise logits
before cross-entropy and never reaches the checkpoint, so the exported model scores exactly
what it was trained to score. Do not move it into the model config: the reranker serializes
as a plain `Qwen3ForCausalLM` so it loads in vLLM and stock HF, and those loaders would
silently ignore a temperature there — training and inference would then disagree by exactly
that factor. It is also a reserved generation-config key, so `save_pretrained` rejects it.

**The two drop probabilities are what make one model cover four prompt modes.** Each context
field — the reasoning trace, the originating question — is dropped independently per query,
so at 0.5/0.5 the model sees all four combinations at roughly equal rates, and the
instruction line is chosen to match whatever survived. Validation must use the *same*
probabilities; setting them to 0 to "see full context" measures a mode the model is never
scored in during training.

**`validation_group_key: global_qid` matters more than `validation_fraction`.** That key is
shared across every turn of a trajectory *and* across all three rollouts of the same
question. Splitting on anything else puts different views of the same question on both sides
of the boundary and the validation loss stops meaning anything.
