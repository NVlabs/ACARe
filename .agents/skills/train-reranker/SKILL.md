---
name: train-reranker
description: Launch or modify a Qwen3-Reranker finetune driven from this repo against an upstream NeMo AutoModel checkout - recipe overrides, temperature, context dropout, validation splits. Use when asked to start a training run, sweep a hyperparameter, point training at new data, or debug a run whose loss or validation looks wrong.
---

# Training the reranker

Full reference: `training/README.md`. Assumes the mix already exists; if not, build it via
`dataset/` first.

## The split of responsibility

The trainer AND the recipe live upstream in
[NVIDIA-NeMo/Automodel](https://github.com/NVIDIA-NeMo/Automodel) `main` (merged in
[PR #3786](https://github.com/NVIDIA-NeMo/Automodel/pull/3786), commit `03429168`). Use
`main` directly. This repo holds the data and a launcher. **Do not copy the recipe into this
repo** — a duplicate drifts from upstream and then nobody knows which is authoritative.
Override fields on the command line instead.

## Launch

```bash
export ACAR_AUTOMODEL=/path/to/Automodel     # main checkout (>= 03429168, PR #3786)
training/scripts/run_training.sh             # the mix from dataset/
training/scripts/run_training.sh --sample    # 15-row smoke
```

Read the `[launcher]` lines. They report which code, which recipe and which data are actually
in play — the first thing to check when a run behaves unlike its predecessor.

## Changing anything

Every recipe field is overridable, so a sweep needs no new files:

```bash
training/scripts/run_training.sh --temperature=0.5 --optimizer.lr=3e-6
```

The launcher already overrides `dataset.data_dir_list` and
`validation_dataset.data_dir_list`; both are needed because the recipe carves validation out
of the same file.

To reproduce the Paper Table 6 checkpoint (`nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B`):
upstream `qwen3_4b_reranker_agentir.yaml` defaults to `temperature: 0.3` and
`validation_fraction: 0.1`, whereas ACARe-4B used `--temperature=0.5` and trained the final
checkpoint on the full 16,601-row pool without a validation holdout (the example sweep above
uses `--optimizer.lr=3e-6`, while Paper Table 6 uses the recipe default `5e-6`).

## Things that have actually gone wrong

**Editing the upstream recipe in place.** It makes the run irreproducible from this repo and
dirties a checkout you may later want to rebase. Override instead.

**Pointing at the sample by accident.** `data/sample_mix.jsonl` is 15 rows, under one step at
`global_batch_size: 32`. The launcher warns; heed it.

**An older checkout predating PR 3786 (commit `03429168`).** Fails with `recipe not found`.
Use `main` directly — that PR supplies the model, the collator, the group-aware split and
the recipe.

**Moving temperature into the model config.** It belongs to the objective. The checkpoint
serializes as a plain `Qwen3ForCausalLM`, which stock HF and vLLM load while ignoring a
config temperature — training and inference then differ by exactly that factor. It is also a
reserved generation-config key, so `save_pretrained` refuses outright.

**Setting validation drop probabilities to 0.** They must mirror training, or the two losses
measure different prompt distributions and stop being comparable.

**Splitting validation on anything but `global_qid`.** That key is shared across every turn
of a trajectory and across all three rollouts of a question; any other key puts different
views of the same question on both sides.

**Precision and logit scaling.** Upstream `qwen3_4b_reranker_agentir.yaml` uses
`model.dtype: float32` with an FSDP2 bf16 `MixedPrecisionPolicy` (`param_dtype: bfloat16`,
`reduce_dtype: float32`, `output_dtype: bfloat16`), and the listwise loss scales logits in
fp32 before dividing by temperature. A run whose logged losses all land on the same lattice
points to bf16 logit scaling instead of fp32.

## CUDA / PyTorch version mismatch

`$ACAR_AUTOMODEL/.venv` may carry a torch built for a newer CUDA than the driver, which
surfaces as `Cuda is not available` at GPU-count detection, before any training code runs.
Point `ACAR_PY` at a venv whose torch matches the driver; `python -m` still imports
`nemo_automodel` from the checkout, so the code under test is unaffected.
