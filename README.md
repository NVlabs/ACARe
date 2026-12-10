# ACARe: Agent-Context-Aware Reranker for Iterative Search

[![ACARe 4B model on Hugging Face](https://img.shields.io/badge/Hugging_Face-ACARe_4B-FFD21E?logo=huggingface)](https://huggingface.co/nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B)
[![ACARe preprint on arXiv](https://img.shields.io/badge/arXiv-2610.35840-B31B1B)](https://arxiv.org/abs/2610.35840)

Companion repository for the preprint [**ACARe: Agent-Context-Aware Reranker for Iterative Search**](https://arxiv.org/abs/2610.35840)
and the released checkpoint [**nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B**](https://huggingface.co/nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B).

Orchestrates the three parts of the context-aware reranker work: curating the training data,
training the model, and evaluating it.

The reranker scores a `(sub-query, passage)` pair using the *context* the sub-query came from
— the reasoning trace that motivated it and the originating question — rather than the
sub-query alone. Training data therefore has to come from real agent trajectories, which is
what most of the curation pipeline exists to produce.

| part | what it does |
|------|--------------|
| [`dataset/`](dataset/) | agent rollouts, oracle reranking, negative mining, the r1/r2/r3 training mix |
| [`training/`](training/) | data and a launcher that drives the upstream NeMo AutoModel recipe |
| [`evaluation/`](evaluation/) | one-shot and agentic benchmark runs through retrieval-bench |
| [`external/AgentIR`](external/AgentIR) | pinned public AgentIR with bundled adaptations, whose agent stack drives the rollouts |

Each part has its own `README.md` and a `SKILL.md` runbook.

This is a research-support code repository. The full training data and search indexes are not
bundled here; the trained 4B checkpoint is available on Hugging Face at
[`nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B`](https://huggingface.co/nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B).

## Getting started

The rollout imports the pinned AgentIR submodule with ACARe’s source patches.
From the repository root, install the locked Linux x86-64 environments with uv and
Python 3.11 or 3.12 for the rollout client and Python 3.11 for serving. The server
uses a different Torch build and vLLM permits current setuptools on Python 3.11.

```bash
git submodule update --init --recursive
scripts/prepare_agentir.sh
uv sync --locked --project dataset/rollout --python 3.12
uv sync --locked --project dataset/serving --python 3.11
export ACAR_PY="$PWD/dataset/rollout/.venv/bin/python"
export ACAR_SERVE_PY="$PWD/dataset/serving/.venv/bin/python"
export PYTHONPATH="$PWD/external/AgentIR${PYTHONPATH:+:$PYTHONPATH}"
```

See the [AgentIR adaptation notes](patches/agentir/README.md) for upstream
provenance and instructions for using a separate research checkout.

## Where to start reading

For the data: [`dataset/README.md`](dataset/README.md) explains the three rollouts and what a
training row contains. `dataset/scripts/make_mix.sh` rebuilds the mix from mined files and
verifies it against the collator's contract.

For evaluation: [`evaluation/README.md`](evaluation/README.md). The benchmark harness lives in
[NVIDIA/NeMo-Retriever](https://github.com/NVIDIA/NeMo-Retriever/tree/main/retrieval-bench)
(with ACARe's reranker, context-mode, and benchmark extensions in open
[PR #2889](https://github.com/NVIDIA/NeMo-Retriever/pull/2889)). Run both paths. The reported
experiments show one-shot ranking gains; those results are specific to that setup. What is
specific to the **agentic** path is context conditioning: only there do sub-queries carry the
reasoning trace and originating question the model was trained to read.

For training: [`training/README.md`](training/README.md). The trainer and the recipe live in
[NVIDIA-NeMo/Automodel](https://github.com/NVIDIA-NeMo/Automodel) (added by
[PR #3786](https://github.com/NVIDIA-NeMo/Automodel/pull/3786)); this repo points that recipe
at the curated mix rather than keeping a copy of it.

## Citation

If you use ACARe in your research, please cite:

```bibtex
@misc{sharifymoghaddam2026acare,
  title = {{ACARe}: Agent-Context-Aware Reranker for Iterative Search},
  author = {Sahel Sharifymoghaddam and Yauhen Babakhin and Reza Esfandiarpoor and Oliver Holworthy and Jimmy Lin and Bo Liu},
  year = {2026},
  eprint = {2610.35840},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR},
  url = {https://arxiv.org/abs/2610.35840}
}
```

## License

The NVIDIA-authored code and documentation in this repository are licensed under the
[Apache License, Version 2.0](LICENSE), except where otherwise noted.

The released checkpoint
[`nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B`](https://huggingface.co/nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B)
is for research and development only and is governed by the Creative Commons
Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0).

AgentIR and the upstream material included in the bundled patches retain their
[MIT license and copyright notice](patches/agentir/LICENSE). Refer to the
[AgentIR adaptation notes](patches/agentir/README.md) for provenance.

External models, datasets, and dependencies remain subject to their own licenses.
