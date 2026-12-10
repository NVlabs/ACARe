# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every filesystem location the curation pipeline touches, in one place.

The scripts this package was assembled from each carried their own absolute ``BASE``
constant pointing into a machine-specific directory, which made them unrunnable elsewhere and
made it impossible to tell, without reading every file, which artifacts the pipeline actually
depends on. Everything is resolved here instead, and every value is overridable by an
environment variable so a different machine or cluster needs no code change.

Two roots, because they have different lifetimes:

``ACAR_DATA``    what the pipeline PRODUCES -- trajectories, mined rows, the mix. Cheap to
                 delete and regenerate, so it defaults inside the repo checkout.
``ACAR_INPUTS``  the large inputs it CONSUMES -- the corpus and the FAISS index. They
                 default to ``dataset/inputs`` for a self-contained checkout and can be
                 redirected to shared storage without changing code.

Individual paths can be overridden one at a time (``ACAR_CORPUS``, ``ACAR_INDEX``) for the
common case of pointing at a different corpus without relocating everything else.
"""

from __future__ import annotations

import os
from pathlib import Path

_HERE = Path(__file__).resolve()
# src/acar_dataset/paths.py -> dataset/
_DATASET_DIR = _HERE.parents[2]

#: Produced artifacts. Safe to delete; the pipeline rebuilds them.
DATA = Path(os.environ.get("ACAR_DATA", _DATASET_DIR / "data"))

#: Large inputs, built once and reused.
INPUTS = Path(os.environ.get("ACAR_INPUTS", _DATASET_DIR / "inputs"))

#: The retrieval corpus: one JSON object per line with ``id``/``docid``, text, and ``url``.
#: The url field is what build.filter_domain joins on, so a corpus without it cannot be filtered.
CORPUS = Path(os.environ.get("ACAR_CORPUS", INPUTS / "agentir-corpus.jsonl"))

#: FAISS index shards written by ``acar_dataset.embedding.index``. A glob, not a directory,
#: because the index is sharded and every consumer expands it the same way.
INDEX_GLOB = os.environ.get("ACAR_INDEX", str(INPUTS / "faiss_nemotron3_embed_8b" / "index.*.pkl"))

#: Oracle listwise rankings, sharded per run.
ORACLE = Path(os.environ.get("ACAR_ORACLE", INPUTS / "oracle"))

#: Agent trajectories, one JSON per seed question.
TRAJECTORIES = Path(os.environ.get("ACAR_TRAJECTORIES", DATA / "trajectories"))

#: The WebShaper release, used as the seed questions for the new rollout.
WEBSHAPER_GLOB = os.environ.get(
    "ACAR_WEBSHAPER",
    str(Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        / "hub/datasets--Alibaba-NLP--WebShaper/snapshots/*/data/*.jsonl"))


def ensure(path: Path) -> Path:
    """Create ``path`` (or its parent, if it looks like a file) and return it."""
    target = path if not path.suffix else path.parent
    target.mkdir(parents=True, exist_ok=True)
    return path


def describe() -> str:
    """One-line-per-path summary, for a script to log before it does any work."""
    rows = [("DATA", DATA), ("INPUTS", INPUTS), ("CORPUS", CORPUS),
            ("INDEX_GLOB", INDEX_GLOB), ("ORACLE", ORACLE), ("TRAJECTORIES", TRAJECTORIES),
            ("WEBSHAPER_GLOB", WEBSHAPER_GLOB)]
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"  {k:<{width}}  {v}" for k, v in rows)
