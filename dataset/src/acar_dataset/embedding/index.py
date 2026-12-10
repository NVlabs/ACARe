# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a FAISS dense-retrieval index from a passage corpus using AgentIR-4B.

Designed to run as independent single-GPU jobs. Two modes:

  encode  (default)
      Each job encodes corpus[rank::world_size] and saves incremental checkpoint
      shards as tmp.rankN.partM.pkl. Existing part files are skipped on restart.
      Submit one job per rank (0 .. world_size-1).

  merge
      Collect all per-rank tmp shards, concatenate, write final index.*.pkl
      files, then delete tmp files. Run after all encode jobs have finished.

Usage — encode (one job per rank, 8 ranks total):
    python -m acar_dataset.embedding.index --mode encode \\
        --rank 0 --world-size 8 \\
        --corpus-dataset Tevatron/webshaper-fineweb-1m-corpus \\
        --model Tevatron/AgentIR-4B \\
        --output-dir ./data/faiss_agentir4b

Usage — merge (run once after all encode jobs finish):
    python -m acar_dataset.embedding.index --mode merge \\
        --world-size 8 \\
        --output-dir ./data/faiss_agentir4b

Output:
    ./data/faiss_agentir4b/index.0.pkl   (numpy array + docid list)
    ./data/faiss_agentir4b/index.1.pkl   ...
"""

from __future__ import annotations

import argparse
import logging
import math
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

# On-disk dtype for the stored embeddings, set from --store-dtype.
# Vectors are L2-normalised, so every component lies in [-1, 1] -- far inside fp16's
# range, and quantisation is uniform. Measured cost of fp16 over fp32: max cosine error
# 1.8e-5, top-50 neighbour overlap 99.98%. Halves the index (18GB -> 9.4GB for 4096-dim).
# FAISS IndexFlatIP requires float32, so readers must upcast -- use load_index_shard().
STORE_DTYPE = np.float16


def load_index_shard(path) -> tuple[np.ndarray, list]:
    """Load an index.*.pkl and return reps as float32, whatever dtype they were stored in.

    Handles both the legacy fp32 indexes and fp16 ones written after this change.
    """
    with open(path, "rb") as f:
        reps, docids = pickle.load(f)
    return np.asarray(reps, dtype=np.float32), docids


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------

def _load_corpus(dataset_name: str, data_files: Optional[str]) -> list[dict]:
    from datasets import load_dataset

    logger.info("Loading corpus: %s", dataset_name)
    ds = load_dataset(dataset_name, data_files=data_files, split="train") if data_files \
        else load_dataset(dataset_name, split="train")

    rows = [{"docid": str(row["docid"] if row.get("docid") is not None else row.get("id")),
             "text": row.get("text") or row.get("contents", "")} for row in ds]
    logger.info("Corpus loaded: %d passages.", len(rows))
    return rows


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

from acar_dataset.embedding.encode import EncoderSpec, encode_texts, load_encoder  # noqa: E402


# ---------------------------------------------------------------------------
# Incremental per-rank encoding with checkpoint shards
# ---------------------------------------------------------------------------

def _tmp_path(output_dir: Path, rank: int, part: int) -> Path:
    return output_dir / f"tmp.rank{rank}.part{part}.pkl"


def _encode_and_save(model, tokenizer, spec, texts: list[str], docids: list[str],
                     batch_size: int, max_length: int, device: str,
                     output_dir: Path, rank: int, shard_size: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    n_parts = math.ceil(len(texts) / shard_size)

    for part in range(n_parts):
        path = _tmp_path(output_dir, rank, part)
        if path.exists():
            logger.info("Rank %d: part %d/%d already saved — skipping.", rank, part, n_parts)
            continue

        start, end = part * shard_size, min((part + 1) * shard_size, len(texts))
        logger.info("Rank %d: encoding part %d/%d (%d passages)…", rank, part, n_parts, end - start)

        reps = encode_texts(model, tokenizer, texts[start:end], batch_size, max_length, device,
                            prefix=spec.passage_prefix, store_dtype=STORE_DTYPE,
                            log_prefix=f"Rank {rank} part {part}/{n_parts}: ")

        tmp_write = Path(str(path) + ".tmp")
        with open(tmp_write, "wb") as f:
            pickle.dump((reps, docids[start:end]), f, protocol=4)
        tmp_write.rename(path)
        logger.info("Rank %d: saved %s", rank, path)

    logger.info("Rank %d: all %d parts done.", rank, n_parts)


# ---------------------------------------------------------------------------
# Merge (run once after all encode jobs finish)
# ---------------------------------------------------------------------------

def _merge(output_dir: Path, world_size: int, shard_size: int) -> None:
    """Concatenate the per-rank tmp parts into final index.*.pkl shards.

    Streams: parts are accumulated into a buffer that is flushed as soon as it reaches
    ``shard_size`` rows, so peak memory is one output shard rather than the whole index.
    Holding every part and then concatenating needs ~2x the index size, which OOMs on a
    million-passage corpus (9.4 GB for 4096-dim fp16 -> ~19 GB peak).

    Part order is preserved: rank-major, then part-major, matching the docid order the
    interleaved corpus slice produced.
    """
    existing = sorted(output_dir.glob("index.*.pkl"))
    if existing:
        logger.info("Final shards already exist (%d files) — nothing to do.", len(existing))
        return

    logger.info("Merging shards from %d ranks…", world_size)
    buf_reps: list[np.ndarray] = []
    buf_docids: list = []
    buf_rows = 0
    shard_idx = 0
    total = 0

    def flush() -> None:
        nonlocal buf_reps, buf_docids, buf_rows, shard_idx
        if not buf_docids:
            return
        path = output_dir / f"index.{shard_idx}.pkl"
        reps = np.concatenate(buf_reps, axis=0)
        with open(path, "wb") as f:
            pickle.dump((reps, buf_docids), f, protocol=4)
        logger.info("Wrote %s (%d docs)", path, len(buf_docids))
        shard_idx += 1
        buf_reps, buf_docids, buf_rows = [], [], 0

    for rank in range(world_size):
        part = 0
        while True:
            path = _tmp_path(output_dir, rank, part)
            if not path.exists():
                if part == 0:
                    logger.warning("No tmp files found for rank %d — skipping.", rank)
                break
            with open(path, "rb") as f:
                reps, docids = pickle.load(f)
            buf_reps.append(reps)
            buf_docids.extend(docids)
            buf_rows += len(docids)
            total += len(docids)
            if buf_rows >= shard_size:
                flush()
            part += 1
    flush()

    logger.info("Merged %d passages into %d final shards.", total, shard_idx)

    # Clean up tmp files only once every final shard is safely on disk.
    for rank in range(world_size):
        part = 0
        while True:
            path = _tmp_path(output_dir, rank, part)
            if not path.exists():
                break
            path.unlink()
            part += 1

    logger.info("Merge complete. %d final shards in %s", shard_idx, output_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global STORE_DTYPE
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    STORE_DTYPE = {"float16": np.float16, "float32": np.float32}[args.store_dtype]
    logger.info("Storing embeddings on disk as %s", np.dtype(STORE_DTYPE).name)

    output_dir = Path(args.output_dir)

    if args.mode == "merge":
        _merge(output_dir, args.world_size, args.final_shard_size)
        return

    # encode mode
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    corpus = _load_corpus(args.corpus_dataset, args.corpus_data_files)

    # Interleaved slice: rank gets corpus[rank::world_size]
    my_rows = corpus[args.rank::args.world_size]
    logger.info("Rank %d/%d: %d passages to encode.", args.rank, args.world_size, len(my_rows))

    spec = EncoderSpec.for_model(args.model, pooling=args.pooling, dtype=args.torch_dtype,
                                 passage_prefix=args.passage_prefix)
    model, tokenizer = load_encoder(spec, device)
    _encode_and_save(model, tokenizer, spec,
                     [r["text"] for r in my_rows], [r["docid"] for r in my_rows],
                     args.batch_size, args.max_length, device,
                     output_dir, args.rank, args.shard_size)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build FAISS index (single-GPU per rank).")
    p.add_argument("--mode", default="encode", choices=["encode", "merge"])
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=8)
    p.add_argument("--corpus-dataset", default="Tevatron/webshaper-fineweb-1m-corpus")
    p.add_argument("--corpus-data-files", default=None)
    p.add_argument("--model", default="Tevatron/AgentIR-4B")
    p.add_argument("--passage-prefix", default=None,
                   help="Override the passage prompt. Default: inferred from the model repo.")
    p.add_argument("--pooling", default=None, choices=["mean", "cls", "eos"],
                   help="Override pooling. Default: inferred from the model repo.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--shard-size", type=int, default=20_000,
                   help="Passages per incremental checkpoint shard per rank.")
    p.add_argument("--final-shard-size", type=int, default=500_000,
                   help="Passages per final index.*.pkl shard (merge mode only).")
    p.add_argument("--torch-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--store-dtype", default="float16", choices=["float16", "float32"],
                   help="On-disk dtype of the embeddings. Vectors are L2-normalised so fp16 "
                        "is safe (max cosine error 1.8e-5); readers upcast for FAISS.")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


if __name__ == "__main__":
    main()
