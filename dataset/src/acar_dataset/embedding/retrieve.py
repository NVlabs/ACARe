# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieve top-k candidates per sub-query from a dense index.

One implementation of each step -- index loading, encoder loading, query formatting,
encoding, search, corpus text lookup -- shared by both entry points:

  batch_retrieve()  library call for programmatic batch retrieval
  main()            CLI that additionally prepends known positives and writes JSONL

main() composes batch_retrieve() rather than repeating it; the CLI's extra work
(positive prepending, WebShaper gold lookup, output format) is post-processing on the
returned candidates.

Model differences are configuration, not separate code paths. EncoderSpec carries the
pooling mode, the query formatting style, and any query prompt, auto-detected from the
model repo where it publishes them:

  Tevatron/AgentIR-4B, Qwen3-Embedding-8B   eos pooling, "Instruct: …\\nQuery:" templates
  nvidia/Nemotron-3-Embed-8B-BF16           mean pooling, "query: " prompt

Usage:
    python -m acar_dataset.embedding.retrieve \\
        --input   ./data/agentir_with_context \\
        --output  ./data/retrieved.jsonl \\
        --faiss-index "./data/faiss_nemotron3_embed_8b/index.*.pkl" \\
        --model nvidia/Nemotron-3-Embed-8B-BF16 \\
        --retrieve-top-k 50
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import logging
import pickle
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Corpus encoding and query encoding must agree on pooling, dtype and prompts, so the
# encoder setup lives in encode.py and both sides import it.
from acar_dataset.embedding.encode import (  # noqa: E402
    EncoderSpec,
    encode_texts,
    format_queries,
    load_encoder,
)

# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

def load_index(index_glob: str):
    """Load pickled (reps, docids) shards into one FAISS index; move to GPU when present."""
    import faiss
    import numpy as np
    from tevatron.retriever.searcher import FaissFlatSearcher

    index_files = sorted(glob.glob(index_glob))
    if not index_files:
        raise FileNotFoundError(f"No FAISS index files matched: {index_glob}")
    logger.info("Loading FAISS index from %d shard(s)…", len(index_files))

    with open(index_files[0], "rb") as f:
        reps0, lookup0 = pickle.load(f)
    retriever = FaissFlatSearcher(np.asarray(reps0))
    # FaissFlatSearcher.__init__ only records the dimension; vectors must be added.
    retriever.add(np.asarray(reps0, dtype=np.float32))
    lookup: list = list(lookup0)
    for path in index_files[1:]:
        with open(path, "rb") as f:
            reps, lk = pickle.load(f)
        retriever.add(np.asarray(reps, dtype=np.float32))
        lookup.extend(lk)
    logger.info("FAISS index loaded: %d vectors.", len(lookup))

    try:
        if faiss.get_num_gpus() >= 1:
            co = faiss.GpuClonerOptions()
            co.useFloat16 = True
            retriever.index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0,
                                                     retriever.index, co)
            logger.info("FAISS index moved to GPU.")
    except Exception as exc:
        logger.warning("Could not move FAISS to GPU: %s", exc)
    return retriever, lookup


def load_corpus(dataset_name: str, data_files: Optional[str]) -> tuple[dict, dict]:
    """Return (docid -> text, url -> docid). The url map is empty when the corpus has no urls."""
    from datasets import load_dataset

    logger.info("Loading corpus: %s (data_files=%s)", dataset_name, data_files)
    ds = (load_dataset(dataset_name, data_files=data_files, split="train")
          if data_files else load_dataset(dataset_name, split="train"))
    docid_to_text: dict[str, str] = {}
    url_to_docid: dict[str, str] = {}
    for row in ds:
        did = str(row["docid"] if row.get("docid") is not None else row.get("id"))
        docid_to_text[did] = row.get("text") or row.get("contents", "")
        url = row.get("url") or row.get("link", "")
        if url:
            url_to_docid[url] = did
    logger.info("Corpus loaded: %d docs, %d with URLs.", len(docid_to_text), len(url_to_docid))
    return docid_to_text, url_to_docid


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def batch_retrieve(
    rows: list[dict[str, Any]],
    index_path: str,
    model_name: str,
    dataset_name: str,
    corpus_data_files: Optional[str],
    k: int,
    batch_size: int = 64,
    use_reasoning: bool = True,
    spec: Optional[EncoderSpec] = None,
    docid_to_text: Optional[dict] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Encode every query once, run one FAISS search, return {query_id: [candidates]}.

    The GPU model is released before returning so downstream stages can reuse GPU memory.

    ``spec`` and ``docid_to_text`` let a caller that has already built them pass them in;
    both are constructed here when omitted.
    """
    import torch

    spec = spec or EncoderSpec.for_model(model_name)
    if docid_to_text is None:
        docid_to_text, _ = load_corpus(dataset_name, corpus_data_files)

    retriever, lookup = load_index(index_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_encoder(spec, device)

    query_texts = format_queries(rows, spec, tokenizer, use_reasoning=use_reasoning)
    reps = encode_texts(model, tokenizer, query_texts, batch_size, spec.max_length, device,
                        add_special_tokens=spec.query_style != "qwen3_chat",
                        store_dtype="float32")

    logger.info("Running FAISS search (top-%d)…", k)
    scores_all, indices_all = retriever.search(reps, k)

    del model, retriever
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results: dict[str, list[dict[str, Any]]] = {}
    for row, scores, indices in zip(rows, scores_all, indices_all):
        results[row["query_id"]] = [
            {"docid": str(lookup[idx]), "score": float(score),
             "text": docid_to_text.get(str(lookup[idx]), "")}
            for score, idx in zip(scores, indices)
            if idx >= 0
        ]
    logger.info("Batch retrieval complete for %d queries.", len(results))
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Top-k dense retrieval for sub-queries.")
    p.add_argument("--input", required=True, help="HF dataset dir or JSONL of query rows.")
    p.add_argument("--output", required=True, help="Output JSONL path.")
    p.add_argument("--faiss-index", required=True, help="Glob for index pkl shards.")
    p.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    p.add_argument("--pooling", default=None, choices=["eos", "mean", "cls"],
                   help="Override the pooling inferred from the model repo.")
    p.add_argument("--query-style", default=None,
                   choices=["qwen3_chat", "instruct", "prefix", "plain"],
                   help="Override the query formatting inferred from the model repo.")
    p.add_argument("--query-max-length", type=int, default=8192)
    p.add_argument("--torch-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--use-reasoning", action="store_true",
                   help="Fold each row's reasoning trace into its query.")
    p.add_argument("--corpus-dataset", default="Tevatron/webshaper-fineweb-1m-corpus")
    p.add_argument("--corpus-data-files", default=None)
    p.add_argument("--webshaper-dataset", default="Alibaba-NLP/WebShaper")
    p.add_argument("--retrieve-top-k", type=int, default=50)
    p.add_argument("--no-prepend", action="store_true",
                   help="Do not prepend known positives ahead of the retrieved candidates.")
    p.add_argument("--no-text", action="store_true",
                   help="Emit docids and scores only, no passage text.")
    p.add_argument("--shard-rank", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from datasets import load_from_disk

    spec = EncoderSpec.for_model(args.model, pooling=args.pooling, query_style=args.query_style,
                                 dtype=args.torch_dtype, max_length=args.query_max_length)

    logger.info("Loading dataset: %s", args.input)
    if Path(args.input).is_dir():
        rows = list(load_from_disk(args.input))
    else:
        with open(args.input) as f:
            rows = [json.loads(line) for line in f]
    if args.shard_count > 1:
        rows = [r for i, r in enumerate(rows) if i % args.shard_count == args.shard_rank]
        logger.info("Shard %d/%d: %d rows.", args.shard_rank, args.shard_count, len(rows))
    logger.info("Dataset: %d rows.", len(rows))

    docid_to_text, url_to_docid = load_corpus(args.corpus_dataset, args.corpus_data_files)

    retrieved = batch_retrieve(
        rows=rows, index_path=args.faiss_index, model_name=args.model,
        dataset_name=args.corpus_dataset, corpus_data_files=args.corpus_data_files,
        k=args.retrieve_top_k, batch_size=args.batch_size,
        use_reasoning=args.use_reasoning, spec=spec, docid_to_text=docid_to_text)

    ws_qid_to_docids = _load_webshaper_positives(args.webshaper_dataset, url_to_docid) \
        if (url_to_docid and not args.no_prepend) else {}

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fout:
        for row in rows:
            qid = row["query_id"]
            # Two input schemas carry the same labels under different names: the HF
            # dataset form (positive_passages/negative_passages) and the inline JSONL form
            # (pos_doc/neg_doc). Reading only the first silently emits empty label lists
            # for the second, which the retrieval itself does not notice.
            positives = row.get("positive_passages") or row.get("pos_doc") or []
            negatives = row.get("negative_passages") or row.get("neg_doc") or []

            candidates: list[dict[str, Any]] = []
            seen: set[str] = set()

            def add(did: str, text: str) -> None:
                if did in seen:
                    return
                c = {"docid": did}
                if not args.no_text:
                    c["text"] = text
                candidates.append(c)
                seen.add(did)

            if not args.no_prepend:
                # 1. the row's own oracle-selected positive(s)
                for pos in positives:
                    did = str(pos["docid"])
                    add(did, pos.get("text") or docid_to_text.get(did, ""))
                # 2. WebShaper global positives that exist in this corpus
                ws_qid = qid.rsplit("_turn", 1)[0]
                for did in ws_qid_to_docids.get(ws_qid, []):
                    if docid_to_text.get(did):
                        add(did, docid_to_text[did])
            # 3. retrieved candidates
            for c in retrieved.get(qid, []):
                add(str(c["docid"]), c.get("text", ""))

            fout.write(json.dumps({
                "query_id": qid,
                "candidates": candidates,
                "positive_docids": [str(x["docid"]) for x in positives],
                "negative_docids": [str(x["docid"]) for x in negatives],
            }, ensure_ascii=False) + "\n")

    logger.info("Saved %d records to %s.", len(rows), output_path)


def _load_webshaper_positives(dataset_name: str, url_to_docid: dict) -> dict[str, list[str]]:
    """Map each WebShaper question id to the corpus docids of its gold URLs."""
    from datasets import load_dataset

    logger.info("Loading WebShaper: %s", dataset_name)
    ds = load_dataset(dataset_name, split="main")
    out: dict[str, list[str]] = {}
    total = missing = 0
    for row in ds:
        raw = row.get("urls", "[]")
        try:
            urls = ast.literal_eval(raw) if isinstance(raw, str) else raw
        except Exception:
            urls = []
        docids = []
        for u in urls:
            total += 1
            did = url_to_docid.get(u)
            if did is None:
                missing += 1
            else:
                docids.append(did)
        out[row["id"]] = docids
    logger.info("WebShaper: %d questions, %d gold URLs, %d not in corpus (%.1f%%).",
                len(out), total, missing, 100 * missing / total if total else 0)
    return out


if __name__ == "__main__":
    main()
