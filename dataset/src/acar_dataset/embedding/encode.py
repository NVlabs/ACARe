# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Encoder setup shared by corpus indexing (index.py) and query retrieval (retrieve.py).

Both sides must agree on pooling, dtype and prompts or the vectors are not comparable, so
those live here once rather than in either caller.

A model's conventions are configuration, not code: EncoderSpec.for_model reads the pooling
mode and query/passage prompts from the model repo where it publishes them, so supporting
a new checkpoint is a --model flag.

    Tevatron/AgentIR-4B, Qwen3-Embedding-8B   eos pooling, "Instruct: ...\\nQuery:" templates
    nvidia/Nemotron-3-Embed-8B-BF16           mean pooling, "query: " / "passage: " prompts
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger(__name__)

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

QUERY_TASK = "Given a web search query, retrieve relevant passages that answer the query"
REASONING_TASK = (
    "Given a user's reasoning followed by a web search query, retrieve relevant passages "
    "that answer the query while incorporating the user's reasoning"
)


def read_st_config(model_name: str) -> tuple[str, str, str, bool]:
    """Return (query_prefix, passage_prefix, pooling, include_prompt) from the model repo.

    Checkpoints published as Sentence Transformers models carry their pooling mode and
    prompts in-repo. Repos shipping neither file fall back to no prefixes and the caller's
    default pooling, which is what the Tevatron-trained retrievers use.
    """
    from transformers.utils import cached_file

    q = p = ""
    pooling = ""
    include_prompt = True

    try:
        path = cached_file(model_name, "config_sentence_transformers.json")
        prompts = json.load(open(path)).get("prompts") or {}
        q = prompts.get("query", "")
        p = prompts.get("document", prompts.get("passage", ""))
    except Exception:
        logger.debug("No config_sentence_transformers.json for %s", model_name)

    try:
        path = cached_file(model_name, "1_Pooling/config.json")
        pc = json.load(open(path))
        include_prompt = bool(pc.get("include_prompt", True))
        if pc.get("pooling_mode_cls_token"):
            pooling = "cls"
        elif pc.get("pooling_mode_lasttoken"):
            pooling = "eos"
        elif pc.get("pooling_mode_mean_tokens"):
            pooling = "mean"
    except Exception:
        logger.debug("No 1_Pooling/config.json for %s", model_name)

    return q, p, pooling, include_prompt


@dataclass
class EncoderSpec:
    """How to load a retriever and how to phrase text for it.

    ``query_style`` selects query formatting (used by retrieve.py):
      qwen3_chat  chat template wrapping "Instruct: {task}\\nQuery: {q}"
      instruct    plain "Instruct: {task}\\nQuery:{q}" prefix
      prefix      the model's own short prompt, e.g. "query: "
      plain       raw query text
    """

    model_name: str
    pooling: str = "eos"
    normalize: bool = True
    dtype: str = "float16"
    query_prefix: str = ""
    passage_prefix: str = ""
    query_style: str = "instruct"
    max_length: int = 8192

    @classmethod
    def for_model(cls, model_name: str, **overrides) -> "EncoderSpec":
        """Infer pooling and prompts from the model repo, then apply explicit overrides."""
        q_prefix, p_prefix, pooling, _ = read_st_config(model_name)
        spec = cls(model_name=model_name)
        if pooling:
            spec.pooling = pooling
        if q_prefix or p_prefix:
            spec.query_prefix, spec.passage_prefix = q_prefix, p_prefix
            spec.query_style = "prefix"
        elif "qwen3-embedding" in model_name.lower() or "qwen3_embedding" in model_name.lower():
            spec.query_style = "qwen3_chat"
        for k, v in overrides.items():
            if v is not None:
                setattr(spec, k, v)
        logger.info("EncoderSpec %s: pooling=%s style=%s query_prefix=%r passage_prefix=%r",
                    model_name, spec.pooling, spec.query_style,
                    spec.query_prefix, spec.passage_prefix)
        return spec


def load_encoder(spec: EncoderSpec, device: str):
    """Load the retriever through Tevatron's DenseModel, configured by ``spec``.

    DenseModel implements every pooling mode these checkpoints use (``mean`` for
    Nemotron-3-Embed, ``eos`` for the Tevatron-trained retrievers) and the L2
    normalisation, so the only model-specific work left is prepending the prompt.
    """
    from tevatron.retriever.modeling import DenseModel
    from transformers import AutoTokenizer

    dtype = _DTYPES.get(spec.dtype, torch.float32)
    logger.info("Loading encoder %s (pooling=%s, dtype=%s) on %s",
                spec.model_name, spec.pooling, spec.dtype, device)
    model = DenseModel.load(spec.model_name, pooling=spec.pooling, normalize=spec.normalize,
                            torch_dtype=dtype).to(device).eval()
    # Left padding is required by eos pooling; mean pooling is padding-side agnostic
    # because the attention mask selects the real tokens, so one setting serves both.
    tokenizer = AutoTokenizer.from_pretrained(spec.model_name, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer


@torch.no_grad()
def encode_texts(model, tokenizer, texts: list[str], batch_size: int, max_length: int,
                 device: str, prefix: str = "", add_special_tokens: bool = True,
                 store_dtype=np.float32, log_prefix: str = "") -> np.ndarray:
    """Encode ``texts``, prepending ``prefix`` before tokenisation.

    The prefix is prepended before tokenising so truncation counts it, matching how these
    models were trained and evaluated (Sentence Transformers pools the prompt tokens too
    when the repo sets ``include_prompt``).
    """
    all_reps: list[np.ndarray] = []
    n_batches = math.ceil(len(texts) / batch_size)
    for i in range(n_batches):
        batch = texts[i * batch_size: (i + 1) * batch_size]
        if prefix:
            batch = [prefix + t for t in batch]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length,
                        return_tensors="pt", add_special_tokens=add_special_tokens)
        enc = {k: v.to(device) for k, v in enc.items()}
        reps = model.encode_passage(enc)
        # .float() before .numpy(): numpy has no bfloat16, so a bf16 model's reps raise
        # "unsupported ScalarType BFloat16". Upcasting here also means the stored vector is
        # rounded once (fp32 -> store_dtype) instead of twice.
        all_reps.append(reps.float().cpu().numpy().astype(store_dtype, copy=False))
        if (i + 1) % 50 == 0:
            logger.info("%sEncoded %d / %d batches", log_prefix, i + 1, n_batches)
    return np.concatenate(all_reps, axis=0)


def format_queries(rows: list[dict], spec: EncoderSpec, tokenizer,
                   use_reasoning: bool = False) -> list[str]:
    """Render each row's query in the form its encoder expects."""
    out = []
    for r in rows:
        q = r["query"]
        reasoning = (r.get("reasoning") or "").strip() if use_reasoning else ""
        if spec.query_style == "prefix":
            body = f"Reasoning: {reasoning}\n\nQuery: {q}" if reasoning else q
            out.append(spec.query_prefix + body)
        elif spec.query_style == "plain":
            out.append(f"Reasoning: {reasoning}\n\nQuery: {q}" if reasoning else q)
        elif spec.query_style == "qwen3_chat":
            task = REASONING_TASK if reasoning else QUERY_TASK
            body = f"Reasoning: {reasoning}\n\nQuery: {q}" if reasoning else q
            out.append(tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Instruct: {task}\nQuery: {body}"}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False))
        else:  # instruct
            if reasoning:
                out.append(f"Instruct: {REASONING_TASK}\nQuery:Reasoning: {reasoning}\nQuery: {q}")
            else:
                out.append(f"Instruct: {QUERY_TASK}\nQuery:{q}")
    return out
