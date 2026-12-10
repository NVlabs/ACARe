# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-memory passage truncation for prompt assembly.

THE INVARIANT: truncation happens here, on a copy, immediately before a prompt is built.
It must never be persisted. Stored artifacts -- candidate files, judge unions, mined
datasets -- keep whole documents, and each consumer caps text at its own budget when it
prompts.

This is not a style preference. The oracle's 512-token prompt budget was once written
into the judge-union file, and from there into every mined dataset, so training ran on
passages capped at 512 tokens while the hand-labelled source averaged 2,181. The models
silently learned from a third of each document.
"""
from __future__ import annotations

from typing import Any

_TOKENIZERS: dict[str, Any] = {}


def get_tokenizer(name: str):
    """Cache tokenizers BY NAME.

    The original kept one global slot, so the second distinct tokenizer requested in a
    process silently returned the first -- e.g. grading with Qwen3-0.6B after the oracle
    had loaded a different one would truncate against the wrong vocabulary.
    """
    tok = _TOKENIZERS.get(name)
    if tok is None:
        from transformers import AutoTokenizer
        tok = _TOKENIZERS[name] = AutoTokenizer.from_pretrained(name)
    return tok


def truncate_candidates(candidates: list[dict[str, Any]], max_tokens: int,
                        tok_name: str) -> list[dict[str, Any]]:
    """Return candidates with each ``text`` cut to ``max_tokens``.

    EVERY candidate is shallow-copied, whether or not it needed cutting, and so is the
    list. Copying only the ones that changed would return a mix of fresh dicts and
    aliases of the caller's records, so whether a later mutation leaked back into the
    source would depend on document length -- the kind of difference that shows up as an
    intermittent bug on long documents only. Uniform copying makes the result safe to
    mutate regardless.

    Shallow is deliberate and sufficient: only ``text`` is rewritten, and it is replaced
    rather than mutated in place. Nested values are still shared, so do not mutate those
    through the result.

    ``max_tokens <= 0`` disables truncation but still copies, so the contract does not
    change with the flag.

    Untruncated, a ~54-doc listwise prompt reaches 100k-220k tokens, which drove a 13.6%
    rate of empty oracle responses. The paper works with 512-token snippets.
    """
    if max_tokens <= 0:
        return [dict(c) for c in candidates]
    tok = get_tokenizer(tok_name)
    out = []
    for c in candidates:
        ids = tok.encode(c.get("text") or "", add_special_tokens=False)
        c = dict(c)
        if len(ids) > max_tokens:
            c["text"] = tok.decode(ids[:max_tokens])
        out.append(c)
    return out
