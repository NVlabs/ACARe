# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Listwise oracle reranking of retrieved candidates, via any OpenAI-compatible model.

The oracle is whatever ``--model`` names (any OpenAI-compatible chat model). Nothing in
this module is specific to one provider; where model behaviour matters (thinking-budget
handling, temperature support, request extras) it is handled by capability, not by vendor,
and the observations are attributed inline.

Reads a retrieved-candidates JSONL, joins a dataset for query/reasoning/global_query
metadata, calls the reranker concurrently, and writes a JSONL output with:

  {
    "query_id": "...",
    "oracle_ordered_docids": ["...", ...],   // full candidate list in oracle order
    "positive_oracle_ranks": [2, ...],       // 0-indexed rank of each positive in oracle list
    "negative_oracle_ranks": [12, 5, ...],   // 0-indexed rank of each original AgentIR negative
    "n_candidates": 51,
    "raw_oracle_response": "..."             // raw LLM output for debugging
  }

Usage:
    python -m acar_dataset.oracle.rerank \\
        --candidates  ./data/r2_oracle_pool.jsonl \\
        --dataset     ./data/agentir_with_context \\
        --model       <litellm-model-id> \\
        --base-url    https://your-endpoint.example/v1 \\
        --output      ./data/oracle_ranks.jsonl \\
        [--shard-rank 0 --shard-count 1] \\
        [--concurrency 32] \\
        [--max-tokens 16384] \\
        [--num-retries 4] \\
        [--resume]
"""

from __future__ import annotations

from acar_dataset.oracle.prompts import (NEEDS_ANSWER, STYLES, build as build_prompt_for, parse_ranking,
                                        strip_thinking)
from acar_dataset.common.inference import (LLMResponse, add_llm_args, complete,
                                          linear_backoff)
from acar_dataset.common.truncate import truncate_candidates  # noqa: F401

import argparse
import asyncio
import json
import logging
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Each run must supply its own OpenAI-compatible endpoint with --base-url.
DEFAULT_BASE_URL = ""

# ── Paper-exact prompt (AgentIR arXiv 2603.04384, Figure 6) ──────────────────
# Verbatim from the paper. Inputs are (global question Q, its true answer A,
# probing sub-query q_t) — the reasoning trace is deliberately NOT included,
# matching §3.3 step 3: "We prompt the LLM with the current query qt, the global
# question Q, and Q's true answer A".






# ── Sub-query-primary prompt ────────────────────────────────────────────────
# A deliberate departure from the paper, kept alongside it rather than replacing it.
#
# The paper's prompt tells the oracle to rank "based on relevancy to the probing query,
# while prioritizing usefulness in helping the user correctly answer the complex
# question". That second clause makes the GLOBAL answer the tie-breaker, so the oracle
# promotes whichever passage states the final answer even when it does not address the
# sub-query. Measured on run 1: a labelled negative outranks the positive in 3.0% of
# queries and sits inside the top 10 in 23.8%, and hand-inspection traced the clearest
# inversions to exactly this clause (e.g. 90d1c4ef_turn2, where the rank-0 passage
# answers the global question but ignores the sub-query about lighting restrictions).
#
# Here the ordering criterion is the sub-query alone. Q and A are still supplied, but
# demoted to disambiguating context — they tell the oracle what the sub-query is
# *for*, without letting answer-bearing passages outrank on-topic ones.










async def oracle_call(
    candidates: list[dict[str, Any]],
    query: str,
    global_question: str,
    reasoning: Optional[str],
    model: str,
    base_url: str,
    api_key: str,
    max_tokens: int,
    num_retries: int,
    semaphore: asyncio.Semaphore,
    request_timeout: Optional[float] = None,
    prompt_style: str = "paper",
    correct_answer: str = "",
    min_coverage: float = 0.95,
    disable_thinking: bool = False,
    reasoning_effort: Optional[str] = None,
) -> Optional[tuple[list[int], str]]:
    """Return (1-indexed ranking, raw_response, response metadata), or None."""
    system, prompt = build_prompt_for(
        prompt_style, candidates, query, global_question,
        correct_answer=correct_answer, reasoning=reasoning)

    n_cand = len(candidates)

    def _ranking_text(r: LLMResponse) -> str:
        """The text the ranking should be read from.

        Any inline <think> block is dropped first: its deliberation carries [n] tokens in
        argument order, so leaving it in would let the coverage check below pass on
        tokens parse_ranking then ignores -- the validator and the parser must see the
        same string or a discarded response looks well-formed.

        Falls back to reasoning_content when the content carries no ranking, which is how
        thinking models that use a separate field report.
        """
        content = strip_thinking(r.content)
        return content if re.search(r"\[\d+\]", content) else (r.reasoning or content)

    def _check(r: LLMResponse) -> None:
        # An incomplete response is a FAILURE, not a ranking. parse_ranking() appends any
        # unlisted passages at the tail in raw candidate order, which fabricates positions
        # (an empty reply once fabricated "positive at rank 0", since candidates are
        # ordered positives-first). Require the oracle to actually rank most of the pool.
        raw = _ranking_text(r)
        covered = len({int(m) for m in re.findall(r"\[(\d+)\]", raw) if 1 <= int(m) <= n_cand})
        if covered < max(1, int(min_coverage * n_cand)):
            raise ValueError(f"oracle ranked only {covered}/{n_cand} passages")

    resp = await complete(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": prompt}],
        base_url=base_url, api_key=api_key, max_tokens=max_tokens,
        semaphore=semaphore, num_retries=num_retries, request_timeout=request_timeout,
        disable_thinking=disable_thinking, reasoning_effort=reasoning_effort,
        validate=_check,
        # The endpoints enforce a hard requests-per-minute ceiling; a short exponential
        # backoff just re-collides with it, so wait in fixed multiples instead.
        backoff=linear_backoff(30),
        label="oracle rerank",
    )
    if resp is None:
        return None
    raw = _ranking_text(resp)
    return parse_ranking(raw, n_cand), raw, resp.meta()


async def main_async(args: argparse.Namespace) -> None:
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        logger.error("API key env var %s is not set.", args.api_key_env)
        sys.exit(1)

    # Load candidates JSONL
    logger.info("Loading candidates: %s", args.candidates)
    candidates_by_qid: dict[str, dict] = {}
    with open(args.candidates) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                candidates_by_qid[rec["query_id"]] = rec
    logger.info("Loaded %d candidate records.", len(candidates_by_qid))

    # Load dataset for query/reasoning/global_query metadata
    dataset_path = Path(args.dataset)
    logger.info("Loading dataset: %s", dataset_path)
    if dataset_path.is_dir():
        from datasets import load_from_disk
        ds = load_from_disk(str(dataset_path))
        rows = list(ds)
    else:
        with open(dataset_path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    logger.info("Dataset: %d rows.", len(rows))

    # Shard
    if args.shard_count > 1:
        rows = rows[args.shard_rank :: args.shard_count]
        logger.info("Shard %d/%d: %d rows.", args.shard_rank, args.shard_count, len(rows))

    # Resume: load already-done query_ids
    output_path = Path(args.output)
    done_ids: set[str] = set()
    done_records: dict[str, dict] = {}
    if args.resume and output_path.exists():
        with open(output_path) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(rec["query_id"])
                    done_records[rec["query_id"]] = rec
        logger.info("Resuming: %d rows already done.", len(done_ids))

    semaphore = asyncio.Semaphore(args.concurrency)
    model = args.model
    base_url = args.base_url

    # WebShaper ground-truth answers, keyed by parent question uuid. Every style in
    # NEEDS_ANSWER conditions the oracle on (Q, A); only 'reasoning' omits it. The set
    # lives in prompts.py beside the builders because this gate was previously the
    # hard-coded pair ("paper", "subquery"), so balanced and all four cons_* styles
    # silently rendered an empty answer.
    answers_by_qid: dict[str, str] = {}
    if args.prompt_style in NEEDS_ANSWER:
        from datasets import load_dataset

        ws = load_dataset(args.webshaper, split=args.webshaper_split)
        answers_by_qid = {str(r["id"]): str(r["answer"]) for r in ws}
        logger.info("Loaded %d WebShaper answers for prompt style %r.",
                    len(answers_by_qid), args.prompt_style)
        # An empty answer still renders a syntactically valid prompt ("Correct Answer: "),
        # so a lookup miss is invisible in the output. Fail loudly instead.
        need = {r["query_id"].rsplit("_turn", 1)[0] for r in rows}
        missing = need - set(answers_by_qid)
        if missing:
            raise SystemExit(
                f"--prompt-style {args.prompt_style} needs the answer, but {len(missing)} of "
                f"{len(need)} parent questions have none (e.g. {sorted(missing)[:3]}). "
                f"Check --webshaper/--webshaper-split.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    async def process_row(row: dict) -> Optional[dict]:
        qid = row["query_id"]
        if qid in done_ids:
            return None

        cand_rec = candidates_by_qid.get(qid)
        if cand_rec is None:
            logger.warning("No candidates for %s; skipping.", qid)
            return None

        # Order follows AgentIR searchers/base.py: every passage (prepended AND
        # retrieved) is truncated to snippet_max_tokens first, duplicates are removed,
        # and only then is the window capped.
        candidates = truncate_candidates(cand_rec["candidates"], args.doc_max_tokens, args.tokenizer)
        _seen: set[str] = set()
        _dedup = []
        for _c in candidates:
            _d = str(_c.get("docid"))
            if _d not in _seen:
                _seen.add(_d)
                _dedup.append(_c)
        candidates = _dedup
        if args.max_candidates > 0:
            candidates = candidates[: args.max_candidates]
        # Optional deterministic shuffle, to measure listwise position bias. Seeded per
        # query so the permutation is reproducible across repeat runs.
        if args.shuffle_candidates:
            rng = random.Random(f"{args.shuffle_seed}:{qid}")
            candidates = list(candidates)
            rng.shuffle(candidates)
        positive_docids = cand_rec["positive_docids"]
        negative_docids = cand_rec["negative_docids"]

        query = row["query"]
        global_question = row.get("global_query") or ""
        reasoning = row.get("reasoning") or None

        result = await oracle_call(
            candidates=candidates,
            query=query,
            global_question=global_question,
            reasoning=reasoning,
            model=model,
            base_url=base_url,
            api_key=api_key,
            max_tokens=args.max_tokens,
            num_retries=args.num_retries,
            request_timeout=args.request_timeout,
            semaphore=semaphore,
            prompt_style=args.prompt_style,
            correct_answer=answers_by_qid.get(qid.rsplit("_turn", 1)[0], ""),
            min_coverage=args.min_rank_coverage,
            disable_thinking=args.disable_thinking,
            reasoning_effort=args.reasoning_effort,
        )
        if result is None:
            # Drop rather than emit a fabricated ranking; --resume will retry it.
            logger.warning("No usable oracle ranking for %s; dropping.", qid)
            return None
        ranking, raw, meta = result

        # Build oracle-ordered docid list (0-indexed)
        oracle_ordered = [str(candidates[r - 1]["docid"]) for r in ranking]
        rank_lookup: dict[str, int] = {did: i for i, did in enumerate(oracle_ordered)}

        positive_oracle_ranks = [rank_lookup.get(did) for did in positive_docids]
        negative_oracle_ranks = [rank_lookup.get(did) for did in negative_docids]

        result = {
            "query_id": qid,
            "oracle_ordered_docids": oracle_ordered,
            "positive_oracle_ranks": positive_oracle_ranks,
            "negative_oracle_ranks": negative_oracle_ranks,
            "n_candidates": len(candidates),
            "raw_oracle_response": raw,
            # Instrumentation: without these there is no way to tell whether thinking
            # actually fired, since the trace goes to reasoning_content and only ever
            # surfaces in raw_oracle_response when content came back empty.
            **meta,
        }
        return result

    tasks = [process_row(row) for row in rows]
    logger.info("Processing %d rows (concurrency=%d)…", len(tasks), args.concurrency)

    n_done = 0
    open_mode = "a" if args.resume else "w"
    with open(output_path, open_mode) as fout:
        for coro in asyncio.as_completed(tasks):
            result = await coro
            if result is not None:
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
                n_done += 1
                if n_done % 100 == 0:
                    logger.info("  %d rows written so far.", n_done)

    total = n_done + len(done_ids)
    logger.info("Done. Wrote %d new rows (%d total with resumed).", n_done, total)

    # Stats on positive ranks
    all_pos_ranks = []
    with open(output_path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                for r in rec.get("positive_oracle_ranks", []):
                    if r is not None:
                        all_pos_ranks.append(r)
    if all_pos_ranks:
        import statistics
        logger.info(
            "Positive oracle rank stats: mean=%.2f median=%.2f min=%d max=%d "
            "rank0_pct=%.1f%%",
            statistics.mean(all_pos_ranks),
            statistics.median(all_pos_ranks),
            min(all_pos_ranks),
            max(all_pos_ranks),
            100 * sum(1 for r in all_pos_ranks if r == 0) / len(all_pos_ranks),
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--candidates", required=True,
                   help="Retrieved candidates JSONL (e.g. from acar_dataset.embedding.retrieve or acar_dataset.build.r2_oracle_pool).")
    p.add_argument("--dataset", required=True,
                   help="Path to agentir_with_context dataset directory (load_from_disk) or JSONL file.")
    p.add_argument("--output", required=True, help="Output JSONL path for oracle rank results.")
    p.add_argument("--shard-rank", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    add_llm_args(p, default_base_url=DEFAULT_BASE_URL, default_api_key_env="NVIDIA_API_KEY")
    p.add_argument("--max-tokens", type=int, default=16384,
                   help="Completion budget for one listwise ranking. Thinking is ON by "
                        "default and a reasoning model deliberates before emitting the "
                        "order; a smaller budget is exhausted mid-thought (measured 17%% "
                        "of calls at 8192). finish_reason=length is a failure, never a "
                        "partial ranking, so the cost is retries, not bad data. Lower "
                        "this only together with --disable-thinking.")
    p.add_argument("--prompt-style", choices=sorted(STYLES), default="paper",
                   help="'paper' = AgentIR Figure 6 verbatim, conditioned on (question, correct "
                        "answer, sub-query); no reasoning trace. 'subquery' = ranks by sub-query "
                        "relevance with the question/answer demoted to context, to remove the "
                        "answer-promotion bias. 'reasoning' = the earlier variant that passed the "
                        "reasoning trace but no answer (kept to reproduce old runs).")
    p.add_argument("--webshaper", default="Alibaba-NLP/WebShaper",
                   help="Source of ground-truth answers for --prompt-style paper/subquery.")
    p.add_argument("--webshaper-split", default="main")
    p.add_argument("--max-candidates", type=int, default=50,
                   help="Cap the candidate pool (0 = uncapped). AgentIR searchers/base.py "
                        "holds the window at exactly k by taking prepend + retrieved[:k-m]; "
                        "Fig.2 shows k=50.")
    p.add_argument("--shuffle-candidates", action="store_true",
                   help="Shuffle candidate order before reranking (position-bias probe).")
    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument("--min-rank-coverage", type=float, default=0.0,
                   help="Fraction of candidates the oracle must rank before the response is "
                        "accepted. 0.0 matches AgentIR, whose parse_ranking_output simply "
                        "appends any unlisted passages at the tail. Raise it to retry/drop "
                        "partial rankings instead.")
    p.add_argument("--doc-max-tokens", type=int, default=512,
                   help="Truncate each candidate document to this many tokens (0 = no truncation).")
    p.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B",
                   help="Tokenizer used for --doc-max-tokens.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
