# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Answer-correctness judging: did the agent's final answer match the expected one?

Used to keep only the trajectories that actually solved their question, since a
trajectory that wandered and guessed teaches the reranker nothing about which passages
were useful.

Returns True / False / None, and None is not False: it means the judge never produced a
verdict (endpoint failure, or a reply with no YES/NO in it). Collapsing that into False
would silently discard trajectories for an infrastructure reason.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

from acar_dataset.common.inference import add_llm_args, complete, linear_backoff
from acar_dataset.judge.prompts import ANSWER_CORRECTNESS_JUDGE, build_answer_prompt

logger = logging.getLogger(__name__)


async def judge_answer(question: str, expected_answer: str, agent_answer: Optional[str],
                       model: str, base_url: str, api_key: str, num_retries: int,
                       semaphore: asyncio.Semaphore,
                       disable_thinking: bool = False,
                       request_timeout: Optional[float] = None,
                       reasoning_effort: Optional[str] = None) -> Optional[bool]:
    """True / False / None (None = the judge produced no verdict)."""
    if not agent_answer:
        return False
    resp = await complete(
        model=model,
        messages=[{"role": "system", "content": ANSWER_CORRECTNESS_JUDGE},
                  {"role": "user", "content": build_answer_prompt(
                      question, expected_answer, agent_answer)}],
        base_url=base_url, api_key=api_key,
        # reasoning models spend budget on reasoning_content before the verdict
        max_tokens=2048,
        semaphore=semaphore, num_retries=num_retries,
        request_timeout=request_timeout,
        disable_thinking=disable_thinking,
        reasoning_effort=reasoning_effort,
        temperature=0.0,
        backoff=linear_backoff(30), label="answer judge",
    )
    if resp is None:
        return None
    # Prefer the final content; fall back to reasoning_content (reasoning models often
    # leave content empty and put the verdict in reasoning).
    raw = resp.content.strip() or resp.reasoning
    # Take the LAST yes/no mentioned so a trailing verdict wins over hedging.
    tokens = re.findall(r"\b(YES|NO)\b", raw.upper())
    return tokens[-1] == "YES" if tokens else None


async def run(a: argparse.Namespace) -> None:
    with open(a.input) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    logger.info("%d trajectories to judge", len(rows))
    sem = asyncio.Semaphore(a.concurrency)
    key = os.environ.get(a.api_key_env, "")

    async def one(r: dict) -> dict:
        v = await judge_answer(
            question=r.get(a.question_field, ""),
            expected_answer=str(r.get(a.expected_field, "")),
            agent_answer=r.get(a.answer_field),
            model=a.model, base_url=a.base_url, api_key=key,
            num_retries=a.num_retries, semaphore=sem,
            disable_thinking=a.disable_thinking,
            request_timeout=a.request_timeout,
            reasoning_effort=a.reasoning_effort)
        return {**r, "answer_correct": v}

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    judged = await asyncio.gather(*[one(r) for r in rows])
    with open(out, "w") as fo:
        for r in judged:
            fo.write(json.dumps(r) + "\n")
    n_t = sum(1 for r in judged if r["answer_correct"] is True)
    n_f = sum(1 for r in judged if r["answer_correct"] is False)
    n_n = sum(1 for r in judged if r["answer_correct"] is None)
    logger.info("correct %d / incorrect %d / no verdict %d  -> %s", n_t, n_f, n_n, out)
    if n_n:
        logger.warning("%d trajectories got no verdict — these are judge failures, not "
                       "wrong answers; do not filter them as incorrect", n_n)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="trajectories JSONL")
    p.add_argument("--output", required=True)
    p.add_argument("--question-field", default="question")
    p.add_argument("--expected-field", default="expected_answer")
    p.add_argument("--answer-field", default="final_answer")
    add_llm_args(p, default_api_key_env="NVIDIA_API_KEY")
    p.add_argument("--log-level", default="INFO")
    a = p.parse_args()
    logging.basicConfig(level=getattr(logging, a.log_level),
                        format="%(asctime)s %(levelname)s: %(message)s")
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
