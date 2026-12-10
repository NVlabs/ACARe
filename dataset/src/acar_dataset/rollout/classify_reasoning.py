# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify each reasoning trace as search intent or environment/tool chatter, with an LLM.

WHY NOT A REGEX. Pattern matching cannot separate "It appears that the tool 'visit' is not
recognized. Perhaps the correct name is 'open'." (worthless for retrieval) from "We can't
directly visit but maybe we can search within snippet: 'Hebrew (Israel) - Yedioth Ahronoth'.
Let's search for 'Hebrew translation'." (real search reasoning that merely mentions the same
words). Both contain `visit`, `not`, and a tool token. The distinction is what the trace is
ABOUT, which is a judgement call, so it is made by the same model family used elsewhere in
this pipeline rather than by a hand-tuned pattern list.

The classifier writes a CACHE keyed by a hash of the trace text, so the two dataset variants
(strict / inclusive) share one pass, and a rerun only pays for traces it has not seen.

Verdicts:
    search        keep the trace
    environment   blank it -- the row survives as a base-mode example
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import hashlib
import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger("classify_reasoning")

SYSTEM = (
    "You label reasoning traces written by a web-search agent. The agent works on a research "
    "question by issuing search queries and reading results. Some traces are about the search "
    "itself; others are the agent struggling with its tooling."
)

PROMPT = """Below is one reasoning trace written by a search agent immediately before it issued a search query.

Classify it as exactly one of:

- "search": the trace is about the information need. It interprets earlier results, states what is still unknown, forms hypotheses about the answer, or plans what to look for next. It may mention tools in passing, as long as the substance is about the question being researched.
- "environment": the trace is about the agent's tooling rather than the question. It complains that a tool is missing, unavailable, misnamed, or erroring; speculates about correct tool names, call syntax, or argument formats; quotes tool error messages or tool definitions; or otherwise reasons about how to make the environment work. A trace is "environment" only if this is its substance, not merely a passing remark before real search reasoning.

Reasoning trace:
<<<
{trace}
>>>

Respond with only a JSON object, no other text:
{{"label": "search" | "environment"}}"""


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def collect_traces(traj_dir: str) -> dict:
    """Distinct reasoning traces across every turn that could become a training row."""
    out = {}
    for path in sorted(glob.glob(f"{traj_dir}/*.json")):
        t = json.load(open(path))
        for tn in t.get("turns") or []:
            s = (tn.get("reasoning") or "").strip()
            if s:
                out.setdefault(_hash(s), s)
    return out


def parse_label(text: str) -> str | None:
    if not text:
        return None
    m = re.search(r'"label"\s*:\s*"(search|environment)"', text, re.I)
    if m:
        return m.group(1).lower()
    # the model occasionally answers with the bare word
    m = re.search(r"\b(environment|search)\b", text.strip(), re.I)
    return m.group(1).lower() if m else None


async def main_async(a: argparse.Namespace) -> None:
    from openai import AsyncOpenAI

    key = os.getenv(a.api_key_env, "")
    if not key:
        raise SystemExit(f"${a.api_key_env} is empty")
    client = AsyncOpenAI(api_key=key, base_url=a.base_url, timeout=a.request_timeout)
    # STRIP THE PROVIDER PREFIX. LiteLLM-style tags carry a prefix ("openai/", "nvidia_nim/")
    # that LiteLLM removes before the HTTP call, whereas AsyncOpenAI sends the model tag
    # verbatim and OpenAI-compatible servers reject the unrecognized prefix. Accept either form.
    model = a.model
    for prefix in ("openai/", "nvidia_nim/"):
        if model.startswith(prefix):
            model = model[len(prefix):]
    if model != a.model:
        logger.info("model tag %r -> %r (stripped provider prefix)", a.model, model)

    traces = collect_traces(a.trajectories)
    done = {}
    if os.path.exists(a.output) and a.resume:
        for line in open(a.output):
            try:
                r = json.loads(line)
                if r.get("label"):
                    done[r["hash"]] = r["label"]
            except Exception:
                pass
    todo = {h: s for h, s in traces.items() if h not in done}
    logger.info("distinct traces %d; already classified %d; to do %d",
                len(traces), len(done), len(todo))
    if a.limit:
        todo = dict(list(todo.items())[: a.limit])

    sem = asyncio.Semaphore(a.concurrency)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out_f = open(a.output, "a")
    lock = asyncio.Lock()
    counts = {"search": 0, "environment": 0, "unparsed": 0}

    async def one(h: str, s: str) -> None:
        # Truncate only for the classifier's own input; the stored trace is untouched.
        trace = s if len(s) <= a.max_chars else s[: a.max_chars] + " ...[truncated]"
        async with sem:
            label = None
            for attempt in range(a.num_retries):
                try:
                    r = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": PROMPT.format(trace=trace)}],
                        max_tokens=a.max_tokens,
                        temperature=0.0,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    label = parse_label(r.choices[0].message.content or "")
                    if label:
                        break
                except Exception as exc:
                    if attempt == a.num_retries - 1:
                        logger.warning("trace %s failed: %s", h[:8], exc)
                    await asyncio.sleep(2 * (attempt + 1))
            async with lock:
                counts[label or "unparsed"] += 1
                out_f.write(json.dumps({"hash": h, "label": label,
                                        "preview": " ".join(s.split())[:160]}) + "\n")
                out_f.flush()
                n = sum(counts.values())
                if n % 200 == 0:
                    logger.info("%d/%d  search=%d environment=%d unparsed=%d",
                                n, len(todo), counts["search"], counts["environment"],
                                counts["unparsed"])

    await asyncio.gather(*(one(h, s) for h, s in todo.items()))
    out_f.close()
    total = sum(counts.values()) or 1
    logger.info("done: search=%d (%.1f%%) environment=%d (%.1f%%) unparsed=%d",
                counts["search"], 100 * counts["search"] / total,
                counts["environment"], 100 * counts["environment"] / total,
                counts["unparsed"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectories", required=True)
    p.add_argument("--output", required=True, help="cache jsonl: hash, label, preview")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key-env", default="NVIDIA_API_KEY")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--max-chars", type=int, default=6000)
    p.add_argument("--num-retries", type=int, default=4)
    p.add_argument("--request-timeout", type=int, default=300)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--log-level", default="INFO")
    a = p.parse_args()
    logging.basicConfig(level=a.log_level, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
