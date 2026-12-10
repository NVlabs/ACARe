# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One place for OpenAI-compatible chat inference: request building, retries, capability
handling, and the CLI flags that configure them.

Every stage that calls a model -- listwise oracle reranking, pointwise relevance grading,
trajectory rollout -- needs the same things: hold a concurrency slot, build a request whose
extras depend on how the model is served, retry on failure, and refuse a response that ran
out of budget. That logic was copied into each stage, which is why the same four endpoint
defaults had to be declared four times and why a fix in one place did not reach the others.

What is deliberately NOT here: how to interpret the text. The oracle wants a ranking with
sufficient coverage, the judge wants a 0-4 grade. Callers pass ``validate`` to reject a
response and trigger a retry, and read ``content``/``reasoning`` themselves.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

#: No provider-specific default: each run must select its oracle/judge model explicitly.
DEFAULT_MODEL = ""


@dataclass
class LLMResponse:
    """A completion, with the fields every caller here needs to judge its usability.

    ``content`` and ``reasoning`` are both exposed rather than pre-merged: a thinking
    model may put the answer in either, but the rule for choosing differs per caller
    (the oracle falls back only when no ``[n]`` token is present, the judge searches
    both for a digit), so merging here would force one caller's rule on the other.
    """
    content: str
    reasoning: str
    finish_reason: Optional[str]
    completion_tokens: Optional[int]
    prompt_tokens: Optional[int]

    def meta(self) -> dict[str, Any]:
        """The per-call diagnostics worth persisting alongside a result."""
        return {
            "finish_reason": self.finish_reason,
            "reasoning_len": len(self.reasoning),
            "completion_tokens": self.completion_tokens,
            "prompt_tokens": self.prompt_tokens,
        }


def request_extras(model: str, disable_thinking: bool = False,
                   reasoning_effort: Optional[str] = None) -> dict[str, Any]:
    """Build the provider-specific ``extra_body``, keyed on capability not vendor.

    Two serving stacks, two mechanisms:

    * vLLM-served models take ``chat_template_kwargs`` to switch thinking off. Bedrock
      rejects the field outright ("Extra inputs are not permitted"), so it must only be
      sent to stacks that understand it.
    * Anthropic models think adaptively by default and modulate depth through
      ``output_config.effort`` alone. Do not also send ``thinking``: combining
      ``thinking.type`` with a large ``max_tokens`` is rejected by some endpoints.

    Thinking is ON by default: we send nothing and let the model use its own default,
    which for the reasoning models used here means thinking. Only --disable-thinking
    sends the switch that turns it off. Note this is the inverse of AgentIR's
    --reranker-enable-thinking (store_true, off by default).

    Anthropic models have no equivalent off switch here -- chat_template_kwargs is
    rejected and thinking.type=disabled is not offered -- so disable_thinking is a no-op
    for them; control depth with reasoning_effort instead.
    """
    if "anthropic" in model.lower():
        if reasoning_effort:
            # output_config ONLY. Sending "thinking": {"type": "adaptive"} alongside a large
            # max_tokens can be rejected on some LiteLLM/provider routes, whereas effort
            # alone is accepted at any max_tokens and controls thinking depth.
            return {"output_config": {"effort": reasoning_effort}}
        return {}
    if disable_thinking:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}


def linear_backoff(base: int = 30) -> Callable[[int], float]:
    """Wait base, 2*base, 3*base ... Suited to hard request-rate ceilings, where the
    endpoint stays saturated and backing off briefly just re-collides."""
    return lambda attempt: base * (attempt + 1)


def exponential_backoff(cap: float = 20.0) -> Callable[[int], float]:
    """Wait 1, 2, 4 ... capped. Suited to transient per-request failures."""
    return lambda attempt: min(2 ** attempt, cap)


async def complete(
    *,
    model: str,
    messages: list[dict[str, str]],
    base_url: str,
    api_key: str,
    max_tokens: int,
    semaphore: asyncio.Semaphore,
    temperature: Optional[float] = None,
    num_retries: int = 4,
    request_timeout: Optional[float] = None,
    disable_thinking: bool = False,
    reasoning_effort: Optional[str] = None,
    validate: Optional[Callable[[LLMResponse], None]] = None,
    backoff: Optional[Callable[[int], float]] = None,
    label: str = "call",
) -> Optional[LLMResponse]:
    """Run one chat completion under ``semaphore``, retrying failures.

    ``validate`` may raise to reject a semantically bad response and force a retry; that
    is how callers keep their own correctness checks (ranking coverage, parseable grade)
    inside the retry loop without this module knowing about them.

    Returns None once retries are exhausted. Callers must handle None -- a failed call is
    never silently turned into an empty result, because an empty ranking parsed as a
    ranking is how a fabricated "positive at rank 0" got into the data once.
    """
    import litellm

    backoff = backoff or exponential_backoff()
    async with semaphore:
        for attempt in range(num_retries + 1):
            try:
                kw: dict[str, Any] = dict(model=model, messages=messages,
                                          base_url=base_url, api_key=api_key,
                                          max_tokens=max_tokens)
                # litellm applies its own per-call default (360s) when this is unset, and
                # a timeout is charged in full before the retry re-sends the whole prompt.
                # On an ~86k-token rerank prompt that is minutes of wall clock per failure,
                # so slow endpoints need this raised rather than retried into.
                if request_timeout is not None:
                    kw["timeout"] = request_timeout
                if temperature is not None:
                    kw["temperature"] = temperature
                extras = request_extras(model, disable_thinking, reasoning_effort)
                if extras:
                    kw["extra_body"] = extras

                resp = await litellm.acompletion(**kw)
                choice = resp.choices[0]
                msg = choice.message
                usage = getattr(resp, "usage", None)
                out = LLMResponse(
                    content=msg.content or "",
                    reasoning=getattr(msg, "reasoning_content", None) or "",
                    finish_reason=getattr(choice, "finish_reason", None),
                    completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                    prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                )

                # Budget exhaustion is a FAILURE, never a result. With thinking on, a
                # reasoning model can spend the entire allowance deliberating: content
                # comes back empty and the reasoning trace, if used as a fallback, reads
                # as well-formed output while carrying argument-order rather than
                # final-order tokens -- silently wrong rather than obviously broken.
                if out.finish_reason == "length":
                    raise ValueError(
                        f"response hit the {max_tokens}-token cap (finish_reason=length)")

                if validate is not None:
                    validate(out)
                return out

            except Exception as exc:
                if attempt < num_retries:
                    wait = backoff(attempt)
                    logger.warning("%s attempt %d failed: %s — retry in %.0fs",
                                   label, attempt, exc, wait)
                    await asyncio.sleep(wait)
                else:
                    logger.error("%s exhausted retries: %s", label, exc)
    return None


def _nonblank_argument(value: str) -> str:
    """Reject blank configuration without rewriting caller-supplied values."""
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be blank")
    return value


def add_llm_args(p: argparse.ArgumentParser, *, default_base_url: str = "",
                 default_api_key_env: str = "OPENAI_API_KEY",
                 default_model: str = DEFAULT_MODEL,
                 thinking: bool = True) -> argparse.ArgumentParser:
    """Attach the endpoint/retry flags shared by every model-calling stage.

    Declared once so the endpoint defaults cannot drift apart between stages, which is
    what happened when each script carried its own copy.
    """
    p.add_argument("--model", default=default_model, type=_nonblank_argument,
                   required=not default_model,
                   help="LiteLLM model id. Any OpenAI-compatible model.")
    p.add_argument("--base-url", default=default_base_url or None, type=_nonblank_argument,
                   required=not default_base_url,
                   help="OpenAI-compatible base URL.")
    p.add_argument("--api-key-env", default=default_api_key_env,
                   help=f"env var holding the API key (default {default_api_key_env}).")
    p.add_argument("--num-retries", type=int, default=4)
    p.add_argument("--request-timeout", type=float, default=None,
                   help="Per-call timeout in seconds. Unset uses litellm's default "
                        "(360s), which is too tight for large prompts on a loaded "
                        "endpoint: the call is killed at 360s and the retry re-sends "
                        "everything from scratch.")
    p.add_argument("--concurrency", type=int, default=32,
                   help="max in-flight requests.")
    if thinking:
        p.add_argument("--disable-thinking", action="store_true",
                       help="turn model thinking OFF. Thinking is ON by default; this "
                            "sends chat_template_kwargs.enable_thinking=false, which "
                            "only vLLM-served models honour.")
        p.add_argument("--reasoning-effort", choices=["low", "medium", "high", "max"],
                       default=None,
                       help="thinking depth for models that expose it (Anthropic: "
                            "thinking.type=adaptive + output_config.effort).")
    return p
