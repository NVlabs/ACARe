# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every oracle listwise prompt, in one place.

They were previously spread across three modules, copied rather than shared, and had
drifted apart in wording -- the reasoning family exists in two spellings ("help the user
correctly answer" vs "...user to correctly answer") and two system prompts. The drift is
PRESERVED here rather than tidied away: ``reasoning`` exists to reproduce earlier runs
byte-for-byte, so normalising its wording would defeat its only purpose.

    paper             global question + correct answer + sub-query. No reasoning trace.
                      Verbatim from AgentIR arXiv 2603.04384 Figure 6.
    subquery          same inputs, but ranks by probe relevance alone with the question
                      and answer demoted to disambiguating context, and the answer
                      explicitly not rewarded.
    balanced          probe relevance decides the order; among passages that address the
                      probe, progress toward the complex question breaks the tie. Between
                      paper and subquery: the context is neither a separate reward nor
                      suppressed.
    cons_a..cons_d    selective reordering: refine the retriever's order instead of
                      re-deriving it. The lever is reordering AMOUNT, not criterion.
    probe_first       paper's structure, but the ranking key is lexicographic -- probe
                      relevance decides, the complex question breaks ties only.
    probe_anchor      probe_first plus an explicit rule that a passage stating the correct
                      answer without discussing what the probe names is not relevant.
    reasoning         global question + reasoning trace, NO answer.
    reasoning_answer  global question + correct answer + reasoning trace.

Any style whose text contains the correct answer MUST be listed in ``NEEDS_ANSWER`` below,
or rerank.py will never load the answers and the prompt renders with an empty one.

Pick with :func:`build`, which returns the (system, user) pair for a style. The reasoning
family is two entries rather than one conditional prompt because the system message
differs: one tells the model an answer is coming, the other does not.
"""
from __future__ import annotations

import re
from typing import Any, Optional


# ── paper ───────────────────────────────────────────────────────────────────

PAPER_SYSTEM = (
    "You are an intelligent assistant that can rank passages to best help an user in "
    "correctly answering a question. You will be given a complex question, and its "
    "correct answer. A user, who is trying to solve the complex question, issues a "
    "simpler probing web query, which retrieved some passages. You are to rank these "
    "passages based on their relevancy to the user's probing query, while prioritizing "
    "their usefulness in helping the user to correctly answer the complex question."
)

def build_prompt_paper(
    candidates: list[dict[str, Any]],
    query: str,
    global_question: str,
    correct_answer: str,
) -> str:
    """Figure 6 of the AgentIR paper, verbatim."""
    num = len(candidates)
    prefix = (
        f"A user is trying to answer a complex question: {global_question}. The correct "
        f"answer is: {correct_answer}. A user, trying to solve the complex question, issued "
        f"this probing web query: {query}, which retrieved {num} passages. I will provide "
        f"you with these {num} passages, each indicated by a numerical identifier []. Rank "
        f"the passages based on their relevance to the probing query, as well as their "
        f"usefulness in helping the user to correctly answer the complex question."
    )
    body = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(candidates))
    suffix = (
        f"Complex Question: {global_question}.\n"
        f"Correct Answer: {correct_answer}.\n"
        f"Probing Query: {query}.\n"
        f"Rank the {num} passages above based on their relevance to the probing query, as "
        f"well as their usefulness in helping the user to correctly answer the complex "
        f"question. All the passages should be included and listed using identifiers, in "
        f"descending order of relevance. The output format should be [] > [], e.g., [2] "
        f"> [1], Answer concisely and directly and only respond with the ranking results, "
        f"do not say any word or explain."
    )
    return f"{prefix}\n\n{body}\n\n{suffix}"

# ── sub-query primary ───────────────────────────────────────────────────────

SUBQUERY_SYSTEM = (
    "You are an intelligent assistant that can rank passages by how well they answer a "
    "user's web search query. The user is working through a complex question, and you "
    "will be shown that question and its correct answer as background context only. "
    "Rank the passages solely by how directly and completely they address the user's "
    "probing query. Do not reward a passage for stating the answer to the complex "
    "question unless it also addresses the probing query."
)

def build_prompt_subquery(
    candidates: list[dict[str, Any]],
    query: str,
    global_question: str,
    correct_answer: str,
) -> str:
    """Rank by sub-query relevance; global question and answer are context only."""
    num = len(candidates)
    prefix = (
        f"Background context (for disambiguation only, not a ranking criterion):\n"
        f"The user is working through this complex question: {global_question}\n"
        f"Its correct answer is: {correct_answer}\n\n"
        f"The user issued this probing web query: {query}, which retrieved {num} "
        f"passages. I will provide you with these {num} passages, each indicated by a "
        f"numerical identifier []. Rank the passages by how directly and completely "
        f"they address the probing query. Use the background context only to interpret "
        f"what the probing query is asking for. A passage that states the answer to the "
        f"complex question but does not address the probing query should rank below one "
        f"that addresses the probing query."
    )
    body = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(candidates))
    suffix = (
        f"Background — Complex Question: {global_question}.\n"
        f"Background — Correct Answer: {correct_answer}.\n"
        f"Probing Query: {query}.\n"
        f"Rank the {num} passages above by how directly and completely they address the "
        f"probing query, using the background only as context. All the passages should "
        f"be included and listed using identifiers, in descending order of relevance. "
        f"The output format should be [] > [], e.g., [2] > [1], Answer concisely and "
        f"directly and only respond with the ranking results, do not say any word or "
        f"explain."
    )
    return f"{prefix}\n\n{body}\n\n{suffix}"

# ── balanced: probe-primary, context as tie-break ───────────────────────────

BALANCED_SYSTEM = (
    "You are an intelligent assistant that ranks passages for a user who is working "
    "through a complex question by issuing simpler probing web queries. You will be "
    "given the complex question, its correct answer, and one probing query the user "
    "issued. Rank the passages primarily by how directly and completely they address "
    "the probing query. Use the complex question and its answer to judge what a "
    "genuinely useful response to the probing query looks like: among passages that "
    "address the probing query, the ones that also carry the user forward toward the "
    "complex question rank higher. A passage that states the answer to the complex "
    "question but does not address the probing query is not relevant by that fact alone."
)

def build_prompt_balanced(
    candidates: list[dict[str, Any]],
    query: str,
    global_question: str,
    correct_answer: str,
) -> str:
    """Probe relevance decides the order; the question and answer break ties within it.

    Sits between ``paper`` and ``subquery``. ``paper`` ranks by usefulness toward the
    known answer, which made the oracle demote a precisely responsive passage for a broad
    topic page likelier to contain the answer -- it kept the labelled positive in 59% of
    rows and the ones it demoted carried the answer 28% of the time against 55% for the
    ones it kept. ``subquery`` corrects that by telling the oracle not to reward the
    answer at all, which discards the context instead of using it. Here the context is
    neither a separate reward nor suppressed: it defines what a useful answer to the
    probe would be, and orders passages that are already responsive to the probe.
    """
    num = len(candidates)
    prefix = (
        f"A user is working through a complex question: {global_question}\n"
        f"Its correct answer is: {correct_answer}\n\n"
        f"Working toward that answer, the user issued this probing web query: {query}, "
        f"which retrieved {num} passages. I will provide you with these {num} passages, "
        f"each indicated by a numerical identifier []. Rank the passages by how well they "
        f"serve the user at this step: first by how directly and completely they address "
        f"the probing query, and among those, by how much they carry the user forward "
        f"toward answering the complex question."
    )
    body = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(candidates))
    suffix = (
        f"Complex Question: {global_question}.\n"
        f"Correct Answer: {correct_answer}.\n"
        f"Probing Query: {query}.\n"
        f"Rank the {num} passages above using these criteria, in this order:\n"
        f"1. Does the passage address the probing query? This is the primary criterion.\n"
        f"2. Among passages that address the probing query, prefer those that also carry "
        f"the user forward toward answering the complex question.\n"
        f"3. A passage that states the answer to the complex question but does not address "
        f"the probing query ranks below every passage that does address it.\n"
        f"All the passages should be included and listed using identifiers, in descending "
        f"order of relevance. The output format should be [] > [], e.g., [2] > [1], Answer "
        f"concisely and directly and only respond with the ranking results, do not say any "
        f"word or explain."
    )
    return f"{prefix}\n\n{body}\n\n{suffix}"

# ── conservative: selective reordering of a retrieval ranking ────────────────
#
# Four ways to ask for the SAME thing -- keep the retriever's order except where it is
# clearly wrong. They exist because the lever is reordering AMOUNT, not ranking criterion:
# measured as tau against the input order, paper=0.564, balanced=0.575, nothink=0.513,
# while fidelity to the DR-Synth negatives rises monotonically with that number
# (0.513->36.0%, 0.575->42.7%, 1.000->55.4%). Every criterion-level rewrite so far moved
# conservatism by <0.07, so these target the behaviour directly.
#
# REQUIRES --order inorder. The premise is that the given order carries signal, which is
# false under --shuffle-candidates.
#
# NOTE the head of the list is prepended positives, not retrieval output, so the wording
# says "approximately ordered" rather than claiming a pure similarity ranking.

_CONS_BASE = (
    "You are an intelligent assistant that refines an existing ranking of passages for a "
    "user who is working through a complex question by issuing simpler probing web "
    "queries. The passages are given approximately in the order returned by a dense "
    "retriever, which scored them by embedding similarity to the query. That order is "
    "already a reasonable estimate of relevance. Rank passages primarily by how directly "
    "and completely they address the probing query; among those that do, the ones that "
    "also carry the user toward the complex question rank higher. A passage that states "
    "the answer to the complex question but does not address the probing query is not "
    "relevant by that fact alone."
)
CONSERVATIVE_SYSTEMS = {
    "a": _CONS_BASE + " Your task is to CORRECT the given order where it is clearly wrong, "
         "not to re-derive it. Keep a passage where it is unless you have a specific reason "
         "to move it.",
    "b": _CONS_BASE + " Most passages should keep their position. Change the position of at "
         "most 10 passages, spending those changes where the retriever is most clearly wrong.",
    "c": _CONS_BASE + " Move a passage only if you could state in one sentence why the "
         "retriever got it wrong. Ties, near-ties and passages you are unsure about keep "
         "their given order.",
    "d": _CONS_BASE + " Do not produce a full re-ranking. Move only the clear cases to the "
         "top and the bottom, and leave everything else in its given order.",
}
CONSERVATIVE_CRITERIA = {
    "a": ("1. Default to the given order.\n"
          "2. Move a passage only when its relevance to the probing query clearly differs "
          "from that of its neighbours.\n"
          "3. Among passages that address the probing query, prefer those that also carry "
          "the user forward toward answering the complex question."),
    "b": ("1. Most passages keep their position; change the position of AT MOST 10.\n"
          "2. Spend those changes on the clearest errors -- a passage that plainly answers "
          "the probing query but was ranked low, or one ranked high that plainly does not "
          "address it.\n"
          "3. Among passages that address the probing query, prefer those that also carry "
          "the user forward toward answering the complex question."),
    "c": ("1. Move a passage only if you could state in one sentence why the retriever got "
          "it wrong. If your reason would be \"it seems slightly more relevant\", leave it.\n"
          "2. Ties, near-ties, and passages you are unsure about keep their given order.\n"
          "3. Among passages that address the probing query, prefer those that also carry "
          "the user forward toward answering the complex question."),
    "d": ("1. Identify the few passages that CLEARLY and directly address the probing query "
          "and place them first, keeping their existing relative order.\n"
          "2. Identify the few that are CLEARLY unrelated and place them last, keeping their "
          "existing relative order.\n"
          "3. Leave every other passage exactly where it was, in its given order. A passage "
          "that is neither clearly relevant nor clearly unrelated belongs in this middle "
          "group.\n"
          "4. Among the clearly relevant, prefer those that also carry the user forward "
          "toward answering the complex question."),
}

def build_prompt_conservative(candidates, query, global_question, correct_answer, variant):
    """Selective reordering of a retrieval ranking; ``variant`` selects the wording."""
    num = len(candidates)
    prefix = (
        f"A user is working through a complex question: {global_question}\n"
        f"Its correct answer is: {correct_answer}\n\n"
        f"Working toward that answer, the user issued this probing web query: {query}. "
        f"A dense retriever returned the {num} passages below, approximately in order of "
        f"decreasing similarity to the query; each is indicated by a numerical identifier "
        f"[]. Refine that order."
    )
    body = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(candidates))
    suffix = (
        f"Complex Question: {global_question}.\n"
        f"Correct Answer: {correct_answer}.\n"
        f"Probing Query: {query}.\n"
        f"Refine the given order of the {num} passages using these rules:\n"
        f"{CONSERVATIVE_CRITERIA[variant]}\n"
        f"All the passages should be included and listed using identifiers, in descending "
        f"order of relevance. The output format should be [] > [], e.g., [2] > [1], Answer "
        f"concisely and directly and only respond with the ranking results, do not say any "
        f"word or explain."
    )
    return f"{prefix}\n\n{body}\n\n{suffix}"

# ── probe-first family ──────────────────────────────────────────────────────
#
# WHY: on a 202-query diagnostic sample reranked with the ``paper`` prompt, the chosen positive is
# also one of the GLOBAL question's WebShaper positives 70.3% of the time, against a 58.9%
# base rate in the DR-Synth labels themselves; it overrode the labelled positive toward a
# passage containing the answer string 26 times versus 8 times away from one. That is the
# prompt working as written, not the oracle misbehaving: PAPER_SYSTEM ranks by probe
# relevance "while prioritizing their usefulness in helping the user to correctly answer
# the complex question", and build_prompt_paper repeats "as well as their usefulness..."
# twice more, so a passage carrying the answer outranks one that answers the probe. For the
# probe '"BFC Dynamo" "16 August" 1986' it demoted the BFC Dynamo page to rank 12 and
# promoted a Berlin sports-complex page -- which matches the COMPLEX question's wording
# ("a sports complex with multiple facilities in Berlin"), not the probe's.
#
# Two variants, so the two changes can be attributed separately:
#   probe_first   the ranking key becomes lexicographic -- probe relevance decides the
#                 order, the complex question breaks ties only.
#   probe_anchor  probe_first plus an explicit rule naming the failure mode.
#
# The anchor rule is phrased around what the probe NAMES, not around quoted phrases:
# 82.6% of probes are quoted keyword strings but 17.4% are not (9.6% bare keyword phrases,
# 7.7% longer descriptive phrases such as "Saunders and Otley 1839 novel orphan clerk
# Glasgow"), and none are questions -- median 5 words, none ending in "?". A quote-based
# rule would leave a sixth of the data ungoverned, and those are the vaguer probes where
# drift is most likely.
#
# WATCH FOR OVER-CORRECTION: if these drive "positive is a global positive" BELOW the 58.9%
# base rate, the anchor rule is too strong and is collapsing the oracle onto the retriever's
# own lexical order -- the cons_b outcome, high fidelity bought with trivial negatives.

_PROBE_FIRST_SYSTEM = (
    "You are an intelligent assistant that can rank passages for a user who is working "
    "through a complex question by issuing simpler probing web queries. You will be given "
    "the complex question and its correct answer as background, and the probing query the "
    "user actually issued. The ranking key is relevance to the probing query. Usefulness "
    "for the complex question is used only to break ties between passages that are equally "
    "relevant to the probing query."
)
PROBE_SYSTEMS = {
    "first": _PROBE_FIRST_SYSTEM,
    "anchor": _PROBE_FIRST_SYSTEM + (
        " Read the probing query and identify what it names: the specific entities, works, "
        "people, places, dates and constraints it asks about, whatever its form -- a quoted "
        "phrase list, a bare keyword string, or a descriptive phrase. A passage is relevant "
        "only if it discusses those. A passage that states the correct answer, or that is "
        "useful for the complex question, but does not discuss what the probing query names, "
        "is not relevant to the probing query and ranks below every passage that is. The "
        "correct answer is given only to disambiguate entities; it is not a relevance "
        "criterion."
    ),
}
PROBE_CRITERIA = {
    "first": ("1. Rank the passages by how directly and completely they address the probing "
              "query.\n"
              "2. Use usefulness for the complex question ONLY to break ties between "
              "passages that are equally relevant to the probing query."),
    "anchor": ("1. Identify what the probing query names: the specific entities, works, "
               "people, places, dates and constraints it asks about, whatever its form.\n"
               "2. Rank the passages by how directly and completely they discuss those.\n"
               "3. A passage that states the correct answer, or that is useful for the "
               "complex question, but does not discuss what the probing query names, is NOT "
               "relevant to the probing query -- rank it below every passage that is.\n"
               "4. Use usefulness for the complex question ONLY to break ties between "
               "passages that are equally relevant to the probing query."),
}


def build_prompt_probe(candidates, query, global_question, correct_answer, variant):
    """Probe relevance decides the order; ``variant`` selects how hard that is enforced.

    Structurally identical to :func:`build_prompt_paper` -- same prefix/body/suffix shape,
    same output-format sentence -- so a run differs from the analysed ``paper`` run only in
    the ranking instruction. The answer is still stated in full; it is relabelled
    "background only" rather than withheld, because it genuinely disambiguates which
    entity a terse probe means.
    """
    num = len(candidates)
    prefix = (
        f"A user is trying to answer a complex question: {global_question}. The correct "
        f"answer is: {correct_answer}. Working toward that answer, the user issued this "
        f"probing web query: {query}, which retrieved {num} passages. I will provide you "
        f"with these {num} passages, each indicated by a numerical identifier []. Rank the "
        f"passages by their relevance to the probing query, using usefulness for the "
        f"complex question only to break ties."
    )
    body = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(candidates))
    suffix = (
        f"Complex Question (background only): {global_question}.\n"
        f"Correct Answer (background only, to disambiguate entities): {correct_answer}.\n"
        f"Probing Query: {query}.\n"
        f"Rank the {num} passages above using these rules:\n"
        f"{PROBE_CRITERIA[variant]}\n"
        f"All the passages should be included and listed using identifiers, in descending "
        f"order of relevance. The output format should be [] > [], e.g., [2] > [1], Answer "
        f"concisely and directly and only respond with the ranking results, do not say any "
        f"word or explain."
    )
    return f"{prefix}\n\n{body}\n\n{suffix}"

# ── reasoning trace, no answer ──────────────────────────────────────────────

ORACLE_SYSTEM = (
    "You are an intelligent assistant that can rank passages to best help a user "
    "in correctly answering a complex question. You will be given a complex question "
    "and the user's reasoning trace that motivated a probing web query. Rank the "
    "retrieved passages based on their relevancy to the probing query, while "
    "prioritizing their usefulness in helping the user correctly answer the question."
)

def build_prompt(
    candidates: list[dict[str, Any]],
    query: str,
    global_question: str,
    reasoning: Optional[str],
) -> str:
    num = len(candidates)
    ctx = f"Complex question: {global_question}"
    if reasoning:
        ctx += f"\nUser's reasoning trace: {reasoning}"
    ctx += f"\nProbing web query: {query}"

    prefix = (
        f"{ctx}\n\n"
        f"The user issued the probing query above and retrieved {num} passages. "
        f"I will provide you with these {num} passages, each indicated by a numerical "
        f"identifier []. Rank the passages based on their relevance to the probing query, "
        f"as well as their usefulness in helping the user correctly answer the complex question."
    )
    body = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(candidates))

    suffix_ctx = f"Complex Question: {global_question}."
    if reasoning:
        suffix_ctx += f"\nReasoning Trace: {reasoning}."
    suffix_ctx += f"\nProbing Query: {query}."
    suffix = (
        f"{suffix_ctx}\n"
        f"Rank the {num} passages above based on their relevance to the probing query, "
        f"as well as their usefulness in helping the user correctly answer the complex "
        f"question. All the passages should be included and listed using identifiers, "
        f"in descending order of relevance. "
        f"The output format should be [] > [], e.g., [2] > [1]. "
        f"Answer concisely and directly and only respond with the ranking results, "
        f"do not say any word or explain."
    )
    return f"{prefix}\n\n{body}\n\n{suffix}"

# ── reasoning trace + answer ────────────────────────────────────────────────

ORACLE_REASONING_SYSTEM = (
    "You are an intelligent assistant that can rank passages to best help a user "
    "in correctly answering a complex question. You will be given a complex question, "
    "optionally its correct answer, and the user's reasoning trace that motivated "
    "a probing web query. You are to rank the retrieved passages based on their "
    "relevancy to the probing query, while prioritizing their usefulness in helping "
    "the user to correctly answer the complex question."
)

def build_oracle_prompt(
    candidates: list[dict[str, Any]],
    query: str,
    global_question: str,
    reasoning_trace: Optional[str],
    correct_answer: Optional[str],
) -> str:
    """Build the listwise ranking prompt string."""
    num = len(candidates)

    ctx_parts = [f"Complex question: {global_question}"]
    if correct_answer:
        ctx_parts.append(f"Correct answer: {correct_answer}")
    if reasoning_trace:
        ctx_parts.append(f"User's reasoning trace: {reasoning_trace}")
    ctx_parts.append(f"Probing web query: {query}")
    context_block = "\n".join(ctx_parts)

    prefix = (
        f"{context_block}\n\n"
        f"The user issued the probing query above and retrieved {num} passages. "
        f"I will provide you with these {num} passages, each indicated by a numerical "
        f"identifier []. Rank the passages based on their relevance to the probing query, "
        f"as well as their usefulness in helping the user to correctly answer the complex question."
    )

    body = "\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(candidates))

    suffix_ctx = f"Complex Question: {global_question}."
    if correct_answer:
        suffix_ctx += f"\nCorrect Answer: {correct_answer}."
    if reasoning_trace:
        suffix_ctx += f"\nReasoning Trace: {reasoning_trace}."
    suffix_ctx += f"\nProbing Query: {query}."
    suffix = (
        f"{suffix_ctx}\n"
        f"Rank the {num} passages above based on their relevance to the probing query, "
        f"as well as their usefulness in helping the user to correctly answer the complex "
        f"question. All the passages should be included and listed using identifiers, "
        f"in descending order of relevance. "
        f"The output format should be [] > [], e.g., [2] > [1]. "
        f"Answer concisely and directly and only respond with the ranking results, "
        f"do not say any word or explain."
    )

    return f"{prefix}\n\n{body}\n\n{suffix}"

# ── parsing ─────────────────────────────────────────────────────────────────

def strip_thinking(output: str) -> str:
    """Return only what follows the last ``</think>``, if the model emitted one.

    Some models put their chain of thought inline in the content rather than in a
    separate ``reasoning_content`` field. That deliberation is full of ``[n]`` tokens --
    "is [10] better than [9]?" -- in ARGUMENT order rather than final order, so parsing
    the whole string yields a well-formed-looking ranking that is silently wrong. Only
    the text after the closing tag is the answer.

    The last closing tag is used, so a model that opens a second block mid-answer still
    resolves to its final segment. Text without any closing tag is returned unchanged.
    """
    idx = output.rfind("</think>")
    return output[idx + len("</think>"):] if idx != -1 else output


def parse_ranking(output: str, n: int) -> list[int]:
    """Parse [1] > [3] > ... format; append missing indices at end. Returns 1-indexed list."""
    matches = re.findall(r"\[(\d+)\]", strip_thinking(output))
    seen: set[int] = set()
    ranking: list[int] = []
    for m in matches:
        idx = int(m)
        if 1 <= idx <= n and idx not in seen:
            seen.add(idx)
            ranking.append(idx)
    for idx in sorted(set(range(1, n + 1)) - seen):
        ranking.append(idx)
    return ranking

#: style name -> (system prompt, builder). The builder signature is uniform:
#: (candidates, query, global_question, correct_answer, reasoning) -> str
STYLES: dict[str, tuple[str, Any]] = {
    "paper": (PAPER_SYSTEM,
              lambda c, q, gq, ans, tr: build_prompt_paper(c, q, gq, ans)),
    "subquery": (SUBQUERY_SYSTEM,
                 lambda c, q, gq, ans, tr: build_prompt_subquery(c, q, gq, ans)),
    "balanced": (BALANCED_SYSTEM,
                 lambda c, q, gq, ans, tr: build_prompt_balanced(c, q, gq, ans)),
    **{f"cons_{v}": (CONSERVATIVE_SYSTEMS[v],
                     lambda c, q, gq, ans, tr, _v=v: build_prompt_conservative(c, q, gq, ans, _v))
       for v in ("a", "b", "c", "d")},
    **{f"probe_{v}": (PROBE_SYSTEMS[v],
                      lambda c, q, gq, ans, tr, _v=v: build_prompt_probe(c, q, gq, ans, _v))
       for v in ("first", "anchor")},
    "reasoning": (ORACLE_SYSTEM,
                  lambda c, q, gq, ans, tr: build_prompt(c, q, gq, tr)),
    "reasoning_answer": (ORACLE_REASONING_SYSTEM,
                         lambda c, q, gq, ans, tr: build_oracle_prompt(c, q, gq, tr, ans)),
}


#: Styles whose prompt text includes the complex question's correct answer. Declared
#: HERE, next to the builders, so a new style cannot silently be given an empty answer --
#: which is exactly what happened: rerank.py hard-coded ("paper", "subquery") and every
#: balanced/cons_* run rendered "Its correct answer is: " with nothing after it.
NEEDS_ANSWER = frozenset({"paper", "subquery", "balanced", "reasoning_answer",
                          "cons_a", "cons_b", "cons_c", "cons_d",
                          "probe_first", "probe_anchor"})


def build(style: str, candidates: list[dict[str, Any]], query: str,
          global_question: str, correct_answer: str = "",
          reasoning: Optional[str] = None) -> tuple[str, str]:
    """Return (system, user) for ``style``."""
    if style not in STYLES:
        raise ValueError(f"unknown prompt style {style!r}; expected one of {sorted(STYLES)}")
    system, builder = STYLES[style]
    return system, builder(candidates, query, global_question, correct_answer, reasoning)
