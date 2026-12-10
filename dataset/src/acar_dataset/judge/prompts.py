# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every LLM-judge prompt, in one place.

Two judges, two prompts:

    RELEVANCE  grade one passage against a probing query on a 0-4 scale. Used to check
               that a labelled positive really is one, and to keep documents judged
               relevant out of a negative band.
    ANSWER     decide whether an agent's final answer matches the expected one. Used to
               keep only trajectories that actually solved their question.

Kept apart from the code that calls them so a prompt change is a one-file diff and shows
up in review as a prompt change rather than as an edit to a runner.
"""
from __future__ import annotations


# ── relevance: grade a passage 0-4 ──────────────────────────────────────────

POINTWISE_RELEVANCE_ASSESSMENT = (
    "You are an intelligent assistant that judges how useful a passage is to a user "
    "who is trying to correctly answer a question. You will be given a complex "
    "question, its correct answer, and a simpler probing web query that the user "
    "issued while working toward that answer. You will then be given ONE retrieved "
    "passage. Grade how relevant that passage is to the user's probing query on a "
    "0-4 scale, using the rubric exactly as written. Respond with a single digit and "
    "nothing else."
)


def build_pointwise_prompt(passage: str, query: str, global_question: str, correct_answer: str) -> str:
    return (
        f"Complex Question: {global_question}\n"
        f"Correct Answer: {correct_answer}\n"
        f"Probing Query: {query}\n\n"
        f"Passage:\n{passage}\n\n"
        f"Grade the passage's relevance to the Probing Query on this scale:\n\n"
        f"4 = Completely relevant. The passage directly and fully addresses the probing\n"
        f"    query; it contains the specific information the probing query asks for.\n"
        f"3 = Relevant. The passage addresses the probing query and supplies most of the\n"
        f"    information sought, but is incomplete, indirect, or requires inference.\n"
        f"2 = Partially relevant. The passage touches on the subject of the probing query\n"
        f"    and offers some related information, but does not supply what was asked for.\n"
        f"1 = Marginally relevant. The passage is on the same broad topic or mentions an\n"
        f"    entity from the probing query, but does not address what the query asks.\n"
        f"0 = Not relevant. The passage has no meaningful connection to the probing query.\n\n"
        f"Use the Complex Question and Correct Answer only as context, to understand what\n"
        f"the user is looking for. A passage that states the correct answer to the Complex\n"
        f"Question but does not address the Probing Query is NOT automatically relevant --\n"
        f"grade it on the Probing Query.\n\n"
        f"Answer concisely and directly and only respond with the single digit grade, do\n"
        f"not say any word or explain."
    )


# ── answer correctness: did the agent get it right? ─────────────────────────

ANSWER_CORRECTNESS_JUDGE = "You are an answer correctness judge."

ANSWER_CORRECTNESS_USER_TEMPLATE = (
    "Question: {question}\n"
    "Expected answer: {expected}\n"
    "Agent's answer: {agent_answer}\n\n"
    "Is the agent's answer correct? Reply with only YES or NO."
)


def build_answer_prompt(question: str, expected_answer: str, agent_answer: str) -> str:
    """The user turn for the answer-correctness judge."""
    return ANSWER_CORRECTNESS_USER_TEMPLATE.format(
        question=question, expected=expected_answer, agent_answer=agent_answer)
