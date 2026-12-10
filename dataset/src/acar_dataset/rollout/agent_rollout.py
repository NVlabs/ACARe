# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drive AgentIR's ReAct agent over seed questions and record DR-Synth-style trajectories.

WHY THIS EXISTS INSTEAD OF evaluation/search_agent/tongyi_client.py
tongyi_client is a BrowseComp-Plus evaluation driver. Pointing it at our corpus meant
fighting its CLI rather than configuring it: --dataset-name must equal --corpus-path (only
satisfiable for a Hub dataset, not a local JSONL), the searcher and visit tool disagree on
how a corpus is named, --visit silently swaps the agent's system prompt (and therefore the
search tool's advertised schema), and it writes a BrowseComp-shaped result array that we
then have to reverse-engineer. This module constructs the SAME AgentIR components directly
-- FaissSearcher, SearchToolHandler, MultiTurnReactAgent -- with the configuration we
actually want, and writes the per-turn record we actually need.

WHAT IT PRODUCES, one JSON per question (DR-Synth, paper §3.3 / Appendix B):
    query_id, global_query, gold_answer, prediction, termination
    turns[]: turn, sub_query, reasoning, retrieved_docids, pre_rerank_docids, reranked_docids,
             rerank_output, shown_docids, success
``reranked_docids`` is the FULL k-length oracle ordering, not the top-5 handed back to the
agent, because top-1/bottom-7 mining needs the whole window.

CONFIGURATION MATCHES THE PAPER: retrieve top 50, prepend the global positives P, listwise
rerank with the oracle prompt, return the top 5 to the agent, search-only action space.

TOOL-CALL FORMAT: the selected AgentIR handler reads "query"; the two bundled patches
do not add a "queries" alias. With allow_parallel_search=False, a string or a one-item
list of strings is accepted, but multi-query lists are rejected. Requests containing
only "queries" fail validation without invoking retrieval. Validate Tongyi's emitted
arguments with a real rollout before assuming tool-format compatibility.

    triplets.jsonl -> agent_rollout -> trajectories/*.json -> judge -> build
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace

logger = logging.getLogger(__name__)


def build_searcher(a: argparse.Namespace):
    """FaissSearcher configured for our wiki index + local corpus + oracle reranker.

    FaissSearcher reads plain attributes off a namespace, and its BaseSearcher constructor
    calls create_reranker(args) on the same object, so the reranker settings live here too.
    Every field the two constructors touch must be present -- a missing one surfaces as an
    AttributeError only after the 55GB index has loaded.
    """
    from searcher.searchers.faiss_searcher import FaissSearcher

    ns = SimpleNamespace(
        # retrieval
        index_path=a.index_path,
        model_name=a.retriever_model,
        normalize=True,
        # Pooling and prefix are the retriever's own conventions and MUST match whatever
        # embedded the corpus, or the query lands in a different space than the index and
        # retrieval silently returns near-noise. Qwen3-Embedding-8B is last-token pooled with
        # an "Instruct:/Query:" template; nvidia/Nemotron-3-Embed-8B-BF16 is MEAN pooled with
        # a bare "query: " prefix. The defaults reproduce the original Qwen3 settings; the
        # WebShaper rollout overrides them for Nemotron-3-Embed (mean / 'query: ' / 8192).
        pooling=a.retriever_pooling,
        torch_dtype="float16",
        max_length=a.retriever_max_length,
        attn_implementation=a.retriever_attn_implementation,
        lora=False,
        lora_name_or_path=None,
        tokenizer_name=None,
        # query-only retrieval: the paper's rollout retriever has no reasoning prepended
        # (reasoning-aware retrieval is what gets TRAINED, not what generates the data), so
        # this is the plain instruction prefix.
        task_prefix=a.retriever_task_prefix,
        # corpus for docid -> text
        dataset_name="json",
        data_files=a.corpus,
        # snippet truncation, paper's snippet_max_tokens
        snippet_max_tokens=a.snippet_max_tokens,
        # oracle reranker
        reranker_type="listwise",
        reranker_model=a.reranker_model,
        reranker_model_url=a.reranker_url,
        reranker_api_var=a.reranker_api_var,
        prompt_template=a.prompt_template,
        reranker_top=a.reranker_top,
        reranker_temperature=None,
        reranker_top_p=None,
        reranker_top_k=None,
        reranker_enable_thinking=False,
        reranker_max_ranking_output_tokens=a.reranker_max_tokens,
    )
    return FaissSearcher(ns)


def extract_turns(all_turns) -> list[dict]:
    """Flatten the agent's turn objects into the per-turn record we store."""
    from evaluation.search_agent.tools.types import SearchTurn

    out, i = [], 0
    for t in all_turns:
        if not isinstance(t, SearchTurn):
            continue
        i += 1
        rr = getattr(t, "reranker", None)
        out.append({
            "turn": i,
            "sub_query": t.query,
            "reasoning": t.reasoning,
            "success": bool(t.success),
            "shown_docids": t.docids,
            # retrieved_docids is the retriever's own top-k; pre_rerank_docids is that list
            # after the global positives are prepended and dedup'd in. Both are kept because
            # only the former shows where the retriever would have ranked a gold on its own.
            "retrieved_docids": getattr(rr, "retrieved_docids", None) if rr else None,
            "pre_rerank_docids": getattr(rr, "pre_rerank_docids", None) if rr else None,
            "reranked_docids": getattr(rr, "reranked_docids", None) if rr else None,
            "rerank_output": getattr(rr, "output", None) if rr else None,
            "rerank_reasoning": getattr(rr, "reasoning", None) if rr else None,
        })
    return out


# LiteLLM model tags carry a provider prefix ("openai/", "nvidia_nim/") that LiteLLM strips
# before the HTTP call. AgentIR's listwise reranker talks to a raw OpenAI client, which sends
# the tag verbatim, causing OpenAI-compatible endpoints to reject the prefixed model name.
# Strip standard prefixes here so both spellings work.
_PROVIDER_PREFIXES = ("openai/", "nvidia_nim/")


def normalize_model_tag(tag: str) -> str:
    """Drop a litellm provider prefix from a model tag."""
    for pre in _PROVIDER_PREFIXES:
        if tag.startswith(pre):
            stripped = tag[len(pre):]
            logger.info("model tag %r -> %r (stripped %r)", tag, stripped, pre)
            return stripped
    return tag


def preflight_oracle(model: str, url: str, api_var: str) -> None:
    """One real call to the oracle before any heavy setup; abort if it fails.

    Two silent failures motivated this: an unset key made every call 401 and a provider
    prefix made every call 403, and in both cases the rollout still produced trajectories
    with no reranking for hours.
    """
    import os
    from openai import OpenAI

    key = os.getenv(api_var, "")
    if not key:
        raise SystemExit(f"PREFLIGHT FAILED: ${api_var} is empty. The oracle would fall back "
                         f"to an EMPTY key and every call would 401.")
    try:
        # Send the SAME thinking-disable that the reranker sends, so this call verifies the
        # path rather than merely reaching the server. A bare call here returned text opening
        # with "<think>" while the real oracle calls were correctly non-thinking, which reads
        # in the log as though the setting were being ignored.
        r = OpenAI(api_key=key, base_url=url).chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Reply with the single word: ok"}],
            max_tokens=600,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    except Exception as e:
        raise SystemExit(f"PREFLIGHT FAILED: oracle {model} at {url}: {e}")
    text = r.choices[0].message.content or ""
    logger.info("PREFLIGHT OK: %s at %s -> %r", model, url, text[:40])
    if "<think>" in text:
        logger.warning("PREFLIGHT: reply still contains <think> even with enable_thinking=False "
                       "-- the server is ignoring chat_template_kwargs and every oracle ranking "
                       "will carry reasoning tokens.")


def scan_completed_trajectories(out_dir: Path, known_query_ids: set[str]) -> set[str]:
    """Return completed query_ids on disk; prune corrupt or incomplete files only for known ids."""
    done: set[str] = set()
    for f in out_dir.glob("*.json"):
        if f.stem not in known_query_ids:
            continue
        try:
            rec = json.loads(f.read_text())
        except Exception as exc:
            logger.warning("Removing corrupt trajectory %s: %s", f, exc)
            f.unlink()
            continue
        if isinstance(rec, dict) and rec.get("prediction"):
            qid = rec.get("query_id")
            done.add(str(qid) if qid is not None else f.stem)
        else:
            logger.warning("Removing incomplete trajectory %s (missing prediction)", f)
            f.unlink()
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--triplets", required=True,
                   help="JSONL with query_id, question, answer, global_positive_docids.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--index-path", required=True, help="glob for the FAISS shards.")
    p.add_argument("--corpus", required=True, help="corpus JSONL (id/docid + text).")
    p.add_argument("--retriever-model", default="Qwen/Qwen3-Embedding-8B")
    p.add_argument("--retriever-pooling", default="last",
                   help="must match the corpus index: 'last' for Qwen3-Embedding, "
                        "'mean' for Nemotron-3-Embed.")
    p.add_argument("--retriever-max-length", type=int, default=8192)
    p.add_argument("--retriever-attn-implementation", default="sdpa",
                   help="flash_attention_2 is tevatron's default but is often not installed, "
                        "and sdpa is what built the FAISS indexes.")
    p.add_argument("--retriever-task-prefix",
                   default=("Instruct: Given a web search query, retrieve relevant passages "
                            "that answer the query\nQuery:"),
                   help="prefix prepended to every query; 'query: ' for Nemotron-3-Embed.")
    p.add_argument("--agent-model", default="Alibaba-NLP/Tongyi-DeepResearch-30B-A3B")
    p.add_argument("--agent-port", type=int, default=8200)
    p.add_argument("--reranker-model", default="glm-4.6")
    p.add_argument("--reranker-url", required=True)
    p.add_argument("--reranker-api-var", default="LOCAL_VLLM_KEY")
    p.add_argument("--reranker-top", type=int, default=5,
                   help="how many reranked docs go BACK to the agent (paper: 5).")
    p.add_argument("--reranker-max-tokens", type=int, default=8192)
    p.add_argument("--prompt-template", default="rank_gpt_oracle",
                   help="oracle prompt: rank_gpt_oracle (paper) | probe_first (probe relevance "
                        "decides, complex question breaks ties only) | rank_gpt")
    p.add_argument("--k", type=int, default=50, help="candidates retrieved per search (paper: 50).")
    p.add_argument("--snippet-max-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke).")
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--presence-penalty", type=float, default=1.1)
    p.add_argument("--concurrency", type=int, default=1,
                   help="questions processed in parallel. The reranker is the bottleneck when "
                        "it is a local 8-GPU model, but an API-served oracle (Nemotron) has no "
                        "such limit, so this can go to 5+ freely.")
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--preflight-only", action="store_true",
                   help="make the single oracle call, report, and exit without any rollout.")
    a = p.parse_args()
    logging.basicConfig(level=a.log_level, format="%(asctime)s %(levelname)s: %(message)s")

    # Keep --preflight-only as the existing oracle-only connectivity check.
    if not a.preflight_only:
        from acar_dataset.rollout.agentir_preflight import preflight_agentir

        preflight_agentir()

    a.reranker_model = normalize_model_tag(a.reranker_model)
    preflight_oracle(a.reranker_model, a.reranker_url, a.reranker_api_var)
    if a.preflight_only:
        return

    from evaluation.search_agent.tools.react_agent import MultiTurnReactAgent
    from evaluation.search_agent.tools.tool_search import SearchToolHandler

    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in open(a.triplets) if line.strip()]
    if a.limit:
        rows = rows[: a.limit]

    # RESUME: skip questions whose trajectory is already on disk. Completeness is having a
    # PREDICTION, not terminating with <answer>: a run that exhausts the context still
    # answers, and roughly a quarter of trajectories end that way -- judging them shows 40%
    # are correct, and they carry the longest, least answer-shortcut turns. Keying on
    # termination deleted and re-ran all of them on every requeue, so the same expensive
    # questions were recomputed each chunk and never accumulated.
    known_qids = {str(r["query_id"]) for r in rows}
    done = scan_completed_trajectories(out_dir, known_qids)
    todo = [r for r in rows if str(r["query_id"]) not in done]
    logger.info("%d questions, %d already complete, %d to run.", len(rows), len(done), len(todo))
    if not todo:
        return

    logger.info("Building searcher (index + corpus + oracle reranker)…")
    searcher = build_searcher(a)

    search_tool = SearchToolHandler(
        searcher=searcher,
        k=a.k,
        reasoning_aware=False,      # the rollout retriever is query-only
        prepend_oracle=True,        # DR-Synth step 2: prepend the global positives P
        # REFERENCE DEFAULT. tongyi_client.py exposes --allow-parallel-search as store_true,
        # so upstream runs with it OFF: a multi-query array is rejected with "'query' must
        # be a string, not an array", which corrects the agent into single-string queries.
        # Turning it on made every array fan out into one turn per query with the reasoning
        # trace duplicated across siblings -- 37.9% of smoke turns repeated the previous
        # turn's reasoning, in fan-out groups as wide as 5. That is a different search
        # dynamic than the paper's, so it is off here.
        allow_parallel_search=False,
        url_corpus_path=None,       # no visit tool
    )
    agent = MultiTurnReactAgent(
        llm={"model": a.agent_model,
             "generate_cfg": {"max_input_tokens": 320000, "max_retries": 10,
                              "temperature": a.temperature, "top_p": a.top_p,
                              "presence_penalty": a.presence_penalty},
             "model_type": "qwen_dashscope"},
        search_tool_handler=search_tool,
        visit_tool_handler=None,
    )

    def build_positives(docids) -> list[dict]:
        """Global positives P as {docid, text} dicts -- NOT bare docid strings.

        tool_search.handle_single does `[pos.copy() for pos in positives]` and base.search
        then reads pc['docid'] and pc['text'], so a list of strings raises
        "'str' object has no attribute 'copy'" INSIDE the tool. The turn is recorded as a
        failure with no traceback surfaced to the caller, so every search silently returned
        nothing and the agent answered from parametric memory. Text comes from the
        searcher's corpus map, so a positive missing from the corpus is dropped rather than
        prepended as an empty document. Duplicates are removed: base.search asserts the
        prepended docids are unique.
        """
        out, seen = [], set()
        for d in docids or []:
            d = str(d)
            if d in seen:
                continue
            text = searcher.docid_to_text.get(d)
            if not text:
                continue
            seen.add(d)
            out.append({"docid": d, "text": text})
        return out

    # CONCURRENCY over questions. Each question's ReAct loop is inherently sequential
    # (turn t+1 depends on turn t), so the only axis to parallelise is across questions.
    # That overlaps one question's agent-thinking with another's retrieval and reranking --
    # measured serially, the reranker was busy 46% of wall time and the agent 38%, so both
    # idled roughly half the run waiting on each other.
    # Thread-safety: FaissSearcher carries model_lock/tokenizer_lock and AgentIR's own
    # tongyi_client drives it from a ThreadPoolExecutor, so a shared searcher across threads
    # is the intended usage. Each question writes its own file, so no output contention.
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    lock = threading.Lock()
    counters = {"ok": 0, "search": 0}

    def run_one(i: int, r: dict) -> None:
        qid = str(r["query_id"])
        t0 = time.time()
        positives = build_positives(r.get("global_positive_docids"))
        if not positives:
            logger.warning("query %s: no global positives resolved in corpus; "
                           "the oracle window will have no prepended P", qid)
        task = {"item": {"question": r["question"], "answer": r.get("answer", "")},
                "positives": positives,
                "planning_port": a.agent_port,
                "query_id": qid}
        try:
            res = agent._run(task, a.agent_model)
        except Exception as exc:
            logger.exception("query %s failed: %s", qid, exc)
            return

        turns = extract_turns(res.get("all_turns", []))
        ok = sum(1 for t in turns if t["success"])
        rec = {
            "query_id": qid,
            "global_query": r["question"],
            "gold_answer": r.get("answer", ""),
            "prediction": res.get("prediction"),
            "termination": res.get("termination"),
            "global_positive_docids": r.get("global_positive_docids", []),
            "n_search_turns": len(turns),
            "n_search_success": ok,
            "turns": turns,
        }
        (out_dir / f"{qid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        with lock:
            counters["ok"] += 1
            counters["search"] += ok
            done_n = counters["ok"]
        logger.info("[%d/%d] %s  turns=%d ok=%d  %.0fs  -> %s",
                    done_n, len(todo), qid[:16], len(turns), ok, time.time() - t0,
                    str(res.get("termination"))[:24])

    if a.concurrency > 1:
        logger.info("Running %d questions with concurrency %d", len(todo), a.concurrency)
        with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            futs = [ex.submit(run_one, i, r) for i, r in enumerate(todo, 1)]
            for fu in as_completed(futs):
                fu.result()
    else:
        for i, r in enumerate(todo, 1):
            run_one(i, r)
    n_ok, n_search = counters["ok"], counters["search"]

    logger.info("Done: %d trajectories, %d successful search turns total.", n_ok, n_search)


if __name__ == "__main__":
    main()
