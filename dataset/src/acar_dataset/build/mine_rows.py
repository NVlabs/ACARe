# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mine cross-encoder training rows from the judged WebShaper rollouts.

Produces TWO variants that differ only in which trajectories survive the rejection-sampling
filter:

  strict     termination == "answer" AND judged correct.
             The agent reached a final answer on its own terms and got it right.

  inclusive  judged correct, whatever the termination.
             Adds the trajectories that ran out of context and emitted their answer at the
             limit. Those are real answers -- the smoke produced gold "12,000" / prediction
             "12000" from exactly such a termination -- they just arrived under duress.

Both apply the paper's trajectory-level rule (Section 3.3): a wrong final answer discards
every turn of that trajectory, not just the turn that went wrong.

LABELS, per paper Section 3.3 step 4: the oracle's rank-1 passage is the positive and the
bottom seven of the refined ranking are the hard negatives.

REASONING REDACTION. Some traces are about the environment rather than the search, and
training on them teaches the retriever to associate tooling chatter with a document. Both
sources are blanked -- see the detector below for the mechanics and measured prevalence:

  * the retry after a rejected parallel (array-valued) search call, e.g. "The tool expects a
    single string query, not an array. Let's provide a single query string";
  * confusion about a `visit` tool that does not exist in this configuration, e.g. "It says
    'Error: Tool visit not found'. Perhaps the tool name is something else?".

AgentIR's own training README documents ruling such reasonings out, which is why the released
DR-Synth data carries the literal string "Empty" on 15.7% of its rows. We write the same
marker. Redacted rather than dropped: the sub-query and its oracle labels are unaffected by
the agent's confusion about tooling, so the row remains a full training instance.

global_qid is emitted directly (it is the trajectory id) rather than left to be parsed back
out of query_id downstream.
"""
import argparse
import json
import hashlib
import os
from collections import Counter

from acar_dataset import paths

TRAJ = str(paths.TRAJECTORIES)
JUDGED = str(paths.DATA / "judged.jsonl")
CORPUS = str(paths.CORPUS)
OUT_DIR = str(paths.DATA)
N_NEG = 7

# Marker written in place of a redacted reasoning trace. The released AgentIR data uses the
# literal string "Empty" on 823 of its 5,238 rows (15.7%) -- never "", never null -- so we
# match it exactly rather than inventing a second convention for the same thing.
#
# Note this is NOT the same as an absent field. The collator tests reasoning.strip(), and
# "Empty" is truthy, so a redacted row still trains in reasoning mode with "Empty" as the
# trace -- which is exactly what the released data does.
EMPTY_MARKER = "Empty"

# TOOL-NOISE REDACTION.
#
# Two distinct failure modes put environment chatter into the reasoning field, and only the
# first is visible as a failed SearchTurn:
#
#   1. Parallel (array-valued) search calls. The tool rejects them; the agent retries with a
#      single string. Caught by the prev_failed check below.
#   2. Calls to a `visit` tool that does not exist here. We advertise only `search`
#      (visit_tool_handler=None, SEARCH_ONLY prompt), but Tongyi-DeepResearch is trained with
#      a search+visit pair and keeps reaching for it: 91.2% of trajectories and 9.4% of turns
#      mention `visit`. These land in react_agent's unknown-tool path, NOT as SearchTurn
#      failures, so prev_failed never fires.
#
# Class 2 is decided by an LLM, not a pattern list, because the two cases share every keyword:
#   noise  "the tool 'visit' is not recognized. Perhaps the correct name is 'open'"
#   real   "We can't directly visit but maybe we can search within snippet ... Let's search"
# Labels are produced once by acar_dataset.rollout.classify_reasoning and cached by trace
# hash; on the 500 WebShaper rollouts the classifier marked 11.0% of 14,647 distinct traces
# as environment, against the 8.0% a hand-written regex flagged -- and the two disagreed in
# both directions.
LABELS = str(paths.DATA / "reasoning_labels.jsonl")


def load_reasoning_labels() -> dict:
    """hash(trace) -> "search" | "environment", from the classifier's cache."""
    out = {}
    if not os.path.exists(LABELS):
        raise SystemExit(
            f"missing {LABELS}; run `python -m acar_dataset.rollout.classify_reasoning` first"
        )
    with open(LABELS) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("label"):
                out[r["hash"]] = r["label"]
    return out


def trace_hash(text: str) -> str:
    """Must match classify_reasoning.collect_traces, which hashes the STRIPPED trace."""
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()


def load_judged() -> dict:
    verdict = {}
    with open(JUDGED) as f:
        for line in f:
            r = json.loads(line)
            verdict[str(r["query_id"])] = bool(r.get("correct"))
    return verdict


def collect(verdict: dict, labels: dict, inclusive: bool):
    """Walk the trajectories and emit unresolved rows plus the docids they need."""
    import glob

    rows, need, stats = [], set(), Counter()
    for path in sorted(glob.glob(f"{TRAJ}/*.json")):
        t = json.load(open(path))
        qid = str(t.get("query_id"))
        term = t.get("termination") or ""
        turns = t.get("turns") or []

        if qid not in verdict:
            stats["dropped: trajectory unjudged"] += len(turns)
            continue
        if not verdict[qid]:
            stats["dropped: judged incorrect"] += len(turns)
            continue
        if not inclusive and term != "answer":
            stats[f"dropped: termination {term[:40]!r}"] += len(turns)
            continue

        prev_failed = False
        for tn in turns:
            # A turn whose tool call errored is excluded outright. It reranked nothing, so it
            # carries no positive and no negatives -- there is no row to build -- but state
            # this as an explicit rule rather than leaning on the empty-ranking side effect.
            if not tn.get("success"):
                stats["dropped turn: tool call failed"] += 1
                prev_failed = True
                continue
            order = [str(d) for d in (tn.get("reranked_docids") or [])]
            if len(order) < N_NEG + 1:
                # includes the rejected parallel-call turns, which reranked nothing
                stats["dropped turn: ranking too short"] += 1
                prev_failed = not tn.get("success")
                continue
            reasoning = (tn.get("reasoning") or "").strip()
            if reasoning and prev_failed:
                reasoning = EMPTY_MARKER
                stats["reasoning redacted (followed a tool error)"] += 1
            elif reasoning and labels.get(trace_hash(reasoning)) == "environment":
                reasoning = EMPTY_MARKER
                stats["reasoning redacted (tool/environment chatter)"] += 1
            elif not reasoning:
                reasoning = EMPTY_MARKER
                stats["reasoning absent in the trajectory"] += 1
            pos, negs = order[0], order[-N_NEG:]
            if pos in negs:
                stats["dropped turn: positive also in negatives"] += 1
                prev_failed = not tn.get("success")
                continue
            rows.append({
                "query_id": f"{qid}_turn{tn['turn']}",
                "global_qid": qid,
                "query": tn.get("sub_query") or "",
                "reasoning": reasoning,
                "global_query": t.get("global_query") or "",
                "_pos": pos,
                "_negs": negs,
            })
            need.add(pos)
            need.update(negs)
            stats["kept turn"] += 1
            prev_failed = not tn.get("success")
    return rows, need, stats


def resolve(need: set) -> dict:
    text = {}
    with open(CORPUS) as f:
        for line in f:
            d = json.loads(line)
            i = str(d.get("docid") if d.get("docid") is not None else d.get("id"))
            if i in need:
                text[i] = d.get("text") or d.get("contents") or ""
    return text


def write(rows, text, out_path, stats):
    n = 0
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            if r["_pos"] not in text or any(d not in text for d in r["_negs"]):
                stats["dropped turn: passage text missing"] += 1
                continue
            out = {k: v for k, v in r.items() if not k.startswith("_")}
            out["pos_doc"] = [{"docid": r["_pos"], "text": text[r["_pos"]]}]
            out["neg_doc"] = [{"docid": d, "text": text[d]} for d in r["_negs"]]
            f.write(json.dumps(out) + "\n")
            n += 1
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("strict", "inclusive", "both"), default="both")
    a = p.parse_args()

    verdict = load_judged()
    labels = load_reasoning_labels()
    env = sum(1 for x in labels.values() if x == "environment")
    print(f"reasoning labels {len(labels):,}; environment {env:,} "
          f"({100*env/max(1,len(labels)):.1f}%)")
    correct = sum(1 for v in verdict.values() if v)
    print(f"judged {len(verdict):,} trajectories; correct {correct:,} "
          f"({100*correct/max(1,len(verdict)):.1f}%)\n")

    variants = ("strict", "inclusive") if a.variant == "both" else (a.variant,)
    for v in variants:
        rows, need, stats = collect(verdict, labels, inclusive=(v == "inclusive"))
        print(f"=== {v} ===")
        print(f"  candidate rows {len(rows):,}; distinct docids needed {len(need):,}", flush=True)
        text = resolve(need)
        print(f"  resolved {len(text):,}/{len(need):,} docids", flush=True)
        out = f"{OUT_DIR}/webshaper_{v}_top1_bottom7.jsonl"
        n = write(rows, text, out, stats)
        for k, c in stats.most_common():
            print(f"    {k:52s} {c:7,}")
        gids = len({r["global_qid"] for r in rows})
        print(f"  wrote {n:,} rows over {gids} trajectories -> {out.split('/')[-1]}")
        print(f"  steps at gbs 32, 1 epoch, 10% val: {int(n*0.9)//32}\n")


if __name__ == "__main__":
    main()
