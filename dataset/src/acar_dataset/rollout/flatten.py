# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flatten rollout trajectories into the two artifacts the mining pipeline consumes.

The rollout is the expensive stage — an agent loop plus an oracle rerank per turn — and
it already records the full ranked list for every sub-query. Nothing about choosing
negatives should require running it again. This turns its nested output into the flat
shape the miners already read, so one rollout feeds any number of mining strategies:

    agent_rollout  ──>  flatten.py  ──>  downstream negative miners
                            │
                            ├─ <out>_ranked.jsonl   {query_id, query, global_query,
                            │                        reasoning, oracle_ordered_docids}
                            └─ <out>_queries/       HF dataset with positive_passages

A trajectory record nests turns under a question; a miner works on one row per sub-query.
That reshaping, the correctness filter, and reading each turn's positive are the only
things this does. It deliberately selects no negatives — that is the miners' job, and
keeping it out of here is what makes the strategies interchangeable.

NOTE on the positive: a generated sub-query has no ground-truth label, so the positive is
taken from the top of the reranked list -- --n-positives of them, index 0 by default. It
therefore reflects the ORACLE'S opinion, not a human label. That is a real difference from
a hand-labelled dataset and it propagates into anything trained on these rows.

Asking for more than one positive is mostly about the negative band: every one of them is
excluded from it, so N>1 protects the runners-up from being mined as negatives. Training
still uses one — the miners narrow to a single positive and count how many were dropped.
"""
from __future__ import annotations

import argparse
import glob as _glob
import json
import logging
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)


def iter_turns(paths: str, only_correct: bool, n_positives: int, stats: Counter):
    """Yield one flat row per sub-query, in trajectory order."""
    files = sorted(_glob.glob(paths))
    if not files:
        raise SystemExit(f"no trajectory files matched: {paths}")
    for f in files:
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                traj = json.loads(line)
                stats["trajectories"] += 1
                if only_correct and traj.get("answer_correct") is not True:
                    # None means the judge never returned a verdict, which is not the
                    # same as a wrong answer; both are excluded here but counted apart.
                    stats["dropped: judged incorrect" if traj.get("answer_correct") is False
                          else "dropped: no answer verdict"] += 1
                    continue
                turns = traj.get("turns") or []
                if not turns:
                    stats["dropped: no sub-queries"] += 1
                    continue
                for t in turns:
                    ordered = t.get("oracle_ordered_docids") or []
                    if not ordered:
                        stats["turns skipped: no ranked list"] += 1
                        continue
                    # Top-N of the reranked list. The rollout records index 0 as
                    # positive_docid; anything beyond that comes from the same ordering.
                    pos = [str(d) for d in ordered[:n_positives]]
                    if not pos:
                        stats["turns skipped: no positive"] += 1
                        continue
                    if len(pos) < n_positives:
                        stats[f"turns with fewer than {n_positives} positives"] += 1
                    stats["turns kept"] += 1
                    yield {
                        "query_id": f"{traj['query_id']}_turn{t.get('turn', 0)}",
                        "query": t.get("sub_query") or "",
                        "global_query": traj.get("question") or "",
                        "reasoning": t.get("reasoning") or "",
                        "oracle_ordered_docids": [str(d) for d in ordered],
                        "positive_docids": pos,
                    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectories", required=True,
                   help="rollout output JSONL (glob allowed).")
    p.add_argument("--output", required=True,
                   help="prefix: writes <p>_ranked.jsonl and <p>_queries/.")
    p.add_argument("--n-positives", type=int, default=1,
                   help="how many of the reranked list's top documents to treat as "
                        "positives. 1 (default) takes index 0 only. Raising it excludes "
                        "all N from any mined negative band, while downstream training "
                        "still uses a single positive.")
    p.add_argument("--keep-all", action="store_true",
                   help="keep every trajectory. By default only those the answer judge "
                        "marked correct are used, since a run that wandered and guessed "
                        "says nothing about which passages were useful.")
    p.add_argument("--log-level", default="INFO")
    a = p.parse_args()
    logging.basicConfig(level=getattr(logging, a.log_level),
                        format="%(asctime)s %(levelname)s: %(message)s")

    stats: Counter = Counter()
    rows = list(iter_turns(a.trajectories, not a.keep_all, a.n_positives, stats))
    if not rows:
        raise SystemExit("no sub-queries survived — check --trajectories and --keep-all")

    ranked = Path(f"{a.output}_ranked.jsonl")
    ranked.parent.mkdir(parents=True, exist_ok=True)
    with open(ranked, "w") as fo:
        for r in rows:
            fo.write(json.dumps({k: r[k] for k in
                                 ("query_id", "query", "global_query", "reasoning",
                                  "oracle_ordered_docids")}) + "\n")

    # The miners read query text and the labelled positive from --dataset. Passage TEXT
    # is not stored here: they hydrate it from --passages, so nothing truncated or
    # duplicated is written.
    from datasets import Dataset
    ds = Dataset.from_list([{
        "query_id": r["query_id"], "query": r["query"],
        "global_query": r["global_query"], "reasoning": r["reasoning"],
        "positive_passages": [{"docid": d, "text": ""} for d in r["positive_docids"]],
        "negative_passages": [],
    } for r in rows])
    ds.save_to_disk(f"{a.output}_queries")

    for k, v in stats.most_common():
        print(f"  {k:<34} {v:>7,}")
    print(f"\nwrote {len(rows):,} sub-queries")
    print(f"  ranked lists -> {ranked}")
    print(f"  queries      -> {a.output}_queries")


if __name__ == "__main__":
    main()
