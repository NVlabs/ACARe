# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Combine the rollout variants into the training mix the reranker recipe consumes.

This is the last step of curation: everything upstream produces one mined file per rollout,
and this merges them into the single JSONL that ``ContextAwareRetrievalDatasetConfig`` loads
and ``Qwen3ContextAwareRerankerCollator`` reads.

THE THREE ROLLOUTS

    r1  qwen3_rollout__qwen3_mined       the released AgentIR DR-Synth data, unmodified
    r2  qwen3_rollout__nemotron3_mined   r1's traces and sub-queries, re-mined from a
                                         Nemotron-3-Embed candidate pool
    r3  nemotron3_rollout__nemotron3_mined  a new agent rollout over WebShaper seeds,
                                         Nemotron-mined

r1 and r2 share their traces and sub-queries and differ only in which retriever supplied the
pool the labels were mined from, which is what makes that pair a clean read on the mining
retriever. r3 contributes new trajectories.

IDS. ``query_id`` is rewritten to ``{global_qid}_turn_{i}_rollout_{n}`` because the source
ids collide -- r1 and r2 use the same ``{qid}_turn{i}`` as each other, so a merged file would
otherwise carry each id twice. ``global_qid`` stays the bare seed-question id, shared across
every turn of a trajectory AND across all variants of the same question, so the group-aware
validation split keeps a question's entire footprint on one side of the boundary.

``rollout_id`` is carried as a column so a row's provenance survives the merge.

OUTPUT SCHEMA, one JSON object per line:

    query_id, global_qid, rollout_id, query, reasoning, global_query,
    pos_doc: [{docid, text}]            exactly one
    neg_doc: [{docid, text}] x 7        exactly ``n_passages - 1``

The row count, the distinct-question count and the ``Empty``-reasoning rate are printed so a
mix can be compared against the dataset card without a separate pass.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from acar_dataset import paths

TURN = re.compile(r"^(?P<gid>.+)_turn_?(?P<n>\d+)$")

#: Rollout index -> (card name, default filename stem). The stem is resolved under
#: ``paths.DATA``; ``--r1/--r2/--r3`` override it outright.
ROLLOUTS = {
    1: ("qwen3_rollout__qwen3_mined", "r1_agentir_inline"),
    2: ("qwen3_rollout__nemotron3_mined", "r2_nemotron_mined"),
    3: ("nemotron3_rollout__nemotron3_mined", "r3_rollout_mined"),
}

N_NEG = 7


def _source_path(idx: int, override: str | None, suffix: str):
    if override:
        return override
    return str(paths.DATA / f"{ROLLOUTS[idx][1]}{suffix}.jsonl")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rollouts", default="1,2,3",
                   help="comma-separated rollout indices to include (default: all three)")
    p.add_argument("--suffix", default="_filtered",
                   help="suffix on the per-rollout source filenames, matching what "
                        "build.filter_domain wrote. Training consumes the filtered files, so "
                        "this defaults to them.")
    p.add_argument("--raw", action="store_true",
                   help="merge the UNFILTERED sources instead (equivalent to --suffix '')")
    for i in (1, 2, 3):
        p.add_argument(f"--r{i}", help=f"explicit path to the rollout-{i} mined file")
    p.add_argument("-o", "--output", help="output JSONL (default: <DATA>/mix.jsonl)")
    p.add_argument("--n-neg", type=int, default=N_NEG,
                   help="negatives required per row; rows that differ are rejected")
    a = p.parse_args()

    wanted = sorted({int(x) for x in a.rollouts.split(",") if x.strip()})
    unknown = [i for i in wanted if i not in ROLLOUTS]
    if unknown:
        raise SystemExit(f"unknown rollout(s) {unknown}; known: {sorted(ROLLOUTS)}")

    suffix = "" if a.raw else a.suffix
    sources = [(i, ROLLOUTS[i][0], _source_path(i, getattr(a, f"r{i}"), suffix))
               for i in wanted]
    out_path = a.output or str(paths.ensure(paths.DATA / "mix.jsonl"))

    print("sources:")
    for idx, name, path in sources:
        print(f"  r{idx}  {name:38s} {path}")
    print(f"output:  {out_path}\n")

    missing = [path for _, _, path in sources if not _readable(path)]
    if missing:
        raise SystemExit("missing source file(s):\n  " + "\n  ".join(missing))

    seen_ids: set[str] = set()
    gids: set[str] = set()
    per, empty = Counter(), Counter()
    n = 0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as out:
        for idx, name, path in sources:
            for lineno, line in enumerate(open(path), 1):
                row = json.loads(line)
                gid, turn = _split_id(row, path, lineno)
                qid = f"{gid}_turn_{turn}_rollout_{idx}"
                if qid in seen_ids:
                    raise SystemExit(f"{path}:{lineno}: duplicate query_id after rewrite: {qid}")
                _validate(row, path, lineno, a.n_neg)
                seen_ids.add(qid)
                gids.add(gid)
                per[name] += 1
                empty[name] += (row.get("reasoning") or "") == "Empty"
                out.write(json.dumps({
                    "query_id": qid,
                    "global_qid": gid,
                    "rollout_id": name,
                    "query": row["query"],
                    "reasoning": row.get("reasoning") or "",
                    "global_query": row.get("global_query") or "",
                    "pos_doc": row["pos_doc"],
                    "neg_doc": row["neg_doc"],
                }) + "\n")
                n += 1

    print(f"{'rollout':42s} {'rows':>8s} {'Empty':>8s}")
    for idx, name, _ in sources:
        share = 100 * empty[name] / per[name] if per[name] else 0.0
        print(f"r{idx}  {name:38s} {per[name]:8,} {empty[name]:8,} ({share:.1f}%)")
    print(f"\nwrote {n:,} rows over {len(gids):,} distinct global_qid -> {out_path}")
    print(f"  every query_id unique: {len(seen_ids) == n}")
    for frac in (0.05, 0.10):
        held = int(round(len(gids) * frac))
        print(f"  at validation_fraction {frac}: ~{held} held-out questions, "
              f"~{int(n * (1 - frac)) // 32} steps/epoch at global_batch_size 32")
    return 0


def _readable(path: str) -> bool:
    try:
        with open(path):
            return True
    except OSError:
        return False


def _split_id(row: dict, path: str, lineno: int) -> tuple[str, str]:
    """Recover (global_qid, turn) from the source row.

    ``global_qid`` is trusted when present -- it is the authoritative seed-question id and
    the split key. The turn index still comes from ``query_id``, which is the only place it
    is recorded.
    """
    m = TURN.match(str(row["query_id"]))
    if not m:
        raise SystemExit(f"{path}:{lineno}: query_id {row['query_id']!r} does not end in _turn<N>")
    gid = row.get("global_qid") or m.group("gid")
    if not str(gid).strip():
        raise SystemExit(f"{path}:{lineno}: blank global_qid; the split cannot group this row")
    return str(gid), m.group("n")


def _validate(row: dict, path: str, lineno: int, n_neg: int) -> None:
    """Reject anything the collator would mis-train on, at build time rather than step 0."""
    where = f"{path}:{lineno}"
    if len(row.get("pos_doc") or []) != 1:
        raise SystemExit(f"{where}: expected exactly 1 pos_doc, got {len(row.get('pos_doc') or [])}")
    negs = row.get("neg_doc") or []
    if len(negs) != n_neg:
        raise SystemExit(f"{where}: expected {n_neg} neg_doc, got {len(negs)}")
    pos_id = str(row["pos_doc"][0]["docid"])
    neg_ids = [str(d["docid"]) for d in negs]
    if pos_id in neg_ids:
        raise SystemExit(f"{where}: positive {pos_id} also appears among the negatives")
    if len(set(neg_ids)) != len(neg_ids):
        raise SystemExit(f"{where}: duplicate docids among the negatives")


if __name__ == "__main__":
    sys.exit(main())
