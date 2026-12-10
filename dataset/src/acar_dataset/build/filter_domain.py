# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exclude documents whose source url matches a pattern, from the raw mined files.

The pattern is a parameter, not a policy baked into this module: ``--pattern`` takes any
regular expression and is matched case-insensitively against each corpus url. It defaults to
``nytimes`` because that is the exclusion the paper training pool was built with, but nothing
here knows or cares which publisher that is.

POLICY, which differs by rollout because only some have a ranking to repair from:

  r1  the released AgentIR data. No oracle ranking exists for it, so a dropped negative
      cannot be replaced -- any row with a matching positive OR negative is dropped.

  r2, r3  an oracle ranking is available, so:
      matching positive  -> drop the row. The positive is the label; nothing substitutes.
      matching negative  -> keep the row and replace that negative. Walk UP the ranking from
                            just above the bottom-N window and take the first candidate that
                            does not match, is not the row's own positive, and is not already
                            among its negatives, so the row still carries exactly N.

The walk starts at ``len(ranking) - N_NEG - 1``, the rank immediately better than the current
bottom-N. Ranking lengths differ per rollout, so that index is derived rather than fixed.

A row whose walk cannot find enough clean negatives is dropped and counted, never emitted
short.

Outputs are written beside their inputs with ``--suffix`` appended, so a run excluding a
different domain does not overwrite an existing one.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

from acar_dataset import paths

DATA = str(paths.DATA)
WS = str(paths.DATA)
CORPUS = str(paths.CORPUS)
ORACLE = str(paths.ORACLE)
N_NEG = 7


def matching_docids(corpus: str, pattern) -> set:
    out = set()
    n = 0
    with open(corpus) as f:
        for line in f:
            d = json.loads(line)
            n += 1
            if pattern.search(d.get("url") or ""):
                docid = d.get("docid") if d.get("docid") is not None else d.get("id")
                if docid is not None:
                    out.add(str(docid))
    print(f"corpus {n:,} docs; matching docids {len(out):,}", flush=True)
    return out


def oracle_order(pattern: str) -> dict:
    out = {}
    for p in sorted(glob.glob(pattern)):
        with open(p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[str(r["query_id"])] = [str(d) for d in r["oracle_ordered_docids"]]
    return out


def trajectory_order() -> dict:
    out = {}
    for p in glob.glob(str(paths.TRAJECTORIES / "*.json")):
        with open(p) as f:
            t = json.load(f)
        qid = str(t.get("query_id"))
        for tn in t.get("turns") or []:
            ids = [str(d) for d in (tn.get("reranked_docids") or [])]
            if ids:
                out[f"{qid}_turn{tn['turn']}"] = ids
    return out


def needed_docids(src, excluded, order):
    """Docids the backfill walks could reach, so their text can be resolved up front.

    Only rows that actually need a replacement are considered, and only the part of the
    ranking above the bottom-7 window, which is where the walk goes.
    """
    need = set()
    if order is None:
        return need
    with open(src) as f:
        for line in f:
            r = json.loads(line)
            pos = str(r["pos_doc"][0]["docid"])
            if pos in excluded:
                continue
            if not any(str(d["docid"]) in excluded for d in r["neg_doc"]):
                continue
            ranking = order.get(r["query_id"], [])
            need.update(ranking[: max(0, len(ranking) - N_NEG)])
    return need


def filter_variant(src, dst, excluded, order=None, label="", text=None):
    """order=None -> drop-any policy (r1). Otherwise drop-positive + backfill negatives."""
    stats = Counter()
    starts = Counter()
    text = dict(text or {})
    kept = 0
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            r = json.loads(line)
            pos = str(r["pos_doc"][0]["docid"])
            negs = [str(d["docid"]) for d in r["neg_doc"]]
            hit_neg = [d for d in negs if d in excluded]

            if pos in excluded:
                stats["dropped: excluded positive"] += 1
                continue
            if not hit_neg:
                fout.write(line if line.endswith("\n") else line + "\n")
                kept += 1
                stats["kept unchanged"] += 1
                continue
            if order is None:
                stats["dropped: excluded negative, no ranking to backfill from"] += 1
                continue

            ranking = order.get(r["query_id"], [])
            if not ranking:
                stats["dropped: no ranking for this row"] += 1
                continue
            # text for any docid we might swap in must already be on this row or in the pool
            for d in r["pos_doc"] + r["neg_doc"]:
                text.setdefault(str(d["docid"]), d["text"])

            start = len(ranking) - N_NEG - 1  # first rank better than the current bottom-7
            starts[start] += 1
            keep = [d for d in negs if d not in excluded]
            taken = set(keep) | {pos}
            i = start
            while len(keep) < N_NEG and i >= 0:
                cand = ranking[i]
                i -= 1
                if cand in excluded or cand in taken:
                    continue
                if cand not in text:
                    stats["skipped candidate: no passage text available"] += 1
                    continue
                keep.insert(0, cand)  # better-ranked, so it goes ahead of the existing tail
                taken.add(cand)
            if len(keep) < N_NEG:
                stats["dropped: walk exhausted before 7 clean negatives"] += 1
                continue
            r["neg_doc"] = [{"docid": d, "text": text[d]} for d in keep]
            fout.write(json.dumps(r) + "\n")
            kept += 1
            stats["kept with negatives backfilled"] += 1

    print(f"=== {label} ===")
    for k, v in stats.most_common():
        print(f"    {k:52s} {v:6,}")
    if starts:
        print(f"    backfill start index (len-8): {dict(sorted(starts.items()))}")
    print(f"    wrote {kept:,} rows -> {os.path.basename(dst)}\n")
    return kept


def main(argv=None) -> int:
    """Filter selected rollouts (r1, r2 and/or r3) against --pattern."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DATA, help="directory holding the mined per-rollout files")
    p.add_argument("--corpus", default=CORPUS)
    p.add_argument("--oracle", default=ORACLE, help="root of the sharded oracle rankings")
    p.add_argument("--oracle-shards", default="nemotron_run1/shard_*.jsonl",
                   help="glob pattern for r2 oracle ranking shards, relative to --oracle "
                        "unless absolute (default: nemotron_run1/shard_*.jsonl)")
    p.add_argument("--rollouts", default="1,2,3",
                   help="comma-separated subset of 1,2,3 to filter (default: 1,2,3)")
    p.add_argument("--pattern", default="nytimes",
                   help="case-insensitive regex matched against each document url. The "
                        "default is what the paper training pool excluded; any domain works.")
    p.add_argument("--suffix", default="_filtered",
                   help="appended to each output filename, so excluding a different domain "
                        "does not overwrite an existing run")
    a = p.parse_args(argv)

    wanted = sorted({int(x) for x in a.rollouts.split(",") if x.strip()})
    unknown = [i for i in wanted if i not in (1, 2, 3)]
    if unknown or not wanted:
        raise SystemExit(f"unknown or empty rollout(s) {a.rollouts!r}; valid: 1, 2, 3")

    data = a.data
    excluded = matching_docids(a.corpus, re.compile(a.pattern, re.I))

    o2: dict = {}
    o3: dict = {}
    if 2 in wanted or 3 in wanted:
        print("loading rankings...", flush=True)
        if 2 in wanted:
            oracle_glob = (
                a.oracle_shards
                if os.path.isabs(a.oracle_shards)
                else os.path.join(a.oracle, a.oracle_shards)
            )
            o2 = oracle_order(oracle_glob)
        if 3 in wanted:
            o3 = trajectory_order()
        print(f"  r2 {len(o2):,}  r3 {len(o3):,}\n", flush=True)

    jobs = []
    if 2 in wanted:
        jobs.append((f"{data}/r2_nemotron_mined.jsonl", o2))
    if 3 in wanted:
        jobs.append((f"{data}/r3_rollout_mined.jsonl", o3))

    text = {}
    if jobs:
        need = set()
        for src, order in jobs:
            need |= needed_docids(src, excluded, order)
        print(f"backfill candidates needing text: {len(need):,}", flush=True)
        if need:
            with open(a.corpus) as f:
                for line in f:
                    d = json.loads(line)
                    i = str(d.get("docid") if d.get("docid") is not None else d.get("id"))
                    if i in need:
                        text[i] = d.get("text") or d.get("contents") or ""
        print(f"resolved {len(text):,}/{len(need):,}\n", flush=True)

    sfx = a.suffix
    if 1 in wanted:
        filter_variant(f"{data}/r1_agentir_inline.jsonl", f"{data}/r1_agentir_inline{sfx}.jsonl",
                       excluded, order=None, label="r1 qwen3_rollout__qwen3_mined (drop any match)")
    if 2 in wanted:
        filter_variant(f"{data}/r2_nemotron_mined.jsonl", f"{data}/r2_nemotron_mined{sfx}.jsonl",
                       excluded, order=o2, label="r2 qwen3_rollout__nemotron3_mined", text=text)
    if 3 in wanted:
        filter_variant(f"{data}/r3_rollout_mined.jsonl", f"{data}/r3_rollout_mined{sfx}.jsonl",
                       excluded, order=o3, label="r3 nemotron3_rollout__nemotron3_mined", text=text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
