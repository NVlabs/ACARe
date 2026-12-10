# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mine r2's training rows from the oracle ranking over the Nemotron candidate pool.

r2 reuses r1's sub-queries and reasoning traces verbatim and changes exactly one thing: the
retriever that supplied the candidate pool the labels were mined from. That is what makes
r1/r2 a clean read on the mining retriever, and it is why the query-side fields are copied
from r1's metadata rather than re-derived -- any difference there would confound the
comparison the pair exists to support.

Labels follow the paper: the oracle's rank-1 passage is the positive, and the bottom
``--n-neg`` of the refined ranking are the hard negatives. Taking them from the tail rather
than a fixed rank band means the negatives are the deepest passages of whatever pool the
oracle was given, however long it was.

Passage text comes from the pool file, which already holds the truncated candidate text, so
this needs no pass over the corpus.

A row is dropped, and counted, when the oracle list is too short to yield a positive plus
``n_neg`` distinct negatives, or when any chosen docid has no text in the pool. Nothing is
emitted short.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from acar_dataset import paths

N_NEG = 7
TURN_RE = re.compile(r"^(?P<gid>.+)_turn_?\d+$")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--oracle", default=str(paths.ORACLE / "nemotron_run1"),
                   help="directory of sharded oracle rankings")
    p.add_argument("--shards", default="shard_*.jsonl", help="glob for the shards within --oracle")
    p.add_argument("--pool", default=str(paths.DATA / "r2_oracle_pool.jsonl"),
                   help="candidate pool written by build.r2_oracle_pool; supplies passage text")
    p.add_argument("--meta", default=str(paths.DATA / "r1_agentir_inline.jsonl"),
                   help="r1 rows, the source of query / reasoning / global_query / global_qid")
    p.add_argument("-o", "--output", default=str(paths.DATA / "r2_nemotron_mined.jsonl"))
    p.add_argument("--n-neg", type=int, default=N_NEG)
    a = p.parse_args(argv)

    text: dict[str, str] = {}
    with open(a.pool) as f:
        for line in f:
            for c in json.loads(line)["candidates"]:
                text.setdefault(str(c["docid"]), c["text"])
    print(f"pool text for {len(text):,} docids", flush=True)

    # The query-side fields come from r1. global_qid must survive: it is the split key, and a
    # row that loses it cannot be grouped with the rest of its trajectory.
    meta: dict[str, dict] = {}
    with open(a.meta) as f:
        for line in f:
            r = json.loads(line)
            raw_gid = r.get("global_qid")
            if raw_gid is not None and str(raw_gid).strip():
                gid = str(raw_gid)
            else:
                m = TURN_RE.match(str(r["query_id"]))
                gid = m.group("gid") if m else ""
            meta[r["query_id"]] = {
                "query": r.get("query", ""),
                "reasoning": r.get("reasoning") or "",
                "global_query": r.get("global_query") or "",
                "global_qid": gid,
            }
    print(f"metadata for {len(meta):,} sub-queries", flush=True)

    shards = sorted(glob.glob(os.path.join(a.oracle, a.shards)))
    if not shards:
        raise SystemExit(f"no oracle shards matched {os.path.join(a.oracle, a.shards)!r}")

    rows, stats = [], Counter()
    for path in shards:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                order = [str(d) for d in r["oracle_ordered_docids"]]
                if len(order) < a.n_neg + 1:
                    stats["dropped: oracle list too short"] += 1
                    continue
                pos, negs = order[0], order[-a.n_neg:]
                if pos in negs:
                    stats["dropped: positive also in the tail"] += 1
                    continue
                if any(d not in text for d in [pos] + negs):
                    stats["dropped: passage text missing from the pool"] += 1
                    continue
                m = meta.get(r["query_id"])
                if m is None:
                    stats["dropped: no r1 metadata for this sub-query"] += 1
                    continue
                rows.append({
                    "query_id": r["query_id"],
                    "global_qid": m["global_qid"],
                    "query": m["query"],
                    "reasoning": m["reasoning"],
                    "global_query": m["global_query"],
                    "pos_doc": [{"docid": pos, "text": text[pos]}],
                    "neg_doc": [{"docid": d, "text": text[d]} for d in negs],
                })
                stats["kept"] += 1

    for k, v in stats.most_common():
        print(f"  {k:44s} {v:7,}")

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    gids = {r["global_qid"] for r in rows}
    empty = sum(1 for r in rows if r["reasoning"] == "Empty")
    print(f"\nwrote {len(rows):,} rows over {len(gids):,} questions -> {a.output}")
    print(f"  reasoning == 'Empty': {empty:,} ({100 * empty / max(1, len(rows)):.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
