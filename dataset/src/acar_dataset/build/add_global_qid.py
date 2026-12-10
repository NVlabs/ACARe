# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add a `global_qid` column to the cross-encoder training JSONLs.

`global_qid` is the trajectory identity: every turn of one agent rollout, and every
labeling variant of that same turn, shares it. It becomes the group-aware validation split
key, replacing `global_query`.

WHY AN ID RATHER THAN THE QUESTION TEXT. Splitting on `global_query` compares long free-text
fields for equality, so a single character of drift between two labelings of the same
question silently splits one trajectory across the train/validation boundary -- the exact
leak the group-aware split exists to prevent. An id is exact.

DERIVATION. Every training row is keyed `{trajectory_id}_turn{N}` (the convention the
released DR-Synth data uses), so the id is the prefix before the final `_turn`. Rows whose
key does not match that shape are left untouched and reported rather than guessed at.

Rewrites in place through a temp file and an atomic rename, so an interrupted run cannot
leave a half-written dataset behind.
"""
import argparse
import json
import os
import re

from acar_dataset import paths

BASE = str(paths.DATA)
TURN = re.compile(r"^(?P<gid>.+)_turn\d+$")

DEFAULT_TARGETS = [
    "r1_agentir_inline.jsonl",
    "r2_nemotron_mined.jsonl",
    "r3_rollout_mined.jsonl",
]


def migrate(path_or_rel: str, dry: bool, base: str = BASE) -> None:
    path = path_or_rel if os.path.isabs(path_or_rel) else os.path.join(base, path_or_rel)
    label = path_or_rel
    if not os.path.exists(path):
        print(f"  {label:56s} MISSING")
        return
    tmp = path + ".tmp"
    n = added = skipped = 0
    # gid -> set of global_query texts, to prove the id is at least as coarse as the text
    gq_per_gid: dict[str, set] = {}
    out = open(tmp, "w") if not dry else None
    try:
        with open(path) as fin:
            for line in fin:
                r = json.loads(line)
                n += 1
                qid = str(r.get("query_id") or "")
                m = TURN.match(qid)
                if m:
                    gid = m.group("gid")
                    r["global_qid"] = gid
                    added += 1
                    gq = (r.get("global_query") or "").strip()
                    if gq:
                        gq_per_gid.setdefault(gid, set()).add(gq)
                else:
                    skipped += 1
                if out:
                    out.write(json.dumps(r) + "\n")
    finally:
        if out:
            out.close()
    # a gid mapping to >1 distinct global_query means the id is COARSER than the text, which
    # is safe for splitting (it groups more together); the reverse would be a leak
    multi = sum(1 for v in gq_per_gid.values() if len(v) > 1)
    if dry:
        os.path.exists(tmp) and os.remove(tmp)
    else:
        os.replace(tmp, path)
    print(f"  {label:56s} rows {n:7,}  +global_qid {added:7,}  unparsed {skipped:4,}  "
          f"gids {len(gq_per_gid) or '-':>5}  gid->multi-text {multi}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("targets", nargs="*", default=DEFAULT_TARGETS,
                   help="JSONL paths (absolute, or relative to --base)")
    p.add_argument("--base", default=BASE, help="base directory for relative targets")
    p.add_argument("--apply", action="store_true", help="rewrite files in place (default: dry run)")
    a = p.parse_args()
    dry = not a.apply
    print("DRY RUN (pass --apply to write)\n" if dry else "APPLYING\n")
    for t in a.targets:
        migrate(t, dry, base=a.base)


if __name__ == "__main__":
    main()
