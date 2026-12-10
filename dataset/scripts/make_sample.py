# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cut a tiny local sample out of a full training mix.

Picks the questions with the FEWEST turns that still appear in all three rollouts, so the
file stays small while preserving the r1/r2/r3 mix schema, passage lengths, and
Empty-reasoning convention for a local smoke test. (The committed fixture at
`training/data/sample_mix.jsonl` is synthetic so no corpus or trajectory text is
redistributed; confirm the underlying data license before redistributing any generated
slice.)
"""
import argparse
import json
import sys
from collections import Counter


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mix", help="a full mix produced by acar_dataset.build.mix")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("-n", "--questions", type=int, default=2)
    a = p.parse_args()

    by_q: dict[str, list] = {}
    for line in open(a.mix):
        r = json.loads(line)
        by_q.setdefault(r["global_qid"], []).append(r)

    full = [(q, v) for q, v in by_q.items() if len({x["rollout_id"] for x in v}) == 3]
    if len(full) < a.questions:
        raise SystemExit(f"only {len(full)} questions appear in all three rollouts")
    full.sort(key=lambda kv: len(kv[1]))
    picked = full[:a.questions]

    n = 0
    with open(a.output, "w") as f:
        for _, rows in picked:
            for r in sorted(rows, key=lambda x: x["query_id"]):
                f.write(json.dumps(r) + "\n")
                n += 1
    per = Counter(x["rollout_id"] for _, rows in picked for x in rows)
    print(f"wrote {n} rows over {len(picked)} questions -> {a.output}")
    for k, v in sorted(per.items()):
        print(f"  {k:38s} {v}")
    print("  questions: " + ", ".join(q for q, _ in picked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
