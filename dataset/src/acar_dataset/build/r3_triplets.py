# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""WebShaper rollout triplets: query_id, question, answer, global_positive_docids.

The global positives are WebShaper's own evidence URLs mapped into AgentIR corpus docids
through ws_url2docid.json. They are not labels -- the rollout prepends them to the
retriever's top-k before the oracle reranks, following the AgentIR pipeline, so they seed
the candidate pool rather than decide it.

NO FULLY-RESOLVABLE FILTER: a question with 6 of 7 URLs resolved is still usable -- it
simply seeds one fewer positive -- whereas requiring every evidence URL to resolve would
discard 229 of 500 questions. Per-URL resolution is 88% (3,429/3,893) and questions carry
5-8 URLs, so demanding all of them compounds down to 54%. The 464 unresolved URLs are
genuine absences, not a key-normalisation bug: only 6 recover under
www/case/trailing-slash/percent-encoding, 59 have no hostname at all, 4 are literally
example.com, and the remainder are paywalled or non-archivable domains.
"""
import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

from acar_dataset import paths

D = str(paths.DATA)
U2D = f"{D}/ws_url2docid.json"
WS = paths.WEBSHAPER_GLOB
OUT = f"{D}/webshaper_triplets.jsonl"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--webshaper", default=WS, help="glob for the WebShaper release JSONL")
    p.add_argument("--url-map", default=U2D, help="ws_url2docid.json, from build.url_to_docid")
    p.add_argument("-o", "--output", default=OUT)
    a = p.parse_args(argv)
    globals().update(OUT=a.output)

    u2d = json.load(open(a.url_map))
    rows = [json.loads(line) for p in sorted(glob.glob(a.webshaper)) for line in open(p)]
    print(f"WebShaper questions {len(rows):,}   url->docid entries {len(u2d):,}")

    stats = Counter()
    n_docs = []
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        for r in rows:
            urls = r.get("urls") or []
            got = [u.strip() for u in urls if u and u.strip() in u2d]
            docids = sorted({d for u in got for d in u2d[u]})
            if not docids:
                stats["dropped: no resolvable url"] += 1
                continue
            f.write(json.dumps({
                "query_id": r["id"],
                "question": r["question"],
                "answer": r.get("answer") or "",
                "global_positive_docids": docids,
                # kept for provenance so a later analysis can tell a thin pool from a rich one
                "n_urls": len(urls),
                "n_urls_resolved": len(got),
            }) + "\n")
            stats["kept"] += 1
            n_docs.append(len(docids))
    for k, v in stats.most_common():
        print(f"  {k:30s} {v:4d}")
    n_docs.sort()
    print(f"\nwrote {len(n_docs):,} -> {Path(OUT).name}")
    if n_docs:
        print(f"  global positives per question: median {n_docs[len(n_docs)//2]}  "
              f"min {n_docs[0]}  max {n_docs[-1]}   >=3: {sum(1 for d in n_docs if d >= 3)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
