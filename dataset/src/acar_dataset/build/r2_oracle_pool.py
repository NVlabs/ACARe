# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assemble the oracle-reranking pool for the Nemotron retrieval.

rerank.py does NOT prepend anything: it truncates, dedups and caps whatever `candidates`
it is handed. The qwen3 pool arrived pre-prepended from the old retrieve main(); the
Nemotron k=500 file is deliberately raw (--no-prepend), so the prepending happens here.

Pool per sub-query, in this order:
  1. the turn's own positive passage
  2. the WebShaper global positives for the parent question
  3. Nemotron's top-50
then dedup by docid (first occurrence wins, so positives keep their position) and cap at
51 -- matching the released construction, whose window is "51 passages x 512 tokens".

Output schema matches data/qwen3_8b_retrieved.jsonl so rerank.py consumes it unchanged.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

from acar_dataset import paths

INLINE = str(paths.DATA / "r1_agentir_inline.jsonl")
NEMO = str(paths.DATA / "nemotron3_embed_8b_k500.jsonl")
CORPUS = str(paths.CORPUS)
WS_MAP = str(paths.DATA / "ws_url2docid.json")
OUT = str(paths.DATA / "r2_oracle_pool.jsonl")
CAP = 51
TOP_N = 50


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inline", default=INLINE, help="r1 inline rows, the source of the sub-queries")
    p.add_argument("--retrieved", default=NEMO, help="deep (k=500) Nemotron retrieval per sub-query")
    p.add_argument("--corpus", default=CORPUS)
    p.add_argument("--url-map", default=WS_MAP, help="ws_url2docid.json, from build.url_to_docid")
    p.add_argument("--webshaper", default=paths.WEBSHAPER_GLOB)
    p.add_argument("-o", "--output", default=OUT)
    p.add_argument("--cap", type=int, default=CAP,
                   help="candidates handed to the oracle per sub-query")
    p.add_argument("--top-n", type=int, default=TOP_N,
                   help="retrieved candidates kept before the global positives are prepended")
    a = p.parse_args(argv)
    globals().update(INLINE=a.inline, NEMO=a.retrieved, CORPUS=a.corpus,
                     WS_MAP=a.url_map, OUT=a.output, CAP=a.cap, TOP_N=a.top_n)

    u2d = json.load(open(a.url_map))
    ws = {}
    for p in glob.glob(a.webshaper):
        for line in open(p):
            r = json.loads(line)
            s = []
            for u in r.get("urls") or []:
                for d in u2d.get(u.strip(), []):
                    if d not in s:
                        s.append(d)
            ws[r["id"]] = s
    print(f"WebShaper questions with resolved golds: {len(ws):,}", flush=True)

    rows = {}
    for line in open(INLINE):
        r = json.loads(line)
        rows[r["query_id"]] = r

    # Text for the global positives has to come from the corpus; the turn positive and the
    # retrieved candidates already carry theirs.
    need = set()
    for qid in rows:
        need.update(ws.get(qid.rsplit("_turn", 1)[0], []))
    print(f"global-positive docids needing text: {len(need):,}", flush=True)
    text = {}
    with open(CORPUS) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            docid = r.get("docid") if r.get("docid") is not None else r.get("id")
            if docid is None:
                continue
            d = str(docid)
            if d in need:
                text[d] = r.get("text") or r.get("contents") or ""
    print(f"resolved text for {len(text):,}/{len(need):,}", flush=True)

    n = 0
    sizes = []
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(NEMO) as fin, open(OUT, "w") as fout:
        for line in fin:
            r = json.loads(line)
            qid = r["query_id"]
            src = rows.get(qid)
            if src is None:
                continue
            cands, seen = [], set()

            def add(docid, txt):
                d = str(docid)
                if d in seen or not txt:
                    return
                seen.add(d)
                cands.append({"docid": d, "text": txt})

            for p in src.get("pos_doc") or []:            # 1. the turn's positive
                add(p["docid"], p.get("text", ""))
            for d in ws.get(qid.rsplit("_turn", 1)[0], []):  # 2. WebShaper globals
                add(d, text.get(d, ""))
            for c in r["candidates"][:TOP_N]:              # 3. Nemotron top-50
                add(c["docid"], c.get("text", ""))

            cands = cands[:CAP]
            sizes.append(len(cands))
            fout.write(json.dumps({
                "query_id": qid,
                "candidates": cands,
                "positive_docids": [str(p["docid"]) for p in (src.get("pos_doc") or [])],
                "negative_docids": [str(x["docid"]) for x in (src.get("neg_doc") or [])],
            }) + "\n")
            n += 1
    sizes.sort()
    print(f"\nwrote {n:,} rows -> {OUT}")
    if sizes:
        print(f"  pool size: min {sizes[0]} median {sizes[len(sizes)//2]} max {sizes[-1]} (cap {CAP})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
