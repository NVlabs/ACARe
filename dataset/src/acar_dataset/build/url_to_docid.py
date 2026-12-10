# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve WebShaper gold URLs to corpus docids.

WebShaper cites the pages each answer was built from, but the retrieval corpus is keyed by
docid, so the seed questions cannot be turned into triplets until the citations are mapped
onto documents. This produces that map, and it is what tells the r2 pool builder which
candidates are WebShaper global positives rather than retrieved ones.

Extraction is by regex rather than ``json.loads``, because the corpus carries a long
``contents`` field on every one of ~1.1M lines and parsing it to read two short keys costs
minutes for nothing.

Not every URL resolves. A citation whose page never made it into the corpus has no docid,
and the count of unresolved URLs is reported rather than hidden -- those questions simply
carry fewer global positives.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

from acar_dataset import paths

URL = re.compile(r'"url"\s*:\s*"((?:[^"\\]|\\.)*)"')
IDR = re.compile(r'"id"\s*:\s*(?:"(\d+)"|(\d+))')


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", default=str(paths.DATA / "ws_url2docid.json"))
    p.add_argument("--webshaper", default=paths.WEBSHAPER_GLOB,
                   help="glob for the WebShaper release JSONL")
    p.add_argument("--corpus", default=str(paths.CORPUS))
    a = p.parse_args(argv)

    want: set[str] = set()
    files = sorted(glob.glob(a.webshaper))
    if not files:
        raise SystemExit(f"no WebShaper files matched {a.webshaper!r}")
    for path in files:
        with open(path) as f:
            for line in f:
                for u in json.loads(line).get("urls") or []:
                    want.add(u.strip())
    print(f"{len(files)} WebShaper file(s), {len(want):,} distinct cited urls", flush=True)

    out: dict[str, list[str]] = {}
    n = 0
    with open(a.corpus) as f:
        for line in f:
            n += 1
            m = URL.search(line)
            if not m:
                continue
            u = m.group(1)
            if "\\" in u:
                try:
                    u = json.loads(f'"{u}"')
                except json.JSONDecodeError:
                    continue
            if u in want:
                mi = IDR.search(line)
                if mi:
                    out.setdefault(u, []).append(mi.group(1) or mi.group(2))

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w") as f:
        json.dump(out, f)
    print(f"scanned {n:,} corpus docs; resolved {len(out):,}/{len(want):,} urls "
          f"({100 * len(out) / max(1, len(want)):.1f}%) -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
