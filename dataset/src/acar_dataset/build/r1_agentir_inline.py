# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert AgentIR/DR-Synth rows into the inline-passages JSONL that Automodel loads.

Two things change, and nothing else:

1. The released ``query`` is one blob: a reasoning trace followed by the sub-query, e.g.

       Reasoning: Thus we have a clear answer: the manager who was replaced is ...
       ...
       Query: "#29" "Detroit Tigers" "retired" "number"

   This splits it back into the two fields the reranker trains on -- ``reasoning`` and
   ``query`` -- so the loader does not have to carry a delimiter option. The split takes
   the text after the LAST ``Query:``; the marker appears more than once in 1 of 5,238
   released rows, and in that row the earlier occurrence is quoted inside the trace.

2. ``positive_passages``/``negative_passages`` (or ``negative_sets``) become
   ``pos_doc``/``neg_doc``. Passage dicts are kept as-is: Automodel's
   ``_normalize_inline_doc`` accepts ``{"text": ...}`` and reads ``text``/``image``/
   ``nr_ocr``, so docid and title survive untouched rather than being flattened to
   strings.

``global_query`` is copied through when the input has it. It is not derivable from the
released data -- it comes from the WebShaper question that generated the turn -- so rows
without it simply train in the reasoning-only or base prompt modes.

    python -m acar_dataset.build.r1_agentir_inline --input webshaper_train.jsonl --output train.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)

DELIMITER = "Query:"
REASONING_PREFIX = "Reasoning:"
TURN_RE = re.compile(r"^(?P<gid>.+)_turn_?\d+$")


def split_query(blob: str, delimiter: str = DELIMITER) -> tuple[str, str]:
    """Split a merged ``Reasoning: ... Query: ...`` blob into (reasoning, query).

    Returns ``("", blob)`` when the delimiter is absent, i.e. the whole field is treated
    as the query. That is the conservative direction: a query that keeps a stray trace is
    still trainable, whereas an empty query is not.
    """
    if delimiter not in blob:
        return "", blob.strip()
    head, query = blob.rsplit(delimiter, 1)
    head = head.strip()
    if head.startswith(REASONING_PREFIX):
        head = head[len(REASONING_PREFIX):].strip()
    return head, query.strip()


def _passages(row: dict[str, Any], *names: str) -> list[Any]:
    """First present key among *names*, flattened one level if it holds groups.

    ``negative_sets`` nests one list per group; ``negative_passages`` does not.
    """
    for name in names:
        if name not in row:
            continue
        value = row[name] or []
        if value and isinstance(value[0], list):
            return [doc for group in value for doc in group]
        return list(value)
    return []


def convert_row(row: dict[str, Any], delimiter: str = DELIMITER) -> dict[str, Any] | None:
    """Convert one row; returns None if it has no query or no positive."""
    blob = row.get("query") or ""
    # Derived sets already carry reasoning in its own column and a clean query; only the
    # released data merges them. Prefer the column when it is there, so converting a
    # derived set does not silently drop the trace.
    if row.get("reasoning"):
        reasoning, query = str(row["reasoning"]), blob.strip()
    else:
        reasoning, query = split_query(blob, delimiter)
    positives = _passages(row, "positive_passages", "pos_doc")
    negatives = _passages(row, "negative_sets", "negative_passages", "neg_doc")
    if not query or not positives:
        return None

    out: dict[str, Any] = {"query": query, "pos_doc": positives, "neg_doc": negatives}
    if reasoning:
        out["reasoning"] = reasoning
    # Present in our derived sets, absent from the released data.
    if row.get("global_query"):
        out["global_query"] = row["global_query"]
    if row.get("query_id"):
        out["query_id"] = row["query_id"]
    raw_gid = row.get("global_qid")
    if raw_gid is not None and str(raw_gid).strip():
        out["global_qid"] = raw_gid
    elif row.get("query_id") is not None:
        m = TURN_RE.match(str(row["query_id"]))
        if m:
            out["global_qid"] = m.group("gid")
    return out


def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Yield rows from a .jsonl file or a datasets directory saved to disk."""
    if path.is_dir():
        from datasets import load_from_disk

        for row in load_from_disk(str(path)):
            yield row
        return
    with path.open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help=".jsonl file or saved datasets directory")
    p.add_argument("--output", required=True, help="destination .jsonl")
    p.add_argument("--delimiter", default=DELIMITER,
                   help=f"marker separating reasoning from query (default {DELIMITER!r})")
    p.add_argument("--log-level", default="INFO")
    a = p.parse_args()
    logging.basicConfig(level=a.log_level, format="%(asctime)s %(levelname)s: %(message)s")

    out_path = Path(a.output)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; refusing to overwrite.")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = dropped = with_reasoning = with_global = 0
    with out_path.open("w") as fh:
        for row in read_rows(Path(a.input)):
            converted = convert_row(row, a.delimiter)
            if converted is None:
                dropped += 1
                continue
            kept += 1
            with_reasoning += "reasoning" in converted
            with_global += "global_query" in converted
            fh.write(json.dumps(converted, ensure_ascii=False) + "\n")

    logger.info("wrote %d rows -> %s (dropped %d)", kept, out_path, dropped)
    logger.info("  reasoning present: %d (%.1f%%) | global_query present: %d (%.1f%%)",
                with_reasoning, 100 * with_reasoning / max(kept, 1),
                with_global, 100 * with_global / max(kept, 1))


if __name__ == "__main__":
    main()
