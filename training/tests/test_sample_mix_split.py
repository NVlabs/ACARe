# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import re
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
SAMPLE_MIX = REPOSITORY / "training" / "data" / "sample_mix.jsonl"

# Mirrors NVIDIA-NeMo/Automodel:
#   examples/retrieval/cross_encoder/qwen3_4b_reranker_agentir.yaml
#   nemo_automodel/components/datasets/llm/retrieval_dataset_inline.py (_group_aware_split)
AUTOMODEL_SEED = 42
AUTOMODEL_VALIDATION_FRACTION = 0.1


def _in_validation(
    group: str,
    *,
    seed: int = AUTOMODEL_SEED,
    validation_fraction: float = AUTOMODEL_VALIDATION_FRACTION,
) -> bool:
    digest = hashlib.blake2b(f"{seed}:{group}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2.0**64 < validation_fraction


class SampleMixSplitTests(unittest.TestCase):
    def _load_rows(self) -> list[dict]:
        return [
            json.loads(line)
            for line in SAMPLE_MIX.read_text().splitlines()
            if line.strip()
        ]

    def test_group_aware_split_produces_non_empty_train_and_validation(self) -> None:
        rows = self._load_rows()
        groups = sorted({row["global_qid"] for row in rows})
        self.assertGreaterEqual(len(groups), 2)

        val_groups = {group for group in groups if _in_validation(group)}
        train_groups = set(groups) - val_groups

        self.assertTrue(
            train_groups,
            f"Automodel group-aware split left train empty for groups {groups!r}",
        )
        self.assertTrue(
            val_groups,
            f"Automodel group-aware split left validation empty for groups {groups!r}",
        )

        train_rows = [row for row in rows if row["global_qid"] in train_groups]
        val_rows = [row for row in rows if row["global_qid"] in val_groups]
        self.assertGreater(len(train_rows), 0)
        self.assertGreater(len(val_rows), 0)
        self.assertEqual(len(train_rows) + len(val_rows), len(rows))

    def test_query_id_matches_global_qid_contract(self) -> None:
        rows = self._load_rows()
        seen_query_ids: set[str] = set()
        for row in rows:
            global_qid = row["global_qid"]
            query_id = row["query_id"]
            self.assertIsInstance(global_qid, str)
            self.assertTrue(global_qid.strip())
            self.assertIsInstance(query_id, str)
            self.assertNotIn(query_id, seen_query_ids)
            seen_query_ids.add(query_id)
            self.assertRegex(
                query_id,
                rf"^{re.escape(global_qid)}_turn_\d+_rollout_\d+$",
            )


if __name__ == "__main__":
    unittest.main()
