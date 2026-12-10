# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import os
import subprocess
import sys
import tomllib
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[2]
DATASET_SOURCE = REPOSITORY / "dataset" / "src"


def _load_stub_module():
    path = REPOSITORY / "dataset" / "scripts" / "stub_reranker.py"
    spec = importlib.util.spec_from_file_location("stub_reranker", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PublicSurfaceTests(unittest.TestCase):
    def test_paths_default_to_the_checkout_and_honor_override(self) -> None:
        environment = os.environ.copy()
        for key in ("ACAR_INPUTS", "ACAR_CORPUS", "ACAR_INDEX", "ACAR_ORACLE"):
            environment.pop(key, None)
        environment["PYTHONPATH"] = str(DATASET_SOURCE)
        command = [
            sys.executable,
            "-c",
            "from acar_dataset import paths; print(paths.INPUTS)",
        ]

        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(
            Path(result.stdout.strip()),
            REPOSITORY / "dataset" / "inputs",
        )

        environment["ACAR_INPUTS"] = "/tmp/acar-input-override"
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
        self.assertEqual(result.stdout.strip(), "/tmp/acar-input-override")

    def test_stub_binds_to_loopback_by_default(self) -> None:
        module = _load_stub_module()
        addresses = []

        class FakeServer:
            def __init__(self, address, handler):
                addresses.append(address)

            def serve_forever(self):
                return None

        with mock.patch.object(module, "HTTPServer", FakeServer):
            module.main([])
            module.main(["8400", "--host", "0.0.0.0"])

        self.assertEqual(addresses[0], ("127.0.0.1", 8300))
        self.assertEqual(addresses[1], ("0.0.0.0", 8400))

    def test_synthetic_sample_has_the_training_schema(self) -> None:
        committed = REPOSITORY / "training" / "data" / "sample_mix.jsonl"

        rows = [
            json.loads(line)
            for line in committed.read_text().splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rows), 15)
        self.assertEqual(len({row["global_qid"] for row in rows}), 2)
        self.assertEqual(
            Counter(row["rollout_id"] for row in rows),
            Counter(
                {
                    "qwen3_rollout__qwen3_mined": 5,
                    "qwen3_rollout__nemotron3_mined": 5,
                    "nemotron3_rollout__nemotron3_mined": 5,
                }
            ),
        )
        for row in rows:
            self.assertEqual(len(row["pos_doc"]), 1)
            self.assertEqual(len(row["neg_doc"]), 7)
            documents = row["pos_doc"] + row["neg_doc"]
            self.assertTrue(
                all(doc["docid"].startswith("synthetic-") for doc in documents)
            )
            self.assertTrue(all(doc["text"].strip() for doc in documents))

    def test_manifest_declares_direct_runtime_dependencies(self) -> None:
        manifest = tomllib.loads(
            (REPOSITORY / "dataset" / "pyproject.toml").read_text()
        )
        dependencies = manifest["project"]["dependencies"]
        self.assertIn("litellm", dependencies)


if __name__ == "__main__":
    unittest.main()
