# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class TrainingLauncherTests(unittest.TestCase):
    def test_explicit_overrides_are_forwarded_without_changing_defaults(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary)
            (checkout / "nemo_automodel").mkdir()
            recipe = checkout / "recipe.yaml"
            recipe.touch()
            interpreter = checkout / "capture"
            interpreter.write_text(
                "#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
            )
            interpreter.chmod(0o755)
            environment = {
                "PATH": os.environ["PATH"],
                "HF_HOME": str(checkout / "cache"),
                "ACAR_AUTOMODEL": str(checkout),
                "ACAR_RECIPE": str(recipe),
                "ACAR_PY": str(interpreter),
            }
            commands = []
            overrides = ["--temperature=0.5", "--optimizer.lr=3e-6"]
            for extra in ([], overrides):
                result = subprocess.run(
                    [
                        "bash",
                        str(repo / "training/scripts/run_training.sh"),
                        "--sample",
                        *extra,
                    ],
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=True,
                )
                commands.append(json.loads(result.stdout.splitlines()[-1]))
            self.assertEqual(commands[1], commands[0] + overrides)
            self.assertEqual(
                commands[0][:5],
                [
                    "-m",
                    "nemo_automodel.cli.app",
                    str(recipe),
                    "--nproc-per-node",
                    "8",
                ],
            )
            for key in ("dataset", "validation_dataset"):
                self.assertIn(
                    f"--{key}.data_dir_list={repo / 'training/data/sample_mix.jsonl'}",
                    commands[0],
                )
