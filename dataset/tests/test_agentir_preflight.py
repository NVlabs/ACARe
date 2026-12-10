# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only setup checks; fixture sources must never be imported or executed."""

import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest


REPOSITORY = Path(__file__).resolve().parents[2]
DATASET_SOURCE = REPOSITORY / "dataset" / "src"
FAISS = "searcher/searchers/faiss_searcher.py"
BASE = "searcher/searchers/base.py"
TYPES = "evaluation/search_agent/tools/types.py"
HANDLER = "evaluation/search_agent/tools/tool_search.py"
SOURCES = {
    FAISS: """\
import threading

class FaissSearcher:
    def _init_searcher(self, args):
        self.index_lock = threading.Lock()
    def _retrieve(self, query, k):
        with self.index_lock:
            all_scores, psg_indices = self.retriever.search(q_reps, k)
""",
    BASE: """\
class BaseSearcher:
    def search(self, query, k):
        results = self._retrieve(query, k)
        retrieved_docids = [r.get("docid") for r in results if "docid" in r]
        return {"results": results, "retrieved_docids": retrieved_docids}
""",
    TYPES: """\
class RerankerOutputs:
    retrieved_docids: Optional[List[str]] = None
    pre_rerank_docids: Optional[List[str]] = None
""",
    HANDLER: """\
class SearchToolHandler:
    def handle_single(self, search_result):
        return RerankerOutputs(
            output=search_result.get("rerank_output"),
            retrieved_docids=search_result.get("retrieved_docids"),
        )
""",
}


class AgentIRPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.agentir = self.root / "adapted research checkout"
        self.write_sources(SOURCES)
        self.environment = {
            "PATH": os.environ["PATH"],
            "PYTHONPATH": os.pathsep.join((str(self.agentir), str(DATASET_SOURCE))),
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def write_sources(self, sources: dict[str, str]) -> None:
        for relative, source in sources.items():
            path = self.agentir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            for directory in path.parents:
                if directory == self.agentir:
                    break
                (directory / "__init__.py").write_text(
                    'raise RuntimeError("AgentIR package must not be imported")\n'
                )
            path.write_text(
                'raise RuntimeError("AgentIR module must not be imported")\n' + source
            )

    def run_check(self) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "acar_dataset.rollout.agentir_preflight"],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=5,
        )

    def snapshot(self) -> dict[str, bytes]:
        return {
            str(path.relative_to(self.agentir)): path.read_bytes()
            for path in self.agentir.rglob("*")
            if path.is_file()
        }

    def test_prepared_source_passes_without_git_imports_or_writes(self) -> None:
        before = self.snapshot()
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("AgentIR preflight passed", result.stdout)
        self.assertEqual(before, self.snapshot())
        self.assertFalse((self.agentir / ".git").exists())

    def test_each_missing_adaptation_fails_without_writes(self) -> None:
        cases = (
            (
                FAISS,
                "self.index_lock = threading.Lock()",
                "pass",
                "lock initialization",
            ),
            (
                FAISS,
                "with self.index_lock:",
                "with self.model_lock:",
                "locked FAISS search",
            ),
            (
                BASE,
                'retrieved_docids = [r.get("docid") for r in results if "docid" in r]',
                "pass",
                "capture",
            ),
            (BASE, ', "retrieved_docids": retrieved_docids', "", "search result"),
            (
                TYPES,
                "retrieved_docids: Optional[List[str]] = None",
                "pass",
                "turn field",
            ),
            (
                HANDLER,
                'retrieved_docids=search_result.get("retrieved_docids"),',
                "",
                "turn handoff",
            ),
        )
        for path, original, replacement, message in cases:
            with self.subTest(adaptation=message):
                sources = dict(SOURCES)
                self.assertIn(original, sources[path])
                sources[path] = sources[path].replace(original, replacement)
                self.write_sources(sources)
                before = self.snapshot()
                result = self.run_check()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertIn("scripts/prepare_agentir.sh", result.stderr)
                self.assertEqual(before, self.snapshot())

    def test_threading_import_must_bind_the_module_name(self) -> None:
        """Reject absent, misleading, or nested imports without executing the source."""
        for declaration in (
            "",
            "# import threading",
            "import threading as worker_threads",
            "import math as threading",
            "from threading import Lock",
            "if False:\n    import threading",
            "def unused():\n    import threading",
        ):
            with self.subTest(declaration=declaration):
                self.write_sources(
                    {FAISS: SOURCES[FAISS].replace("import threading", declaration, 1)}
                )
                before = self.snapshot()
                result = self.run_check()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("FAISS threading import", result.stderr)
                self.assertIn("scripts/prepare_agentir.sh", result.stderr)
                self.assertEqual(before, self.snapshot())

    def test_equivalent_threading_import_forms_pass(self) -> None:
        """Accept imports that retain the threading name used by the lock constructor."""
        for declaration in ("import threading as threading", "import json, threading"):
            with self.subTest(declaration=declaration):
                self.write_sources(
                    {FAISS: SOURCES[FAISS].replace("import threading", declaration, 1)}
                )
                before = self.snapshot()
                result = self.run_check()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(before, self.snapshot())

    def test_comments_and_reformatting_do_not_change_the_result(self) -> None:
        self.write_sources(
            {
                path: "# Research checkout commentary.\n"
                + ast.unparse(ast.parse(source))
                for path, source in SOURCES.items()
            }
        )
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_lock_names_in_comments_and_other_classes_do_not_pass(self) -> None:
        source = SOURCES[FAISS].replace(
            "with self.index_lock:", "with self.model_lock:"
        )
        source += "\n# with self.index_lock:\n" + SOURCES[FAISS].replace(
            "FaissSearcher", "OtherSearcher"
        )
        self.write_sources({FAISS: source})
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("locked FAISS search", result.stderr)

    def test_shadowing_an_adapted_checkout_does_not_hide_missing_patches(self) -> None:
        shadow = self.root / "unprepared"
        shutil.copytree(self.agentir, shadow)
        (shadow / TYPES).write_text("class RerankerOutputs:\n    pass\n")
        self.environment["PYTHONPATH"] = (
            str(shadow) + os.pathsep + self.environment["PYTHONPATH"]
        )
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("turn field", result.stderr)

    def test_missing_or_invalid_source_gives_setup_instructions(self) -> None:
        for source in ("", "this is not valid Python!"):
            with self.subTest(source=source):
                self.write_sources({TYPES: source})
                result = self.run_check()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("AgentIR preflight failed", result.stderr)
                self.assertIn("scripts/prepare_agentir.sh", result.stderr)

    def test_direct_rollout_checks_before_oracle_or_output_setup(self) -> None:
        probe = textwrap.dedent("""\
            from acar_dataset.rollout import agent_rollout
            def oracle_probe(*args):
                print("ORACLE_REACHED")
            agent_rollout.preflight_oracle = oracle_probe
            agent_rollout.main()
        """)
        arguments = [
            "--triplets",
            "missing.jsonl",
            "--output-dir",
            str(self.root / "output"),
            "--index-path",
            "missing.index",
            "--corpus",
            "missing.corpus",
            "--reranker-url",
            "http://127.0.0.1:1/v1",
        ]
        self.write_sources({TYPES: "class RerankerOutputs:\n    pass\n"})
        result = subprocess.run(
            [sys.executable, "-c", probe, *arguments],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AgentIR preflight failed", result.stderr)
        self.assertNotIn("ORACLE_REACHED", result.stdout)
        self.assertFalse((self.root / "output").exists())

        # Preserve the existing explicitly oracle-only mode, even without AgentIR.
        result = subprocess.run(
            [sys.executable, "-c", probe, *arguments, "--preflight-only"],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ORACLE_REACHED", result.stdout)

        self.write_sources(SOURCES)
        stop_at_oracle = probe.replace(
            'print("ORACLE_REACHED")', 'raise SystemExit("ORACLE_REACHED")'
        )
        result = subprocess.run(
            [sys.executable, "-c", stop_at_oracle, *arguments],
            cwd=self.root,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertIn("AgentIR preflight passed", result.stdout)
        self.assertEqual(result.stderr.strip(), "ORACLE_REACHED")
        self.assertFalse((self.root / "output").exists())

    def test_smoke_checks_the_override_before_starting_a_server(self) -> None:
        checkout = self.root / "acar"
        scripts = checkout / "dataset" / "scripts"
        scripts.mkdir(parents=True)
        smoke = Path(
            shutil.copy2(REPOSITORY / "dataset/scripts/smoke_rollout.sh", scripts)
        )
        shutil.copytree(DATASET_SOURCE, checkout / "dataset/src")
        triplets = self.root / "triplets.jsonl"
        triplets.write_text('{"question":"synthetic", "answer":"synthetic"}\n')
        corpus = self.root / "corpus.jsonl"
        corpus.touch()
        index = self.root / "index.pkl"
        index.touch()
        hook = self.root / "hook.sh"
        hook.write_text(
            "nvidia-smi() { return 0; }\n"
            'server_probe() { echo SERVER_REACHED > "$SERVER_MARKER"; return 1; }\n'
            "curl() { return 1; }\nsleep() { return 0; }\n"
        )
        marker = self.root / "server-started"
        environment = {
            **self.environment,
            "ACAR_AGENTIR": str(self.agentir),
            "ACAR_PY": sys.executable,
            "ACAR_SERVE_PY": "server_probe",
            "SERVER_MARKER": str(marker),
            "ACAR_TRIPLETS": str(triplets),
            "ACAR_CORPUS": str(corpus),
            "ACAR_INDEX": str(index),
            "ACAR_SMOKE_OUT": str(self.root / "smoke"),
            "BASH_ENV": str(hook),
        }
        self.write_sources({TYPES: "class RerankerOutputs:\n    pass\n"})
        result = subprocess.run(
            ["bash", str(smoke)],
            cwd=self.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AgentIR preflight failed", result.stderr)
        self.assertFalse(marker.exists())
        self.assertNotIn("serve Tongyi", result.stdout)

        # A prepared override gets through preflight to the stubbed server command.
        self.write_sources(SOURCES)
        environment["ACAR_SMOKE_OUT"] = str(self.root / "prepared-smoke")
        result = subprocess.run(
            ["bash", str(smoke)],
            cwd=self.root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertIn("AgentIR preflight passed", result.stdout)
        self.assertTrue(marker.exists(), result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
