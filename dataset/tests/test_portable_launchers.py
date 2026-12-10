# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
ORACLE = REPOSITORY / "dataset" / "scripts" / "serve_oracle.sh"
SMOKE = REPOSITORY / "dataset" / "scripts" / "smoke_rollout.sh"


class PortableLauncherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        scripts = self.root / "dataset" / "scripts"
        scripts.mkdir(parents=True)
        self.oracle = Path(shutil.copy2(ORACLE, scripts))
        self.smoke = Path(shutil.copy2(SMOKE, scripts))
        # Stop before GPU commands or model startup; capture fixture configuration only.
        hook = self.root / "probe.sh"
        hook.write_text(
            'nvidia-smi() { printf "%s\\n" "$OUT" "$TRIPLETS" "$INDEX" "$CORPUS" '
            '"$FORK" "$PY" "$SERVE_PY" "$LOCAL_VLLM_KEY" "${ACAR_VLLM_API_KEY:-}"; return 73; }\n'
            'hostname() { printf "%s\\n" "$SERVE_PY" "${VLLM_API_KEY:-}" >&2; return 73; }\n'
        )
        self.environment = {"PATH": os.environ["PATH"], "BASH_ENV": str(hook)}

    def run_smoke(self, **overrides: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(self.smoke)],
            env={**self.environment, **overrides},
            capture_output=True,
            text=True,
            timeout=5,
        )

    def test_shell_syntax(self) -> None:
        for script in (ORACLE, SMOKE):
            subprocess.run(["bash", "-n", str(script)], check=True)

    def test_internal_paths_and_destructive_cleanup_are_absent(self) -> None:
        text = ORACLE.read_text() + SMOKE.read_text()
        for forbidden in (
            "/lustre/",
            "/home/",
            "rm -rf",
        ):
            self.assertNotIn(forbidden, text)

    def test_research_workflow_parameters_are_retained(self) -> None:
        oracle = ORACLE.read_text()
        for expected in (
            "ORACLE_MODEL:-zai-org/GLM-4.6-FP8",
            "ORACLE_TP:-8",
            "ORACLE_CTX:-40960",
            "--max-num-seqs 16",
            "agent.heartbeat",
            'while [ ! -f "$RDV/STOP" ]',
        ):
            self.assertIn(expected, oracle)

        smoke = SMOKE.read_text()
        for expected in (
            "ACAR_AGENT_GPUS:-0,1",
            "ACAR_RETRIEVER_GPUS:-2",
            "ACAR_AGENT_TP:-2",
            "ACAR_AGENT_CTX:-131072",
            "--retriever-pooling mean",
            "--retriever-max-length 8192",
            "--prompt-template rank_gpt_oracle",
            "--k 50",
            "--reranker-top 5",
            "--snippet-max-tokens 512",
            "ORACLE_RDV",
            "agent.heartbeat",
        ):
            self.assertIn(expected, smoke)

    def test_remote_oracle_bind_requires_acknowledgement_and_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            environment = self.environment.copy()
            for name in ("ACAR_ALLOW_REMOTE_BIND", "ACAR_VLLM_API_KEY"):
                environment.pop(name, None)
            environment["ACAR_BIND_HOST"] = "0.0.0.0"
            result = subprocess.run(
                ["bash", str(self.oracle), str(Path(temporary) / "rdv")],
                capture_output=True,
                text=True,
                env=environment,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ACAR_ALLOW_REMOTE_BIND=1", result.stderr)

    def test_remote_code_requires_a_pinned_revision(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            environment = self.environment.copy()
            environment.update(
                {
                    "ACAR_BIND_HOST": "127.0.0.1",
                    "ACAR_TRUST_REMOTE_CODE": "1",
                }
            )
            environment.pop("ACAR_ORACLE_REVISION", None)
            oracle = subprocess.run(
                ["bash", str(self.oracle), str(Path(temporary) / "rdv")],
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertNotEqual(oracle.returncode, 0)
            self.assertIn("requires ACAR_ORACLE_REVISION", oracle.stderr)

            environment.pop("ACAR_AGENT_REVISION", None)
            environment["ACAR_SMOKE_OUT"] = str(Path(temporary) / "smoke")
            smoke = subprocess.run(
                ["bash", str(self.smoke)],
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertNotEqual(smoke.returncode, 0)
            self.assertIn("requires ACAR_AGENT_REVISION", smoke.stderr)

    def test_existing_smoke_output_is_not_removed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "smoke"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("keep")
            environment = self.environment.copy()
            for name in ("ACAR_TRUST_REMOTE_CODE", "ACAR_AGENT_REVISION"):
                environment.pop(name, None)
            environment["ACAR_SMOKE_OUT"] = str(output)
            result = subprocess.run(
                ["bash", str(self.smoke)],
                capture_output=True,
                text=True,
                env=environment,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_text(), "keep")

    def test_api_key_is_passed_by_environment(self) -> None:
        oracle = ORACLE.read_text()
        self.assertIn('export VLLM_API_KEY="$ACAR_VLLM_API_KEY"', oracle)
        self.assertNotIn("--api-key", oracle)

    def test_smoke_honors_data_and_input_roots(self) -> None:
        data, inputs = self.root / "produced", self.root / "inputs"
        result = self.run_smoke(ACAR_DATA=str(data), ACAR_INPUTS=str(inputs))
        self.assertEqual(result.returncode, 73, result.stderr)
        self.assertEqual(
            result.stdout.splitlines()[1:5],
            [
                str(data / "smoke_acar_rollout"),
                str(data / "webshaper_triplets.jsonl"),
                str(inputs / "faiss_nemotron3_embed_8b" / "index.*.pkl"),
                str(inputs / "agentir-corpus.jsonl"),
            ],
        )

    def test_dotenv_resolves_before_paths_interpreters_and_client_key(self) -> None:
        output = self.root / "configured-output"
        (self.root / ".env").write_text(
            f"ACAR_SMOKE_OUT={output}\n"
            "ACAR_TRIPLETS=/fixture/questions.jsonl\nACAR_INDEX=/fixture/index.*.pkl\n"
            "ACAR_CORPUS=/fixture/corpus.jsonl\nACAR_AGENTIR=/fixture/AgentIR\n"
            "ACAR_PY=/fixture/retrieval-python\nACAR_SERVE_PY=/fixture/serving-python\n"
            "ACAR_VLLM_API_KEY=synthetic-fixture-key\n"
        )
        result = self.run_smoke(ACAR_PY="/fixture/inherited-python")
        self.assertEqual(result.returncode, 73, result.stderr)
        self.assertEqual(
            result.stdout.splitlines()[1:],
            [
                str(output),
                "/fixture/questions.jsonl",
                "/fixture/index.*.pkl",
                "/fixture/corpus.jsonl",
                "/fixture/AgentIR",
                "/fixture/retrieval-python",
                "/fixture/serving-python",
                "synthetic-fixture-key",
                "synthetic-fixture-key",
            ],
        )

    def test_oracle_honors_dotenv_serving_interpreter_and_key(self) -> None:
        (self.root / ".env").write_text(
            "ACAR_SERVE_PY=/fixture/serving-python\n"
            "ACAR_VLLM_API_KEY=synthetic-fixture-key\n"
        )
        result = subprocess.run(
            ["bash", str(self.oracle), str(self.root / "rdv")],
            env={
                **self.environment,
                "ACAR_BIND_HOST": "127.0.0.1",
                "SERVE_PY": "/fixture/legacy",
            },
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 73, result.stderr)
        self.assertEqual(
            result.stderr.splitlines(),
            [
                "/fixture/serving-python",
                "synthetic-fixture-key",
            ],
        )

    def test_remote_code_rejects_mutable_revisions(self) -> None:
        for revision in ("main", "v1.0", "abcdef0"):
            result = self.run_smoke(
                ACAR_TRUST_REMOTE_CODE="1", ACAR_AGENT_REVISION=revision
            )
            self.assertIn("full commit SHA", result.stderr)
            result = subprocess.run(
                ["bash", str(self.oracle), str(self.root / "rdv")],
                env={
                    **self.environment,
                    "ACAR_BIND_HOST": "127.0.0.1",
                    "ACAR_TRUST_REMOTE_CODE": "1",
                    "ACAR_ORACLE_REVISION": revision,
                },
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertIn("full commit SHA", result.stderr)

    def test_remote_code_accepts_full_revision(self) -> None:
        result = self.run_smoke(
            ACAR_TRUST_REMOTE_CODE="1", ACAR_AGENT_REVISION="a" * 40
        )
        self.assertEqual(result.returncode, 73, result.stderr)

    def test_oracle_readiness_uses_bind_address_and_preserves_auth(self) -> None:
        hook = Path(self.environment["BASH_ENV"])
        hook.write_text(
            "fixture_server() { return 0; }\n"
            "hostname() { echo server.example; }\n"
            "kill() { return 0; }\n"
            "sleep() { return 91; }\n"
            "curl() {\n"
            '  printf "%s\\n" "$@" >> "$PROBE_ARGS"\n'
            '  local prev=""\n'
            '  for arg in "$@"; do\n'
            '    if [ "$prev" = "-K" ]; then\n'
            '      stat -c %a "$arg" > "$PROBE_MODE"\n'
            '      cat "$arg" > "$PROBE_CFG"\n'
            "    fi\n"
            '    prev="$arg"\n'
            "  done\n"
            '  touch "$RDV/STOP"\n'
            "}\n"
        )
        for i, (bind, probe) in enumerate(
            (
                ("192.0.2.10", "192.0.2.10"),
                ("0.0.0.0", "127.0.0.1"),
                ("127.0.0.1", "127.0.0.1"),
                ("localhost", "localhost"),
                ("::", "[::1]"),
                ("::1", "[::1]"),
                ("2001:db8::10", "[2001:db8::10]"),
                ("node.example", "node.example"),
            )
        ):
            with self.subTest(bind=bind):
                rdv = self.root / f"rdv-{i}"
                capture = self.root / f"curl-{i}.txt"
                mode_file = self.root / f"mode-{i}.txt"
                cfg_copy = self.root / f"cfg-{i}.txt"
                expected_cfg = rdv / "glm46" / "curl_auth.cfg"
                result = subprocess.run(
                    ["bash", str(self.oracle), str(rdv)],
                    env={
                        **self.environment,
                        "ACAR_BIND_HOST": bind,
                        "ACAR_ALLOW_REMOTE_BIND": "1",
                        "ACAR_VLLM_API_KEY": "synthetic-fixture-key",
                        "ACAR_SERVE_PY": "fixture_server",
                        "PORT": "8101",
                        "PROBE_ARGS": str(capture),
                        "PROBE_MODE": str(mode_file),
                        "PROBE_CFG": str(cfg_copy),
                    },
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                captured_text = capture.read_text()
                self.assertNotIn("Authorization:", captured_text)
                self.assertNotIn("synthetic-fixture-key", captured_text)
                self.assertEqual(
                    captured_text.splitlines(),
                    [
                        "-sf",
                        "-K",
                        str(expected_cfg),
                        f"http://{probe}:8101/v1/models",
                    ]
                    * 2,
                )
                self.assertEqual(mode_file.read_text().strip(), "600")
                self.assertEqual(
                    cfg_copy.read_text(),
                    'header = "Authorization: Bearer synthetic-fixture-key"\n',
                )
                self.assertFalse(expected_cfg.exists())

    def test_curl_auth_config_escapes_keys_and_cleans_up_in_both_launchers(self) -> None:
        special_key = r'alpha\beta"gamma'
        expected_line = 'header = "Authorization: Bearer alpha\\\\beta\\"gamma"\n'

        # 1. serve_oracle.sh
        hook = Path(self.environment["BASH_ENV"])
        hook.write_text(
            "fixture_server() { return 0; }\n"
            "hostname() { echo server.example; }\n"
            "kill() { return 0; }\n"
            "sleep() { return 91; }\n"
            "curl() {\n"
            '  printf "%s\\n" "$@" >> "$PROBE_ARGS"\n'
            '  local prev=""\n'
            '  for arg in "$@"; do\n'
            '    if [ "$prev" = "-K" ]; then\n'
            '      stat -c %a "$arg" > "$PROBE_MODE"\n'
            '      cat "$arg" > "$PROBE_CFG"\n'
            "    fi\n"
            '    prev="$arg"\n'
            "  done\n"
            '  touch "$RDV/STOP"\n'
            "}\n"
        )
        rdv = self.root / "rdv-escape"
        capture = self.root / "oracle-escape-args.txt"
        mode_file = self.root / "oracle-escape-mode.txt"
        cfg_copy = self.root / "oracle-escape-cfg.txt"
        result = subprocess.run(
            ["bash", str(self.oracle), str(rdv)],
            env={
                **self.environment,
                "ACAR_BIND_HOST": "127.0.0.1",
                "ACAR_VLLM_API_KEY": special_key,
                "ACAR_SERVE_PY": "fixture_server",
                "PORT": "8102",
                "PROBE_ARGS": str(capture),
                "PROBE_MODE": str(mode_file),
                "PROBE_CFG": str(cfg_copy),
            },
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Authorization:", capture.read_text())
        self.assertNotIn(special_key, capture.read_text())
        self.assertEqual(mode_file.read_text().strip(), "600")
        self.assertEqual(cfg_copy.read_text(), expected_line)
        self.assertFalse((rdv / "glm46" / "curl_auth.cfg").exists())

        # 2. smoke_rollout.sh
        smoke_hook = self.root / "smoke-auth-hook.sh"
        smoke_hook.write_text(
            "nvidia-smi() { return 0; }\n"
            "fixture_python() { return 0; }\n"
            "fixture_server() { return 0; }\n"
            "sleep() { return 1; }\n"
            "curl() {\n"
            '  printf "%s\\n" "$@" >> "$PROBE_ARGS"\n'
            '  local prev=""\n'
            '  for arg in "$@"; do\n'
            '    if [ "$prev" = "-K" ]; then\n'
            '      stat -c %a "$arg" > "$PROBE_MODE"\n'
            '      cat "$arg" > "$PROBE_CFG"\n'
            "    fi\n"
            '    prev="$arg"\n'
            "  done\n"
            '  if [ -f "$PROBE_ONCE" ]; then return 1; fi\n'
            '  : > "$PROBE_ONCE"\n'
            "  return 0\n"
            "}\n"
        )
        triplets = self.root / "smoke-triplets.jsonl"
        triplets.write_text('{"question":"q","answer":"a"}\n')
        corpus = self.root / "smoke-corpus.jsonl"
        corpus.write_text("{}\n")
        index = self.root / "smoke-index.0.pkl"
        index.touch()
        oracle_rdv = self.root / "smoke-rdv"
        oracle_rdv.mkdir()
        (oracle_rdv / "glm46.endpoint").write_text("http://127.0.0.1:8102/v1\n")
        smoke_out = self.root / "smoke-auth-out"
        smoke_args = self.root / "smoke-escape-args.txt"
        smoke_mode = self.root / "smoke-escape-mode.txt"
        smoke_cfg = self.root / "smoke-escape-cfg.txt"
        smoke_once = self.root / "smoke-once"

        result = subprocess.run(
            ["bash", str(self.smoke)],
            env={
                "PATH": os.environ["PATH"],
                "BASH_ENV": str(smoke_hook),
                "ACAR_PY": "fixture_python",
                "ACAR_SERVE_PY": "fixture_server",
                "ACAR_TRIPLETS": str(triplets),
                "ACAR_CORPUS": str(corpus),
                "ACAR_INDEX": str(index),
                "ACAR_SMOKE_OUT": str(smoke_out),
                "ACAR_VLLM_API_KEY": special_key,
                "ORACLE_RDV": str(oracle_rdv),
                "PROBE_ARGS": str(smoke_args),
                "PROBE_MODE": str(smoke_mode),
                "PROBE_CFG": str(smoke_cfg),
                "PROBE_ONCE": str(smoke_once),
            },
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertNotEqual(result.returncode, 0)
        smoke_captured = smoke_args.read_text()
        self.assertNotIn("Authorization:", smoke_captured)
        self.assertNotIn(special_key, smoke_captured)
        self.assertEqual(
            smoke_captured.splitlines(),
            [
                "-sf",
                "-K",
                str(smoke_out / "curl_auth.cfg"),
                "http://127.0.0.1:8102/v1/models",
            ]
            * 2,
        )
        self.assertEqual(smoke_mode.read_text().strip(), "600")
        self.assertEqual(smoke_cfg.read_text(), expected_line)
        self.assertFalse((smoke_out / "curl_auth.cfg").exists())

    def test_index_preflight_preserves_globs_with_spaces_and_leading_dash(self) -> None:
        hook = Path(self.environment["BASH_ENV"])
        hook.write_text(
            "nvidia-smi() { return 0; }\n"
            "fixture_python() { echo INDEX_PREFLIGHT_PASSED; return 73; }\n"
        )
        triplets = self.root / "triplets.jsonl"
        triplets.write_text("{}\n")
        for i, (name, override, exists) in enumerate(
            (
                ("inputs", False, True),
                ("inputs with spaces", False, True),
                ("override with spaces", True, True),
                ("-inputs", True, True),
                ("missing inputs", False, False),
                ("missing override", True, False),
            )
        ):
            with self.subTest(name=name):
                inputs = self.root / name
                index_dir = inputs / "faiss_nemotron3_embed_8b"
                index_dir.mkdir(parents=True)
                (inputs / "agentir-corpus.jsonl").write_text("{}\n")
                if exists:
                    (index_dir / "index.0.pkl").touch()
                environment = {
                    **self.environment,
                    "ACAR_INPUTS": str(inputs),
                    "ACAR_TRIPLETS": str(triplets),
                    "ACAR_SMOKE_OUT": str(self.root / f"smoke-{i}"),
                    "ACAR_PY": "fixture_python",
                }
                if override:
                    pattern = index_dir / "index.*.pkl"
                    environment["ACAR_INDEX"] = str(
                        pattern.relative_to(self.root)
                        if name.startswith("-")
                        else pattern
                    )
                result = subprocess.run(
                    ["bash", str(self.smoke)],
                    cwd=self.root,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                self.assertEqual(result.returncode, 73 if exists else 1, result.stderr)
                self.assertEqual("INDEX_PREFLIGHT_PASSED" in result.stdout, exists)
                self.assertEqual("missing index" in result.stdout, not exists)


if __name__ == "__main__":
    unittest.main()
