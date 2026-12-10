# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from acar_dataset.build import (
    filter_domain,
    r1_agentir_inline,
    r2_mine_rows,
    r2_oracle_pool,
    r3_triplets,
    url_to_docid,
)
from acar_dataset.common.inference import LLMResponse
from acar_dataset.judge import answer as judge_answer_mod
from acar_dataset.oracle import rerank as oracle_rerank
from acar_dataset.rollout import agent_rollout


def _make_row(qid: str, pos_id: str, neg_ids: list[str]) -> dict:
    return {
        "query_id": qid,
        "global_qid": qid.split("_turn")[0],
        "query": "sub-query",
        "reasoning": "reasoning",
        "global_query": "global question",
        "pos_doc": [{"docid": pos_id, "text": f"text-{pos_id}"}],
        "neg_doc": [{"docid": d, "text": f"text-{d}"} for d in neg_ids],
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


class FilterDomainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.oracle = self.root / "oracle"
        self.trajectories = self.root / "trajectories"
        self.data.mkdir()
        self.oracle.mkdir()
        self.trajectories.mkdir()

        self.corpus = self.root / "corpus.jsonl"
        corpus_rows = [
            {"id": f"d{i}", "url": f"https://example.org/{i}", "text": f"clean text {i}"}
            for i in range(1, 20)
        ]
        corpus_rows.append(
            {"id": "bad1", "url": "https://www.nytimes.com/article", "text": "excluded text"}
        )
        _write_jsonl(self.corpus, corpus_rows)

    def test_rollouts_1_3_skips_missing_r2_and_backfills_r3(self) -> None:
        # r1: one clean row, one row with an excluded negative (dropped under r1 policy)
        _write_jsonl(
            self.data / "r1_agentir_inline.jsonl",
            [
                _make_row("q1_turn1", "d1", [f"d{i}" for i in range(2, 9)]),
                _make_row("q2_turn1", "d1", ["bad1"] + [f"d{i}" for i in range(2, 8)]),
            ],
        )
        # r2_nemotron_mined.jsonl intentionally omitted.
        # r3: one row with an excluded negative that must backfill from d9 above the bottom-7 window
        _write_jsonl(
            self.data / "r3_rollout_mined.jsonl",
            [
                _make_row("q3_turn1", "d1", ["bad1", "d10", "d11", "d12", "d13", "d14", "d15"]),
            ],
        )
        (self.trajectories / "q3.json").write_text(
            json.dumps(
                {
                    "query_id": "q3",
                    "turns": [
                        {
                            "turn": 1,
                            "reranked_docids": [
                                "d1",
                                "d8",
                                "d9",
                                "bad1",
                                "d10",
                                "d11",
                                "d12",
                                "d13",
                                "d14",
                                "d15",
                            ],
                        }
                    ],
                }
            )
        )

        with mock.patch.object(filter_domain.paths, "TRAJECTORIES", self.trajectories):
            rc = filter_domain.main(
                [
                    "--data",
                    str(self.data),
                    "--corpus",
                    str(self.corpus),
                    "--oracle",
                    str(self.oracle),
                    "--rollouts",
                    "1,3",
                ]
            )
        self.assertEqual(rc, 0)

        r1_out = _read_jsonl(self.data / "r1_agentir_inline_filtered.jsonl")
        self.assertEqual([r["query_id"] for r in r1_out], ["q1_turn1"])
        self.assertFalse((self.data / "r2_nemotron_mined_filtered.jsonl").exists())

        r3_out = _read_jsonl(self.data / "r3_rollout_mined_filtered.jsonl")
        self.assertEqual(len(r3_out), 1)
        neg_ids = [d["docid"] for d in r3_out[0]["neg_doc"]]
        self.assertEqual(len(neg_ids), 7)
        self.assertNotIn("bad1", neg_ids)
        self.assertEqual(neg_ids[0], "d9")
        self.assertEqual(r3_out[0]["neg_doc"][0]["text"], "clean text 9")

    def test_oracle_shards_supports_arbitrary_shard_counts_and_custom_globs(self) -> None:
        # r2 with two queries backed by 2 shards (not 4)
        _write_jsonl(
            self.data / "r2_nemotron_mined.jsonl",
            [
                _make_row("q1_turn1", "d1", ["bad1", "d10", "d11", "d12", "d13", "d14", "d15"]),
                _make_row("q2_turn1", "d2", ["bad1", "d10", "d11", "d12", "d13", "d14", "d15"]),
            ],
        )
        shards_dir = self.oracle / "nemotron_run1"
        _write_jsonl(
            shards_dir / "shard_0_of_2.jsonl",
            [
                {
                    "query_id": "q1_turn1",
                    "oracle_ordered_docids": [
                        "d1",
                        "d7",
                        "bad1",
                        "d10",
                        "d11",
                        "d12",
                        "d13",
                        "d14",
                        "d15",
                    ],
                }
            ],
        )
        _write_jsonl(
            shards_dir / "shard_1_of_2.jsonl",
            [
                {
                    "query_id": "q2_turn1",
                    "oracle_ordered_docids": [
                        "d2",
                        "d8",
                        "bad1",
                        "d10",
                        "d11",
                        "d12",
                        "d13",
                        "d14",
                        "d15",
                    ],
                }
            ],
        )

        # Default --oracle-shards (nemotron_run1/shard_*.jsonl) should load both *_of_2 shards
        rc = filter_domain.main(
            [
                "--data",
                str(self.data),
                "--corpus",
                str(self.corpus),
                "--oracle",
                str(self.oracle),
                "--rollouts",
                "2",
            ]
        )
        self.assertEqual(rc, 0)
        r2_out = _read_jsonl(self.data / "r2_nemotron_mined_filtered.jsonl")
        self.assertEqual(len(r2_out), 2)
        by_qid = {r["query_id"]: [d["docid"] for d in r["neg_doc"]] for r in r2_out}
        self.assertEqual(by_qid["q1_turn1"][0], "d7")
        self.assertEqual(by_qid["q2_turn1"][0], "d8")

        # Explicit absolute --oracle-shards glob over 3 shards in a custom directory
        custom_dir = self.root / "custom_shards"
        _write_jsonl(
            custom_dir / "part_0.jsonl",
            [
                {
                    "query_id": "q1_turn1",
                    "oracle_ordered_docids": [
                        "d1",
                        "d5",
                        "bad1",
                        "d10",
                        "d11",
                        "d12",
                        "d13",
                        "d14",
                        "d15",
                    ],
                }
            ],
        )
        _write_jsonl(
            custom_dir / "part_1.jsonl",
            [
                {
                    "query_id": "q2_turn1",
                    "oracle_ordered_docids": [
                        "d2",
                        "d6",
                        "bad1",
                        "d10",
                        "d11",
                        "d12",
                        "d13",
                        "d14",
                        "d15",
                    ],
                }
            ],
        )
        _write_jsonl(custom_dir / "part_2.jsonl", [])

        rc = filter_domain.main(
            [
                "--data",
                str(self.data),
                "--corpus",
                str(self.corpus),
                "--oracle",
                str(self.oracle),
                "--oracle-shards",
                str(custom_dir / "part_*.jsonl"),
                "--rollouts",
                "2",
                "--suffix",
                "_custom",
            ]
        )
        self.assertEqual(rc, 0)
        custom_out = _read_jsonl(self.data / "r2_nemotron_mined_custom.jsonl")
        by_qid = {r["query_id"]: [d["docid"] for d in r["neg_doc"]] for r in custom_out}
        self.assertEqual(by_qid["q1_turn1"][0], "d5")
        self.assertEqual(by_qid["q2_turn1"][0], "d6")

    def test_matching_docids_supports_docid_id_integer_zero_and_skips_none(self) -> None:
        corpus = self.root / "mixed_keys_corpus.jsonl"
        _write_jsonl(
            corpus,
            [
                {"docid": 0, "url": "https://www.nytimes.com/zero-docid"},
                {"docid": "d-str", "url": "https://www.nytimes.com/str-docid"},
                {"id": "i-str", "url": "https://www.nytimes.com/str-id"},
                {"url": "https://www.nytimes.com/missing-id"},
                {"docid": "clean", "url": "https://example.org/clean"},
            ],
        )
        matched = filter_domain.matching_docids(str(corpus), re.compile("nytimes", re.I))
        self.assertEqual(matched, {"0", "d-str", "i-str"})
        self.assertNotIn("None", matched)

        zero_id_corpus = self.root / "zero_id_corpus.jsonl"
        _write_jsonl(
            zero_id_corpus,
            [{"id": 0, "url": "https://www.nytimes.com/zero-id"}],
        )
        self.assertEqual(
            filter_domain.matching_docids(str(zero_id_corpus), re.compile("nytimes", re.I)),
            {"0"},
        )


class JudgeAnswerForwardingTests(unittest.TestCase):
    def test_judge_answer_forwards_request_timeout_and_reasoning_effort(self) -> None:
        captured: dict = {}

        async def fake_complete(**kwargs):
            captured.update(kwargs)
            return LLMResponse(
                content="YES",
                reasoning="",
                finish_reason="stop",
                completion_tokens=1,
                prompt_tokens=10,
            )

        with mock.patch.object(judge_answer_mod, "complete", side_effect=fake_complete):
            verdict = asyncio.run(
                judge_answer_mod.judge_answer(
                    question="What is 2+2?",
                    expected_answer="4",
                    agent_answer="4",
                    model="anthropic/claude-opus-4",
                    base_url="http://127.0.0.1:8000/v1",
                    api_key="test-key",
                    num_retries=2,
                    semaphore=asyncio.Semaphore(1),
                    disable_thinking=False,
                    request_timeout=123.5,
                    reasoning_effort="high",
                )
            )
        self.assertTrue(verdict)
        self.assertEqual(captured["request_timeout"], 123.5)
        self.assertEqual(captured["reasoning_effort"], "high")

    def test_judge_answer_defaults_remain_backward_compatible(self) -> None:
        captured: dict = {}

        async def fake_complete(**kwargs):
            captured.update(kwargs)
            return LLMResponse(
                content="NO",
                reasoning="",
                finish_reason="stop",
                completion_tokens=1,
                prompt_tokens=10,
            )

        with mock.patch.object(judge_answer_mod, "complete", side_effect=fake_complete):
            verdict = asyncio.run(
                judge_answer_mod.judge_answer(
                    question="What is 2+2?",
                    expected_answer="4",
                    agent_answer="5",
                    model="test-model",
                    base_url="http://127.0.0.1:8000/v1",
                    api_key="test-key",
                    num_retries=1,
                    semaphore=asyncio.Semaphore(1),
                )
            )
        self.assertFalse(verdict)
        self.assertIsNone(captured["request_timeout"])
        self.assertIsNone(captured["reasoning_effort"])

    def test_judge_run_forwards_cli_timeout_and_reasoning_effort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in.jsonl"
            out = root / "out.jsonl"
            _write_jsonl(
                inp,
                [{"question": "q", "expected_answer": "a", "final_answer": "a"}],
            )
            captured: dict = {}

            async def fake_complete(**kwargs):
                captured.update(kwargs)
                return LLMResponse(
                    content="YES",
                    reasoning="",
                    finish_reason="stop",
                    completion_tokens=1,
                    prompt_tokens=5,
                )

            args = argparse.Namespace(
                input=str(inp),
                output=str(out),
                question_field="question",
                expected_field="expected_answer",
                answer_field="final_answer",
                model="test-model",
                base_url="http://127.0.0.1:8000/v1",
                api_key_env="TEST_JUDGE_KEY",
                num_retries=1,
                request_timeout=45.0,
                concurrency=1,
                disable_thinking=True,
                reasoning_effort="medium",
            )
            with (
                mock.patch.dict(os.environ, {"TEST_JUDGE_KEY": "secret"}),
                mock.patch.object(judge_answer_mod, "complete", side_effect=fake_complete),
            ):
                asyncio.run(judge_answer_mod.run(args))

            self.assertEqual(captured["request_timeout"], 45.0)
            self.assertEqual(captured["reasoning_effort"], "medium")
            rows = _read_jsonl(out)
            self.assertEqual(rows[0]["answer_correct"], True)


class OracleRerankTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _make_args(self, candidates: Path, dataset: Path, output: Path, resume: bool) -> argparse.Namespace:
        return argparse.Namespace(
            candidates=str(candidates),
            dataset=str(dataset),
            output=str(output),
            shard_rank=0,
            shard_count=1,
            model="test-model",
            base_url="http://127.0.0.1:8000/v1",
            api_key_env="TEST_ORACLE_KEY",
            num_retries=0,
            request_timeout=None,
            concurrency=2,
            disable_thinking=False,
            reasoning_effort=None,
            max_tokens=1024,
            prompt_style="reasoning",
            webshaper="Alibaba-NLP/WebShaper",
            webshaper_split="main",
            max_candidates=50,
            shuffle_candidates=False,
            shuffle_seed=42,
            min_rank_coverage=0.0,
            doc_max_tokens=0,
            tokenizer="unused",
            resume=resume,
        )

    def test_jsonl_dataset_and_overwrite_vs_resume_mode(self) -> None:
        candidates_path = self.root / "candidates.jsonl"
        dataset_path = self.root / "dataset.jsonl"
        output_path = self.root / "oracle.jsonl"

        _write_jsonl(
            candidates_path,
            [
                {
                    "query_id": "q1_turn1",
                    "candidates": [{"docid": "d1", "text": "t1"}, {"docid": "d2", "text": "t2"}],
                    "positive_docids": ["d1"],
                    "negative_docids": ["d2"],
                },
                {
                    "query_id": "q2_turn1",
                    "candidates": [{"docid": "d3", "text": "t3"}, {"docid": "d4", "text": "t4"}],
                    "positive_docids": ["d3"],
                    "negative_docids": ["d4"],
                },
            ],
        )
        _write_jsonl(
            dataset_path,
            [
                {"query_id": "q1_turn1", "query": "sub1", "global_query": "gq1", "reasoning": "r1"},
                {"query_id": "q2_turn1", "query": "sub2", "global_query": "gq2", "reasoning": "r2"},
            ],
        )

        # Pre-seed a stale record to verify non-resume overwrites instead of appending
        _write_jsonl(output_path, [{"query_id": "stale_turn1", "oracle_ordered_docids": ["x"]}])

        called_queries: list[str] = []

        async def fake_oracle_call(**kwargs):
            called_queries.append(kwargs["query"])
            return [1, 2], "[1] > [2]", {"finish_reason": "stop"}

        with (
            mock.patch.dict(os.environ, {"TEST_ORACLE_KEY": "secret"}),
            mock.patch.object(oracle_rerank, "oracle_call", side_effect=fake_oracle_call),
        ):
            # 1. Non-resume run: overwrites stale file; writes only q1_turn1 and q2_turn1
            asyncio.run(
                oracle_rerank.main_async(
                    self._make_args(candidates_path, dataset_path, output_path, resume=False)
                )
            )
            first_rows = _read_jsonl(output_path)
            self.assertEqual(sorted(r["query_id"] for r in first_rows), ["q1_turn1", "q2_turn1"])

            # 2. Second non-resume run: overwrites again without duplicating records
            asyncio.run(
                oracle_rerank.main_async(
                    self._make_args(candidates_path, dataset_path, output_path, resume=False)
                )
            )
            second_rows = _read_jsonl(output_path)
            self.assertEqual(len(second_rows), 2)
            self.assertEqual(sorted(r["query_id"] for r in second_rows), ["q1_turn1", "q2_turn1"])

            # 3. Resume run with only q1_turn1 already present: keeps q1_turn1 and appends q2_turn1
            _write_jsonl(
                output_path,
                [
                    {
                        "query_id": "q1_turn1",
                        "oracle_ordered_docids": ["d2", "d1"],
                        "positive_oracle_ranks": [1],
                        "negative_oracle_ranks": [0],
                    }
                ],
            )
            called_queries.clear()
            asyncio.run(
                oracle_rerank.main_async(
                    self._make_args(candidates_path, dataset_path, output_path, resume=True)
                )
            )
            resumed_rows = _read_jsonl(output_path)
            self.assertEqual(called_queries, ["sub2"])
            self.assertEqual([r["query_id"] for r in resumed_rows], ["q1_turn1", "q2_turn1"])
            self.assertEqual(resumed_rows[0]["oracle_ordered_docids"], ["d2", "d1"])
            self.assertEqual(resumed_rows[1]["oracle_ordered_docids"], ["d3", "d4"])


class AgentRolloutStartupScanTests(unittest.TestCase):
    def test_scan_leaves_unrelated_json_untouched_and_prunes_only_known_bad_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)

            # Unrelated JSON files (including malformed JSON and empty dicts) must never be deleted
            unrelated_ok = out_dir / "summary.json"
            unrelated_ok.write_text(json.dumps({"total": 42}))
            unrelated_corrupt = out_dir / "other_metadata.json"
            unrelated_corrupt.write_text("{not valid json")
            other_split = out_dir / "q999.json"
            other_split.write_text(json.dumps({"query_id": "q999", "prediction": ""}))

            # Known query_ids: one complete, one incomplete, one corrupt
            complete = out_dir / "q1.json"
            complete.write_text(json.dumps({"query_id": "q1", "prediction": "42"}))
            incomplete = out_dir / "q2.json"
            incomplete.write_text(json.dumps({"query_id": "q2", "prediction": ""}))
            corrupt = out_dir / "q3.json"
            corrupt.write_text("{corrupt")

            with self.assertLogs(agent_rollout.logger, level="WARNING") as logs:
                done = agent_rollout.scan_completed_trajectories(out_dir, {"q1", "q2", "q3", "q4"})

            self.assertEqual(done, {"q1"})
            self.assertTrue(complete.exists())
            self.assertFalse(incomplete.exists())
            self.assertFalse(corrupt.exists())

            # Unrelated files untouched
            self.assertTrue(unrelated_ok.exists())
            self.assertEqual(json.loads(unrelated_ok.read_text()), {"total": 42})
            self.assertTrue(unrelated_corrupt.exists())
            self.assertEqual(unrelated_corrupt.read_text(), "{not valid json")
            self.assertTrue(other_split.exists())

            # Warnings logged for both removed known files
            joined = "\n".join(logs.output)
            self.assertIn("q2.json", joined)
            self.assertIn("q3.json", joined)


class GlobalQidTests(unittest.TestCase):
    def test_r1_convert_row_preserves_and_derives_global_qid(self) -> None:
        base = {
            "query": "Reasoning: think\nQuery: search",
            "positive_passages": [{"docid": "p1", "text": "pos"}],
            "negative_passages": [{"docid": "n1", "text": "neg"}],
        }

        explicit = r1_agentir_inline.convert_row(
            {**base, "query_id": "q1_turn1", "global_qid": "explicit_gid"}
        )
        self.assertIsNotNone(explicit)
        self.assertEqual(explicit["global_qid"], "explicit_gid")

        derived = r1_agentir_inline.convert_row({**base, "query_id": "ws_123_turn1"})
        self.assertIsNotNone(derived)
        self.assertEqual(derived["global_qid"], "ws_123")

        derived_underscore = r1_agentir_inline.convert_row(
            {**base, "query_id": "ws_456_turn_12", "global_qid": "   "}
        )
        self.assertIsNotNone(derived_underscore)
        self.assertEqual(derived_underscore["global_qid"], "ws_456")

        unmatched = r1_agentir_inline.convert_row({**base, "query_id": "plain_qid"})
        self.assertIsNotNone(unmatched)
        self.assertNotIn("global_qid", unmatched)

    def test_r2_mine_rows_falls_back_when_global_qid_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oracle_dir = root / "oracle"
            _write_jsonl(
                oracle_dir / "shard_0.jsonl",
                [
                    {"query_id": "q1_turn1", "oracle_ordered_docids": ["p1", "n1", "n2"]},
                    {"query_id": "q2_turn_3", "oracle_ordered_docids": ["p2", "n1", "n2"]},
                    {"query_id": "q3_turn2", "oracle_ordered_docids": ["p3", "n1", "n2"]},
                ],
            )
            pool_path = root / "pool.jsonl"
            _write_jsonl(
                pool_path,
                [
                    {
                        "query_id": "q1_turn1",
                        "candidates": [
                            {"docid": "p1", "text": "tp1"},
                            {"docid": "p2", "text": "tp2"},
                            {"docid": "p3", "text": "tp3"},
                            {"docid": "n1", "text": "tn1"},
                            {"docid": "n2", "text": "tn2"},
                        ],
                    }
                ],
            )
            meta_path = root / "meta.jsonl"
            _write_jsonl(
                meta_path,
                [
                    {"query_id": "q1_turn1", "global_qid": "keep_q1", "query": "sub1"},
                    {"query_id": "q2_turn_3", "query": "sub2"},
                    {"query_id": "q3_turn2", "global_qid": "  ", "query": "sub3"},
                ],
            )
            out_path = root / "nested" / "r2_out" / "mined.jsonl"

            rc = r2_mine_rows.main(
                [
                    "--oracle",
                    str(oracle_dir),
                    "--pool",
                    str(pool_path),
                    "--meta",
                    str(meta_path),
                    "--n-neg",
                    "2",
                    "-o",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            rows = _read_jsonl(out_path)
            by_qid = {r["query_id"]: r["global_qid"] for r in rows}
            self.assertEqual(
                by_qid,
                {
                    "q1_turn1": "keep_q1",
                    "q2_turn_3": "q2",
                    "q3_turn2": "q3",
                },
            )


class R2OraclePoolTests(unittest.TestCase):
    def test_docid_text_corpus_and_custom_parent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_path = root / "ws.jsonl"
            _write_jsonl(
                ws_path,
                [{"id": "q1", "urls": ["https://example.org/zero", "https://example.org/g2"]}],
            )
            url_map_path = root / "u2d.json"
            url_map_path.write_text(
                json.dumps(
                    {
                        "https://example.org/zero": ["0"],
                        "https://example.org/g2": ["g2"],
                    }
                )
            )
            corpus_path = root / "corpus.jsonl"
            _write_jsonl(
                corpus_path,
                [
                    {"docid": 0, "text": "global text zero"},
                    {"docid": "g2", "text": "global text two"},
                ],
            )
            inline_path = root / "inline.jsonl"
            _write_jsonl(
                inline_path,
                [
                    {
                        "query_id": "q1_turn1",
                        "pos_doc": [{"docid": "p1", "text": "turn pos"}],
                        "neg_doc": [{"docid": "n1", "text": "turn neg"}],
                    }
                ],
            )
            retrieved_path = root / "retrieved.jsonl"
            _write_jsonl(
                retrieved_path,
                [
                    {
                        "query_id": "q1_turn1",
                        "candidates": [{"docid": "c1", "text": "retrieved cand"}],
                    }
                ],
            )
            out_path = root / "nested" / "pool" / "r2_pool.jsonl"

            rc = r2_oracle_pool.main(
                [
                    "--inline",
                    str(inline_path),
                    "--retrieved",
                    str(retrieved_path),
                    "--corpus",
                    str(corpus_path),
                    "--url-map",
                    str(url_map_path),
                    "--webshaper",
                    str(ws_path),
                    "-o",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            rows = _read_jsonl(out_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(
                rows[0]["candidates"],
                [
                    {"docid": "p1", "text": "turn pos"},
                    {"docid": "0", "text": "global text zero"},
                    {"docid": "g2", "text": "global text two"},
                    {"docid": "c1", "text": "retrieved cand"},
                ],
            )

    def test_zero_row_output_and_custom_parent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_path = root / "ws.jsonl"
            _write_jsonl(ws_path, [])
            url_map_path = root / "u2d.json"
            url_map_path.write_text("{}")
            corpus_path = root / "corpus.jsonl"
            _write_jsonl(corpus_path, [])
            inline_path = root / "inline.jsonl"
            _write_jsonl(inline_path, [])
            retrieved_path = root / "retrieved.jsonl"
            _write_jsonl(retrieved_path, [])
            out_path = root / "nested" / "empty" / "r2_pool.jsonl"

            rc = r2_oracle_pool.main(
                [
                    "--inline",
                    str(inline_path),
                    "--retrieved",
                    str(retrieved_path),
                    "--corpus",
                    str(corpus_path),
                    "--url-map",
                    str(url_map_path),
                    "--webshaper",
                    str(ws_path),
                    "-o",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            self.assertEqual(_read_jsonl(out_path), [])


class UrlToDocidTests(unittest.TestCase):
    def test_escaped_slashes_and_custom_parent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_path = root / "ws.jsonl"
            _write_jsonl(
                ws_path,
                [
                    {
                        "id": "q1",
                        "urls": [
                            "https://example.org/a/b?x=1",
                            "https://example.org/caf\u00e9",
                        ],
                    }
                ],
            )
            corpus_path = root / "corpus.jsonl"
            corpus_path.write_text(
                '{"id": 101, "url": "https:\\/\\/example.org\\/a\\/b?x=1", "contents": "a"}\n'
                '{"id": "202", "url": "https:\\/\\/example.org\\/caf\\u00e9", "contents": "b"}\n'
            )
            out_path = root / "nested" / "maps" / "ws_url2docid.json"

            rc = url_to_docid.main(
                [
                    "--webshaper",
                    str(ws_path),
                    "--corpus",
                    str(corpus_path),
                    "-o",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            mapping = json.loads(out_path.read_text())
            self.assertEqual(
                mapping,
                {
                    "https://example.org/a/b?x=1": ["101"],
                    "https://example.org/caf\u00e9": ["202"],
                },
            )


class R3TripletsTests(unittest.TestCase):
    def test_strips_url_whitespace_and_creates_parent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_path = root / "ws.jsonl"
            _write_jsonl(
                ws_path,
                [
                    {
                        "id": "q1",
                        "question": "Q1?",
                        "answer": "A1",
                        "urls": ["  https://example.org/p1 \n", "https://example.org/missing"],
                    }
                ],
            )
            url_map_path = root / "u2d.json"
            url_map_path.write_text(json.dumps({"https://example.org/p1": ["d1"]}))
            out_path = root / "nested" / "triplets" / "out.jsonl"

            rc = r3_triplets.main(
                [
                    "--webshaper",
                    str(ws_path),
                    "--url-map",
                    str(url_map_path),
                    "-o",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            rows = _read_jsonl(out_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["global_positive_docids"], ["d1"])
            self.assertEqual(rows[0]["n_urls"], 2)
            self.assertEqual(rows[0]["n_urls_resolved"], 1)

    def test_zero_row_output_and_custom_parent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws_path = root / "ws.jsonl"
            _write_jsonl(
                ws_path,
                [{"id": "q1", "question": "Q1?", "answer": "A1", "urls": ["https://missing.org/"]}],
            )
            url_map_path = root / "u2d.json"
            url_map_path.write_text("{}")
            out_path = root / "nested" / "empty_triplets" / "out.jsonl"

            rc = r3_triplets.main(
                [
                    "--webshaper",
                    str(ws_path),
                    "--url-map",
                    str(url_map_path),
                    "-o",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            self.assertEqual(_read_jsonl(out_path), [])


class EmbeddingRetrieveTests(unittest.TestCase):
    def test_batch_retrieve_skips_faiss_negative_sentinel_indices(self) -> None:
        from acar_dataset.embedding import retrieve

        class FakeRetriever:
            def search(self, reps, k):
                return [[0.9, 0.5, -1.0]], [[1, 0, -1]]

        spec = mock.Mock(query_style="plain", max_length=128)
        with (
            mock.patch.object(retrieve, "load_index", return_value=(FakeRetriever(), ["d0", "d1"])),
            mock.patch.object(retrieve, "load_encoder", return_value=(object(), object())),
            mock.patch.object(retrieve, "format_queries", return_value=["q1"]),
            mock.patch.object(retrieve, "encode_texts", return_value=[[1.0]]),
            mock.patch("torch.cuda.is_available", return_value=False),
        ):
            results = retrieve.batch_retrieve(
                rows=[{"query_id": "q1_turn1", "query": "test"}],
                index_path="unused",
                model_name="unused",
                dataset_name="unused",
                corpus_data_files=None,
                k=3,
                spec=spec,
                docid_to_text={"d0": "text-0", "d1": "text-1"},
            )

        self.assertEqual(
            results["q1_turn1"],
            [
                {"docid": "d1", "score": 0.9, "text": "text-1"},
                {"docid": "d0", "score": 0.5, "text": "text-0"},
            ],
        )

    def test_load_corpus_preserves_integer_zero_docid(self) -> None:
        from acar_dataset.embedding import index, retrieve

        ds_docid = [{"docid": 0, "text": "zero-docid", "url": "https://example.org/0"}]
        ds_id = [{"id": 0, "contents": "zero-id"}]

        with mock.patch("datasets.load_dataset", return_value=ds_docid):
            d2t, u2d = retrieve.load_corpus("unused", None)
            self.assertEqual(d2t, {"0": "zero-docid"})
            self.assertEqual(u2d, {"https://example.org/0": "0"})
            self.assertEqual(
                index._load_corpus("unused", None),
                [{"docid": "0", "text": "zero-docid"}],
            )

        with mock.patch("datasets.load_dataset", return_value=ds_id):
            d2t, _ = retrieve.load_corpus("unused", None)
            self.assertEqual(d2t, {"0": "zero-id"})
            self.assertEqual(
                index._load_corpus("unused", None),
                [{"docid": "0", "text": "zero-id"}],
            )


if __name__ == "__main__":
    unittest.main()
