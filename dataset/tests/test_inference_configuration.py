# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import contextlib
import io
import unittest

from acar_dataset.common.inference import add_llm_args


class InferenceConfigurationTests(unittest.TestCase):
    def test_model_and_endpoint_must_be_explicit(self):
        parser = add_llm_args(argparse.ArgumentParser())
        for args in (
            [],
            ["--model", "openai/example"],
            ["--base-url", "https://example.org/v1"],
        ):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(args)

    def test_explicit_provider_configuration_is_preserved(self):
        parser = add_llm_args(argparse.ArgumentParser())
        result = parser.parse_args(
            [
                "--model",
                "openai/example",
                "--base-url",
                "https://example.org/v1",
                "--api-key-env",
                "EXAMPLE_KEY",
            ]
        )
        self.assertEqual(result.model, "openai/example")
        self.assertEqual(result.base_url, "https://example.org/v1")
        self.assertEqual(result.api_key_env, "EXAMPLE_KEY")
        self.assertEqual(result.num_retries, 4)
        self.assertEqual(result.concurrency, 32)

    def test_blank_model_and_endpoint_are_rejected(self):
        parser = add_llm_args(argparse.ArgumentParser())
        for option in ("--model", "--base-url"):
            for value in ("", " ", "\t", "\n"):
                args = [
                    "--model",
                    "openai/example",
                    "--base-url",
                    "https://example.org/v1",
                ]
                args[args.index(option) + 1] = value
                with self.subTest(option=option, value=value):
                    stderr = io.StringIO()
                    with (
                        contextlib.redirect_stderr(stderr),
                        self.assertRaises(SystemExit) as error,
                    ):
                        parser.parse_args(args)
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(option, stderr.getvalue())
                    self.assertIn("must not be blank", stderr.getvalue())

    def test_nonblank_values_are_not_normalized(self):
        parser = add_llm_args(argparse.ArgumentParser())
        model, url = " openai/example ", " https://example.org/v1 "
        result = parser.parse_args(["--model", model, "--base-url", url])
        self.assertEqual(result.model, model)
        self.assertEqual(result.base_url, url)
