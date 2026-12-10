# Configuring inference

Oracle reranking (`oracle.rerank`), answer judging (`judge.answer`), and reasoning-trace
classification (`rollout.classify_reasoning`) call OpenAI-compatible LLM endpoints.
Oracle reranking and answer judging require explicit `--model` and `--base-url` arguments.
`rollout.classify_reasoning` requires `--model` and defaults `--base-url` to `None`, so pass
`--base-url` explicitly for non-OpenAI endpoints (its default `--api-key-env` is
`NVIDIA_API_KEY`). Use the LiteLLM model ID and OpenAI-compatible URL of a service you can
access. The service can be self-hosted or provided by your organization.

For an existing experiment, supply its original model and endpoint explicitly. This
configuration requirement does not select a replacement model or change prompts, sampling
settings, thinking controls, or candidate ranking rules.

For example, append the following to a curation command together with its input/output
arguments, after exporting these variables for your service:

```bash
--model "$ACAR_ORACLE_MODEL" --base-url "$ACAR_LLM_BASE_URL" --api-key-env OPENAI_API_KEY
```

`--api-key-env` names the environment variable containing the credential, not the
credential itself. The existing default variable for reranking, answer judging, and
reasoning-trace classification is `NVIDIA_API_KEY`; override it when using another provider.
Keep real keys out of source files and examples.

Agentic evaluation uses `ACAR_LLM_BASE_URL` (or `OPENAI_BASE_URL`), `OPENAI_API_KEY`,
and `agent.llm_model` in its YAML configuration. One-shot evaluation does not require an
agent model or endpoint.
