# Local input artifacts

This directory is the default location for large inputs consumed by the curation pipeline.
Its contents are intentionally not committed.

Expected paths are:

- `agentir-corpus.jsonl`: corpus records with `id` or `docid`, document text, and source URL
- `faiss_nemotron3_embed_8b/index.*.pkl`: FAISS embedding shards (serialized with Python
  `pickle` for AgentIR/Tevatron compatibility — only load shards from trusted sources)
- `oracle/`: optional sharded oracle-ranking outputs

Use `ACAR_INPUTS` to move the whole directory to shared storage, or set `ACAR_CORPUS`,
`ACAR_INDEX`, and `ACAR_ORACLE` individually. Run the following command to inspect the
resolved paths:

```bash
python -c "from acar_dataset import paths; print(paths.describe())"
```

Do not commit downloaded corpora, generated indexes, model checkpoints, or credentials.
Confirm the applicable data and model licenses before redistribution.
