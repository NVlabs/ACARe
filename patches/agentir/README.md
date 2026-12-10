# AgentIR adaptations

The submodule uses public [texttron/AgentIR](https://github.com/texttron/AgentIR)
at commit `9102796661c0cbc4e6c8c0a9d9bcaca667a8345b`. Three source patches supply the
adaptations used by this project's rollouts:

- `0001-faiss-runtime.patch`: serialized FAISS searches, an optional CPU-only index,
  lazy passage-text lookup, and caller-selected attention implementation.
- `0002-retrieved-docids.patch`: retain the retriever's ranking before oracle positives
  are prepended and carry it into the recorded search turns.
- `0003-import-dense-model.patch`: import Tevatron's DenseModel from its defining package
  so text retrieval does not load its multimodal CLI.

Install the ACARe environments using the [root setup instructions](../../README.md#getting-started).
The rollout uses `dataset/rollout/uv.lock` and the server uses `dataset/serving/uv.lock`.
AgentIR's own project and lockfile describe upstream's broader environment.

Prepare the dependency from the repository root:

```bash
git submodule sync -- external/AgentIR
git submodule update --init --recursive
scripts/prepare_agentir.sh
```

The helper checks the pinned commit and applies all three patches to a clean checkout.
Running it again after successful preparation makes no changes. Patches leave the submodule intentionally modified; running
`git submodule update --force` would discard them and other local changes.

To prepare a separate checkout, pass its path to the helper, then set `ACAR_AGENTIR`
when launching the smoke rollout. Existing research checkouts can remain separate;
the helper does not reset, fetch, or switch them.

The smoke launcher and direct rollout command check for locked FAISS search and the
`retrieved_docids` handoff before starting a rollout. The check reads the source selected
by Python's import path without importing AgentIR's ML dependencies or changing files.
It accepts the existing adapted research source regardless of its Git commit, comments,
or formatting. Missing adaptations stop the run with preparation instructions.
This is a setup check, not a GPU or retrieval-quality validation. The rollout command's
existing `--preflight-only` option remains an oracle-only connectivity check.

These are source patches, so ordinary imports use the adapted code. They preserve the
research implementation without replacing classes or methods at runtime. Commentary
about particular private environments has been generalized; executable changes are retained.

The upstream code is MIT-licensed. Its original notice is reproduced in
[`LICENSE`](LICENSE) and remains present in the submodule. Keep that notice with the
patches.

## Outstanding Tongyi Validation

The selected `SearchToolHandler` requires `query`. With `allow_parallel_search=False`,
it accepts a string or a one-item list of strings and rejects multi-query lists.
Requests containing only `queries` are rejected without invoking retrieval. The two
bundled research patches do not add a `queries` alias, and the source preflight does
not validate the model's emitted tool-call format.

Before claiming end-to-end Tongyi-DeepResearch compatibility, validate a real rollout
with the intended model and prompt. Inspect the emitted arguments and confirm a
successful retrieval and reranking turn in the saved trajectory. This validation
remains outstanding. Any alias support would be an additional functional adaptation,
not part of the two bundled research patches.
