# Judge and Miner Input Formats

The rollout, answer judge, and miner do not currently connect without an intermediate
format conversion. The stage listing in the README is not a runnable end-to-end recipe.

## Rollout to Judge

`rollout.agent_rollout` writes one JSON file per question. `judge.answer --input`
reads a JSONL file, not a directory. Its existing field-selection options are:

| Value | Rollout field | Judge default field | Judge option |
| --- | --- | --- | --- |
| Question | `global_query` | `question` | `--question-field` |
| Reference answer | `gold_answer` | `expected_answer` | `--expected-field` |
| Agent answer | `prediction` | `final_answer` | `--answer-field` |

Selecting field names does not convert the per-question files into JSONL.

## Judge to Miner

The judge preserves the input fields and adds `answer_correct`: true, false, or null.
Null means the judge did not produce a verdict, not that the answer was incorrect.

The miner reads `correct`, not `answer_correct`, and applies Python truth-value
conversion. A record containing only `answer_correct: true` is therefore treated as
incorrect. A non-empty string such as `"false"` in `correct` is treated as true.

Do not feed the judge output directly to the miner or assume that it supplies a compatible
`correct` field. Use independently verified verdict artifacts and retain their provenance.
A validated conversion and the expected mined-row counts are not supplied with this
repository; they must be established before claiming end-to-end r3 reproduction.

## Miner to Mix

`build.mine_rows` writes `webshaper_{strict|inclusive}_top1_bottom7.jsonl`, whereas
`build.filter_domain` and `build.mix` expect `r3_rollout_mined.jsonl`. Copy, symlink, or
rename the chosen variant to `r3_rollout_mined.jsonl` before running `make_mix.sh`.
