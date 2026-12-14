# JR1 · Can two individually harmless message deletions be combined?

This directory contains development experiments on new HotpotQA and 2WikiMultihopQA training questions. See [the main protocol](PROTOCOL.md), [the supplementary audit protocol](AUDIT_PROTOCOL.md) and [the results](REPORT.md).

The main protocol was committed at `9b53cf26d09207d947575ce7e27e8361b5ba8645` before sampling. The budgeted diagnostic was registered at `0ceaface7349dd8dce5d68d91dd43fb5184a0321` while generation was in progress and before answer scoring. Neither supersedes an earlier result. The parent is MAB2 `3f4eb6fd481cf1d8c16814e12754b1556cdb8af7`. Keep [the inherited CV implementation](../collaboration_value_20261211/) in its sibling location. Its `panel.py` supplies retrieval and answer scoring. Its `infer.py` supplies the prompts, sampling engine and vote.

## What a clean checkout can test

Run from this directory using Python 3.11. The tests use only the standard library, no private inputs, downloads or GPU. They exercise the actual batch builder with a deterministic synthetic engine, the 16 correctness patterns, exact text versus alias agreement, shared baseline restrictions, missing or corrupted calls, aggregate accounting, audit selection under changed labels, tie expectations and shared budgets. They do not reproduce the model outputs.

```sh
python -B -m unittest -v test_jr test_audit test_position
```

## Reproduction with local resources

Install the [measured versions](requirements.txt) in a dedicated CUDA environment. Use the following shell variables, all absolute paths.

| Variable | Contents |
|---|---|
| HOTPOT | HotpotQA distractor `hotpot_train_v1.1.json` |
| WIKI | Corrected author release of 2WikiMultihopQA, including `train.json` with answer_id and line-delimited `id_aliases.json` with Q_id, aliases and demonyms |
| EXPOSURES | Private Formal8 exclusion union, JSON arrays ids, question_group_hashes and content_hashes |
| PRIOR_PANEL | Private 64-row CV panel.jsonl with IDs and questions |
| MODELS | Parent of local Qwen2.5-0.5B-Instruct and Qwen2.5-3B-Instruct Hugging Face directories, each including tokenizer files |
| PRIVATE | New private working directory under the storage root |
| OUT | New directory for aggregate JSON only |

The exclusion union and prior questions are necessary for the identical draw. They are not distributed. The checkpoints are standard pretrained instruction models, not private fine-tuned weights. Raw passages, aliases, ID lists, keys, outputs, audit choices and timing logs stay in private storage. The code does not fetch checkpoints at runtime.

```sh
python -m pip install -r requirements.txt
python -B prepare.py --hotpot "$HOTPOT" --wiki-dir "$WIKI" --exposures "$EXPOSURES" --prior-panel "$PRIOR_PANEL" --out "$PRIVATE"
python -B worker.py --root "$PRIVATE" --models "$MODELS"
python -B score.py --root "$PRIVATE" --models "$MODELS" --out "$OUT"
python -B audit.py --root "$PRIVATE" --models "$MODELS" --out "$OUT"
```

To redraw the figure from the aggregate JSON files in this directory, run `python -B plot.py`. The plot uses only the standard library.

The preparation step uses only training files. One input has fewer than four candidate documents. Retrieval returns all available documents up to four. A and B independently read the same question and retrieved evidence. For any graph the terminal also reads that evidence. The graph does not require information transfer from A to B. The 3B reader sees the identical greedy notes made by the smaller model. Its own direct baseline uses the same 3B weights and quantization.

Only the worker needs a CUDA device. Do not use its internal reader option to bypass the cumulative process limit. A normal restart uses the same public command and checks completed batches. Generation uses left padding, batch 16 for the 0.5B FP16 model and 8 for the 3B NF4 model. Fixed seeds do not guarantee bit-identical results across hardware or package versions. Do not change batching in a resumed run. The two CPU analysis commands use saved traces and local tokenizers. Exact historical durations cannot be regenerated from weights.

## Data and accounting

- Each private task has a blind panel.jsonl (id, question, context), a separate keys.jsonl (id, references) and atomic batch files in small/ and large/. The worker reads the blind panel only and the required upstream traces. Every observation contains the graph request, seed and cost metadata plus generated text. The request itself is recorded as a digest.
- `checks.py` checks coverage, budget, inherited notes, rendered request identities, equal mask lengths, seed sharing and time allocation before the scorer reads keys. `metrics.py` defines agreement, harm, repair, recurrence and paired changes. Blank outputs are retained as errors. For a sampled cell s,t, the direct prediction is shared by both upstream draws with that t. Per-seed costs describe standalone systems. Do not sum them across cells.
- [summary.json](summary.json) reports the actual number of generated calls, logical tokens excluding padding, allocated generation and batch service time, and actual wall time for both worker processes. Worker time includes setup. The service timer spans rendering, tokenization, synchronized generation and decoding. Per-row allocation divides by batch size. It is not isolated request latency. CPU preparation and postprocessing are outside the GPU cap.
- [hotpot.json](hotpot.json) and [2wiki.json](2wiki.json) contain raw aggregate counts, per-reader controls, greedy and per-seed scores, actual and standalone cost tables. A paired name X_vs_Y means moving from Y to X. The yes/no breakdown by the primary reference and the overlap of harmful questions across readers are exploratory. They are outside the screens.
- `audit.py` projects the mixed traces onto the five historical calls. Its selector receives only this restricted view plus the no-note prompt reservation. It fixes private weights before consulting fourth outcomes for evaluation. [audit.json](audit.json) gives exact expectations over tied choices, not fractional questions generated by the models. The audit is a counterfactual allocation of already observed calls. It adds no inference to the physical bill.

## Exploratory work after the main readout

The [question-level decomposition](question_counts.json) uses the main traces with no further generation. The [position study](POSITION_PROTOCOL.md) was fixed after seeing JR1 and before the three new 3B conditions. The same 512 questions are reused. Its [aggregate results](position.json) include the combined bill. The underlying 3B direct and AB predictions are reused once, with no resampling. The new masks and position variants add 1,536 terminal calls. Do not treat this as another independent panel or add the parent ledger twice.

```sh
python -B question_counts.py --root "$PRIVATE" --out "$OUT"
python -B position.py --root "$PRIVATE" --models "$MODELS"
python -B score_position.py --root "$PRIVATE" --models "$MODELS" --out "$OUT"
```

Only `position.py` in this second group needs CUDA. It uses a new private position/ folder and refuses to overwrite an existing attempt. No other program modifies the parent traces. The tests also check all 16 possible recurrence patterns and the distinction between recovered harms, lost gains and new changes on previously concordant questions.
