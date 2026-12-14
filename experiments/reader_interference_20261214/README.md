# JR2 · When do weak evidence notes interfere with a stronger reader?

Follow-up on **512 fresh questions** after [JR1](../joint_removal_20261213/REPORT.md). The [prospective protocol](PROTOCOL.md) was committed as [a5696a7](https://github.com/fallenplum/MAB2/commit/a5696a7d84a52d691f5162a5f44e7f19a2abe7f7) before selecting the new panels. The original study and the exploratory position follow-up remain at [5ef4cc2](https://github.com/fallenplum/MAB2/commit/5ef4cc272ce21d50ce97e8c6115553b33af7a34f). See [the JR2 report](REPORT.md), [budget](summary.json), [HotpotQA](hotpot.json) and [2Wiki](2wiki.json).

## Reproduction

Keep the two sibling directories [joint_removal_20261213](../joint_removal_20261213/) and [collaboration_value_20261211](../collaboration_value_20261211/) from the same checkout. Run the following from the JR2 folder. The synthetic tests need only Python 3.11 and cannot reproduce model outcomes.

```sh
python -B -m unittest -v test_reader
```

Use [JR1's environment and input descriptions](../joint_removal_20261213/README.md). Set PARENT to the JR1 private root, PRIVATE to a new JR2 private root and OUT to a new aggregate directory. The parent blind panels and its execution ledgers, the earlier exclusion manifest and the prior CV question list are required to reproduce the exact panel and budget. Only the second command below requires CUDA. No model weights, answer files, per-question outputs or identifiers are published.

```sh
python -B sample.py --hotpot "$HOTPOT" --wiki-dir "$WIKI" --exposures "$EXPOSURES" --prior-panel "$PRIOR_PANEL" --parent "$PARENT" --out "$PRIVATE"
python -B runner.py --root "$PRIVATE" --models "$MODELS" --parent "$PARENT"
python -B measure.py --root "$PRIVATE" --models "$MODELS" --parent "$PARENT" --out "$OUT"
```

Sampling takes the next eligible question groups under JR1's fixed ranking. Each panel.jsonl contains only the blind ID, question and retrieved evidence. The independent scorer alone consumes keys.jsonl after generation. The worker writes notes.json once and saves all four answers per reader in atomic batches. It refuses to overwrite an attempt. A 10,800-second hard limit covers both cycles in aggregate. The subprocess times include model setup. Service times sum synchronized, per-row shares of whole batches. They omit model loads and do not measure individual response latency. Token counts are logical tokens, excluding padding and counting the first generated stop token if present.

## Reading the data

The [reader comparison](jr2.svg) can be regenerated from the public task JSON files by running `python -B figure.py` in this directory.

D is direct answering, R uses the two real notes, M masks both bodies with as many x tokens as needed to equalize the full prompt length with R, and U exchanges intact notes between paired questions. Every reader receives the original retrieved evidence. Both readers use the same exchange assignment. The permutation keeps the entire pool of notes unchanged. Individual prompt lengths can still vary. The title overlap check detects identical visible document titles after case folding, not semantic independence.

The JSON field `overall` reports observed scores and paired differences. For X-Y, corrected and damaged describe moving from Y to X. `costs` separates terminal-only costs from standalone systems, which pay for note generation whenever applicable. Do not add standalone costs to the physical bill. `actual` charges two producer calls and eight terminal calls per input, with no duplicate charge for note reuse. `by_type` reports reference-based yes/no and other subsets. `exploratory_both_direct_correct` compares harms only where both readers start from a correct direct answer to inspect the unequal opportunity for damage. This selection uses offline outcomes and is excluded from both prospective screens.
