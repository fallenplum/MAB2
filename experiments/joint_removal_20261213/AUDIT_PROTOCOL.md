# JR1-A · Can observable message overlap tell us which joint deletions to audit?

Separate prospective diagnostic on the same development inputs, 2026-12-14. Written during blind inference before scoring any JR1 answer. No additional GPU work. It cannot rescue or change either JR1 hypothesis. The audit unit is a question with identical trimmed greedy AB, A-only and B-only answers. This information is available before seeing the fourth answer. Analyze all eligible questions separately for each task and reader.

## Information and expenditure

Available for all 256 questions are the question, passages, realized notes A/B and the three greedy answers. Charge these five calls to every policy, once per question, including ineligible cases. No gold, judgment of prior correctness, no-note outputs, other reader outputs, sampled runs, masking or swapping results may influence selection. The public terminal template and tokenizer yield the no-note input length. Charge one prospective query its input plus the maximum 24 answer tokens at reservation time. Verify this against the actual call only after selection.

For n eligible questions make k=floor(n/4) disjoint price blocks by sorting on (reservation, ID) and splitting into k contiguous groups of lengths floor(n/k) or ceil(n/k), longer groups first. Never discard the remainder. Each policy selects exactly one question per block. If k=0, select nothing. The shared upper budget in tokens is the sum of block maxima. Actual costs need not match. Report realized input/output tokens, apportioned service seconds, joint audit calls and the common history separately. Uniformly random choices and ties are integrated exactly within each block. All reported selection expectations are finite-panel averages. No repeated random seeds, intervals or bootstrap. A realized draw always satisfies the cap.

## Frozen priorities

Primary priority is Jaccard similarity of **evidence words** in A and B. Extract lowercase ASCII alphanumeric tokens of length at least four or with a digit. Keep only tokens in the retrieved context and exclude tokens in the question and in the common predicted answer. Treat an empty union as zero. This proxy may include function words, does not identify a fact, and is not an assertion of causality.

Compare to uniform random, lowest reservation, longest pair of notes by total output tokens, unfiltered token-set Jaccard (all ASCII alphanumeric tokens), and double answer copying (the nonempty complete lowercase alphanumeric answer sequence occurs contiguously in each note). Higher priority wins except for lowest price. The implementation must construct selection weights from a restricted input object before loading the fourth outcomes for this analysis. Report all ties by expectation, including chance performance for uninformative scores.

## Evaluation

The main measure is the expected number and fraction of all greedy harmful joint deletions discovered. Also report repairs, changes in raw trimmed answer text and discoveries per 1,000 incremental logical tokens. Undefined ratios are null. The primary priority merits another study only if the original small-reader event screen passes on both tasks and the expected number of harms exposed exceeds every listed baseline on each of the two small-reader tasks. The larger reader is diagnostic. A failed screen ends this proxy, not the overall project. No other priority can be promoted on these inputs.

A query exposes the joint-deletion answer. Its correctness is only measurable by offline scoring. This is an offline prioritization comparison, with no claim of saved serving cost or answer quality improvement. A real system must still resolve disagreements without gold, and is free to use a different graph. The fixed AB/A/B transcript itself costs more than requesting a single direct answer.
