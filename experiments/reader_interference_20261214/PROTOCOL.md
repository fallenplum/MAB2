# JR2 · Does receiver interference replicate with a natural-language control?

Prospective development replication, 2026-12-14. JR1-B suggested that weak notes can interfere with a stronger reader even when question order is controlled. JR1 was inspected. Its panels are excluded. No changes to JR1 or other project decisions.

## Population, assignment and blinding

Use another 256 question groups from each training split. Apply the JR1 selector unchanged (including its original ranking salt), excluding the same historical union and 64 CV questions plus all 512 JR1 normalized questions and IDs. Take the next eligible groups and exclude new HotpotQA groups from 2Wiki. Keep the same retrieval, evidence, reference aliases, scoring, prompts and decoding limits. Do not read dev/test. Keys are for scores only. Do not select based on correctness, answer type, grade, or the later reader output.

Greedy Qwen2.5-0.5B-Instruct FP16 generates A and B independently. Both readers (this same small checkpoint and Qwen2.5-3B-Instruct NF4) read the same realized messages. Each answers every question under four conditions with passages first, then the question, then notes. All calls retain full retrieved passages.

- D. Direct, no notes.
- R. The two real notes generated for this question.
- M. JR1 repeated-x replacement of both bodies, retaining both headers, matching the R input length exactly for each reader.
- U. Both notes from one other question in the same task. Sort by combined recorded output tokens of A and B, then A output tokens and raw question ID. Pair consecutive questions and exchange the entire pair of notes bidirectionally. No fixed point and no unused donor. Apply the identical permutation for each reader. This preserves the distribution of complete natural-language notes and the corpus-level message budget. Report the actual rendered token gap, which can be nonzero. Unrelatedness here means a different normalized question, not guaranteed semantic independence.

## Analysis before inspecting JR2 results

Primary directional screen on the 3B reader only. On EACH dataset R must have strictly lower EM than both D and M to support replication of the loss under the original layout. A tie or failure on either task fails this screen. A secondary directional screen requires (R-D) for the 3B reader to be strictly more negative than for the 0.5B reader on both tasks. Report all point differences even when the direction disagrees. A sign screen alone does not establish magnitude or generality.

Use the signed identity R-D = (R-U) + (U-M) + (M-D) in correct counts and EM points for each task and reader. A positive R-U means that on-topic notes perform better than the matched cross-question control. A negative R-U indicates greater harm with own notes. Mixed signs prevent a general attribution. A negative U-M indicates that even text from a different question performs worse than the artificial mask. These are observed contrasts for specified prompts, not a decomposition into latent causes. No promotion of a policy or pooling tasks to rescue a failed direction.

Report task EM and F1, paired corrections and damages, count of questions where R harms both readers, yes/no versus other decompositions, logical calls, token counts and synchronized batch service time. As an exposure control report the number of pairs sharing any retrieved passage title. All pairs stay in the results. A fresh draw is disjoint from known exclusions but could overlap pretraining. One model family, one quantization per size, two tasks and two parallel independent upstream roles. No claims about deep graphs or deployment. No confidence intervals or bootstrap.

## Stopping

One complete local run in the remaining shared 10,800 GPU-process seconds including JR1 and JR1-B. Single RTX 4060. Use the prior generation engine with batch 16 small and 8 large. Charge all new calls once, including U, even though they are research-only. Do not retry a failed arm to improve results. Require complete outcomes in all cells before opening keys and keep failures visible. No further model calls in this cycle after this independent check. Preserve de-identified public records and private per-item traces.
