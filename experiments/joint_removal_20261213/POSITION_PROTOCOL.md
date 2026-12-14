# JR1-B · Reader sensitivity to the position and content of notes

2026-12-14. Exploratory follow-up after inspecting the JR1 aggregates. The 3B reader answered 133 vs 124 questions correctly on HotpotQA and 127 vs 88 on 2Wiki when comparing direct answering to adding both messages. This observation prompted the design. No independent confirmation, new threshold, new candidate policy or revision of a prior gate is permitted.

## Fixed contrasts

For every original question in both tasks (256 each), use the original retrieved context, exact 0.5B greedy notes, uppercase role labels, 3B NF4 reader, system instructions, greedy decoding, batch size 8 and order. Use the already paid no-note and intact AB outputs from JR1. Add three new terminal requests per question to complete a two-by-two design.

| Prompt position | Real bodies | Repeated x bodies |
|---|---|---|
| Passages, question, notes | original AB | new mask |
| Passages, notes, question | new last | new last_mask |

Use identical text sections and double newlines, moving the question with its label. Preserve note order. Match each masked prompt's complete token length to the corresponding intact prompt, checking both the tokenizer and observed input. Use the same repeated x construction as JR1, permitting the number of x tokens to be determined separately for each layout. If position by itself changes the intact token count, report the number of changes and maximum absolute difference. Do not exclude these questions.

The primary descriptive contrast is EM(last) minus EM(original AB), with paired corrections and damages. Include the same calculation for the masked pair, the difference of these two contrasts, and all cells against direct. Separate recovery of original direct-to-AB errors from new damage. Report EM, token F1, correct counts, actual tokens, calls and synchronized allocated service seconds. Break out yes/no versus all other references as exploratory diagnostics. No post hoc change of the answer parser. A masked string is an artificial prompt. This comparison cannot establish factual redundancy, isolate a cognitive mechanism or prove deployment value.

## Execution

Use only the local RTX 4060 and the same checkpoints. Charge all setup, failed attempts and new calls in a separate ledger. Keep combined process time for JR1 and JR1-B below the original 10,800 second ceiling. No additional trials if a required condition fails. Keep all original panels, outputs, scores, trials and labels unchanged. The GPU process receives only the original blind panel and existing recorded calls, never the keys. Score once the complete matrix has passed its checks. No intervals or bootstrap.
