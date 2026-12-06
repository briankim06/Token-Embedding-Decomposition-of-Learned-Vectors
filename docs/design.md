# Design

This file summarizes the project's design. It must be committed before any M3 run, and it records decisions as they are made.

**Not written yet** (required before M3): hypotheses, neologism method, tests, and the paper-deviation table.

## Token dictionary construction

Code: `src/lexdecomp/dictionary.py`. Config: the `dictionary:` block and the per-model `exclude_tokens` in `configs/synthetic.yaml` and `configs/nulls.yaml`. Steps run in this order.

1. **Embeddings as consumed.** E (V × d) is the output of the model's input-embedding module for every id. This includes internal scaling, such as Gemma's √d.
2. **Rule-based drops** (before centering and before the norm cut). Each id is dropped for the first matching reason, checked in this order:

   | Reason | Rule |
   | --- | --- |
   | `byte_fallback` | The token string matches `<0xHH>` (SentencePiece byte pieces `<0x00>`–`<0xFF>`). Decision 2026-12-06: dropped by rule, not left to the norm cut. |
   | `special` | The id is in `tokenizer.all_special_ids`. |
   | `added_special` | The id is an added token flagged `special` (for Gemma: `<start_of_turn>`, `<end_of_turn>`). |
   | `unused` | The token string matches `<unusedN>`. |
   | `no_token` | The embedding row has no tokenizer entry. |
   | `excluded` | The token is listed in `exclude_tokens`. The neologism placeholder `<unused0>` is excluded from every Gemma dictionary. Each excluded string must map to exactly one id. |

3. **Centering** (on by default): subtract μ, the mean of the rows that survive step 2.
4. **Norm cut** (`low_norm`): drop rows whose centered norm is below the 1st percentile of the centered norms.
5. **Normalization:** atoms are unit-norm for selection. The centered norms are kept, so weights can be reported on either scale.
6. **Word-start filter** (`not_word_start`, off by default): keep only tokens that start with a space, `Ġ`, or `▁`.

Every dropped id is written with its reason to `results/dictionaries/<model>/dropped_tokens.jsonl`. The count per reason (zeros included), the norm cutoff, the final atom count, and whether the embeddings are tied go to `results/dictionaries/<model>/metrics.json`.
