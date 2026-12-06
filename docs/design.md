# Design: token-embedding decomposition of learned vectors

Status: **draft for review** (2026-12-06). This document must be committed before any M3 run. It fixes the hypotheses, method, and tests before any neologism is trained.

Scope: the **form version**, the P0 artifact submitted with the Hewitt Lab interest form. Everything outside P0 is listed under "Planned follow-up" and is not part of this version.

Marking: **Fixed** items come from the project spec or from a recorded review decision. **Proposed** items are choices the spec leaves open; each needs approval in review before M3. Every proposed item is also listed in the last section.

## 1. Question

The lab's "Vocabulary Embedding Decomposition" idea: write a learned vector as a weighted sum of a few token embeddings, chosen greedily (find the most similar token, record its weight, remove that direction, repeat). This project asks:
1. Does the greedy procedure recover known token mixtures?
2. Do learned vectors need fewer tokens than random vectors?
3. Does a short token sum still do what the learned vector did?

The learned vectors are neologism embeddings (Hewitt et al., arXiv 2510.08506): a new word's input embedding is trained while the model stays frozen, so the vector lives in the same space as the token dictionary.

## 2. Hypotheses (fixed before any experiment)

Every outcome is reportable. Hypothesis outcomes are never asserted in tests.

| ID | Question | Hypothesis | What counts against it |
| --- | --- | --- | --- |
| RQ1 Recovery | Given a synthetic vector built from m known tokens, does the algorithm return them? | Support recall ≥ 0.9 for m ≤ 5 without noise, degrading as m and noise grow. | Recall < 0.9 at m = 3 without noise (then later results are not interpretable). |
| RQ2 Sparsity | Do learned vectors need fewer tokens than chance? | Single-concept neologism deltas reach a given FVE with fewer tokens than covariance-matched random vectors. The compound concept needs more tokens than either single concept. | Learned vectors fall inside the null band. |
| RQ3 Behavior | Does a k-token reconstruction preserve behavior? | Retention rises with k and beats the random-token control. For use-like, the most lexical concept, k ≤ 5 retains most of the behavior. | Retention matches the control until k is large, or the residual alone carries the behavior. |
| RQ4 Stability | Are the chosen tokens stable across seeds? | Top-10 token sets overlap across seeds well above the overlap for random vectors. | Overlap near the random level. |

RQ5 (steering-vector dictionaries) is planned follow-up.

## 3. Method

### 3.1 Models and data (fixed)

| Item | Value |
| --- | --- |
| Neologism model | `google/gemma-3-1b-it` at revision `dcc83ea8…` (float32) |
| Second dictionary (baselines only) | `openai-community/gpt2` at revision `607a30d7…` |
| Questions | `GAIR/lima` at revision `68958e98…`, read from its JSONL files |
| Hardware | One Apple M4 Pro laptop, 48 GB, MPS backend. No paid APIs. |

Full revisions are in `configs/` and the Hub checks are in `docs/paper_notes.md`.

### 3.2 Token dictionary construction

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

Near-duplicate atoms are measured (`lexdecomp duplicates`, `results/duplicates/<model>/metrics.json`) but do not change the rules above (decision 2026-12-06).

### 3.3 Decomposition (fixed)

Code: `pursuit.py` (float64, CPU, single vector) and `pursuit_batched.py` (float32, batched, MPS). T11 checks that the two agree.

- **MP:** pick argmax_i |⟨d_i, r⟩|, then r ← r − ⟨d_i, r⟩ d_i. Re-picks are allowed and their weights summed. FVE(k) counts picks.
- **OMP:** the same pick (selected atoms excluded), then refit all selected weights by least squares, r = x − D_Sᵀ w.
- **Weights** are signed.
- **Early stop:** the single-vector path stops once ‖r_k‖ ≤ 1e-10 ‖x‖, a test relative to the target norm; curves are padded by repeating the last FVE.
- **Targets:**
  - primary: the training delta, x_trained − x_init
  - secondary: x_trained − μ
- **Primary method** for neologism decompositions and the plug-in: OMP, with k_max = 64.
- **Proposed: the k-term reconstruction** used for plug-in, Table B, and Figure 3 is the decomposition run with k_max = k. For OMP this is the least-squares refit at step k, not the first k weights of the k_max = 64 run. For MP the two coincide.

### 3.4 Metrics (fixed)

- FVE(k) = 1 − ‖r_k‖² / ‖x‖², for k = 1…64.
- k@τ for τ ∈ {0.5, 0.8, 0.9}, reported as "> 64" when never reached.
- Null percentile of FVE(k) at k ∈ {1, 5, 10, 20}, against the covariance-matched null (ties count half).
- Top-10 tokens with weights, decoded with visible whitespace.
- Stability across the three seeds:
  - Jaccard overlap of the top-10 sets, raw and after folding case and leading whitespace
  - pairwise cosine of the trained vectors
  - the same overlap for covariance-matched null vectors, as the random reference for RQ4
- Diagnostics per vector: cosine between the final and initial vector, and ‖delta‖ / ‖x_init‖.

### 3.5 Baselines and synthetic controls (fixed; run in M2)

- **Synthetic sparse mixtures:**
  - m ∈ {1, 2, 3, 5, 10, 20} distinct random atoms, |w| ~ U[0.5, 1.5] with a random sign
  - SNR ∈ {∞, 10, 3}, a power ratio ‖s‖²/‖n‖² rescaled to be exact per trial
  - 200 trials per cell, MP and OMP on the same targets
  - recall within m and within 2m picks
- **Nulls** (1,000 samples each, MP and OMP, k_max = 64):
  - isotropic N(0, I)
  - covariance-matched N(0, cov of centered token rows), the main null
  - dense mixture: the mean of 500 distinct centered token rows
  - median and 5th–95th percentile band saved per k
- **Experiment gate:** on each real dictionary, OMP mean recall within 6 picks on noiseless 3-token mixtures must be ≥ 0.9, in both the float32 batched run and a float64 rerun. Result: passed on both dictionaries (`results/synthetic/<model>/metrics.json`, `gate`).
- **Seeds:** every sampler takes an explicit seed, saved in the run's `config.yaml`.

### 3.6 Neologism training

**Concepts** (fixed). Instructions are verbatim from paper Table 6 (`configs/concepts.yaml`).

| Concept | Teacher instruction | Verifier(s) | Init token |
| --- | --- | --- | --- |
| short-text | "Be as concise as possible." | mean word count | " accurate" |
| single-sentence | Table 6 paragraph ("Answer in a single sentence. …") | share of one-sentence responses | " accurate" |
| use-like | "In your answer, use the word ‘like’ as much as possible." | "like" per 100 words | " single" |
| short-text+use-like | both instructions, short-text first | both verifiers, reported separately | " single" |
| long-text (replacement only) | "Be as verbose as possible." | mean word count | " accurate" |

**Prompt and placeholder** (fixed):
- The directive is `{question} Give me a {neologism} answer.`, inside the Gemma chat template (user turn, then the model turn).
- The placeholder is `<unused0>` (id 6). Its input embedding is replaced by the trainable vector through input-embedding splicing. The vocabulary is not resized, and no model weight has gradients enabled.

**Data:**
- Fixed: 500 training and 100 held-out questions, one chosen and one rejected response each. Chosen responses come from the local model given the teacher instruction; rejected responses are the model's default answer. Only training pairs whose chosen response passes the verifier are kept.
- Proposed:
  - Held-out questions are 100 drawn from LIMA `test.jsonl` with seed 0.
  - Training questions are 500 drawn from LIMA `train.jsonl` with seed 0, using the first user turn of each conversation.
  - The teacher prompt is `{question} {instruction}` in the user turn.
  - Both chosen and rejected responses use greedy decoding, capped at 200 new tokens.

**Loss** (fixed): APO-up with β = 0.1 and the reference term subtracted (standard DPO):

```latex
\mathcal{L} = -\log\sigma\Big(\beta\big[\log\tfrac{p_\theta(y_c|x)}{p_\theta(y_r|x)} - \log\tfrac{p_{\theta_0}(y_c|x)}{p_{\theta_0}(y_r|x)}\big]\Big) - \log\sigma\Big(\beta\log\tfrac{p_\theta(y_c|x)}{p_{\theta_0}(y_c|x)}\Big)
```

- Log-probs are summed over response tokens only.
- θ₀ is the frozen model with the placeholder at x_init; its log-probs are computed once and cached.
- There is no norm hinge. The vector norm is logged every step.

**Optimization** (fixed; these are the spec's assumed defaults, because the paper gives none):
- Adam without weight decay, batch size 8, 2 epochs, float32.
- Learning rate from {1e-3, 3e-3, 1e-2}, chosen by held-out loss on seed 0 and then used for seeds 1 and 2.
- Three seeds per concept.

**Gates** (fixed thresholds):
- **Time check:** time 20 training steps and 20 generations. If the projected P0 total exceeds 4 hours, halve the training set and report it.
- **Teacher gate:** on held-out questions, the teacher must reach word count ≤ ½ of the default, ≥ 80% one-sentence responses, or ≥ 3× the default "like" rate. A concept that fails is reported and replaced by long-text.
- **Training gate:** the seed's neologism must close ≥ 50% of the default-to-teacher gap on held-out questions. A failing concept is shown as failed and excluded from RQ2–RQ4.
- **Proposed:** for the compound concept, every gate applies to each verifier separately, and the concept passes only if all its verifiers pass.

**Verifiers** (T10; definitions fixed, tokenization proposed):
- word count is whitespace-separated words
- a sentence counter that does not split on "e.g." or decimals
- whole-word, case-insensitive "like" occurrences per 100 words

**Saved per run:** initial and final vectors, loss and norm curves, config, and git commit.

### 3.7 Plug-in behavioral evaluation (fixed unless marked)

All conditions use the same 100 held-out questions, greedy decoding, and the 200-token cap. Plug-in conditions use the seed-0 vector. Every generation is saved with its score.

| Condition | What fills the slot | Role |
| --- | --- | --- |
| Default | Nothing: the directive is omitted | Floor |
| Teacher | The natural-language instruction | Ceiling reference |
| Neologism | The trained vector (all three seeds) | Retention 100% by definition |
| Soft plug-in | x_init + Σ_{j≤k} w_j d_j, k ∈ {1, 2, 5, 10, 20, 50} | Main result |
| Word plug-in | The top-1 and top-3 tokens typed as words in the directive | The lab's plug-in test |
| Random-token control | The same weights on k random atoms, k ∈ {1, 5, 20} | Do the specific tokens matter? |
| Residual-only control | x_init + (delta − Σ_{j≤k} w_j d_j), k ∈ {1, 5, 20} | Does the behavior hide in the residual? |
| Init-only control | The init token's embedding | Does the init word alone do anything? |

- The atoms d_j are the centered, unit-norm dictionary atoms used for selection.
- **Proposed** for the word plug-in: each token is decoded and stripped of leading whitespace. Top-3 words are joined by spaces in selection order: `Give me a {w1 w2 w3} answer.`
- **Proposed** for the random-token control: the atoms are drawn uniformly from the dictionary with seed 0, excluding the k selected atoms.
- **Retention:**
  - primary: R(k) = (s_k − s_default) / (s_neologism − s_default)
  - second column: R_teacher(k) = (s_k − s_default) / (s_teacher − s_default)
  - both with bootstrap 95% intervals over questions (1,000 resamples)
  - the compound concept is reported per verifier

### 3.8 Results contract and reproducibility (fixed)

- Each run writes `results/<experiment>/<run>/` with `config.yaml` (fully resolved), `meta.json` (git commit, seed, model and revision, package versions, device, times), `metrics.json`, and raw artifacts.
- Only `metrics.json` and figures are committed.
- Every number in the README, writeup, figures, and reports is read from these files.
- Decoding is greedy.
- MPS is not guaranteed bit-reproducible, so results carry intervals.

## 4. Tests and acceptance criteria

A milestone is done only when its tests pass under `uv run pytest`. T1–T13 are written before the code they check.

| ID | Test | Passes when | Milestone | Status |
| --- | --- | --- | --- | --- |
| T1 | One-atom recovery | 2.5 × atom i returns i first, weight 2.5 ± 1e-6, FVE(1) = 1 | M1 | passing |
| T2 | Orthonormal dictionary | MP and OMP give identical supports and weights | M1 | passing |
| T3 | OMP orthogonality | After every step, \|⟨r, d_s⟩\| < 1e-8 for all selected s | M1 | passing |
| T4 | Monotone FVE | FVE never decreases, MP and OMP, 100 targets | M1 | passing |
| T5 | Sparse recovery | OMP recovers all 3 atoms within 3 picks in ≥ 95% of 200 trials (2,000 atoms, 512-d) | M1 | passing |
| T6 | Splice equivalence | Spliced embeddings holding the placeholder's own row match token-id input; max logit diff < 1e-3 | M3 | not written |
| T7 | Frozen weights | After 5 steps, a parameter checksum is unchanged; only the vector differs | M3 | not written |
| T8 | Placeholder | The placeholder maps to one id and appears exactly once per templated prompt | M3 | not written |
| T9 | Loss masking | Summed response-only log-probs and the APO-up loss match hand-computed values on a toy example | M3 | not written |
| T10 | Verifiers | Hand-written cases: word count; a sentence count not split by "e.g." or decimals; whole-word case-insensitive "like" rate | M3 | not written |
| T11 | Float paths agree | float64 and float32 batched paths pick the same first token and agree on FVE(10) within 1e-3 on 20 vectors | M1 | passing |
| T12 | Determinism | Two `--smoke` synthetic runs with one seed give identical `metrics.json` | M2 | passing |
| T13 | Plug-in identity | x_init + full delta reproduces the neologism's generations exactly on 5 prompts | M4 | not written |
| T14 | Smoke | Every CLI command exits 0 with `--smoke` | M5 | not written |

The experiment gate (§3.5) is checked in M2 and has passed.

## 5. Deviations from the paper's recipe

Paper: Hewitt et al., arXiv 2510.08506 v1. Each row is checked against the paper in `docs/paper_notes.md`.

| Item | Paper | This project | Why |
| --- | --- | --- | --- |
| Model | Gemma-3-4B-IT | Gemma-3-1B-IT | Laptop timebox; the 4B rerun is planned follow-up |
| Chosen responses | A "strong LLM" (not named), given the Table 6 instruction | The same local 1B model, given the same instruction | No paid APIs. A teacher gate checks that the instruction moves the verifier. |
| Rejected responses | The model's default behavior (sampling not stated) | Default answer, greedy (proposed) | Determinism |
| Data size | 700 LIMA questions × 3 samples (2,100) | 500 training + 100 held-out questions, 1 sample each | Timebox |
| Concepts | 7 single concepts (Table 6); no short+like compound | short-text, single-sentence, use-like, plus a short-text+use-like compound; long-text as replacement | The compound tests RQ2's "more tokens" prediction |
| Loss | APO-up, Eq. 2 adds the reference log-ratio; β not given | APO-up with the reference subtracted (standard DPO), β = 0.1 | The printed `+` is taken as a typo; β is a project choice |
| Norm control | Hinge 0.1 × max(‖e‖ − 1, 0), only in multi-template runs (App. A.6) | No hinge; norm logged every step | Matches the paper's main recipe |
| Optimizer, LR, steps, batch | Not given | Adam, batch 8, 2 epochs, LR from {1e-3, 3e-3, 1e-2} by held-out loss on seed 0 | Spec defaults |
| Placeholder | A new tilde word (e.g. `~like`), not in the vocabulary | The existing unused token `<unused0>`, spliced; no vocabulary resize | No resizing; the output vocabulary is unchanged, as in the paper |
| Retention metric | (x − base) / (training data − base) | Primary: neologism-relative R(k). Second column: teacher-relative R_teacher(k), this project's equivalent of the paper's formula. | The decomposition's question is how much of the vector's behavior survives |
| Decoding | Greedy stated only for §6 references | Greedy everywhere | Determinism |

## 6. Planned follow-up (not in the form version)

| Item | Spec priority |
| --- | --- |
| RQ5: GPT-2 small steering vectors (SST-2, layers 4/6/8) with a layer-matched dictionary. The dictionary gets its own cache, keyed by model revision and layer. | P1 |
| Mean-embedding initialization (init B) | P1 |
| Norm-matched soft plug-in | P1 |
| Non-negative weights (NNLS refit) and the deflated-dictionary variant | P1 |
| Plain likelihood loss, as a one-seed comparison against APO-up | P1 |
| Norm-hinge ablation | P1 |
| Gemma-3-4B-IT rerun, the paper's model | P2 |
| SAE decoder directions as a third vector source | P2 |
| Real-token reference (leave-one-out decomposition of 200 real tokens) | P2 |

## 7. Proposed items needing approval before M3

1. **k-term reconstruction:** decompose with k_max = k (the OMP refit at step k), not a prefix of the k_max = 64 run (§3.3).
2. **Question split:** 100 held-out questions from LIMA `test.jsonl` and 500 training questions from `train.jsonl` (first user turn), both drawn with seed 0 (§3.6).
3. **Prompting and decoding:** teacher prompt `{question} {instruction}`; greedy decoding, capped at 200 tokens, for chosen and rejected responses (§3.6).
4. **Compound concept:** every gate applies per verifier, and the concept passes only if all its verifiers pass (§3.6).
5. **Verifier tokenization:** whitespace word split (§3.6).
6. **Word plug-in:** decoded, whitespace-stripped tokens; top-3 joined by spaces in selection order (§3.7).
7. **Random-token control:** uniform atoms with seed 0, excluding the selected atoms (§3.7).
8. **RQ4 random reference:** top-10 overlap of covariance-matched null vectors (§3.4).
