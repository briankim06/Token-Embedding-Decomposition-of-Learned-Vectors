# Design: token-embedding decomposition of learned vectors

Status: **MVP scope, reviewed 2026-12-06.** This document is committed before any training run. It fixes the hypotheses, method, and tests before any neologism is trained.

**Amended twice after the first training run** (use-like, seed 0). Both amendments are in §8, each with its reason and what was known when it was made.
- Amendment 1 changes the optimization rule for the short-text run and later runs.
- Amendment 2 changes the teacher that writes the chosen responses.

**Outcome (2026-12-07):** M3 ended with a negative result, because no concept passed its gates. The plug-in evaluation, the writeup and the figures were not produced. §8 records the outcome, the exploratory analyses that followed, and the closing decision; §4 has the final test status.

Scope, in build order:
1. **MVP** (this version, shipped first): one concept (use-like), one seed (0), and the minimum controls, on the Gemma-3-1B-IT dictionary.
2. **Full P0**, which resumes after the MVP: four concepts, three seeds, and all controls. Its parts are marked **(full P0)** below.
3. **Planned follow-up** (P1/P2, §6).

Every item below comes from the project spec or from a recorded review decision (§7). **One concept, one seed:** the MVP writeup states this limit next to every result.

## 1. Question

The lab's "Vocabulary Embedding Decomposition" idea: write a learned vector as a weighted sum of a few token embeddings, chosen greedily (find the most similar token, record its weight, remove that direction, repeat). This project asks:
1. Does the greedy procedure recover known token mixtures?
2. Do learned vectors need fewer tokens than random vectors?
3. Does a short token sum still do what the learned vector did?

The learned vectors are neologism embeddings (Hewitt et al., arXiv 2510.08506): a new word's input embedding is trained while the model stays frozen, so the vector lives in the same space as the token dictionary.

## 2. Hypotheses (fixed before any experiment)

Every outcome is reportable. Hypothesis outcomes are never asserted in tests.

| ID | Question | Hypothesis | What counts against it | In the MVP |
| --- | --- | --- | --- | --- |
| RQ1 Recovery | Given a synthetic vector built from m known tokens, does the algorithm return them? | Support recall ≥ 0.9 for m ≤ 5 without noise, degrading as m and noise grow. | Recall < 0.9 at m = 3 without noise (then later results are not interpretable). | Yes (Gemma dictionary) |
| RQ2 Sparsity | Do learned vectors need fewer tokens than chance? | Single-concept neologism deltas reach a given FVE with fewer tokens than covariance-matched random vectors. The compound concept needs more tokens than either single concept. | Learned vectors fall inside the null band. | Single-concept part only (use-like vs the null band). The compound comparison is full P0. |
| RQ3 Behavior | Does a k-token reconstruction preserve behavior? | Retention rises with k and beats the random-token control. For use-like, the most lexical concept, k ≤ 5 retains most of the behavior. | Retention matches the control until k is large, or the residual alone carries the behavior. | Yes, except "the residual alone carries the behavior": the residual-only control is full P0. |
| RQ4 Stability | Are the chosen tokens stable across seeds? | Top-10 token sets overlap across seeds well above the overlap for random vectors. | Overlap near the random level. | No (needs seeds 1 and 2; full P0) |

RQ5 (steering-vector dictionaries) is planned follow-up.

## 3. Method

### 3.1 Models and data

| Item | Value |
| --- | --- |
| Neologism model | `google/gemma-3-1b-it` at revision `dcc83ea8…` (float32) |
| Teacher for chosen responses (Amendment 2, §8) | `google/gemma-3-4b-it` at revision `093f9f38…` (float32), run locally. The v1 runs used the 1B model as its own teacher. |
| Second dictionary (baselines only) | `openai-community/gpt2` at revision `607a30d7…`. Its M2 results are kept but are not in the MVP; GPT-2 returns with the steering work. |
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

### 3.3 Decomposition

Code: `pursuit.py` (float64, CPU, single vector) and `pursuit_batched.py` (float32, batched, MPS). T11 checks that the two agree.

- **MP:** pick argmax_i |⟨d_i, r⟩|, then r ← r − ⟨d_i, r⟩ d_i. Re-picks are allowed and their weights summed. FVE(k) counts picks.
- **OMP:** the same pick (selected atoms excluded), then refit all selected weights by least squares, r = x − D_Sᵀ w.
- **Weights** are signed.
- **Early stop:** the single-vector path stops once ‖r_k‖ ≤ 1e-10 ‖x‖, a test relative to the target norm; curves are padded by repeating the last FVE.
- **Targets:**
  - primary: the training delta, x_trained − x_init
  - secondary: x_trained − μ
- **Targets in the MVP:** the primary target only. The secondary target is full P0.
- **Primary method** for neologism decompositions and the plug-in: OMP, with k_max = 64.
- **The k-term reconstruction** used for the plug-in and the tables is the decomposition run with k_max = k. For OMP this is the least-squares refit at step k, not the first k weights of the k_max = 64 run. For MP the two coincide.

### 3.4 Metrics

- FVE(k) = 1 − ‖r_k‖² / ‖x‖², for k = 1…64.
- k@τ for τ ∈ {0.5, 0.8, 0.9}, reported as "> 64" when never reached.
- Null percentile of FVE(k) at k ∈ {1, 5, 10, 20}, against the covariance-matched null (ties count half).
- Top-10 tokens with weights, decoded with visible whitespace.
- **(full P0)** Stability across the three seeds:
  - Jaccard overlap of the top-10 sets, raw and after folding case and leading whitespace
  - pairwise cosine of the trained vectors
  - the same overlap for covariance-matched null vectors, as the random reference for RQ4
- Diagnostics per vector: cosine between the final and initial vector, and ‖delta‖ / ‖x_init‖.

### 3.5 Baselines and synthetic controls (run in M2)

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

**Concepts.** Instructions are verbatim from paper Table 6 (`configs/concepts.yaml`).

**MVP:**
- The concept is **use-like** only, with seed 0.
- **Fallback:** if use-like fails the teacher gate or the training gate, the failure is reported and short-text runs once, through its own gates. Nothing is retuned.
- **Amendment 1 (§8)** was made after use-like failed the training gate. It changes the optimization rule before the short-text run. use-like is not rerun.

**(full P0)** All rows below, with three seeds each.

| Concept | Teacher instruction | Verifier(s) | Init token |
| --- | --- | --- | --- |
| short-text | "Be as concise as possible." | mean word count | " accurate" |
| single-sentence | Table 6 paragraph ("Answer in a single sentence. …") | share of one-sentence responses | " accurate" |
| use-like | "In your answer, use the word ‘like’ as much as possible." | "like" per 100 words | " single" |
| short-text+use-like | both instructions, short-text first | both verifiers, reported separately | " single" |
| long-text (replacement only) | "Be as verbose as possible." | mean word count | " accurate" |

**Prompt and placeholder:**
- The directive is `{question} Give me a {neologism} answer.`, inside the Gemma chat template (user turn, then the model turn).
- The placeholder is `<unused0>` (id 6). Its input embedding is replaced by the trainable vector through input-embedding splicing. The vocabulary is not resized, and no model weight has gradients enabled.

**Data:**
- 500 training and 100 held-out questions, one chosen and one rejected response each.
- Chosen responses come from the local model given the teacher instruction; rejected responses are the model's default answer.
- That bullet describes the v1 runs. Under Amendment 2 (§8) the chosen responses are written by Gemma-3-4B-IT, and the rejected responses still come from the 1B model.
- Only training pairs whose chosen response passes the verifier are kept.
- Held-out questions are 100 drawn from LIMA `test.jsonl` with seed 0.
- Training questions are 500 drawn from LIMA `train.jsonl` with seed 0, using the first user turn of each conversation.
- The teacher prompt is `{question} {instruction}` in the user turn.
- Both chosen and rejected responses use greedy decoding, capped at 200 new tokens.

**Loss:** APO-up with β = 0.1 and the reference term subtracted (standard DPO):

```latex
\mathcal{L} = -\log\sigma\Big(\beta\big[\log\tfrac{p_\theta(y_c|x)}{p_\theta(y_r|x)} - \log\tfrac{p_{\theta_0}(y_c|x)}{p_{\theta_0}(y_r|x)}\big]\Big) - \log\sigma\Big(\beta\log\tfrac{p_\theta(y_c|x)}{p_{\theta_0}(y_c|x)}\Big)
```

- Log-probs are summed over response tokens only.
- θ₀ is the frozen model with the placeholder at x_init; its log-probs are computed once and cached. Because θ = θ₀ at the first step, the first sigmoid's argument is 0 for every example (T9).
- There is no norm hinge. The vector norm is logged every step.

**Optimization** (the spec's assumed defaults, because the paper gives none):
- Adam without weight decay, batch size 8, 2 epochs, float32.
- Learning rate from {1e-3, 3e-3, 1e-2}, chosen by held-out loss on seed 0. The MVP runs this three-value sweep. **(full P0)** The chosen rate is reused for seeds 1 and 2.
- The two bullets above are the rule the use-like run used. From the short-text run on, Amendment 1 (§8) replaces the 2-epoch budget and the fixed grid.

**Gates** (thresholds fixed by the spec):
- **Time check:** time 20 training steps and 20 generations. If the projected P0 total exceeds 4 hours, halve the training set and report it.
- **Teacher gate:** on held-out questions, the teacher must reach word count ≤ ½ of the default, ≥ 80% one-sentence responses, or ≥ 3× the default "like" rate. In the MVP, a failure triggers the short-text fallback above. **(full P0)** A concept that fails is reported and replaced by long-text.
- **Training gate:** the seed's neologism must close ≥ 50% of the default-to-teacher gap on held-out questions. A failing concept is shown as failed and excluded from RQ2–RQ4.
- **(full P0)** For the compound concept, every gate applies to each verifier separately, and the concept passes only if all its verifiers pass.

**Verifiers** (T10):
- word count is whitespace-separated words
- a sentence counter that does not split on "e.g." or decimals
- whole-word, case-insensitive "like" occurrences per 100 words

**Saved per run:** initial and final vectors, loss and norm curves, config, and git commit.

### 3.7 Plug-in behavioral evaluation

All conditions use the same 100 held-out questions, greedy decoding, and the 200-token cap. Plug-in conditions use the seed-0 vector. Every generation is saved with its score.

**MVP conditions:**
- default, teacher, neologism
- soft plug-in at k ∈ {1, 5, 20}
- random-token control at the same k
- word plug-in with the top-1 token

**(full P0)** All rows of the table below.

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
- **Word plug-in:** each token is decoded and stripped of leading whitespace. Top-3 words are joined by spaces in selection order: `Give me a {w1 w2 w3} answer.`
- **Random-token control:** the atoms are drawn uniformly from the dictionary with seed 0, excluding the k selected atoms.
- **Retention:**
  - primary: R(k) = (s_k − s_default) / (s_neologism − s_default)
  - second column: R_teacher(k) = (s_k − s_default) / (s_teacher − s_default)
  - both with bootstrap 95% intervals over questions (1,000 resamples)
  - the compound concept is reported per verifier

### 3.8 MVP outputs and writeup

- **Figure 1:** FVE(k) of the use-like delta over the Gemma covariance-matched null band (median and 5th–95th percentile). The MP/OMP and other null bands are shown or listed alongside.
- **Figure 2:** R(k) for the soft plug-in and the random-token control at k ∈ {1, 5, 20}, with 95% intervals. The top-1 word plug-in is a marker.
- **Table:** the top-10 tokens with weights, plus the summary numbers:
  - k@0.5, k@0.8, k@0.9
  - null percentile at k = 5
  - R(1), R(5), R(20), in both versions
  - cosine to the init vector
- **RQ1:** stated in one sentence citing the Gemma experiment gate and synthetic recall, which are in `results/synthetic/gemma-3-1b-it/metrics.json`.
- **Writeup:** one page, `docs/writeup.md`, with five parts:
  1. question
  2. method, including every deviation from the paper
  3. results
  4. what failed
  5. questions for the lab

  Numbers and figure references come from `results/`.
- **Repo:** a public repo with the README and this document.

**None of the outputs in this subsection was produced.** No vector passed its gates, so the plug-in evaluation was skipped, and the writeup and the figures were then skipped as well (§8, decisions 22 and 25). The README has a short results section with the measured numbers instead.

### 3.9 Results contract and reproducibility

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
| T6 | Splice equivalence | Spliced embeddings holding the placeholder's own row match token-id input; max logit diff < 1e-3 | M3 | passing |
| T7 | Frozen weights | After 5 steps, a parameter checksum is unchanged; only the vector differs | M3 | passing |
| T8 | Placeholder | The placeholder maps to one id and appears exactly once per templated prompt | M3 | passing |
| T9 | Loss inputs | Response log-probs equal a hand-computed sum over response positions only, and the preference term's argument is 0 for every example at the first step | M3 | passing |
| T10 | Verifiers | Hand-written cases: word count; a sentence count not split by "e.g." or decimals; whole-word case-insensitive "like" rate | M3 | passing |
| T11 | Float paths agree | float64 and float32 batched paths pick the same first token and agree on FVE(10) within 1e-3 on 20 vectors | M1 | passing |
| T12 | Determinism | Two `--smoke` synthetic runs with one seed give identical `metrics.json` | M2 | passing |
| T13 | Plug-in identity | x_init + full delta reproduces the neologism's generations exactly on 5 prompts | M4 | not written: the plug-in evaluation was skipped |
| T14 | Smoke | Every CLI command exits 0 with `--smoke` | M5 | not met: `plugin` and `figures` are stubs that exit with code 3 |

Status as of 2026-12-07, with 209 tests passing under `uv run pytest`:
- **T1 to T12** pass. T6 and T9 run on both a tiny random Gemma-3 model and the real Gemma-3-1B-IT. T7 and the zero-argument part of T9 run on the tiny model. T10 is `tests/test_verifiers.py`.
- **T13** was not written, because no vector passed its gates and the plug-in evaluation was skipped (§8).
- **T14** is not met. The commands from `dictionary` to `train` each have a `--smoke` test that exits 0. `diagnose` is tested on a smoke run, and `decompose` on a small synthetic dictionary. `plugin` and `figures` were never implemented.

T1–T14 were planned for the MVP, which reuses milestones M3–M5:
- **M3:** use-like training on seed 0, with T6–T10. Done; it ended with a negative result (§8).
- **M4:** decomposition and the MVP plug-in conditions, with T13. The decomposition ran as an exploratory analysis; the plug-in conditions were skipped.
- **M5:** the one-page writeup, with T14. Skipped; the README carries a short results section instead.

The full P0 later extends the same modules. The experiment gate (§3.5) is checked in M2 and has passed.

## 5. Deviations from the paper's recipe

Paper: Hewitt et al., arXiv 2510.08506 v1. Each row is checked against the paper in `docs/paper_notes.md`.

| Item | Paper | This project | Why |
| --- | --- | --- | --- |
| Model | Gemma-3-4B-IT | Gemma-3-1B-IT | Laptop timebox; the 4B rerun is planned follow-up |
| Chosen responses | A "strong LLM" (not named), given the Table 6 instruction | v1 runs: the same local 1B model, given the same instruction. Amendment 2 (§8): a local Gemma-3-4B-IT, given the same instruction. | No paid APIs. A teacher gate checks that the instruction moves the verifier. The 1B self-teacher followed the instructions only weakly in both v1 runs. |
| Rejected responses | The model's default behavior (sampling not stated) | Default answer, greedy | Determinism |
| Data size | 700 LIMA questions × 3 samples (2,100) | 500 training + 100 held-out questions, 1 sample each | Timebox |
| Concepts | 7 single concepts (Table 6); no short+like compound | MVP: use-like, seed 0 (short-text fallback). Full P0: short-text, single-sentence, use-like, plus a short-text+use-like compound, three seeds; long-text as replacement. | Timebox. The compound tests RQ2's "more tokens" prediction. |
| Loss | APO-up, Eq. 2 adds the reference log-ratio; β not given | APO-up with the reference subtracted (standard DPO), β = 0.1 | The printed `+` is taken as a typo; β is a project choice |
| Norm control | Hinge 0.1 × max(‖e‖ − 1, 0), only in multi-template runs (App. A.6) | No hinge; norm logged every step | Matches the paper's main recipe |
| Optimizer, LR, steps, batch | Not given | Adam, batch 8. use-like run: 2 epochs, LR from {1e-3, 3e-3, 1e-2} by held-out loss on seed 0. From the short-text run on: Amendment 1 (§8), with the grid extended up to 1e-1 and early stopping within 8 epochs. | Spec defaults, then Amendment 1 |
| Placeholder | A new tilde word (e.g. `~like`), not in the vocabulary | The existing unused token `<unused0>`, spliced; no vocabulary resize | No resizing; the output vocabulary is unchanged, as in the paper |
| Retention metric | (x − base) / (training data − base) | Primary: neologism-relative R(k). Second column: teacher-relative R_teacher(k), this project's equivalent of the paper's formula. | The decomposition's question is how much of the vector's behavior survives |
| Decoding | Greedy stated only for §6 references | Greedy everywhere | Determinism |

## 6. Deferred work

**Deferred to the full P0** (resumes after the MVP ships):
- the short-text, single-sentence, and compound concepts
- seeds 1 and 2, and with them the stability question (RQ4)
- the residual-only and init-only controls
- soft plug-in at k ∈ {2, 10, 50}, random-token control beyond k ∈ {1, 5, 20}, and the top-3 word plug-in
- the secondary decomposition target (x_trained − μ)
- the full deliverable set (three figures, two tables, a two-page writeup)

**Planned follow-up (P1/P2):**

| Item | Spec priority |
| --- | --- |
| RQ5: GPT-2 small steering vectors (SST-2, layers 4/6/8) with a layer-matched dictionary. The dictionary gets its own cache, keyed by model revision and layer. The GPT-2 input dictionary returns here. | P1 |
| Mean-embedding initialization (init B) | P1 |
| Norm-matched soft plug-in | P1 |
| Non-negative weights (NNLS refit) and the deflated-dictionary variant | P1 |
| Plain likelihood loss, as a one-seed comparison against APO-up | P1 |
| Norm-hinge ablation | P1 |
| Gemma-3-4B-IT rerun, the paper's model | P2 |
| SAE decoder directions as a third vector source | P2 |
| Real-token reference (leave-one-out decomposition of 200 real tokens) | P2 |

## 7. Decisions recorded in review (2026-12-06)

Choices the spec left open, approved in review:
1. **k-term reconstruction:** decompose with k_max = k (the OMP refit at step k), not a prefix of the k_max = 64 run (§3.3).
2. **Question split:** 100 held-out questions from LIMA `test.jsonl` and 500 training questions from `train.jsonl` (first user turn), both drawn with seed 0 (§3.6).
3. **Prompting and decoding:** teacher prompt `{question} {instruction}`; greedy decoding, capped at 200 tokens, for chosen and rejected responses (§3.6).
4. **Compound concept (full P0):** every gate applies per verifier, and the concept passes only if all its verifiers pass (§3.6).
5. **Verifier tokenization:** whitespace word split (§3.6).
6. **Word plug-in:** decoded, whitespace-stripped tokens; top-3 joined by spaces in selection order (§3.7).
7. **Random-token control:** uniform atoms with seed 0, excluding the selected atoms (§3.7).
8. **RQ4 random reference (full P0):** top-10 overlap of covariance-matched null vectors (§3.4).

MVP decisions:

9. **Milestones:** the MVP reuses M3 (training), M4 (decomposition and plug-in), and M5 (writeup).
10. **Fallback:** if use-like fails the teacher gate or the training gate, short-text runs once (§3.6).
11. **Writeup figures:** FVE over the null band, and retention; the recall result goes in one sentence (§3.8).

## 8. Amendments (after the first training run)

§1 to §7 were fixed before any neologism was trained. Changes made after that point are listed here, each with its date, what was known when it was made, and its reason.

### Amendment 1 (2026-12-06): learning-rate grid extension and early stopping

- **When:** after the use-like seed-0 run and before any short-text run.
- **What was known:** the use-like results in `results/neologism/use-like-gemma-3-1b-it-seed0/metrics.json`. use-like passed the teacher gate and failed the training gate, with closure 0.223 against a threshold of 0.5.
- **Reason:** the best learning rate was at the edge of the grid, and the loss was still falling at epoch 2.
  - Held-out loss was 0.935, 0.630 and 0.140 at 1e-3, 3e-3 and 1e-2, so the selected rate was the largest in the grid.
  - At 1e-2 the mean training loss was 0.823 in epoch 1 and 0.373 in epoch 2 (`lr0.01_loss.npy` in the same directory).

**Rule.** It replaces the 2-epoch budget and the fixed three-value grid of §3.6.

1. **Grid extension:** train every rate in {1e-3, 3e-3, 1e-2}. If the selected rate is the largest in the grid, add 3e-2. If the selected rate is again the largest, add 1e-1. Stop when the best rate is interior or the grid ends.
2. **Stopping:** train until the held-out loss has not improved for one epoch, with a maximum of 8 epochs.
3. **Selection** stays on held-out loss.

**Unchanged:** the gates, their thresholds, β, and the data size.

**Scope:**
- The rule applies to the short-text fallback run and to every later training run.
- use-like is not rerun. It stays recorded as failed at the training gate, under the original rule (2 epochs, three rates).
- The use-like and short-text results therefore come from different optimization rules. Any text that puts them side by side says so.

**Implementation reading.** The amendment leaves the details below open. They were fixed before the short-text run.

- The held-out loss is computed after every epoch, on the same filtered held-out pairs that selection used before.
- "Not improved" means the epoch's held-out loss is not strictly below the lowest held-out loss of the earlier epochs. A non-finite loss counts as not improved.
- Each learning rate keeps the vector from its lowest-loss epoch. That loss is the rate's score, and the rate with the lowest score is selected.
- "Interior" means the selected rate is not the largest rate tried. If the selected rate is still the largest after 1e-1 is added, it is used and the report says the grid ended at its edge.
- The time check projects the upper bound: five rates, 8 epochs each, and a held-out loss pass after every epoch. The 4-hour limit is unchanged.
- **(full P0)** Seeds 1 and 2 reuse seed 0's selected rate and apply the same stopping rule.

### Decisions recorded with Amendment 1 (2026-12-06)

Numbering continues from §7.

12. **use-like** is recorded as failed at the training gate and is not rerun.
13. **Short-text data filter:** a pair is kept when the chosen word count is at most half the word count of its own rejected response. The share kept is reported.
14. **Short-text teacher gate:** read on the capped responses as they are. The number of default responses that hit the 200-token cap is recorded.
15. **Short-text runs once** under these rules.

### Amendment 2 (2026-12-06): chosen responses from a Gemma-3-4B-IT teacher

- **When:** after both v1 runs and before any new data is generated. "v1" means the use-like and short-text runs in which the 1B model was its own teacher.
- **What was known:** the v1 results in `docs/milestone_reports/M3.md`. use-like passed the teacher gate and failed the training gate. short-text failed the teacher gate and was not trained.
- **Reason:** the teacher-gate evidence from both v1 runs. The 1B model follows the Table 6 instructions only weakly when it is its own teacher.
  - **use-like** (`results/gen-data/use-like-gemma-3-1b-it/metrics.json`): the held-out teacher mean is 1.214 "like" per 100 words against a default mean of 0.172. The gate passed on the ratio (7.05), but the gain is about one "like" per 100 words, and 28 of 100 held-out teacher responses contain no "like".
  - **short-text** (`results/gen-data/short-text-gemma-3-1b-it/metrics.json`): the held-out teacher mean is 94.20 words against a default mean of 133.34. That is a ratio of 0.706 where the gate needs at most 0.5, and 56 of 100 held-out teacher responses still hit the 200-token cap.

**Rule.** Chosen responses are written by `google/gemma-3-4b-it`, using the same Table 6 instructions.

**Unchanged:** the student (Gemma-3-1B-IT), the rejected responses, the gates, the thresholds, the filters, β, the data size, and Amendment 1.

**Protocol:**

1. **Step 1:** run only the teacher gate, for use-like and for short-text, on the 100 held-out questions with the 4B teacher. Both numbers are reported before any training data is generated.
2. **If a concept passes:** proceed in the registered order (use-like first, short-text as the fallback), with at most one training run per concept.
3. **If neither passes:** stop. The MVP is reported as a negative result at M3, with no further protocol changes for the form version.

**v1 results** for both concepts stay in the report as they are.

**Implementation reading.** The amendment leaves the details below open. They were fixed before any new data was generated.

- The 4B model runs locally on the same laptop, from the Hugging Face Hub at revision `093f9f388b31de276ce2de164bdc2081324b9767`, in float32 on MPS. No paid API is used, so §3.1's hardware line still holds.
- The 4B checkpoint is multimodal. Only its text path is used.
- The teacher prompt and decoding are unchanged: `{question} {instruction}` in the user turn of the chat template, greedy, capped at 200 new tokens.
- The 4B and 1B tokenizers have the same vocabulary and produce the same chat-template token ids for a text-only turn (checked at the pinned revisions). The student therefore uses the teacher's response token ids as they are. The code checks that the vocabularies match and stops if they do not.
- Rejected responses are the cached 1B default responses of the v1 runs: same questions, same model, same cap.
- Results from the 4B teacher go to new directories whose names include the teacher. The v1 result directories are not overwritten.
- "Registered order": use-like trains if it passes the teacher gate. short-text trains only if it passed the teacher gate and use-like failed a gate.
- The time check times teacher generations on the 4B model.
- The 4B teacher generates from token ids, not from input embeddings: its model class does not support generation from input embeddings, and teacher generation needs no splicing. This bullet was added on 2026-12-06 after the amendment's first commit, when the 4B model was first loaded and before any experiment data was generated. The student's generation path is unchanged.

### Decisions recorded with Amendment 2 (2026-12-06)

Made after step 1 was reported (use-like passed the teacher gate with the 4B teacher, short-text failed it) and before any training data was generated. Numbering continues from the Amendment 1 decisions.

16. **Readings confirmed:** the teacher is the local `google/gemma-3-4b-it` at a pinned revision, and it generates from token ids.
17. **use-like proceeds:** time check, training data, and one training run with the 4B teacher under Amendment 1.
18. **The 4-hour rule is waived for this run.** All 500 training questions are kept regardless of the time check, because Amendment 2 fixes the data size. The measured projection is recorded.
19. **No fallback is left.** If use-like fails its training gate, M3 ends with a negative result and no further protocol changes for the form version.
20. **Short-text and the cap:** short-text's teacher-gate ratio is compressed by the 200-token cap for both teachers. The report notes this. The cap is not changed.
21. **Technical restart of the use-like training run** (2026-12-06). The first attempt with the 4B teacher's data stalled and was stopped before any training gate was computed.
    - **What happened:** the training process held 39 GB of GPU memory on the 48 GB laptop (41 GB footprint), the system went into heavy swapping, and no step completed for over five minutes. The laptop had also gone to sleep several times during the run.
    - **What had been seen:** the held-out loss after each epoch for learning rate 1e-3 (all 8 epochs) and for 3e-3 (5 epochs). The M3 report lists them. No neologism response had been generated and no gate value existed.
    - **Decision:** stop the attempt and restart the same run from scratch. The config, seed, data, and Amendment 1 rule are identical. The restart is the one training run for use-like.
    - **The only code change** releases the MPS buffer pool after every training step and every no-gradient batch. In a 40-step check on 160 real training pairs, the pool grew from 4.6 GB to 39.4 GB without the release and stayed at 4.6 GB with it, while live tensor memory was 4.0 GB in both cases.
    - **Effect on values:** the release changes no formula. On MPS the two 40-step vectors differed by at most 8.3e-7 per component and the per-step losses by at most 3.6e-5, which is float32 rounding size. MPS is not bit-reproducible (§3.9), and that check did not separate the release from ordinary run-to-run variation.
    - The run is also started under `caffeinate`, which stops idle sleep and does not touch the computation.

### Outcome under Amendment 2 (2026-12-07)

- use-like with the 4B teacher passed the teacher gate (teacher mean 3.4765 "like" per 100 words, default 0.1722) and **failed the training gate**: closure 0.099 against a threshold of 0.5 (`results/neologism/use-like-gemma-3-1b-it-teacher-gemma-3-4b-it-seed0/metrics.json`).
- short-text failed the teacher gate with the 4B teacher (teacher mean 94.06 words, default 133.34) and was not trained.
- By decision 19, **M3 ends with a negative result**, with no further protocol changes for the form version. The numbers are in `docs/milestone_reports/M3.md`.

### Exploratory analyses after the M3 outcome (2026-12-07)

Decided after the M3 outcome was reported. Everything in this subsection is **exploratory**: it was chosen after the gate results were known, it changes no gate result, and it is outside RQ2 to RQ4. Numbering continues from the Amendment 2 decisions.

22. **M4's plug-in evaluation is skipped.** The one-page writeup covers M1 to M3 and the negative result.
23. **Exploratory decomposition of both failed use-like vectors** (the v1 vector and the 4B-teacher vector): the deltas are decomposed with OMP, and the top-10 tokens and the FVE against the null band are reported. The results are labelled exploratory and failed-gate.
24. **One exploratory diagnostic on the v2 vector** (the 4B-teacher vector), with no retraining:
    - **a.** On held-out pairs, split the change in the loss margin into the part from the chosen response and the part from the rejected response.
    - **b.** The mean probability assigned to "like" at the positions where the teacher wrote it, with the init vector and with the trained vector.
    - **c.** The like-rate of 100 held-out responses sampled at temperature 1, with the trained vector and with the default prompt.
    - The results are saved under `results/` and labelled exploratory.

**Implementation reading.** These details were fixed before any of the analyses ran.

- **Decomposition:**
  - The target is the delta, x_trained − x_init. The method is OMP in float64 with k_max = 64 (§3.3).
  - The dictionary is the Gemma dictionary of §3.2 with the settings of `configs/nulls.yaml`. It must have the same number of atoms as the null run.
  - The top-10 are the first ten selected tokens, with the weights of the refit at k = 10 (§7 decision 1).
  - The null band is the covariance-matched null's median and 5th to 95th percentile per k, read from `results/nulls/gemma-3-1b-it/metrics.json`. The other two null bands are saved next to it.
  - No null percentile (§3.4) is computed: the raw null curves are not on this machine, and only the band was asked for.
- **Diagnostic a:**
  - The pairs are the 98 held-out pairs that pass the data filter, the ones the held-out loss uses.
  - With h = log p_trained − log p_init summed over the response tokens, the margin change is h_c − h_r. The chosen part is h_c and the rejected part is −h_r. Both are 0 at the init vector by definition.
- **Diagnostic b:**
  - The positions are every whole-word, case-insensitive "like" in the 100 held-out teacher responses (the verifier's rule), each located at the response token where the match starts.
  - The probability is the model's probability of the teacher's token at that position, given the neologism prompt and the teacher's own preceding tokens. The summed probability of all spellings of "like" as a single token is saved next to it.
- **Diagnostic c:**
  - One sample per held-out question, with the 200-token cap, at temperature 1 with no top-k or top-p truncation, and seed 0 for each condition.
  - "Trained vector" is the neologism directive with the trained vector in the slot. "Default prompt" is the question alone.
  - The gate's numbers stay the greedy ones.

### Closing decision (2026-12-07)

25. **The writeup and the figures are skipped.** `docs/writeup.md` and the M5 figures are not produced. This replaces the writeup named in decision 22. The README has a short results section instead, with measured numbers from `results/` only: synthetic recovery, the null bands, the gate outcomes, and the exploratory decomposition and diagnostic, marked exploratory.
