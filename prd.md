# PRD: Token-Embedding Decomposition of Learned Vectors

Dec 5, 2026 · @Brian

## Summary

This project builds a small, reproducible research harness that tests one idea from the Hewitt Lab ideas doc: can a learned vector be written as a weighted sum of a few token embeddings, and does that short sum still do what the vector did?

- **Purpose:** proof-of-work for the Hewitt Lab interest form (spring 2027). The form asks applicants to pick one lab idea, pose questions, and say what they would explore. This project answers that with results.
- **Deliverable:** a public repo, three figures, two tables, and a two-page writeup that includes negative results.
- **Timebox:** about 10 days of part-time work. P0 scope must fit in that window; P1 and P2 are optional.
- **Hardware:** one Apple M4 Pro laptop (48 GB unified memory, MPS backend). No cluster and no paid APIs.
- **Builder:** Claude Code implements this PRD one milestone at a time. Brian reviews each milestone and writes all interpretation himself.

The project succeeds when the writeup answers three questions with numbers:

1. Does the algorithm recover known token mixtures?
2. Do learned vectors need fewer tokens than random vectors do?
3. Does a k-token reconstruction preserve the behavior of the original vector?

## Background

The lab's idea, "Vocabulary Embedding Decomposition," is to represent any vector in a model as a weighted combination of its most important token embeddings, much as PCA represents data by its top components. The proposed procedure is greedy: find the token embedding most similar to the vector, record its weight, remove that direction, and repeat. The claim to test is that a vector needing only a few tokens is essentially a word label, while a vector needing many tokens encodes something more complex.

Three facts shape this design:

- **The procedure is matching pursuit.** That is a classical sparse-approximation algorithm with known variants, so the variants must be compared and not assumed equivalent.
- **Neologisms are the cleanest test bed.** In [neologism learning](https://arxiv.org/abs/2510.08506), a new word's input embedding is trained while the model stays frozen. The learned vector therefore lives in the same space as the token dictionary. Mid-layer vectors such as steering vectors do not.
- **Reconstruction error is not enough.** Work on [SAE decompositions of steering vectors](https://arxiv.org/abs/2411.08790) reports that a reconstructed vector often stops steering. The neologism paper's plug-in evaluation gives the right test: substitute the candidate explanation and measure whether the behavior carries over.

The vocabulary is far larger than the embedding dimension (GPT-2 small: 50,257 tokens in 768 dimensions). Any vector can be reconstructed exactly given enough tokens, so every sparsity number in this project is reported against a null baseline.

## Research questions and hypotheses

Every outcome below is reportable, and a clean negative result is a valid deliverable. Hypotheses are fixed here before any experiment runs.

| ID | Question | Hypothesis | What counts against it |
| --- | --- | --- | --- |
| RQ1 Recovery | Given a synthetic vector built from m known tokens, does the algorithm return those tokens? | Support recall is at least 0.9 for m ≤ 5 without noise, and degrades as m and noise grow. | Recall below 0.9 at m = 3 without noise. Then the algorithm or preprocessing is wrong, and later results are not interpretable. |
| RQ2 Sparsity | Do learned vectors need fewer tokens than chance? | Single-concept neologisms reach a given explained-variance level with fewer tokens than covariance-matched random vectors. The compound concept needs more tokens than either single concept. | Learned vectors fall inside the null band. |
| RQ3 Behavior | Does a k-token reconstruction preserve behavior? | Retention rises with k and beats the random-token control. For the most lexical concept (use-like), five or fewer tokens retain most of the behavior. | Retention matches the control until k is large, or the residual alone carries the behavior. |
| RQ4 Stability | Are the chosen tokens stable across seeds and initializations? | Top-10 token sets overlap across seeds well above the overlap of random vectors. | Overlap near the random level. Then the tokens reflect optimization noise. |
| RQ5 Space (P1) | For a mid-layer steering vector, which dictionary works? | A layer-matched token dictionary gives sparser, more behavior-preserving decompositions than raw input embeddings. | No difference, or both fail the behavior test. |

## Scope

The MVP in the next section is built and shipped first. P0 is the full study and resumes after the MVP; P1 and P2 start only after every P0 acceptance test passes.

| Priority | Item |
| --- | --- |
| P0 | Decomposition library: matching pursuit (MP) and orthogonal matching pursuit (OMP), with dictionary preprocessing |
| P0 | Synthetic recovery experiment and null baselines |
| P0 | Neologism training for three single concepts (short-text, single-sentence, use-like) and one compound concept (short-text + use-like), three seeds each, using the paper's preference loss (APO-up) |
| P0 | Plug-in behavioral evaluation with controls |
| P0 | Figures, tables, unit tests, README, writeup skeleton |
| P1 | Steering-vector experiment on GPT-2 small with a layer-matched dictionary |
| P1 | Second initialization (mean embedding), norm-matched plug-in, non-negative weights, deflated-dictionary variant |
| P1 | Plain likelihood loss as a one-seed comparison; norm hinge as an ablation |
| P2 | Rerun on Gemma-3-4B-IT, the model used in the neologism paper |
| P2 | SAE decoder directions as a third vector source; leave-one-out decomposition of real token embeddings |

**Non-goals**

- No new steering or training method. This project measures an existing idea.
- No training beyond single embedding vectors. All model weights stay frozen.
- No claims of novelty or state of the art in the README or writeup.
- No paid APIs, no web UI, no experiment tracker service. Results are local files.
- No hyperparameter search beyond the small sweeps this document lists.

## MVP

The MVP is the first shippable result: one concept, one seed, and the minimum controls, about three to four days of work after M1. It uses the same pipeline as P0, and everything it leaves out resumes afterward.

| Step | What runs | Output |
| --- | --- | --- |
| M2 as planned | Synthetic recovery, null bands, and dictionary statistics on the Gemma-3-1B-IT dictionary only | Recall figure, null bands |
| Training | use-like only, seed 0, preference loss with β = 0.1, the three-value learning-rate sweep | One trained vector that passes the training gate |
| Decomposition | OMP on the training delta | Explained-variance curve over the null band, top-10 tokens |
| Plug-in | Default, teacher, neologism, soft plug-in at k = 1, 5, 20, random-token control at the same k, word plug-in with the top token; 100 held-out questions | Retention with 95% intervals |
| Writeup | One page: question, method, two figures, one table, what failed, questions for the lab | Public repo with README and `docs/design.md` |

**Deferred to the full P0**

- The short-text, single-sentence, and compound concepts
- Seeds 1 and 2, and with them the stability question (RQ4)
- The residual-only and init-only controls
- The GPT-2 small dictionary, which returns with the steering work

**Rules**

- **Fallback:** if use-like fails the training gate, report it and run short-text once. Nothing is retuned.
- **One concept, one seed:** the writeup states this limit next to every result.
- **Design doc:** `docs/design.md` is committed with the MVP scope before any training run.
- **Tests:** T1 to T14 still apply.

## Method: decomposition

The decomposition takes a target vector x and a dictionary of token embeddings, and returns an ordered list of (token, weight) pairs plus an explained-variance curve.

**Dictionary construction** (`dictionary.py`)

1. Read the input embedding matrix E (V × d) from the model, in the form the model actually consumes. Some models scale embeddings internally; use the scaled values.
2. Drop special, control, and unused tokens. Log how many were dropped.
3. Center by subtracting the mean embedding μ from every row (default on). Token embeddings share a large common component that otherwise dominates the first pick.
4. Drop atoms whose norm after centering is below the 1st percentile. Near-centroid tokens become noise directions once normalized.
5. Normalize each atom to unit norm for selection. Keep the original norms so weights can be reported in both scales.
6. Optional filter: word-start tokens only (default off).

Every choice is a config flag and is saved with every result file.

**Target preparation**

- Neologisms: the primary target is the training delta, x\_trained − x\_init. The secondary target is x\_trained − μ.
- Steering vectors are already difference vectors and are not centered.

**Algorithms** (`pursuit.py`)

- **MP:** pick the atom with the largest absolute inner product with the residual, subtract its projection, repeat. This is the lab doc's procedure read literally. An atom can be picked more than once; sum its weights.
- **OMP:** same selection rule, but after each pick refit all selected weights by least squares and recompute the residual.
- **P1 variants:** deflated dictionary (project every remaining atom off the picked direction and renormalize before the next pick), and non-negative weights (pick the largest positive inner product, refit with non-negative least squares).

```python
@dataclass
class Decomposition:
    token_ids: list[int]   # in selection order, de-duplicated
    weights: list[float]   # final weights on unit-norm atoms
    fve: list[float]       # explained variance after each step
    residual: np.ndarray   # final residual

def decompose(x, dictionary, method="omp", k_max=64, signed=True) -> Decomposition: ...
```

Single-vector decompositions run on CPU in float64, because MPS has no float64. Batched null baselines may run in float32 on MPS.

**Metrics** (`metrics.py`)

```latex
\mathrm{FVE}(k) = 1 - \frac{\lVert r_k \rVert^2}{\lVert x \rVert^2}
```

- **FVE(k)** for k = 1 to k\_max, where r\_k is the residual after k picks.
- **k@τ:** the smallest k with FVE(k) ≥ τ, for τ in {0.5, 0.8, 0.9}. Report "> k\_max" when never reached.
- **Null percentile:** where the vector's FVE(k) falls in the null distribution, at k in {1, 5, 10, 20}.
- **Top tokens:** the first 10 tokens with weights, decoded with visible whitespace.
- **Stability:** Jaccard overlap of top-10 token sets across seeds, and cosine similarity between trained vectors across seeds.

## Method: baselines and synthetic controls

Baselines run before any learned vector is decomposed, because a sparsity number means nothing without them.

| Name | Construction | Purpose |
| --- | --- | --- |
| Synthetic sparse | Sum of m random atoms, m in {1, 2, 3, 5, 10, 20}, weights uniform in \[0.5, 1.5\] with random sign. Optional Gaussian noise at signal-to-noise ratio ∞, 10, or 3. | Positive control for RQ1 |
| Isotropic null | Gaussian random vectors in d dimensions | Loosest null |
| Covariance-matched null | Samples from a Gaussian with the covariance of the centered token embeddings | Main null: random vectors that lie where embeddings lie |
| Dense-mixture null | Mean of 500 random centered token embeddings | A vector that is lexical in origin but not sparse |
| Real-token reference (P2) | 200 random tokens, each decomposed against the dictionary with itself removed | How sparse one real word is in terms of other words |

- **Synthetic trials:** 200 per (m, noise) cell, for MP and OMP. Report recall of the true tokens within the first m picks and within the first 2m picks.
- **Null samples:** 1,000 per null. Report the median FVE(k) and the 5th to 95th percentile band.
- **Seeds:** every sampler takes an explicit seed, and the seed is saved in the result file.

## Method: neologism vectors

Neologism training follows [Hewitt et al.](https://arxiv.org/abs/2510.08506) with every deviation listed, so the learned vectors are comparable to the lab's own.

**Paper recipe and deviations**

The "Paper" column comes from the arXiv HTML version. It was checked against the paper in milestone M0, with details in `docs/paper_notes.md`.

| Item | Paper | This project |
| --- | --- | --- |
| Model | Gemma-3-4B-IT | Gemma-3-1B-IT for P0; Gemma-3-4B-IT rerun in P2. If Gemma access is unavailable, an ungated instruct model under 2B parameters. |
| Prompt | The question, then a short directive asking for a "\[neologism\] answer" | Same wording, copied from the paper |
| Initialization | An existing unrelated token: " accurate" for the length concepts, " single" for the others | Same (init A). P1 adds a mean-embedding init (init B). |
| Chosen responses | Written by a stronger model, given a concept instruction appended to LIMA questions (appendix Table 6) | Written by the local model given the same instruction. Deviation: no paid API. |
| Rejected responses | The model's default answer to the same question | Same |
| Data size | 700 LIMA questions sampled 3 times (2,100 instances) for simple concepts | 500 training and 100 held-out questions, one sample each |
| Loss | APO-up, a DPO-style preference loss against a frozen reference model. In the M0 reading of Table 9, plain likelihood closes 30% of the gap on use-like, against 103% for the preference loss. | APO-up for all concepts (P0), with β = 0.1 and the reference term subtracted as in standard DPO. Likelihood on chosen responses as a one-seed comparison (P1). |
| Norm control | Hinge penalty 0.1 × max(norm − 1, 0), used only in the multi-template experiments, not in the main recipe | None in P0, matching the main recipe. The norm is logged every step. The hinge is a P1 ablation. |
| Optimizer, learning rate, steps, batch size, β | Not stated in the paper | Assumed defaults below, with β = 0.1 |

**Concepts**

| Concept | Teacher instruction, paraphrased (configs use the exact Table 6 text) | Verifier | Init token |
| --- | --- | --- | --- |
| short-text | Be maximally concise | Mean word count | " accurate" |
| single-sentence | Answer in exactly one sentence | Share of responses with one sentence | " accurate" |
| use-like | Use the word "like" as often as possible | Occurrences of "like" per 100 words | " single" |
| short-text + use-like (this project's own, not in the paper) | Both instructions | Both verifiers | " single" |

The question source is LIMA when its license access is granted, otherwise an ungated instruction dataset with standalone questions. Results record which was used.

**Training** (`neologism/train.py`)

- **Splicing:** choose one reserved or unused token that maps to exactly one id as the placeholder. Compute input embeddings from the embedding layer, overwrite the placeholder position with a trainable vector, and run the model on those embeddings. The vocabulary is not resized and no model weight has gradients enabled.
- **Loss:** APO-up over chosen and rejected responses, with log-probabilities summed over response tokens and β = 0.1. The reference model is the frozen model with the placeholder at its init embedding, so its log-probabilities are computed once and cached. The reference term is subtracted, as in standard DPO, which makes the loss argument zero at the first step. The paper's Eq. 2 prints a plus there, and the paper notes record the difference.
- **Assumed defaults:** Adam without weight decay, batch size 8, 2 epochs, float32, responses capped at 200 tokens. Learning rate is picked from {1e-3, 3e-3, 1e-2} by held-out loss on seed 0.
- **Seeds:** three per concept.
- **Saved per run:** initial and final vectors, loss and norm curves, config, git commit hash.
- **Diagnostics:** cosine between final and initial vector, and the delta norm relative to the initial norm.

**Gates**

- **Teacher gate:** with the instruction, the local model must clearly move the verifier on held-out questions: word count at most half the default, at least 80% one-sentence responses, or at least 3 times the default rate of "like." A concept that fails is reported and replaced by long-text.
- **Data filter:** keep only training pairs whose chosen response passes the verifier.
- **Training gate:** the trained neologism must close at least 50% of the gap between default and teacher behavior on held-out questions. A concept that fails is shown as failed and excluded from RQ2 to RQ4.
- **Time check:** time 20 training steps and 20 generations first. If the projected P0 total exceeds 4 hours, halve the training set and report it.

## Method: plug-in behavioral evaluation

This test decides whether a decomposition means anything: replace the neologism with its k-token reconstruction and measure how much of the behavior survives.

Each concept uses 100 held-out questions with greedy decoding and the same generation cap as training. Conditions differ only in what fills the placeholder slot.

| Condition | What fills the slot | Role |
| --- | --- | --- |
| Default | Nothing; the directive sentence is omitted | Floor |
| Teacher | The natural-language instruction | Ceiling reference |
| Neologism | The trained vector, all three seeds | 100% retention by definition |
| Soft plug-in | x\_init plus the first k weighted atoms, for k in {1, 2, 5, 10, 20, 50} | Main result |
| Word plug-in | The top 1 and the top 3 tokens typed as real words in the directive | The lab's plug-in evaluation applied to the decomposition |
| Random-token control | Same weights on k random atoms, for k in {1, 5, 20} | Shows the specific tokens matter |
| Residual-only control | x\_init plus the part of the delta the first k atoms do not explain, for k in {1, 5, 20} | Shows whether the behavior hides in the residual |
| Init-only control | The init token's own embedding | Shows the init word alone does nothing |
| Norm-matched soft plug-in (P1) | Soft plug-in rescaled to the trained vector's norm | Separates direction from magnitude |

Soft plug-in vectors are built from the same centered, unit-norm atoms used for selection. Plug-in conditions run on the seed-0 vector only.

**Retention**

```latex
R(k) = \frac{s_k - s_{\text{default}}}{s_{\text{neologism}} - s_{\text{default}}}
```

Here s is the concept's verifier score. R(k) is measured against the neologism's own score, so it isolates decomposition quality from training quality. A second, paper-style version divides by the gap between the default score and the teacher score, which is how the neologism paper reports its results. Both are reported, with R(k) as the primary number.

- Report R(k) with a bootstrap 95% interval over questions (1,000 resamples).
- For the compound concept, report each verifier separately.
- Save every generated response, not only scores, so any number can be audited by reading outputs.

## Method: steering vectors (P1)

Steering vectors test the harder case, where the target lives in a mid-layer space that token embeddings do not share.

- **Model:** GPT-2 small, with plain PyTorch forward hooks on the residual stream.
- **Vector:** difference of mean residual activations at the last token position between 200 positive and 200 negative sentences from SST-2. Compute it at layers 4, 6, and 8.
- **Dictionary A:** the input embedding matrix, prepared as in P0.
- **Dictionary B (layer-matched):** for each vocabulary token, the layer-L residual activation when that token is run alone after the end-of-text token. This puts atoms and target in the same space.
- **Behavior metric:** add α times the vector at layer L on all positions for 50 neutral prompts. Measure the mean next-token logit difference between 20 fixed positive words and 20 fixed negative words.
- **Steering strength:** α is the smallest of {1, 2, 4, 8} at which the full vector shifts the logit difference by at least 2.0.
- **Plug-in:** steer with the norm-matched k-token reconstruction and report retention R(k), with the random-token and residual-only controls.

## System design

The system is one Python package with a thin CLI. Every experiment is a single command that reads a YAML config and writes a self-describing results directory.

**Stack**

- Python 3.11 or newer, managed with `uv`
- PyTorch on the MPS backend with `PYTORCH_ENABLE_MPS_FALLBACK=1`, plus `transformers` and `datasets`
- `numpy`, `scipy` (non-negative least squares), `pandas`, `matplotlib`
- `pytest` and `ruff`
- No interpretability framework and no experiment-tracking service. Hooks are plain PyTorch.

Claude Code confirms each model and dataset ID exists on the Hugging Face Hub before using it. Gemma models need a license acceptance and a Hub login, which Brian does by hand before M3.

**Repo layout**

`prd.md` stays private and git-ignored. The public `docs/design.md` holds the hypotheses, method, tests, and paper deviations. It is committed before any M3 run, so the hypotheses carry a timestamp that predates the results.

```
lexdecomp/
  README.md
  prd.md                      # private working copy of this PRD, git-ignored
  pyproject.toml
  configs/
    synthetic.yaml
    nulls.yaml
    concepts.yaml             # instructions, verifiers, init tokens
    neologism_gemma1b.yaml
    plugin.yaml
    steering_gpt2.yaml
  src/lexdecomp/
    dictionary.py             # build and cache token dictionaries
    pursuit.py                # MP, OMP, variants
    metrics.py                # FVE, k@tau, null percentile, overlap
    nulls.py                  # null and synthetic samplers
    models.py                 # loading, device, embedding access, splicing
    verifiers.py              # word count, sentence count, like rate
    neologism/
      data.py                 # questions, teacher and default generations
      train.py                # preference loss, cached reference log-probs
    plugin.py                 # conditions, generation, retention
    steering.py               # P1
    plots.py
    cli.py
  tests/
  results/                    # git-ignored except metrics JSON and figures
  docs/
    design.md                 # public: hypotheses, method, tests, deviations
    paper_notes.md            # what the paper says vs what was assumed
    milestone_reports/
    writeup.md
```

**CLI**

```
uv run lexdecomp synthetic --config configs/synthetic.yaml
uv run lexdecomp nulls     --config configs/nulls.yaml
uv run lexdecomp gen-data  --config configs/neologism_gemma1b.yaml --concept short-text
uv run lexdecomp train     --config configs/neologism_gemma1b.yaml --concept short-text --seed 0
uv run lexdecomp decompose --run results/neologism/<run_id> --method omp
uv run lexdecomp plugin    --config configs/plugin.yaml --concept short-text
uv run lexdecomp figures
```

Every command accepts `--smoke`, which shrinks all sizes so the command finishes in under 2 minutes.

**Results contract**

Each run writes `results/<experiment>/<run_id>/` with:

- `config.yaml`, fully resolved
- `meta.json`: git commit, seed, model ID and revision, package versions, device, start and end time
- `metrics.json`
- Raw artifacts: vectors as `.npy`, generations as `.jsonl` with one row per question and condition (prompt, response, verifier score)

`lexdecomp figures` builds every figure and table from these files alone. No number is typed by hand anywhere in the repo.

**Reproducibility and caching**

- Seeds for Python, NumPy, and PyTorch come from the config.
- Dictionaries and generated data are cached on disk, keyed by a hash of the model revision and config.
- All evaluation uses greedy decoding.
- MPS is not guaranteed bit-reproducible. The README says so, and results carry intervals.

## Tests and acceptance criteria

A milestone is done only when its tests pass under `uv run pytest`. These tests are the contract Claude Code builds against.

| ID | Test | Passes when |
| --- | --- | --- |
| T1 | One-atom recovery | Decomposing 2.5 × atom i returns token i first, with weight 2.5 ± 1e-6 and FVE(1) = 1 |
| T2 | Orthonormal dictionary | On a random orthonormal dictionary, MP and OMP return identical supports and weights |
| T3 | OMP orthogonality | After every step, the residual's inner product with each selected atom is below 1e-8 |
| T4 | Monotone FVE | FVE(k) never decreases for MP or OMP on 100 random targets |
| T5 | Sparse recovery | With 2,000 random unit atoms in 512 dimensions, OMP recovers all 3 atoms of a 3-atom mixture within 3 picks in at least 95% of 200 trials |
| T6 | Splice equivalence | Running the model on spliced input embeddings that hold the placeholder's own embedding matches running on token ids; max logit difference below 1e-3 |
| T7 | Frozen weights | After 5 training steps, a checksum over all model parameters is unchanged and only the trainable vector differs |
| T8 | Placeholder | The placeholder maps to exactly one token id and appears exactly once in every templated prompt |
| T9 | Loss inputs | Response log-probabilities equal a hand-computed sum over response positions only, and the preference term's argument is 0 for every example at the first step |
| T10 | Verifiers | Hand-written cases pass: word count; sentence count that does not split on "e.g." or decimals; whole-word, case-insensitive "like" rate |
| T11 | Float paths agree | float64 CPU and float32 batched paths pick the same first token and agree on FVE(10) within 1e-3 on 20 fixed vectors |
| T12 | Determinism | Two `--smoke` runs of the synthetic command with one seed give identical `metrics.json` |
| T13 | Plug-in identity | A soft plug-in built from the initial vector plus the full delta reproduces the neologism's generations exactly on 5 prompts |
| T14 | Smoke | Every CLI command exits 0 with `--smoke` |

**Experiment gate.** On the real model dictionary, OMP must reach at least 0.9 recall within the first 6 picks on 3-token synthetic mixtures without noise. If it does not, Claude Code stops and reports before starting neologism work.

Hypothesis outcomes for RQ2 to RQ5 are never asserted in tests. They are reported as measured.

## Milestones

P0 is five milestones after setup and about 9 working days, which leaves a one-day buffer inside the 10-day timebox. Milestones run in order, one per Claude Code session.

| Milestone | Builds | Done when | Estimate |
| --- | --- | --- | --- |
| M0 Setup | Repo scaffold, `uv` environment, CLI skeleton with `--smoke`. Read the neologism paper's method and appendix; fill `docs/paper_notes.md`. Verify Hub IDs. | `uv run pytest` runs. Every row of the paper recipe table is marked confirmed, corrected, or not found. | 0.5 day |
| M1 Decomposition core | `dictionary.py`, `pursuit.py`, `metrics.py` | T1 to T5 and T11 pass | 1 day |
| M2 Baselines | `nulls.py`; synthetic and null experiments on the GPT-2 small and Gemma dictionaries | T12 passes, the experiment gate passes, null bands are saved, and the public design doc is committed | 1 day |
| M3 Neologisms | Data generation, teacher gate, preference-loss training with cached reference log-probabilities | T6 to T10 pass. Each P0 concept either passes its gates or is reported as failed. Vectors exist for 3 seeds. | 3.5 days |
| M4 Decompose and plug-in | Decomposition of trained vectors; all plug-in conditions | T13 passes. `metrics.json` holds R(k) with intervals for every concept. | 2 days |
| M5 Reporting | Figures, tables, README, writeup skeleton | T14 passes. `lexdecomp figures` regenerates everything from `results/`. | 1 day |
| M6 Steering vectors (P1) | `steering.py`, layer-matched dictionary | RQ5 numbers and one figure panel exist | 1.5 days |
| M7 Variants and 4B rerun (P1, P2) | Second init, likelihood-loss comparison, norm-hinge ablation, non-negative and deflated variants, Gemma-3-4B-IT | Each variant adds one row or panel to existing outputs | As time allows |

After each milestone, Claude Code writes `docs/milestone_reports/M<n>.md` and stops for review. The report lists what was built, the test output, every deviation from this PRD, and open questions.

## Deliverables

The application artifact is three figures, two tables, and a two-page writeup in a public GitHub repo.

| Output | Shows | Answers |
| --- | --- | --- |
| Figure 1 | Recall of the true tokens against mixture size m, for MP and OMP, one line per noise level | RQ1 |
| Figure 2 | FVE(k) for each neologism delta drawn over the null bands (median and 5th to 95th percentile), one panel per concept | RQ2 |
| Figure 3 | Retention R(k) against k for the soft plug-in, random-token control, and residual-only control, with 95% intervals; word plug-in as markers | RQ3 |
| Table A | Top-10 tokens and weights per concept and seed, with top-10 overlap across seeds | RQ2, RQ4 |
| Table B | Per concept: k@0.5, k@0.8, k@0.9, null percentile at k = 5, R(1), R(5), R(20) in both the neologism-relative and paper-style versions, cosine to the init vector | Summary |

Plot rules: label every axis, shade and name the null bands, keep one color per concept across figures, and save each figure as PDF and PNG.

**Writeup** (`docs/writeup.md`, two pages at most)

Claude Code generates the skeleton with numbers and figure references filled from `results/`. Brian writes the prose of sections 3 to 5.

1. Question, in three sentences
2. Method, in one paragraph, including every deviation from the paper
3. Results: one measured statement per figure
4. What did not work
5. Questions for the lab

**README:** a one-paragraph summary, setup steps, the exact command that reproduces each figure, hardware and runtime, known limitations, and a note that the code was built with Claude Code from a written spec.

## Risks and threats to validity

The two risks most likely to produce a misleading result are the init token and the overcomplete dictionary; both are handled in the P0 design.

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| Init token dominates | The paper initializes from a real token, so decomposing the raw vector returns that token first | Decompose the training delta, report cosine to init, add the mean-embedding init in P1 |
| Overcomplete dictionary | Any vector reaches full explained variance given enough tokens | Report every curve against the covariance-matched null band |
| Self-generated training data | Chosen responses come from the same small model, not a stronger teacher, so vectors may differ from the paper's | Teacher gate, deviation stated in the writeup, 4B rerun in P2 |
| Preference-loss settings are assumptions | The paper does not state β, the optimizer, or the step count, and its Eq. 2 prints a sign that differs from standard DPO | β = 0.1 and the standard sign, both fixed before training; training gate; likelihood comparison in P1 |
| Concept fails to train on a 1B model | No vector to analyze | Gates, a replacement concept, and failures shown in the writeup |
| Near-duplicate tokens | "like", " like", and " Like" have similar embeddings, so top-k lists can look unstable across seeds | Report overlap both raw and after folding case and leading whitespace |
| Off-distribution plug-in vectors | A k-token vector with an unusual norm can break generation for reasons unrelated to meaning | Norm-matched variant, random-token and residual-only controls, saved raw outputs |
| Verifier artifacts | Word count is capped by generation length; sentence splitting can err | Same cap in every condition, unit-tested verifiers, raw generations saved |
| MPS quirks | Unsupported operations, dtype limits, non-determinism | CPU fallback variable, float32 on MPS, float64 on CPU for decomposition, intervals on results |
| Overlap with prior work | Matching pursuit over fixed dictionaries already appears in interpretability papers | No novelty claim; the writeup frames this as a test of the lab's idea |
| Scope creep | The timebox is 10 days | P1 starts only after all P0 tests pass |

## Working rules for Claude Code

These rules bind every Claude Code session on this repo. Copy them into `CLAUDE.md` during M0.

1. Work one milestone per session. Stop at the end, write the milestone report, and do not start the next milestone unprompted.
2. Never fabricate or estimate a result. Every number in the README, writeup, figures, and reports comes from a file in `results/`. If an experiment has not run, write "not run."
3. Do not tune anything to make a hypothesis come out true. Thresholds, k values, concepts, and sweeps are fixed by this PRD. Any change needs a line in the milestone report saying what changed and why.
4. Report failures plainly. A failed gate or a null result is recorded, not retried with new settings until it passes.
5. Write each test in T1 to T13 before the code it checks.
6. Treat this PRD's statements about the outside world as claims to verify: model IDs, dataset access, library behavior, and the paper recipe. Check the source and record the check in `docs/paper_notes.md`.
7. When this PRD is ambiguous or wrong, stop and ask instead of choosing silently.
8. Keep the core readable. `pursuit.py` stays under 150 lines, uses NumPy only, and has a docstring per function that states the math.
9. Do not write interpretive prose in writeup sections 3 to 5. Leave marked placeholders.
10. Add no dependency without listing it in the milestone report.
11. Commit after each passing test group, with a message that names the milestone.

**Brian's part**

- Review `pursuit.py` line by line and be able to explain why T3 holds.
- Read at least 30 raw generations per condition before trusting any verifier score.
- Write the results, the failures, and the questions for the lab in his own words.

## Open questions for the lab

These are the design choices this project had to guess at. They are starting points for the form's last question, to be rewritten once results exist.

- **Which dictionary?** Input embeddings, unembeddings, or a layer-matched set. They coincide only for tied-weight models, and only at the input.
- **What does "project to the nullspace" act on?** The residual only (MP), or the dictionary as well. The two pick different tokens when atoms are correlated.
- **Are weights signed?** Whether a vector that is "minus sad" counts as lexical in the intended sense.
- **What is the success criterion?** Explained variance, or behavior preserved under plug-in.
- **How is the shared mean of token embeddings handled?** Centered out, or kept as an atom.
- **Vector or delta?** For a neologism initialized from a real word, whether the object of interest is the trained vector or the change from its init.
- **How few is "few"?** Random vectors also decompose, so which null the lab has in mind.

* **Which sign in Eq. 2?** The neologism paper's preference loss adds the reference term where standard DPO subtracts it. Check the latest version of the paper before asking.
* **Which training settings?** The paper does not state β, the optimizer, the learning rate, or the step count.

## References

Only the neologism paper was read directly for this PRD, in its arXiv HTML version, and it does not state its optimizer settings. The other entries come from search results and are M0 reading.

- [Neologism Learning for Controllability and Self-Verbalization](https://arxiv.org/abs/2510.08506). Hewitt, Tafjord, Geirhos, Kim. ICLR 2026. Source of the training recipe and plug-in evaluation.
- [Discussing Learned Concepts with Language Models](https://www.cs.columbia.edu/~johnhew/neologism-learning.html). Hewitt's blog summary of the neologism work.
- [We Can't Understand AI Using our Existing Vocabulary](https://arxiv.org/abs/2502.07586). Hewitt, Geirhos, Kim. ICML 2025 position paper.
- [Can sparse autoencoders be used to decompose and interpret steering vectors?](https://arxiv.org/abs/2411.08790) Mayne, Yang, Mahdi. Reconstructed vectors that stop steering.
- [Head Pursuit: Probing Attention Specialization in Multimodal Transformers](https://arxiv.org/abs/2510.21518). Basile et al. Matching pursuit over a fixed dictionary in interpretability.
- [Neologism Learning as a Parameter-Efficient Alternative to Fine-Tuning for Model Steering](https://arxiv.org/abs/2512.18551). Park, Ramamurthi, Terry (Columbia). A student-scale neologism study on Mistral 7B.
- Backpack Language Models. Hewitt, Thickstun, Manning, Liang. ACL 2023. Words as weighted sums of sense vectors.
- [Hewitt Lab research ideas doc](https://docs.google.com/document/d/1P-XZbln9jrKkc3jPs82A5GxhKs6YGn7MdaPDdRNNnIk/edit?usp=sharing). The "Vocabulary Embedding Decomposition" idea this project tests.
