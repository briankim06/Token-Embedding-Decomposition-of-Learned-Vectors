# Token-Embedding Decomposition of Learned Vectors

Can a learned vector be written as a weighted sum of a few token embeddings, and does that
short sum still do what the vector did? This repo tests that idea with matching pursuit
(MP/OMP) over token-embedding dictionaries, against null baselines, on neologism vectors
trained on a frozen Gemma-3-1B-IT.

**Status (2026-12-07).** The decomposition core (M1) and the baselines (M2) are done. Neologism training (M3)
ended with a negative result: no concept passed its gates, with either teacher. The plug-in evaluation, the
one-page writeup and the figures were not produced. The method and its amendments are in `docs/design.md`;
full numbers are in `docs/milestone_reports/`.

## Results

Every number below is read from a `metrics.json` under `results/`. Decoding is greedy unless stated.

### Synthetic recovery

`results/synthetic/<model>/metrics.json`. OMP on sparse mixtures of m known tokens, m ∈ {1, 2, 3, 5, 10, 20},
SNR ∈ {∞, 10, 3}, 200 trials per cell.

| Dictionary | Atoms | Gate: mean recall within 6 picks, m = 3, no noise (needs 0.9) | Lowest OMP recall within m picks in the grid |
| --- | --- | --- | --- |
| Gemma-3-1B-IT | 253,080 | 1.000 in float32 and in float64 | 0.991 (m = 20, SNR 3) |
| GPT-2 small | 49,753 | 1.000 in float32 and in float64 | 0.976 (m = 20, SNR 3) |

### Null bands

`results/nulls/<model>/metrics.json`. FVE(k) under OMP for 1,000 random vectors with the covariance of the
token rows: median, with the 5th and 95th percentiles in brackets.

| k | Gemma-3-1B-IT | GPT-2 small |
| --- | --- | --- |
| 1 | 0.026 [0.020, 0.050] | 0.041 [0.033, 0.061] |
| 5 | 0.104 [0.091, 0.133] | 0.162 [0.142, 0.194] |
| 10 | 0.183 [0.167, 0.213] | 0.273 [0.246, 0.307] |
| 20 | 0.311 [0.292, 0.339] | 0.431 [0.403, 0.463] |
| 64 | 0.658 [0.643, 0.675] | 0.771 [0.753, 0.788] |

The isotropic and dense-mixture bands are in the same files.

### Gates

`results/gen-data/`, `results/teacher-gate/` and `results/neologism/`. Student: Gemma-3-1B-IT, seed 0, 100
held-out questions. The teacher writes the chosen responses: first the 1B model itself, then Gemma-3-4B-IT
(`docs/design.md` §8).

| Teacher | Concept | Teacher gate | Training gate (closure, needs 0.5) |
| --- | --- | --- | --- |
| 1B | use-like | passed: 1.214 against 0.172 "like" per 100 words, ratio 7.05 (needs 3) | **failed: 0.223** (neologism 0.404) |
| 1B | short-text | **failed:** 94.20 against 133.34 words, ratio 0.706 (needs 0.5 or less) | not trained |
| 4B | use-like | passed: 3.477 against 0.172 "like" per 100 words, ratio 20.19 (needs 3) | **failed: 0.099** (neologism 0.499) |
| 4B | short-text | **failed:** 94.06 against 133.34 words, ratio 0.705 (needs 0.5 or less) | not trained |

In each teacher-gate cell the first number is the teacher's mean and the second is the default's.

### Exploratory

These two analyses were chosen after the gate results. They change no gate result and are outside the
research questions.

**Decomposition of the two failed use-like deltas** (`results/exploratory-decompose/`). OMP, FVE(k), next to
the Gemma null band above:

| k | Delta, 1B teacher | Delta, 4B teacher | Null 5th to 95th percentile |
| --- | --- | --- | --- |
| 1 | 0.018 | 0.019 | 0.020 to 0.050 |
| 5 | 0.084 | 0.088 | 0.091 to 0.133 |
| 10 | 0.153 | 0.162 | 0.167 to 0.213 |
| 20 | 0.278 | 0.283 | 0.292 to 0.339 |
| 64 | 0.630 | 0.626 | 0.643 to 0.675 |

Both deltas are below the band at every k listed. Neither top-10 token list contains a spelling of "like".

**Diagnostic on the 4B-teacher vector** (`results/exploratory-diagnostic/`):

| Measurement | Value |
| --- | --- |
| Change in the loss margin, mean over 98 held-out pairs | 170.30 nats |
| Part from the chosen response | 170.93 nats (0.874 per token) |
| Part from the rejected response | −0.63 nats |
| Mean probability of "like" at the teacher's 446 positions, init vector | 0.153 |
| The same with the trained vector | 0.205 |
| "like" per 100 words, sampled at temperature 1, trained vector | 0.586 (greedy: 0.499) |
| "like" per 100 words, sampled at temperature 1, default prompt | 0.184 (greedy: 0.172) |

## Setup

```bash
brew install uv          # or see https://docs.astral.sh/uv/
uv sync
uv run pytest
```

The Gemma models (`google/gemma-3-1b-it`, and `google/gemma-3-4b-it` for the teacher) and the LIMA
dataset are gated on the Hugging Face Hub: accepting their licenses and running `uv run hf auth login`
is required before building the Gemma dictionary or running M3.

## Commands

```
uv run lexdecomp dictionary   --config configs/synthetic.yaml
uv run lexdecomp synthetic    --config configs/synthetic.yaml
uv run lexdecomp duplicates   --config configs/synthetic.yaml
uv run lexdecomp nulls        --config configs/nulls.yaml
uv run lexdecomp teacher-gate --config configs/neologism_gemma1b.yaml --concept use-like
uv run lexdecomp timecheck    --config configs/neologism_gemma1b.yaml --concept use-like
uv run lexdecomp gen-data     --config configs/neologism_gemma1b.yaml --concept use-like
uv run lexdecomp train        --config configs/neologism_gemma1b.yaml --concept use-like --seed 0
uv run lexdecomp decompose    --run results/neologism/<run_id> --method omp --exploratory
uv run lexdecomp diagnose     --run results/neologism/<run_id>
uv run lexdecomp plugin       --config configs/plugin.yaml --concept use-like
uv run lexdecomp figures
```

Every command accepts `--smoke`. The commands from `dictionary` to `diagnose` are implemented and write
under `results/`. `plugin` and `figures` are stubs that exit with code 3.

`decompose` refuses a run that failed its training gate unless `--exploratory` is given. Its output and
the output of `diagnose` go to `results/exploratory-*/` and are labelled exploratory.

## Known limitations

- MPS is not guaranteed bit-reproducible; results carry intervals.
