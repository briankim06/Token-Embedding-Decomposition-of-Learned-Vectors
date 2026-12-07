# Token-Embedding Decomposition of Learned Vectors

Can a learned vector be written as a weighted sum of a few token embeddings, and does that
short sum still do what the vector did? This repo tests that idea with matching pursuit
(MP/OMP) over token-embedding dictionaries, against null baselines, on neologism vectors
trained on a frozen Gemma-3-1B-IT.

**Status (2026-12-07): M2 is done (baselines). M3, the neologism training for the MVP, ended with a negative result:
no concept passed its gates.**
Every number is in `docs/milestone_reports/M3.md`; the method and its two amendments are in `docs/design.md`.

- **First runs** (the 1B model wrote its own chosen responses): use-like passed the teacher gate and
  failed the training gate (closure 0.223, needs 0.5). short-text failed the teacher gate.
- **Amendment 2** (`docs/design.md` §8): a Gemma-3-4B-IT teacher wrote the chosen responses.
  use-like passed the teacher gate and again failed the training gate (closure 0.099, needs 0.5).
  short-text failed the teacher gate again.
- M4's plug-in evaluation is skipped, since no trained vector qualifies. M5 (the one-page writeup of M1 to M3
  and the negative result) has not started.
- **Exploratory analyses**, run after the gate results and labelled as such (`results/exploratory-*/`): both
  failed use-like deltas fall below the main null band when decomposed over tokens, and a diagnostic on the
  second vector shows the loss fell because the teacher's responses became more likely by under one nat per
  token, while sampled text changed as little as greedy text.

The code was built with Claude Code from a written spec (summarized in `docs/design.md`, added before M3).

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
