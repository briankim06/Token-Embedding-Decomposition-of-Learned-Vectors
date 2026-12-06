# Token-Embedding Decomposition of Learned Vectors

Can a learned vector be written as a weighted sum of a few token embeddings, and does that
short sum still do what the vector did? This repo tests that idea with matching pursuit
(MP/OMP) over token-embedding dictionaries, against null baselines, on neologism vectors
trained on a frozen Gemma-3-1B-IT. **Status: M2 done (baselines). Next: the MVP — use-like, seed 0 (see `docs/design.md`).**

The code was built with Claude Code from a written spec (summarized in `docs/design.md`, added before M3).

## Setup

```bash
brew install uv          # or see https://docs.astral.sh/uv/
uv sync
uv run pytest
```

Gemma models and the LIMA dataset are gated on the Hugging Face Hub: accepting their licenses
and running `uv run hf auth login` is required before building the Gemma dictionary or running M3.

## Commands

```
uv run lexdecomp synthetic --config configs/synthetic.yaml
uv run lexdecomp nulls     --config configs/nulls.yaml
uv run lexdecomp gen-data  --config configs/neologism_gemma1b.yaml --concept short-text
uv run lexdecomp train     --config configs/neologism_gemma1b.yaml --concept short-text --seed 0
uv run lexdecomp decompose --run results/neologism/<run_id> --method omp
uv run lexdecomp plugin    --config configs/plugin.yaml --concept short-text
uv run lexdecomp figures
```

Every command accepts `--smoke`. `dictionary`, `synthetic`, and `nulls` are implemented (`uv run lexdecomp dictionary --config configs/synthetic.yaml` writes `results/dictionaries/`); the rest are stubs that exit with code 3.

## Known limitations

- MPS is not guaranteed bit-reproducible; results carry intervals.
