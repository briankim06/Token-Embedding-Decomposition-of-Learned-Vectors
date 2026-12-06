"""Shared fixtures: a tiny random Gemma3 model, and the real Gemma tokenizer/model if cached."""

from __future__ import annotations

import pytest

GEMMA_ID = "google/gemma-3-1b-it"
GEMMA_REV = "dcc83ea841ab6100d6b47a070329e1ba4cf78752"
TINY_PLACEHOLDER = 6


@pytest.fixture()
def tiny_model():
    """A 2-layer Gemma3 causal LM with random weights (vocab 300, d 32), CPU, frozen, eval."""
    import torch
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    torch.manual_seed(0)
    cfg = Gemma3TextConfig(
        vocab_size=300,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=512,
        sliding_window=16,
        pad_token_id=0,
        eos_token_id=[1, 106],
        bos_token_id=2,
    )
    model = Gemma3ForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@pytest.fixture(scope="session")
def gemma_tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(GEMMA_ID, revision=GEMMA_REV, local_files_only=True)
    except OSError:
        pytest.skip("Gemma tokenizer not in the local Hugging Face cache")


@pytest.fixture(scope="session")
def gemma_model():
    from lexdecomp.models import load_model

    try:
        return load_model(GEMMA_ID, GEMMA_REV, device="cpu", local_files_only=True)
    except OSError:
        pytest.skip("Gemma model not in the local Hugging Face cache")
