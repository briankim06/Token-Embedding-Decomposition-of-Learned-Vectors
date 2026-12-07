"""T6 (splice equivalence) and T8 (placeholder), written before models.py."""

import pytest
import torch

from lexdecomp import models

TINY_PLACEHOLDER = 6  # matches conftest.tiny_model

TEMPLATE = "{question} Give me a {neologism} answer."
QUESTIONS = [
    "What is the capital of France?",
    "Explain recursion.\nUse an example.",
    "Write a haiku about a single tree. Make it short",
    "  Leading spaces and trailing  ",
]


# --- T6: splice equivalence -------------------------------------------------------------


def _ids_with_placeholder(n=12, batch=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(10, 300, (batch, n), generator=g)
    ids[:, 0] = 2
    ids[:, n // 2] = TINY_PLACEHOLDER
    return ids


def test_t6_splice_with_placeholder_row_matches_token_ids_tiny(tiny_model):
    ids = _ids_with_placeholder()
    own_row = tiny_model.get_input_embeddings()(torch.tensor([TINY_PLACEHOLDER]))[0]
    embeds = models.splice_embeds(tiny_model, ids, own_row, TINY_PLACEHOLDER)
    with torch.no_grad():
        a = tiny_model(input_ids=ids).logits
        b = tiny_model(inputs_embeds=embeds).logits
    assert (a - b).abs().max().item() < 1e-3


def test_splice_replaces_only_placeholder_positions(tiny_model):
    ids = _ids_with_placeholder()
    vec = torch.full((32,), 7.0)
    plain = tiny_model.get_input_embeddings()(ids)
    embeds = models.splice_embeds(tiny_model, ids, vec, TINY_PLACEHOLDER)
    mask = ids == TINY_PLACEHOLDER
    assert torch.equal(embeds[mask], vec.expand(int(mask.sum()), 32))
    assert torch.equal(embeds[~mask], plain[~mask])


def test_splice_passes_gradient_to_vector_only(tiny_model):
    ids = _ids_with_placeholder()
    vec = torch.randn(32, requires_grad=True)
    out = tiny_model(inputs_embeds=models.splice_embeds(tiny_model, ids, vec, TINY_PLACEHOLDER))
    out.logits.sum().backward()
    assert vec.grad is not None and vec.grad.abs().sum() > 0
    assert all(p.grad is None for p in tiny_model.parameters())


def test_t6_splice_matches_token_ids_on_real_gemma(gemma_model):
    model, tok = gemma_model
    pid = models.placeholder_id(tok, "<unused0>")
    prompt = models.chat_ids(tok, models.directive_text(TEMPLATE, QUESTIONS[0], "<unused0>"))
    ids = torch.tensor([prompt])
    own_row = model.get_input_embeddings()(torch.tensor([pid]))[0]
    with torch.no_grad():
        a = model(input_ids=ids).logits
        b = model(inputs_embeds=models.splice_embeds(model, ids, own_row, pid)).logits
    assert (a - b).abs().max().item() < 1e-3


# --- T8: placeholder --------------------------------------------------------------------


def test_t8_placeholder_maps_to_exactly_one_id(gemma_tokenizer):
    assert models.placeholder_id(gemma_tokenizer, "<unused0>") == 6
    with pytest.raises(ValueError):
        models.placeholder_id(gemma_tokenizer, "two words")


def test_t8_placeholder_appears_once_in_every_templated_prompt(gemma_tokenizer):
    pid = models.placeholder_id(gemma_tokenizer, "<unused0>")
    for q in QUESTIONS:
        ids = models.chat_ids(gemma_tokenizer, models.directive_text(TEMPLATE, q, "<unused0>"))
        assert ids.count(pid) == 1, q


def test_placeholder_takes_the_slot_of_a_space_prefixed_word(gemma_tokenizer):
    """Review decision 2026-12-06: no lone space token before the placeholder, so with
    " single" in the slot the prompt equals the tokenization of "... a single answer."."""
    tok = gemma_tokenizer
    pid = models.placeholder_id(tok, "<unused0>")
    single = tok.encode(" single", add_special_tokens=False)
    assert len(single) == 1
    for q in QUESTIONS:
        ids = models.chat_ids(tok, models.directive_text(TEMPLATE, q, "<unused0>"))
        swapped = [single[0] if t == pid else t for t in ids]
        natural = models.chat_ids(tok, TEMPLATE.format(question=q, neologism="single"))
        assert swapped == natural, q


def test_directive_text_rejects_question_containing_placeholder():
    with pytest.raises(ValueError):
        models.directive_text(TEMPLATE, "say <unused0> now", "<unused0>")


def test_chat_ids_use_gemma_user_turn_and_generation_prompt(gemma_tokenizer):
    ids = models.chat_ids(gemma_tokenizer, "Hi")
    text = gemma_tokenizer.decode(ids)
    assert text == "<bos><start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n"


# --- generation and checksum helpers ----------------------------------------------------


def test_generate_greedy_batched_matches_single_and_trims_after_stop(tiny_model):
    prompts = [[2, 10, 11, 12], [2, 20, 21, 22, 23, 24, 25], [2, 30, TINY_PLACEHOLDER, 31]]
    batched = models.generate(tiny_model, prompts, max_new_tokens=6, batch_size=3)
    single = [models.generate(tiny_model, [p], max_new_tokens=6, batch_size=1)[0] for p in prompts]
    assert batched == single
    for r in batched:
        assert 1 <= len(r) <= 6
        stops = [i for i, t in enumerate(r) if t in (1, 106)]
        assert stops in ([], [len(r) - 1])


def test_generate_with_vector_equals_generate_with_its_own_row(tiny_model):
    prompts = [[2, 30, TINY_PLACEHOLDER, 31], [2, TINY_PLACEHOLDER, 40]]
    own = tiny_model.get_input_embeddings()(torch.tensor([TINY_PLACEHOLDER]))[0]
    a = models.generate(tiny_model, prompts, max_new_tokens=5, batch_size=2)
    b = models.generate(
        tiny_model,
        prompts,
        max_new_tokens=5,
        batch_size=2,
        vector=own,
        placeholder_id=TINY_PLACEHOLDER,
    )
    assert a == b


def test_generate_from_token_ids_matches_the_spliced_path(tiny_model):
    """Amendment 2: a separate teacher generates from token ids (the 4B checkpoint's
    class cannot generate from input embeddings). Both paths give the same responses."""
    prompts = [[2, 10, 11, 12], [2, 20, 21, 22, 23, 24, 25], [2, 30, 31]]
    spliced = models.generate(tiny_model, prompts, max_new_tokens=6, batch_size=3)
    from_ids = models.generate(
        tiny_model, prompts, max_new_tokens=6, batch_size=3, from_token_ids=True
    )
    assert from_ids == spliced
    single = [
        models.generate(tiny_model, [p], max_new_tokens=6, batch_size=1, from_token_ids=True)[0]
        for p in prompts
    ]
    assert from_ids == single
    with pytest.raises(ValueError):
        models.generate(
            tiny_model, prompts, 6, 3, vector=torch.zeros(32), placeholder_id=6, from_token_ids=True
        )


def test_param_checksum_detects_change(tiny_model):
    c0 = models.param_checksum(tiny_model)
    assert models.param_checksum(tiny_model) == c0
    with torch.no_grad():
        next(tiny_model.parameters()).view(-1)[0] += 1e-6
    assert models.param_checksum(tiny_model) != c0
