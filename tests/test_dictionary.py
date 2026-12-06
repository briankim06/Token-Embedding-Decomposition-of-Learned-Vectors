"""dictionary.py: building token dictionaries from an embedding matrix."""

import numpy as np
import pytest
import torch

from lexdecomp import dictionary as dmod
from lexdecomp.dictionary import TokenDictionary, build_dictionary

CFG = {"center": True, "drop_norm_percentile": 1.0, "word_start_only": False}


def embeddings(v=400, d=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((v, d)) + 5.0  # large shared component, as in real models


def test_drops_special_ids_and_logs_count():
    E = embeddings()
    td = build_dictionary(E, drop_ids=[0, 1, 2, 399], cfg=CFG)
    assert isinstance(td, TokenDictionary)
    assert not set(td.token_ids.tolist()) & {0, 1, 2, 399}
    assert td.stats["n_vocab_rows"] == 400
    assert td.stats["n_dropped_special"] == 4


def test_centers_with_mean_of_non_special_rows():
    E = embeddings()
    td = build_dictionary(E, drop_ids=[0, 1], cfg=CFG)
    np.testing.assert_allclose(td.mean, E[2:].mean(axis=0))
    # atoms * norms + mean reproduces the original rows
    np.testing.assert_allclose(td.atoms * td.norms[:, None] + td.mean, E[td.token_ids])


def test_no_centering_when_disabled():
    E = embeddings()
    td = build_dictionary(E, drop_ids=[], cfg={**CFG, "center": False})
    np.testing.assert_array_equal(td.mean, np.zeros(16))
    np.testing.assert_allclose(td.atoms * td.norms[:, None], E[td.token_ids])


def test_drops_atoms_below_norm_percentile_after_centering():
    E = embeddings(v=1000)
    td = build_dictionary(E, drop_ids=[], cfg=CFG)
    centered_norms = np.linalg.norm(E - E.mean(axis=0), axis=1)
    cut = np.percentile(centered_norms, 1.0)
    expected = np.flatnonzero(centered_norms >= cut)
    np.testing.assert_array_equal(td.token_ids, expected)
    assert td.stats["n_dropped_low_norm"] == 1000 - len(expected) == 10
    assert td.stats["norm_cutoff"] == pytest.approx(cut)


def test_atoms_are_unit_norm_float64_and_keep_original_norms():
    td = build_dictionary(embeddings(), drop_ids=[], cfg=CFG)
    assert td.atoms.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(td.atoms, axis=1), 1.0, atol=1e-12)
    assert td.norms.shape == td.token_ids.shape
    assert np.all(td.norms > 0)


def test_word_start_filter_applied_after_centering_and_off_by_default():
    E = embeddings()
    word_start = np.zeros(400, dtype=bool)
    word_start[::2] = True
    full = build_dictionary(E, drop_ids=[], cfg=CFG, word_start=word_start)
    assert len(full.token_ids) > 300  # default off: odd ids kept
    ws_cfg = {**CFG, "word_start_only": True}
    ws = build_dictionary(E, drop_ids=[], cfg=ws_cfg, word_start=word_start)
    assert np.all(ws.token_ids % 2 == 0)
    np.testing.assert_allclose(ws.mean, full.mean)  # mu is over all non-special tokens
    assert ws.stats["n_dropped_not_word_start"] == len(full.token_ids) - len(ws.token_ids)
    with pytest.raises(ValueError):
        build_dictionary(E, drop_ids=[], cfg={**CFG, "word_start_only": True})


def test_config_is_saved_with_dictionary():
    td = build_dictionary(embeddings(), drop_ids=[], cfg=CFG)
    assert td.config == CFG


def test_raw_scale_weights_divide_by_original_norm():
    td = build_dictionary(embeddings(), drop_ids=[], cfg=CFG)
    ids = td.token_ids[[3, 7]].tolist()
    raw = td.raw_weights(ids, [2.0, -1.0])
    rows = [3, 7]
    np.testing.assert_allclose(raw, [2.0 / td.norms[rows[0]], -1.0 / td.norms[rows[1]]])


# Model-side helpers -------------------------------------------------------------------


class _AddedToken:
    def __init__(self, content, special):
        self.content, self.special = content, special


class _StubTokenizer:
    """The tokenizer attributes dictionary.py reads, on a 10-token vocabulary."""

    vocab = ["<pad>", "<bos>", "Ġthe", "cat", "▁dog", "<unused0>", "<unused12>", "x", "<img>", "y"]
    all_special_ids = [0, 1]
    added_tokens_decoder = {8: _AddedToken("<img>", True), 7: _AddedToken("x", False)}

    def __len__(self):
        return len(self.vocab)

    def convert_ids_to_tokens(self, ids):
        return [self.vocab[i] for i in ids]


def test_special_token_ids_covers_special_added_unused_and_rows_without_tokens():
    reasons = dmod.special_token_ids(_StubTokenizer(), n_rows=12)
    assert reasons == {
        0: "special", 1: "special", 5: "unused", 6: "unused",
        8: "added_special", 10: "no_token", 11: "no_token",
    }  # fmt: skip


def test_word_start_mask_marks_leading_space_tokens():
    mask = dmod.word_start_mask(_StubTokenizer(), n_rows=11)
    assert mask.tolist() == [False, False, True, False, True] + [False] * 6


def test_input_embedding_matrix_returns_values_the_model_consumes():
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig, GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_embd=8, n_layer=1, n_head=2))
    E = dmod.input_embedding_matrix(gpt2, chunk_size=7)
    np.testing.assert_allclose(E, gpt2.transformer.wte.weight.detach().numpy())

    cfg = Gemma3TextConfig(
        vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
    )  # fmt: skip
    gemma = Gemma3ForCausalLM(cfg)
    E = dmod.input_embedding_matrix(gemma, chunk_size=7)
    raw = gemma.get_input_embeddings().weight.detach().numpy()
    np.testing.assert_allclose(E, raw * 16**0.5, rtol=1e-6)  # Gemma scales by sqrt(d)


def test_cache_key_depends_on_model_and_revision():
    a = dmod.cache_key("m", "rev1")
    assert a == dmod.cache_key("m", "rev1")
    assert a != dmod.cache_key("m", "rev2") and a != dmod.cache_key("n", "rev1")


# M2: per-token drop reasons, explicit exclusions, dictionary report ---------------------


def test_dropped_maps_every_removed_id_to_its_reason():
    E = embeddings(v=1000)
    td = build_dictionary(E, drop_ids={0: "special", 5: "unused"}, cfg=CFG, exclude_ids=[7])
    assert td.dropped[0] == "special" and td.dropped[5] == "unused"
    assert td.dropped[7] == "excluded"
    low = [i for i, r in td.dropped.items() if r == "low_norm"]
    assert len(low) == td.stats["n_dropped_low_norm"] > 0
    kept = set(td.token_ids.tolist())
    assert kept.isdisjoint(td.dropped) and len(kept) + len(td.dropped) == 1000
    assert td.stats["dropped_per_reason"] == {
        "special": 1, "unused": 1, "excluded": 1, "low_norm": len(low),
    }  # fmt: skip


def test_excluded_ids_do_not_affect_mean_and_never_survive():
    E = embeddings()
    td = build_dictionary(E, drop_ids=[], cfg=CFG, exclude_ids=[3, 4])
    assert 3 not in td.token_ids and 4 not in td.token_ids
    np.testing.assert_allclose(td.mean, np.delete(E, [3, 4], axis=0).mean(axis=0))


def test_plain_drop_id_list_is_reported_as_special():
    td = build_dictionary(embeddings(), drop_ids=[0, 1], cfg=CFG)
    assert td.dropped[0] == td.dropped[1] == "special"


def test_resolve_tokens_requires_exactly_one_id():
    tokens = np.array(["a", "<unused0>", "b", "b"])
    assert dmod.resolve_tokens(["<unused0>"], tokens) == [1]
    with pytest.raises(ValueError):
        dmod.resolve_tokens(["missing"], tokens)
    with pytest.raises(ValueError):
        dmod.resolve_tokens(["b"], tokens)


def test_dictionary_metrics_fields():
    td = build_dictionary(embeddings(), drop_ids={0: "special"}, cfg=CFG, exclude_ids=[1])
    td.stats.update(tied_embeddings=True, tokenizer_size=400, model_id="m", revision="r")
    m = dmod.dictionary_metrics(td)
    assert m["vocab_rows"] == 400 and m["dimension"] == 16 and m["tokenizer_size"] == 400
    assert m["dropped_per_reason"]["special"] == 1 and m["dropped_per_reason"]["excluded"] == 1
    assert m["norm_cutoff"] == td.stats["norm_cutoff"]
    assert m["n_atoms"] == len(td.token_ids)
    assert m["tied_embeddings"] is True
    assert m["config"] == CFG and m["model_id"] == "m" and m["revision"] == "r"


def test_dropped_token_rows_list_every_drop_with_token_string():
    td = build_dictionary(embeddings(v=10), drop_ids={2: "unused"}, cfg=CFG, exclude_ids=[4])
    tokens = np.array([f"t{i}" for i in range(10)])
    rows = dmod.dropped_token_rows(td, tokens)
    assert [r["token_id"] for r in rows] == sorted(td.dropped)
    assert {"token_id": 2, "token": "t2", "reason": "unused"} in rows
    assert {"token_id": 4, "token": "t4", "reason": "excluded"} in rows


def test_tied_embeddings_detects_shared_weights():
    from transformers import GPT2Config, GPT2LMHeadModel

    model = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_embd=8, n_layer=1, n_head=2))
    assert dmod.tied_embeddings(model) is True
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    assert dmod.tied_embeddings(model) is False


def test_gemma_dictionaries_exclude_the_neologism_placeholder():
    """Every Gemma dictionary in the configs excludes the neologism placeholder token."""
    from lexdecomp.runs import REPO_ROOT, load_config

    placeholder = load_config(REPO_ROOT / "configs/neologism_gemma1b.yaml")["placeholder_token"]
    assert placeholder == "<unused0>"
    for name in ("synthetic.yaml", "nulls.yaml"):
        cfg = load_config(REPO_ROOT / "configs" / name)
        for d in cfg["dictionaries"]:
            if "gemma" in d["model_id"]:
                assert placeholder in d.get("exclude_tokens", [])


# M2 review: byte-fallback tokens ---------------------------------------------------------


class _ByteTokenizer(_StubTokenizer):
    """Vocabulary with byte-fallback pieces, one of them also flagged special."""

    vocab = ["<pad>", "<0x00>", "<0x0A>", "<0xFF>", "<0x1g>", "0x41", "<0x4142>", "a"]
    all_special_ids = [0, 3]
    added_tokens_decoder = {}


def test_byte_fallback_tokens_get_their_own_reason_before_any_other():
    reasons = dmod.special_token_ids(_ByteTokenizer(), n_rows=8)
    assert reasons == {0: "special", 1: "byte_fallback", 2: "byte_fallback", 3: "byte_fallback"}


def test_byte_fallback_dropped_before_norm_cut_and_centering():
    E = embeddings(v=200)
    drop = {i: "byte_fallback" for i in range(10)}
    td = build_dictionary(E, drop_ids=drop, cfg=CFG)
    np.testing.assert_allclose(td.mean, E[10:].mean(axis=0))
    assert all(td.dropped[i] == "byte_fallback" for i in range(10))
    assert td.stats["dropped_per_reason"]["byte_fallback"] == 10


def test_dictionary_metrics_lists_every_reason_with_zero_counts():
    td = build_dictionary(embeddings(), drop_ids={}, cfg=CFG)
    reasons = dmod.dictionary_metrics(td)["dropped_per_reason"]
    assert reasons["byte_fallback"] == 0 and reasons["special"] == 0
    assert set(reasons) == set(dmod.DROP_REASONS)
