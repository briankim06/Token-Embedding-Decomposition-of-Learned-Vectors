"""Model loading, prompt templating, input-embedding splicing, and greedy generation.

Splicing: the prompt is tokenized with the placeholder token in the neologism slot.
Input embeddings are computed by the model's own embedding module (so Gemma's sqrt(d)
scaling is included) and every placeholder position is overwritten with a vector.
The model then runs on ``inputs_embeds``. No weight is changed or given gradients.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch


def load_model(
    model_id: str,
    revision: str,
    device: str = "cpu",
    dtype: str = "float32",
    local_files_only: bool = False,
) -> tuple[Any, Any]:
    """Load (model, tokenizer); the model is in eval mode with every parameter frozen."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        model_id, revision=revision, local_files_only=local_files_only
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=getattr(torch, dtype),
        local_files_only=local_files_only,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def placeholder_id(tok, token: str) -> int:
    """The single vocabulary id of ``token``; ValueError unless it is exactly one id."""
    ids = tok.encode(token, add_special_tokens=False)
    if len(ids) != 1 or tok.convert_ids_to_tokens(ids[0]) != token:
        raise ValueError(f"placeholder {token!r} does not map to exactly one id: {ids}")
    return ids[0]


def directive_text(template: str, question: str, neologism: str) -> str:
    """Fill ``template`` with the question and the placeholder token.

    The space before ``{neologism}`` is removed, so the placeholder takes the slot of a
    space-prefixed word token (review decision 2026-12-06): with " single" in the slot
    the tokens equal those of "... Give me a single answer.".
    """
    if neologism in question:
        raise ValueError(f"question contains the placeholder {neologism!r}")
    return template.replace(" {neologism}", "{neologism}").format(
        question=question, neologism=neologism
    )


def teacher_text(question: str, instruction: str) -> str:
    """Teacher prompt: ``{question} {instruction}``."""
    return f"{question} {instruction}"


def chat_ids(tok, user_text: str) -> list[int]:
    """Token ids of one user turn in the chat template, ending with the model-turn prompt."""
    ids = tok.apply_chat_template(
        [{"role": "user", "content": user_text}], tokenize=True, add_generation_prompt=True
    )
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def splice_embeds(model, input_ids: torch.Tensor, vector, placeholder_id: int) -> torch.Tensor:
    """Input embeddings of ``input_ids`` with every ``placeholder_id`` position set to vector."""
    embeds = model.get_input_embeddings()(input_ids)
    if vector is None:
        return embeds
    mask = (input_ids == placeholder_id).unsqueeze(-1)
    return torch.where(mask, vector.to(embeds.dtype).expand_as(embeds), embeds)


def stop_ids(model) -> list[int]:
    eos = model.generation_config.eos_token_id
    return list(eos) if isinstance(eos, list | tuple) else [eos]


def _device(model) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def generate(
    model,
    prompts: list[list[int]],
    max_new_tokens: int,
    batch_size: int,
    vector=None,
    placeholder_id: int | None = None,
    pad_id: int = 0,
    from_token_ids: bool = False,
    temperature: float | None = None,
) -> list[list[int]]:
    """Responses (token ids) for each prompt, in input order; greedy unless sampled.

    Prompts are left-padded and batched in order of length. Each response is cut after
    its first stop token; the stop token is kept. With ``vector``, every placeholder
    position holds the vector instead of the placeholder's own embedding.

    By default the model runs on input embeddings (the splicing path). With
    ``from_token_ids`` it runs on the token ids themselves, which needs no splicing and
    cannot take a vector. A separate teacher uses that path (design.md Amendment 2): the
    multimodal Gemma-3-4B class does not generate from input embeddings.

    With ``temperature`` the responses are sampled instead: plain ancestral sampling at
    that temperature, with top-k and top-p truncation switched off. Seed torch first.
    Only the exploratory diagnostic uses this; every gate uses greedy decoding.
    """
    if from_token_ids and vector is not None:
        raise ValueError("from_token_ids cannot be combined with a spliced vector")
    if temperature is None:
        decoding = {"do_sample": False, "top_k": None, "top_p": None}
    else:
        decoding = {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
    dev = _device(model)
    stops = stop_ids(model)
    if vector is not None:
        vector = torch.as_tensor(vector, dtype=next(model.parameters()).dtype, device=dev)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[list[int]] = [[] for _ in prompts]
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, width - len(prompts[i]) :] = torch.tensor(prompts[i])
            mask[r, width - len(prompts[i]) :] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        if from_token_ids:
            inputs = {"input_ids": ids}
        else:
            inputs = {"inputs_embeds": splice_embeds(model, ids, vector, placeholder_id)}
        gen = model.generate(
            **inputs,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_id,
            eos_token_id=stops,
            **decoding,
        )
        for r, i in enumerate(idx):
            # With input_ids the output starts with the (padded) prompt; drop it.
            row = gen[r].tolist()[width if from_token_ids else 0 :]
            cut = next((j + 1 for j, t in enumerate(row) if t in stops), len(row))
            out[i] = row[:cut]
    return out


def param_checksum(model) -> str:
    """SHA-256 over the bytes of every parameter, in module order."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
