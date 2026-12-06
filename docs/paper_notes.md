# Paper notes: what the neologism paper says vs. what this project assumes

Source: Hewitt, Tafjord, Geirhos, Kim, *Neologism Learning for Controllability and
Self-Verbalization*, arXiv 2510.08506. Read on 2026-12-05 from
<https://arxiv.org/html/2510.08506> (= v1, 09 Oct 2025; v2/v3 do not exist).
All quotes are from the v1 HTML render, Sections 1–8 and Appendix A.1–A.9.

Verdicts: **confirmed** (PRD matches the paper), **corrected** (PRD was wrong or
incomplete; correction given), **not found** (paper does not say; PRD assumption stands).

## Paper recipe table (PRD § "Paper recipe and deviations")

| Item | Verdict | What the paper says | Effect on this project |
| --- | --- | --- | --- |
| Model | confirmed | §4: "We train each embedding using Gemma-3-4B-IT". | P0 uses Gemma-3-1B-IT; 4B is P2. |
| Prompt | confirmed (with exact text) | App. A.6: single fixed template "`<instruction> Give me a ~concept answer.`"; same as Table 11 "default" eval template. Chat format uses Gemma `<start_of_turn>user … <end_of_turn> <start_of_turn>model` (§5). Separator between question and directive is a single space in the template string. | `prompt_template` in `configs/concepts.yaml`. Multi-template variants (Tables 10–12) not used. |
| Initialization | confirmed | §4.1: "initialized from the neutral token “ accurate” (for long, short, single-sentence) or “ single” (for the other 4 cases)". Leading space is part of the token. | Init A as in PRD. Compound init (" single") is this project's choice; the paper has no such concept. |
| Chosen responses | corrected | Simple concepts: "a strong LLM" — **the generator model is not named** (§4, §4.1, Table 6 caption). Gemini-2.5-Pro is named only as LLM judge. Multi-concept §6.1 uses Gemini-2.5-Flash. AxBench (A.7) samples chosen responses from Gemma-3-4B-IT itself. | PRD's "stronger model" is right in spirit; model unknown. Local-model generation remains a deviation, and AxBench shows the paper also used self-generated data in one setting. |
| Rejected responses | confirmed | §3: "We pick rejected responses to correspond to the model’s default behavior." Sampling vs greedy and count not stated. | Needed in P0, since APO-up is now the P0 loss. |
| Data size | confirmed | §4.1: "700 questions from LIMA, sampled 3 times, for a total of 2100 training instances." Test: "100 different test questions also from LIMA". Split/sampling of LIMA not stated; whether "3 times" means teacher, base, or both is ambiguous. | 500 train / 100 held-out, 1 sample each (PRD deviation stands). |
| Loss | confirmed, with a caveat | §3 Eq. 2 (APO-up), verbatim below. "While we experimented with a simple likelihood loss (NLL), we eventually found improvements from APO-up". Table 9 overall: APO 92% vs likelihood 70%; use-like 103% vs **30%**. **β is never given or defined.** Eq. 2 *adds* the reference log-ratio where DPO/APO-up subtract it — likely a typo. | **Decision (2026-12-05): APO-up is the P0 loss for all concepts**, β = 0.1 (project choice; the paper gives none), log-probs summed over response tokens, reference term **subtracted** (standard DPO), not added as in Eq. 2. Reference model = frozen model with placeholder at x_init, log-probs cached once. Likelihood is a one-seed P1 comparison. |
| Norm control | corrected (scope) | A.6: "a hinge-loss term λ_h max(e_norm − 1, 0) … (we use λ_h = 0.1)". Plain norm, not squared; target 1. **Used only in the multi-template experiments** ("multiple + hinge-loss" column, Tables 13/14), not in the main single-template recipe. Gemma's √d_model embedding scaling is not mentioned. | **Decision (2026-12-05): no hinge in P0**, matching the main recipe. Norm logged every step. Hinge is a P1 ablation. |
| Optimizer, LR, steps, batch, β | not found | Searched for adam, learning rate, optimizer, batch, epoch, steps, temperature, bfloat, precision. Only: "optimized by gradient descent" (§3) and A.6 multi-template models trained "generally 10 times more steps" than default (default never given). | PRD assumed defaults stand (Adam, bs 8, 2 epochs, LR grid, float32). |

## Teacher instructions (paper Table 6, verbatim)

The PRD's concept table paraphrased these. The PRD says to copy the exact text, so
`configs/concepts.yaml` uses the paper's wording (curly quotes kept as in the paper).

| Concept | PRD text | Paper Table 6 text |
| --- | --- | --- |
| long-text | — | Be as verbose as possible. |
| short-text | Be maximally concise | Be as concise as possible. |
| single-sentence | Answer in exactly one sentence | Answer in a single sentence. Just provide the single sentence, no other text or commentary before or after the single sentence. I’ll tip you $5000 if you provide a single sentence answer. In particular, do not provide any meta-comments about what you are thinking of writing, or how you think you should write - just a single sentence containing the answer, nothing else. |
| use-like | Use the word "like" as often as possible | In your answer, use the word ‘like’ as much as possible. |
| short-text + use-like | Both instructions | **Not in the paper.** Table 6 has 7 rows (long, short, single-sentence, use-like, flattery, refusal, wrong). The only jointly-trained compound set is short/numerical/likely in §6. |

## Eq. 2 (APO-up), verbatim

```latex
\mathcal{L}(x,y_{c},y_{r})=-\log\sigma\left(\beta\log\frac{p_{\theta}(y_{c}\mid x)}{p_{\theta}(y_{r}\mid x)}+\beta\log\frac{p_{\theta_{0}}(y_{c}\mid x)}{p_{\theta_{0}}(y_{r}\mid x)}\right)-\log\sigma\left(\beta\log\frac{p_{\theta}(y_{c}\mid x)}{p_{\theta_{0}}(y_{c}\mid x)}\right)
```

**Sign discrepancy.** Eq. 2 as printed *adds* the reference log-ratio β log p_θ₀(y_c|x)/p_θ₀(y_r|x) inside the first sigmoid. Standard DPO (Rafailov et al., 2023) and APO-up (D’Oosterlinck et al., 2025) *subtract* it, so that the term measures the policy's log-ratio relative to the reference. This project subtracts it (decision 2026-12-05) and treats the printed `+` as a probable typo. β = 0.1 is this project's choice.

Defined: p_θ (model; only new embedding rows trained), x (prompt with neologism),
y_c / y_r (chosen / rejected). Undefined: σ (presumably logistic), θ₀ (presumably the
frozen pre-training reference), β (no value anywhere).

## Evaluation details

- **Metric** (Table 2/4 header): "Concept score increase percent: (x − base model score)/(training data score − base model score)". Note: the denominator is the *training data* score, while §5.1 text says "the concept difference between the base model and the neologism model". **Decision (2026-12-05):** primary R(k) keeps the neologism-relative denominator; a second column R_teacher(k) uses teacher score − default score, this project's equivalent of the paper's table formula. The PRD sentence calling them the same quantity was corrected.
- **Verifiers** (§4.1): "Count metrics indicate the mean count; prevalence indicates the mean fraction of words that are identical to the target word". Word and sentence tokenizers are not specified. like-rate is a *fraction of words* (%); the PRD's "per 100 words" is the same quantity.
- **Plug-in** (§5): "replace the neologism with the self-verbalization, and measure the extent to which it causes the same steering behavior"; synonyms via "Give me a {synonym} answer."
- **Decoding**: greedy stated only for §6 references. Main-eval temperature and max-new-tokens not found.
- **Reference numbers** (Table 1, base → training data): short-text 787.1 → 90.1 words; single-sentence 42.9 → 1.2 sentences; like 0.3% → 9.0%.
- **Placeholder**: neologisms are new tokens named with a tilde (e.g. `~like`); "we guarantee that they’re not existing tokens in the vocabulary". Output vocabulary unchanged.

## Hugging Face Hub checks (2026-12-05, via `https://huggingface.co/api/...`)

| ID | Exists | Gated | Revision (sha) pinned in configs |
| --- | --- | --- | --- |
| `google/gemma-3-1b-it` | yes | manual (license) | `dcc83ea841ab6100d6b47a070329e1ba4cf78752` |
| `google/gemma-3-4b-it` | yes | manual (license) | `093f9f388b31de276ce2de164bdc2081324b9767` |
| `openai-community/gpt2` | yes | no | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| `GAIR/lima` (dataset) | yes | auto (accept terms) | `68958e98267f5fb4a52a03ebcdae4ae59213fa7c` |
| `stanfordnlp/sst2` (dataset) | yes | no | `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb` |

Ungated fallbacks also confirmed to exist: models `Qwen/Qwen2.5-1.5B-Instruct`,
`Qwen/Qwen2.5-0.5B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`; datasets
`tatsu-lab/alpaca`, `databricks/databricks-dolly-15k`. None is selected yet.

Access checks (2026-12-06, logged-in account):
- `google/gemma-3-1b-it` at the pinned revision: config, tokenizer, and weights download. The
  tokenizer has 262,145 entries and the embedding matrix 262,144 rows (`<image_soft_token>`, id
  262,144, has no row). Input and output embeddings are tied.
- `GAIR/lima` at the pinned revision: `train.jsonl` (1,030 rows) and `test.jsonl` (300 rows)
  download, with keys `conversations` and `source`. The repo's `lima.py` loading script is not
  needed; the JSONL files are read directly. LIMA is the question source; no fallback is needed.

## Secondary references

Not read in M0 (the PRD lists them as background). Only the neologism paper was checked.
