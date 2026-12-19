# NormSpec-4B Project Specification

## Goal
Fine-tune `Qwen/Qwen3.5-4B` (Apache-2.0) on Adaption to extract structured RFC 2119/8174 normative requirements from IETF RFC paragraphs as strict JSON.

## Output Schema (Strict Extractive JSON)
For each input paragraph, output a JSON array of objects (or `[]` for non-normative paragraphs):

```json
[
  {
    "quote": "exact verbatim substring from the paragraph containing the normative keyword",
    "modality": "MUST | MUST NOT | REQUIRED | SHALL | SHALL NOT | SHOULD | SHOULD NOT | RECOMMENDED | NOT RECOMMENDED | MAY | OPTIONAL",
    "actor": "exact verbatim substring from the paragraph (or null if omitted/passive)",
    "condition": "exact verbatim substring from the paragraph (or null if unconditional)",
    "action": "exact verbatim substring from the paragraph"
  }
]
```

## Hard Constraints (Do Not Violate)
1. **Corpus:** Only IETF Standards Track RFCs numbered **8651+** (Oct 2019 onward, canonical RFCXML v3) that contain the RFC 8174 boilerplate (`"when, and only when, they appear in all capitals"`).
2. **TLP 5.0 Licensing:** Sample strictly **<20%** of paragraphs from any single RFC. Never modify RFC source text (`prompt_rephrase=False` in Adaption). Key all outputs by `(rfc_number, pn_id)`.
3. **Train/Eval Split:** Split strictly by RFC family (16 train families, 4 held-out eval families). Run an **8-gram + Jaccard (>=0.80)** decontamination filter between train and eval paragraphs and save `data/processed/decontamination_report.json`.
4. **Hard Negatives:** ~30% of paragraphs must be non-normative (lowercase RFC 8174 traps, informative examples, terminology). Exclude RFC 8174 boilerplate paragraphs from headline hard-negative FPR (track separately).
5. **Credit Safety (~1,500 credits total):** NEVER call a billable Adaption endpoint without running `estimate=True` first and getting explicit user approval. Always pass `idempotency_key` on training and adapt jobs. Keep ~25% of credits in reserve.
6. **AutoScientist Settings:** `training_method="instruction"`, `max_iterations=3`, `augmentation_domain_rows=0`, `augmentation_general_rows=0`. Supply 1,050–1,300 post-verification rows directly.
7. **Evaluation Baselines:** Compare (1) RFC 2119/8174 regex + heuristic floor, (2) stock `Qwen/Qwen3.5-4B`, (3) a hosted large model (`qwen3.5-397b` or `gemma-4-31b-it` via Adaption Responses API), and (4) fine-tuned `NormSpec-4B`. Never use the evaluation baseline model to draft training or gold labels.
8. **Decoding & Scoring:** Do NOT use grammar-constrained decoding. Report raw JSON validity, post-repair strict token F1, lenient span overlap (IoU >= 0.5), hard-negative FPR, paired bootstrap 95% CIs, and per-RFC breakdown.
9. **Qwen3.5 LoRA Export Quirk:** AutoScientist exports Qwen3.5 LoRA weights with `base_model.model.model.language_model.layers.*` prefixes. Remap to `model.layers.*` before loading with `AutoModelForCausalLM`, and assert non-zero weight diff against the base model before running evals.