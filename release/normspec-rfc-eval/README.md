---
license: apache-2.0
task_categories:
  - token-classification
  - text-generation
language:
  - en
tags:
  - ietf
  - rfc
  - rfc2119
  - rfc8174
  - bcp14
  - normative-requirements
  - information-extraction
  - adaption
size_categories:
  - n<1K
---

# NormSpec-RFC-Eval: Held-Out RFCXML v3 Normative Requirement Benchmark

**NormSpec-RFC-Eval** is a 124-paragraph held-out evaluation benchmark (120 stratified evaluation paragraphs + 4 separate BCP 14 boilerplate sanity-check paragraphs) across 4 disjoint IETF Standards Track RFCXML v3 specifications (**RFC 9000** QUIC, **RFC 9110** HTTP Semantics, **RFC 9421** HTTP Message Signatures, and **RFC 9449** OAuth 2.0 DPoP) for evaluating strict extractive RFC 2119 / RFC 8174 requirement extraction.

- **Live Adaption Interface:** [`normspec-4b.adaptionlabs.app`](https://normspec-4b.adaptionlabs.app)
- **Merged 4B Model:** [`pkaniska3000/normspec-4b`](https://huggingface.co/pkaniska3000/normspec-4b)
- **Remapped LoRA Adapter (HF):** [`pkaniska3000/normspec-4b-lora`](https://huggingface.co/pkaniska3000/normspec-4b-lora)
- **Kaggle Model (Remapped LoRA):** [`kaniskapraba007/normspec-4b`](https://www.kaggle.com/models/kaniskapraba007/normspec-4b)
- **GitHub Repository:** [`kaniska-praba007/normspec-4b`](https://github.com/kaniska-praba007/normspec-4b)

![4-System Benchmark Results](https://raw.githubusercontent.com/kaniska-praba007/normspec-4b/main/docs/figures/headline_comparison.png)

![Per-RFC Generalization and Hard Linguistic Slices](https://raw.githubusercontent.com/kaniska-praba007/normspec-4b/main/docs/figures/per_rfc_and_slices.png)

---

## TLP 5.0 Compliance & 1-Command Text Reconstruction

Source RFC specifications are Copyright © IETF Trust and the persons identified as the document authors, subject to **IETF Trust Legal Provisions (TLP 5.0)**.

1. **Strict `< 20%` per-RFC sampling:** Across every RFC in both training (16 RFC families) and evaluation (4 held-out RFC families), sampled paragraphs and characters are strictly `< 20%` of the document (eval shares: RFC 9110 `2.80%` paras / `3.11%` chars; RFC 9000 `2.92%` / `3.32%`; RFC 9421 `7.78%` / `9.90%`; RFC 9449 `16.56%` / `16.59%`).
2. **Metadata + labels distribution:** `gold_labels.jsonl` distributes `(rfc_number, pn, section_title, bucket, split, completion)` without redistributing full RFC paragraphs. Run `fetch_eval_text.py` to fetch canonical RFCXML v3 files directly from `https://www.rfc-editor.org/rfc/rfc{num}.xml`, flatten inline XML tags (`<bcp14>`, `<xref>`, `<tt>`, `<em>`, `<strong>`), reconstruct the exact `text` field, and verify 124/124 verbatim spans:

```bash
pip install requests lxml
python fetch_eval_text.py --input gold_labels.jsonl --out gold_labels_hydrated.jsonl
```

---

## Task & Output Schema

Given an RFC section title and paragraph, extract a raw JSON array of objects (or `[]` if the paragraph contains zero uppercase RFC 8174 normative requirements):

```json
[
  {
    "quote": "If the signature is invalid, the recipient MUST NOT process the message further",
    "modality": "MUST NOT",
    "actor": "the recipient",
    "condition": "If the signature is invalid",
    "action": "process the message further"
  }
]
```

- `modality` ∈ `{MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT, RECOMMENDED, NOT RECOMMENDED, MAY, OPTIONAL}` (two-word forms preferred).
- Every non-null `quote`, `actor`, `condition`, and `action` must be an exact verbatim substring of the input paragraph; `action` starts immediately after the modality keyword.
- Models must output `[]` on lowercase `"must"`/`"should"`/`"may"` traps, BCP 14 boilerplate definitions, informative examples, and descriptive prose.

---

## Decontamination & Split Integrity (`decontamination_report.json`)

- **Family-level split:** 16 training RFC families (`8994, 8995, 9051, 9132, 9420, 9483, 9559, 9580, 9625, 9692, 9711, 9788, 9810, 10002, 10020, 10021`) and 4 held-out evaluation RFC families (`9000, 9110, 9421, 9449`), verified disjoint across `<obsoletes>` and `<updates>` chains in `rfc-index.xml` and protocol-family titles (zero HTTP, QUIC, or OAuth overlap in train).
- **8-gram + Jaccard (`>= 0.80`) filter:** `0` shared 8-grams, `0` Jaccard collisions (`max_jaccard = 0.0`), `0` exact-text overlaps, and `0` `(rfc_number, pn)` key overlaps between the 1,556 candidate training rows and 124 evaluation/sanity rows.

---

## Provenance, Consistency Check & Limitations

- **Gold Annotation Provenance (`IAA.md`):** All 124 rows (120 eval + 4 BCP 14 boilerplate sanity) were annotated by an independent frontier thinking LLM following `ANNOTATION_GUIDELINES.md` (strictly disjoint from the `deepseek-v4.1-flash-1017` training teacher and all Qwen evaluation models), passed deterministic extractive span verification (`124/124`), and had the **13 most ambiguous borderline rows** (condition/action boundaries, passive `actor: null`, pronoun resolution, multi-clause splits) audited and accepted by the human author. The remaining 111 rows were not individually human-labeled.
- **Independent Blind 15-Row LLM-vs-LLM Consistency Check:** A fresh, isolated LLM annotator (disjoint model family, zero access to gold labels or predictions) blindly labeled a stratified 15-row subset (`9` normative, `4` lowercase traps, `2` other non-normative):
  - Binary normative-vs-`[]` Cohen's $\kappa = 1.0000$ (`100.0%` raw agreement)
  - Clause F1 = `100.0%`
  - Span Strict F1 = `97.62%` (`1 / 70` field-level disagreement, on pronoun resolution)
  - *Caveat:* This measures **LLM-vs-LLM guideline consistency**, not independent human inter-annotator reliability; two LLMs reading the same written rubric can share systematic biases.
- **Small Slice Sizes:** Fine-grained slices (`n=20` non-null condition clauses, `n=21` passive-actor clauses, `n=20` multi-clause paragraphs, `n=45` hard-negative paragraphs, `n=4` boilerplate rows) carry wider uncertainty and should be treated as **directional** alongside the 2,000-resample paired bootstrap 95% confidence intervals in `RESULTS.md`.
