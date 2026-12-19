---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
language:
  - en
datasets:
  - pkaniska3000/normspec-rfc-eval
tags:
  - lora
  - peft
  - ietf
  - rfc
  - rfc2119
  - rfc8174
  - information-extraction
  - qwen3.5
  - adaption
  - autoscientist
---

# NormSpec-4B-LoRA: Remapped PEFT LoRA Adapter for `Qwen/Qwen3.5-4B`

This repository provides the **clean, key-remapped PEFT LoRA adapter** (`r=16, lora_alpha=32`) produced by **Adaption AutoScientist** Run `a8ec5bd9-16fb-4a8c-ad71-25d03dc71791` for extracting structured RFC 2119 / RFC 8174 normative requirements as strict verbatim JSON.

- **Live Adaption Interface:** [`normspec-4b.adaptionlabs.app`](https://normspec-4b.adaptionlabs.app)
- **Merged Standalone Weights:** [`pkaniska3000/normspec-4b`](https://huggingface.co/pkaniska3000/normspec-4b)
- **Kaggle Model Mirror (Remapped LoRA):** [`kaniskapraba007/normspec-4b`](https://www.kaggle.com/models/kaniskapraba007/normspec-4b)
- **Held-Out Evaluation Benchmark:** [`pkaniska3000/normspec-rfc-eval`](https://huggingface.co/datasets/pkaniska3000/normspec-rfc-eval)
- **GitHub Repository:** [`kaniska-praba007/normspec-4b`](https://github.com/kaniska-praba007/normspec-4b)

## Qwen3.5 VLM-Prefix Key Remapping Applied (`256 / 256` Tensors)

AutoScientist exports Qwen3.5 LoRA checkpoints from its VLM wrapper with `base_model.model.model.language_model.layers.*` tensor prefixes and `togethercomputer/Qwen3.5-4B` in `adapter_config.json`. All **256/256** LoRA tensors in this repository have already been remapped to standard `base_model.model.model.layers.*` (`base_model_name_or_path: "Qwen/Qwen3.5-4B"`), verified with zero missing/unexpected keys, non-zero weight diff against base `Qwen/Qwen3.5-4B`, and **20/20 exact greedy output parity** against the merged model.

## Loading with `peft` (`enable_thinking=False`)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen3.5-4B"
lora_id = "pkaniska3000/normspec-4b-lora"

tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, lora_id).eval()
```

---

**NormSpec-4B** is an Apache-2.0 4B language model (`Qwen/Qwen3.5-4B` LoRA fine-tuned via **Adaption AutoScientist**) for extracting structured **RFC 2119 / RFC 8174** normative requirements (`quote`, `modality`, `actor`, `condition`, `action`) as strict verbatim JSON arrays from IETF RFCXML v3 paragraphs—without grammar-constrained decoding.

- **Live Adaption Interface:** [`normspec-4b.adaptionlabs.app`](https://normspec-4b.adaptionlabs.app)
- **Merged Weights (Apache-2.0):** [`pkaniska3000/normspec-4b`](https://huggingface.co/pkaniska3000/normspec-4b)
- **Remapped PEFT LoRA Adapter (HF):** [`pkaniska3000/normspec-4b-lora`](https://huggingface.co/pkaniska3000/normspec-4b-lora)
- **Kaggle Model (Remapped LoRA, Apache-2.0):** [`kaniskapraba007/normspec-4b`](https://www.kaggle.com/models/kaniskapraba007/normspec-4b)
- **Held-Out Evaluation Benchmark (TLP 5.0-safe):** [`pkaniska3000/normspec-rfc-eval`](https://huggingface.co/datasets/pkaniska3000/normspec-rfc-eval)
- **GitHub Repository:** [`kaniska-praba007/normspec-4b`](https://github.com/kaniska-praba007/normspec-4b)

---

## Executive Summary (Conservative, Verified Findings)

![4-System Headline Comparison](https://raw.githubusercontent.com/kaniska-praba007/normspec-4b/main/docs/figures/headline_comparison.png)

On an LLM-annotated, human-audited (13 borderline rows) **120-paragraph held-out set** across 4 disjoint RFCXML v3 families (**RFC 9000, 9110, 9421, 9449**; 2,000 paired bootstrap resamples, greedy decoding, **no** grammar-constrained decoding):

1. **Significant lift over Stock `Qwen/Qwen3.5-4B` (Headline Base-Model Win):**
   - **Span Strict F1:** improved from **33.7** to **86.7** (**`+53.0`**, 95% paired bootstrap CI **`[+42.6, +63.6]`**).
   - **Clause F1:** improved from **49.1** to **96.6** (**`+47.6`**, 95% CI **`[+35.4, +61.5]`**).
   - **Raw JSON Validity:** improved from **88.3%** to **100.0%** (`120/120` valid raw JSON outputs without grammar constraints).
   - Every extraction slice (`Action Strict +55.5`, `Active Actor +52.6`, `Passive Actor Null +52.4`, `Condition Det +49.1`, `Non-Null Condition Token F1 +61.5`, `Multi-Clause +41.7`) has a 95% paired bootstrap CI excluding 0, at the cost of a **Hard-Negative FPR** increase from **0.0%** to **6.7%** (`3/45` lowercase traps; paired delta `+6.7 [0.0, +14.8]`).

2. **Fixed-Budget Tradeoff vs. Hosted `qwen3.5-397B` (6,144-Token Output Cap):**
   - Under an identical `max_output_tokens=6144` budget, results are **mixed** and reflect a systems/reliability tradeoff:
   - `NormSpec-4B` eliminates reasoning-budget exhaustion (**100.0%** vs. **87.5%** valid JSON; all `15/15` `397B` failures emitted empty output after burning 6,144 internal thinking tokens), driving unconditional gains on **Clause F1** (`96.6` vs. `83.3`, delta **`+13.3 [+5.0, +22.3]`**), **Span Strict F1** (`86.7` vs. `74.2`, **`+12.5 [+3.6, +21.1]`**), **Active Actor F1** (`92.7` vs. `70.3`, **`+22.4 [+7.7, +35.7]`**), and directional lift on **Passive Actor Null** (`52.4%` vs. `19.1%`, **`+33.3 [+0.0, +61.3]`**).
   - Conversely, `qwen3.5-397b` achieves lower **Hard-Neg FPR** (**0.0%** vs. **6.7%**) and higher **Condition Detection F1** (**73.9** vs. **68.0**, delta `-5.9 [-25.8, +12.1]`), and conditional on its `105/120` valid-JSON rows reaches **97.4 Clause F1 / 86.7 Span Strict F1** (matching `NormSpec-4B`).

3. **Mixed / Complementary Comparison vs. Deterministic Regex Floor:**
   - Because RFC 8174 uppercase keywords are lexically explicit, a well-crafted **Regex + clause-splitting heuristic** is a strong baseline rather than a strawman:
   - **Regex wins** on **Clause F1** (**99.0** vs. **96.6**, paired delta **`-2.4 [-4.7, -0.5]`**, CI excludes 0), **Hard-Neg FPR** (**0.0%** vs. **6.7%**), and point estimates for **Condition Detection F1** (`72.7` vs. `68.0`, `-4.7 [-21.9, +11.3]`), **Passive Actor Null** (`71.4%` vs. `52.4%`, `-19.1 [-55.0, +15.8]`), and **Multi-Clause F1** (`97.9` vs. `95.7`, `-2.2 [-5.6, +0.0]`).
   - **`NormSpec-4B` matches overall Span Strict F1** (`86.7` vs. `86.8`, delta **`-0.2 [-4.5, +4.1]`**) and shows directional point-estimate gains (95% CIs include 0) on semantic span boundaries: **Active Actor Strict F1** (`92.7` vs. `86.3`, **`+6.3 [-3.7, +17.8]`**), **Action Strict F1** (`92.9` vs. `89.9`, **`+3.1 [-0.7, +6.8]`**), and **Non-Null Condition Token F1** (`85.0` vs. `80.0`, **`+5.0 [-11.8, +23.1]`**). In practice, an uppercase regex gate (`0.0%` FPR) paired with `NormSpec-4B` span extraction is complementary.

---

## Full 4-System Evaluation Results (`eval/RESULTS.md`)

### Headline Comparison (120 Held-Out Eval Paragraphs; 4 Boilerplate Rows Separate)

| System | Raw JSON % | Repaired JSON % | Clause F1 (95% CI) | Span Strict F1 (95% CI) | Span Lenient IoU>=0.5 (95% CI) | Hard-Neg FPR % (95% CI) | Boilerplate Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Regex Floor | 100.0% | 100.0% | 99.0 (96.9–100.0) | 86.8 (83.4–90.3) | 85.8 (81.9–89.6) | 0.0% (0.0–0.0) | 4/4 (100%) |
| Qwen3.5-4B (Base) | 88.3% | 88.3% | 49.1 (36.0–60.4) | 33.7 (24.4–42.6) | 30.6 (21.7–39.6) | 0.0% (0.0–0.0) | 4/4 (100%) |
| Qwen3.5-397B (Hosted) | 87.5% | 87.5% | 83.3 (74.7–91.0) | 74.2 (65.8–82.5) | 73.3 (64.6–82.0) | 0.0% (0.0–0.0) | 4/4 (100%) |
| **NormSpec-4B (Ours)** | **100.0%** | **100.0%** | **96.6** (93.5–99.0) | **86.7** (81.8–91.2) | **86.6** (81.5–91.2) | **6.7%** (0.0–14.8) | **4/4 (100%)** |

### Hard Linguistic Slices (Stripping Out `null == null` Inflation)

![Unseen Protocol Generalization and Hard Linguistic Slices](https://raw.githubusercontent.com/kaniska-praba007/normspec-4b/main/docs/figures/per_rfc_and_slices.png)

> *Small evaluation slices (`n=20` non-null condition clauses, `n=21` passive-actor clauses, `n=20` multi-clause paragraphs, `n=45` hard negatives, `n=4` boilerplate rows) carry wider uncertainty and should be read as **directional** alongside the 95% bootstrap CIs below.*

| System | Cond Det P / R / F1 | Non-Null Cond Tok F1 (n=20) | Passive Actor Null Acc (n=21) | Active Actor Strict F1 (n=82) | Multi-Clause Para F1 (n=20) |
|---|---:|---:|---:|---:|---:|
| Regex Floor | 66.7 / 80.0 / 72.7 | 80.0 | 71.4% (matched: 71.4%) | 86.3 | 97.9 |
| Qwen3.5-4B (Base) | 15.2 / 25.0 / 18.9 | 23.5 | 0.0% (matched: 0.0%) | 40.1 | 54.0 |
| Qwen3.5-397B (Hosted) | 65.4 / 85.0 / 73.9 | 85.0 | 19.1% (matched: 30.8%) | 70.3 | 71.8 |
| **NormSpec-4B (Ours)** | 56.7 / 85.0 / 68.0 | 85.0 | 52.4% (matched: 52.4%) | 92.7 | 95.7 |

### Paired Bootstrap Deltas (2,000 Resamples)

![Paired Bootstrap 95% CI Forest Plot](https://raw.githubusercontent.com/kaniska-praba007/normspec-4b/main/docs/figures/paired_deltas_forest.png)

| Metric | vs. Stock 4B (`Δ [95% CI]`) | vs. Regex Floor (`Δ [95% CI]`) | vs. Qwen3.5-397B (`Δ [95% CI]`) |
|---|---:|---:|---:|
| Clause F1 | **+47.6** `[+35.4, +61.5]`* | **-2.4** `[-4.7, -0.5]`* | **+13.3** `[+5.0, +22.3]`* |
| Span Strict F1 | **+53.0** `[+42.6, +63.6]`* | -0.2 `[-4.5, +4.1]` | **+12.5** `[+3.6, +21.1]`* |
| Span Lenient F1 (IoU>=0.5) | **+56.0** `[+45.5, +66.1]`* | +0.9 `[-3.7, +5.2]` | **+13.3** `[+4.0, +22.2]`* |
| Hard-Neg FPR % (lower better) | +6.7 `[+0.0, +14.8]` | +6.7 `[+0.0, +14.8]` | +6.7 `[+0.0, +14.8]` |
| Action Strict F1 | **+55.5** `[+45.0, +66.8]`* | +3.1 `[-0.7, +6.8]` | **+12.2** `[+3.5, +21.1]`* |
| Condition Det F1 | **+49.1** `[+25.0, +71.4]`* | -4.7 `[-21.9, +11.3]` | -5.9 `[-25.8, +12.1]` |
| Non-Null Cond Tok F1 (n=20) | **+61.5** `[+30.1, +88.9]`* | +5.0 `[-11.8, +23.1]` | +0.0 `[-20.0, +19.2]` |
| Passive Actor Null Acc (n=21) | **+52.4** `[+27.8, +73.7]`* | -19.1 `[-55.0, +15.8]` | +33.3 `[+0.0, +61.3]` |
| Active Actor Strict F1 (n=82) | **+52.6** `[+38.2, +67.0]`* | +6.3 `[-3.7, +17.8]` | **+22.4** `[+7.7, +35.7]`* |
| Multi-Clause Para F1 (n=20) | **+41.7** `[+20.6, +66.7]`* | -2.2 `[-5.6, +0.0]` | **+23.9** `[+6.7, +45.1]`* |

*\* 95% paired bootstrap confidence interval excludes 0.*

---

## Quickstart (`transformers`, Greedy Decoding, `enable_thinking=False`)

```python
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = """Extract all RFC 2119/8174 normative requirements expressed with UPPERCASE keywords (MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT, RECOMMENDED, NOT RECOMMENDED, MAY, OPTIONAL) from the IETF RFC paragraph below.
Output ONLY a raw JSON array (no markdown fences, no commentary). Output [] if there are no uppercase normative requirements (abstain on lowercase must/should/may, BCP 14 boilerplate, examples, and descriptive prose).
Emit one object per distinct normative clause with exact keys: quote, modality, actor, condition, action.
Rules:
- Prefer two-word modalities (MUST NOT, SHALL NOT, SHOULD NOT, NOT RECOMMENDED) over single-word forms.
- quote: shortest contiguous verbatim clause containing the keyword, actor (if stated), action, and in-clause condition (no trailing period).
- actor: verbatim subject noun phrase, or null if passive/omitted.
- condition: verbatim triggering clause/phrase (may be from another sentence in the paragraph), or null if unconditional.
- action: verbatim verb phrase starting IMMEDIATELY AFTER the modality keyword (do not include the modality keyword).
- Every non-null span must be an exact verbatim substring of the paragraph."""

model_id = "pkaniska3000/normspec-4b"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="auto").eval()

user_msg = (
    f"{SYSTEM_PROMPT}\n\n"
    "Section title: Signature Verification\n\n"
    "Paragraph:\nIf the signature is invalid, the recipient MUST NOT process the message further."
)
prompt = tok.apply_chat_template(
    [{"role": "user", "content": user_msg}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tok(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(json.loads(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)))
```

---

## Adaption Pipeline & Qwen3.5 LoRA Key-Remap Provenance

```mermaid
flowchart LR
    A["RFCXML v3 Corpus (16 Train / 4 Eval Families, <20% TLP 5.0)"] --> B["8-Gram + Jaccard Decontamination (0 Overlaps)"]
    B --> C["Adaption Blueprint + Responses API (deepseek-v4.1-flash-1017)"]
    C --> D["Deterministic Span & Boundary Verifier (1,551 / 1,556 = 99.68%)"]
    D --> E["Adaption Visualize Audit + AutoScientist LoRA (Qwen3.5-4B)"]
    E --> F["256/256 VLM-Prefix Key Remap + 20/20 Merge Parity -> NormSpec-4B"]
```

- **Corpus (`scripts/01_fetch_rfcxml.py`):** 16 disjoint IETF Standards Track RFCXML v3 families (`>= 8651`: `8994, 8995, 9051, 9132, 9420, 9483, 9559, 9580, 9625, 9692, 9711, 9788, 9810, 10002, 10020, 10021`), `< 20%` paragraph and character share per RFC, strictly decontaminated (`0` shared 8-grams, `0` Jaccard collisions) against the 4 held-out eval RFCs (`9000, 9110, 9421, 9449`).
- **Synthetic Teacher + Deterministic Verifier (`scripts/02_verify_labels.py`, `scripts/03_generate_train.py`):** Generated via Adaption Responses API using `deepseek-v4.1-flash-1017` (strictly isolated from Qwen evaluation models) guided by `docs/BLUEPRINT.md`, filtered by a deterministic extractive substring + action-boundary verifier (`1,551 / 1,556 = 99.68%` verified; `31.01%` empty-array `[]` hard negatives; `1,452` clauses across 10 modalities).
- **Adaption Datasets & AutoScientist Run (`logs/runs_log.json`):**
  - Visualize-audited dataset ID: `d3150a05-16dd-4108-b9ae-559973af6347`
  - Raw training dataset ID: `09e08db4-1867-4187-afe9-024fbb5d3779`
  - AutoScientist Run ID: `a8ec5bd9-16fb-4a8c-ad71-25d03dc71791` (`model="Qwen/Qwen3.5-4B"`, `training_method="instruction"`, `max_iterations=3`, `augmentation_domain_rows=0`, `augmentation_general_rows=0`, LoRA `r=16, alpha=32, lr=5e-5, n_epochs=1`).
- **Qwen3.5 LoRA Key Remap (`scripts/06_remap_adapter.py`):** AutoScientist exports Qwen3.5 LoRA weights with VLM-wrapped prefixes (`base_model.model.model.language_model.layers.*`). All `256/256` tensors were remapped to `base_model.model.model.layers.*` for standard `AutoModelForCausalLM` compatibility, verified for non-zero weight diff against base `Qwen/Qwen3.5-4B` and **20/20 exact greedy output parity** between `base + remapped LoRA` and `merge_and_unload()` (`logs/merge_parity_report.json`).

---

## Limitations & Failure Modes (`eval/ERROR_TAXONOMY.md`, `eval/IAA.md`)

1. **Lowercase Hard-Negative Regression (6.7% FPR):** Fine-tuning increased Hard-Neg FPR from `0.0%` (stock 4B) to `6.7%` (`3/45` rows), triggered primarily by lowercase `"is required to"` (`2` rows) and `"should"` (`1` row) being promoted to uppercase modalities.
2. **Passive-Voice Actor Extraction (52.4% Null Accuracy):** On passive clauses (`n=21`, e.g., `"MUST be acknowledged by the server"`), `NormSpec-4B` predicts `actor: null` on `11/21` clauses (`52.4%`, up from `0.0%` on stock 4B and `19.1%` on `397B`, but below Regex's `71.4%`), placing the grammatical patient NP in `actor` on the remaining 10.
3. **Evaluation Gold Provenance & LLM-vs-LLM Consistency:** The 124-row evaluation set was annotated by an independent frontier thinking LLM (disjoint from the DeepSeek training teacher and Qwen baselines), passed 100% deterministic span verification, and had all 13 borderline rows audited by the human author. A blind 15-row second-LLM check (`eval/iaa_ai_relabel_15.jsonl`) yielded $\kappa = 1.0000$, `100.0%` Clause F1, and `97.62%` Span Strict F1—this reflects **LLM-vs-LLM rubric consistency**, not independent human inter-annotator agreement.
4. **Corpus Scope:** Small evaluation slices (`n=20, 21, 45, 4`) are directional; `OPTIONAL` had `0` verified training instances; training paragraphs were capped at `600` characters to maintain TLP 5.0 `< 20%` character-share bounds across 1,556 paragraphs.

---

## Repository Layout

- `scripts/00_probe_adaption.py` — Zero-credit AutoScientist model probe
- `scripts/01_fetch_rfcxml.py` — RFCXML v3 parser, family-disjoint split, TLP `<20%` share & 8-gram/Jaccard decontamination
- `scripts/02_verify_labels.py` — Deterministic schema, modality, action-boundary & verbatim-substring verifier (10/10 unit tests)
- `scripts/03_generate_train.py` — Responses API teacher generation + verifier-guided retry + Adaption upload
- `scripts/04_train_autoscientist.py` — Idempotent AutoScientist launcher, poller & checkpoint downloader
- `scripts/05_eval_baselines.py` — Regex Floor, Stock 4B, and Hosted `qwen3.5-397b` evaluation baselines
- `scripts/06_remap_adapter.py` — Zstd checkpoint extractor & `256/256` Qwen3.5 LoRA tensor key remapper
- `scripts/07_score_eval.py` — Deterministic Hungarian clause matcher, SQuAD/IoU scorer & 2,000-resample paired bootstrap CIs
- `scripts/08_publish_release.py` — TLP 5.0 eval packager & Hugging Face release publisher
- `scripts/fetch_eval_text.py` — Standalone canonical RFCXML v3 text reconstructor for `normspec-rfc-eval`
