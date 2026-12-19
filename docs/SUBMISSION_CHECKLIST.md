# HackCulture Submission Checklist — NormSpec-4B

## Submission Deadline & Freeze
- **Portal Deadline:** `19 Dec 2026, 11:59 PM`
- **Hard Freeze (3 hours before deadline):** `19 Dec 2026, 8:59 PM`
- **Rule:** Submissions cannot be edited after clicking submit. Every URL below must return HTTP 200 in an incognito browser before submitting.

---

## Required & Optional Form Fields

### 1. Project Title * (Required)
- [ ] Drafted & finalized
- **Value:** `NormSpec-4B: Extractive RFC 2119/8174 Normative Requirement Extractor`

### 2. Briefly describe your idea * (Required)
- [ ] Drafted with final verified numbers (no placeholders)
- **Template (fill X, Y, Z, CI after Phase 5):**
  > NormSpec-4B is an Apache-2.0 4B model (LoRA fine-tuned on Qwen/Qwen3.5-4B via Adaption) that extracts structured RFC 2119/8174 normative requirements (`quote`, `modality`, `actor`, `condition`, `action`) as strict extractive JSON from IETF RFCXML v3 paragraphs, while abstaining on non-normative prose (lowercase RFC 8174 traps, examples, terminology). Built end-to-end with Adaption Blueprint, Visualize, and AutoScientist on 16 disjoint RFC 8651+ families (8-gram/Jaccard decontaminated). On an LLM-annotated, human-audited 120-paragraph held-out set across 4 RFC families, NormSpec-4B improved span-level F1 from X to Y over stock Qwen3.5-4B (95% paired bootstrap CI), with Z% false-positive rate on hard negatives, alongside comparisons against a regex floor and a large hosted baseline.

### 3. Project GitHub repository (Optional — Strongly Recommended)
- [ ] Public repo live with scripts (`00`–`08`), `ANNOTATION_GUIDELINES.md`, `BLUEPRINT.md`, `decontamination_report.json`, and `RESULTS.md`
- **URL:** `https://github.com/<handle>/normspec-4b`

### 4. Social Media post link (LinkedIn) * (Required)
- [ ] Published public post (concise build summary + results table + links to HF/Kaggle/GitHub + tag Adaption & HackCulture)
- **URL:** `https://www.linkedin.com/posts/...`

### 5. Social Media post link (X) (Optional)
- [ ] Optional: cross-post build thread if ahead of schedule; leave blank if pressed for time
- **URL:** `https://x.com/...` (optional)

### 6. Kaggle Link * (Required)
- [ ] Public Kaggle Model uploaded using legacy 32-char `KAGGLE_KEY` (merged Apache-2.0 weights or remapped LoRA + Model Card)
- **URL:** `https://www.kaggle.com/models/<handle>/normspec-4b`

### 7. Hugging Face Link * (Required)
- [ ] Public Hugging Face model repo (`normspec-4b` merged Apache-2.0 weights) with Model Card linking `normspec-4b-lora