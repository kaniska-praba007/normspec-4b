# NormSpec-4B — MVP Phase-Wise Execution Guide

## MVP Definition of Done (Ship Before Any Stretch Work)
- Clean, decontaminated RFCXML v3 dataset (16 train RFC families, 4 held-out eval RFC families; RFC >= 8651; <20% per RFC).
- 1,050–1,300 programmatically verified extractive training rows audited in Adaption Visualize (public Visualize Collection link).
- 1 completed AutoScientist LoRA run on `Qwen/Qwen3.5-4B` (Apache-2.0) with remapped + merged weights verified against base.
- 120 LLM-annotated, human-audited held-out gold paragraphs (see `eval/IAA.md` for provenance) scored deterministically across all 4 systems (Regex floor, stock `Qwen/Qwen3.5-4B`, hosted large baseline, `NormSpec-4B`) with paired bootstrap 95% CIs, per-RFC table, 15-item blind re-label check, and ~10-error taxonomy.
- Public release on Hugging Face (merged weights, remapped LoRA, `gold_labels.jsonl` + fetch script, Model Card) and Kaggle Models, submitted on HackCulture at least 3 hours before deadline.

**MVP Cut Line (DO NOT BUILD unless Phases 0–6 are 100% done early):**
- Second AutoScientist training run
- Kaggle interactive comparison notebook
- GGUF / 4-bit quantization exports
- Training on >1,500 verified rows

---

## Phase 0: Environment, Repo Scaffold & Zero-Cost Probe (Hours 0–1)
- [x] **0.1** Confirm live HackCulture portal deadline (with timezone) and exact required submission URLs; record them in `docs/SUBMISSION_CHECKLIST.md`.
- [x] **0.2** Create directory tree: `scripts/`, `data/raw_xml/`, `data/processed/`, `eval/`, `logs/`, `docs/`, `artifacts/`.
- [x] **0.3** Create `.gitignore` ignoring `.env`, `data/raw_xml/`, `artifacts/`, `*.tgz`, `*.safetensors`, `*.bin`, `.venv/`, `__pycache__/`.
- [x] **0.4** Create `requirements.txt` (`adaption>=0.16.0`, `lxml`, `requests`, `pydantic`, `python-dotenv`, `scikit-learn`, `numpy`, `tqdm`, `huggingface_hub`, `kaggle`, `torch`, `transformers`, `peft`, `safetensors`, `accelerate`), set up `.venv`, and install dependencies.
- [x] **0.5** Write and run `scripts/00_probe_adaption.py` (ZERO CREDITS): call `client.autoscientist.list_models()`, print full metadata for `Qwen/Qwen3.5-4B` (ID, LoRA support, context limit, `train_with_reasoning`), and save to `logs/model_probe.json`.
- **Exit Gate:** `Qwen/Qwen3.5-4B` confirmed available in `logs/model_probe.json`; `.venv` clean; 0 credits spent.

---

## Phase 1: Canonical RFCXML v3 Corpus & Decontamination (Hours 1–3)
- [x] **1.1** Write `scripts/01_fetch_rfcxml.py` following `docs/RFCXML_V3_NOTES.md`:
  - Download & cache `https://www.rfc-editor.org/rfc-index.xml`.
  - Filter to non-obsoleted IETF Standards Track RFCs with `rfc_number >= 8651`.
  - Parse `<obsoletes>` and `<updates>` graphs to lock **4 held-out eval RFC families** (default candidates: RFC 9110, RFC 9000, RFC 9449, RFC 9421—verify zero graph overlap) and **16 disjoint train RFC families**.
  - Fetch `https://www.rfc-editor.org/rfc/rfc{num}.xml` for all 20 RFCs and verify the RFC 8174 string on the full XML before stripping `<boilerplate>`, `<abstract>`, `<back>`, `<artwork>`, and `<sourcecode>`.
  - Extract `<t>` paragraphs using `"".join(t_elem.itertext())`, capturing `(rfc_number, pn, section_title, text)`.
  - Enforce strictly **< 20% of total paragraphs sampled per RFC** (TLP 5.0 compliance).
  - Tag each paragraph into 4 heuristic buckets: `normative_candidate`, `lowercase_trap`, `bcp14_boilerplate`, `other_non_normative`.
- [x] **1.2** Build stratified splits:
  - `data/processed/train_unlabeled.jsonl`: ~1,600–1,800 paragraphs (~70% `normative_candidate`, ~30% non-boilerplate hard negatives; exclude `bcp14_boilerplate` from headline traps or cap to <= 10 rows).
  - `eval/eval_unlabeled.jsonl`: 120 stratified paragraphs across the 4 held-out RFC families (~75 normative candidates including compound/passive/conditional clauses, ~45 non-boilerplate hard negatives) + `eval/boilerplate_sanity.jsonl` (4–8 BCP 14 boilerplate paragraphs kept strictly separate).
- [x] **1.3** Run 8-gram + Jaccard (>= 0.80) decontamination between `train_unlabeled.jsonl` and `eval_unlabeled.jsonl`; drop any colliding train rows and write `data/processed/decontamination_report.json`.
- **Exit Gate:** All 20 RFCXML v3 files parse cleanly; per-RFC share < 20% verified; `decontamination_report.json` reports `0` train/eval leaks; row counts printed.

---

## Phase 2: Guidelines, Verifier & 20-Row Pilot Probe (Hours 3–5)
- [x] **2.1** Finalize `docs/ANNOTATION_GUIDELINES.md` with exact span-boundary rules (`quote`, `modality`, `actor`, `condition`, `action`, passive voice -> `actor: null`, unconditional -> `condition: null`, multi-clause splitting, non-normative -> `[]`) and 5 calibrated few-shot examples.
- [x] **2.2** Copy the exact span rules and 5 few-shot examples verbatim into `docs/BLUEPRINT.md` (guarantees zero span-convention drift between gold labels and synthetic teacher).
- [x] **2.3** Write `scripts/02_verify_labels.py` (deterministic structural & extractive hygiene gate) plus unit tests on 10 hand-crafted edge cases:
  - Valid JSON array (plus deterministic markdown-fence strip repair logged separately).
  - Exact schema keys and valid 11-keyword `modality` enum.
  - `modality` keyword appears verbatim in `quote` (uppercase).
  - Every non-null span (`quote`, `actor`, `condition`, `action`) is an exact substring of the input paragraph (with whitespace normalization).
  - Empty array `[]` required for non-normative outputs; deduplicate identical objects within a paragraph.
- [x] **2.4** Run a 20-row pilot (`scripts/03_generate_train.py --pilot`):
  - Call `datasets.adapt(..., prompt_rephrase=False, estimate=True)` on 20 stratified train rows using `docs/BLUEPRINT.md` as `brand_controls.blueprint`.
  - Log `estimated_credits` and `available_credits` to `logs/credit_probes.json`.
- [x] **[HUMAN GATE 1]** Review pilot credit quote with user. Decide whether to run full label generation via `datasets.adapt` (`prompt_rephrase=False`) OR via Adaption Responses API fallback (`deepseek-v4-flash` / `glm-5.3-flash`, ~1–2 credits) + raw upload. Confirm `PROCEED`.
- **Exit Gate:** `02_verify_labels.py` passes 10/10 unit tests; pilot credit quote logged; user approved generation path.

---

## Phase 3: Train Set Generation, Verification & Visualize Audit (Hours 5–9)
*[PARALLEL HUMAN TRACK: User begins hand-labeling `eval/eval_unlabeled.jsonl` -> `eval/gold_labels.jsonl` (120 rows, 100% by hand) while Phase 3 & Phase 4 compute runs.]*
*[DEVIATION (user-authorized): gold labels were annotated by an LLM agent and the 13 most ambiguous rows were human-audited; 124/124 pass `02_verify_labels.py`. Provenance documented in `eval/IAA.md`.]*

- [x] **3.1** Execute `scripts/03_generate_train.py --full` using the approved path (with `idempotency_key` logged to `logs/runs_log.json`).
- [x] **3.2** Run `scripts/02_verify_labels.py` on the generated train completions, dropping any row failing schema, modality, or substring checks. Save `data/processed/train_verified.jsonl` and `data/processed/verification_stats.json`.
- [x] **3.3** Assert **1,050 <= len(train_verified) <= 1,500** (strictly above AutoScientist's 1,000-row SFT floor). Verify ~25–35% of verified rows are empty-array `[]` hard negatives and all 11 modalities are represented where present.
- [x] **3.4** Format `data/processed/train_autoscientist.jsonl` with exact `prompt` (system + section title + paragraph) and `completion` (compact JSON string) columns and upload via `client.datasets.upload_file(...)`. Record `dataset_id` in `logs/runs_log.json`.
- [x] **3.5** **[HUMAN GATE 2]** Open the uploaded dataset in **Adaption Visualize** web UI, manually spot-check 20 rows (normative + hard negatives), verify modality/length balance, and save the public **Visualize Collection URL** in `docs/SUBMISSION_CHECKLIST.md`.
- **Exit Gate:** >= 1,050 verified rows uploaded; `dataset_id` logged; Visualize Collection URL saved.

---

## Phase 4: AutoScientist Training & Baselines in Parallel (Hours 9–17)
- [x] **4.1** Write `scripts/04_train_autoscientist.py`:
  - Configure `model="Qwen/Qwen3.5-4B"`, `training_method="instruction"`, `max_iterations=3`, `augmentation_domain_rows=0`, `augmentation_general_rows=0`, `idempotency_key="normspec-run-1"`.
  - Print exact request payload and UI/API credit estimate.
- [x] **[HUMAN GATE 3]** Confirm AutoScientist training credit estimate leaves ~25% reserve. User replies `PROCEED`.
- [x] **4.2** Launch `scripts/04_train_autoscientist.py`, save full launch config + `run.id` to `logs/runs_log.json`, and poll safely (treating `succeeded`, `failed`, `cancelled`, `eval_failed` as terminal; resume polling if 4-hr wait times out—never double-launch).
- [x] **4.3** *(While AutoScientist trains)* Write `scripts/05_eval_baselines.py` covering all 3 baselines on `eval/eval_unlabeled.jsonl` + `eval/boilerplate_sanity.jsonl`:
  - **Baseline 1 (Floor):** Deterministic RFC 2119/8174 regex + clause-splitting heuristic.
  - **Baseline 2 (Primary):** Stock `Qwen/Qwen3.5-4B` (greedy decoding, `temperature=0.0`, NO grammar-constrained decoding, identical prompt template as training).
  - **Baseline 3 (Hosted Reference):** `qwen3.5-397b` (or `gemma-4-31b-it`) via Adaption Responses API (< 1 credit for 120 rows; print token estimate first).
- [x] **4.4** Save raw model outputs to `eval/preds_regex.jsonl`, `eval/preds_base_4b.jsonl`, and `eval/preds_hosted_large.jsonl`.
- **Exit Gate:** AutoScientist Run 1 reaches `succeeded`; `artifacts/best-checkpoint.tgz` downloaded via `with_streaming_response.download(run.id)`; all 3 baseline prediction files generated; user finishes 120-row `eval/gold_labels.jsonl`.

---

## Phase 5: Qwen3.5 Remap, Merge & Deterministic Evaluation (Hours 17–21)
- [x] **5.1** Write and run `scripts/06_remap_and_merge.py`:
  - Extract `artifacts/best-checkpoint.tgz`.
  - Inspect `adapter_model.safetensors` keys; remap `base_model.model.model.language_model.layers.*` -> `model.layers.*` and save clean LoRA to `artifacts/normspec-4b-lora/`.
  - Load base `Qwen/Qwen3.5-4B` + remapped LoRA, **assert non-zero weight diff** against base, and merge into `artifacts/normspec-4b/`.
  - Run a **20-prompt greedy parity check** confirming merged `artifacts/normspec-4b/` matches base + remapped LoRA identically.
- [x] **5.2** Run inference with `NormSpec-4B` on `eval/eval_unlabeled.jsonl` + `eval/boilerplate_sanity.jsonl` (identical prompt, greedy decoding, NO grammar constraints) -> `eval/preds_normspec_4b.jsonl`.
- [x] **5.3** Write and run `scripts/07_score_eval.py` comparing all 4 systems against `eval/gold_labels.jsonl`:
  - Raw JSON validity rate (%) and post-repair JSON validity rate (%).
  - Requirement-level matching (`quote` + `modality` exact/IoU match) macro F1.
  - Per-field deterministic scores (`actor`, `condition`, `action`): **strict SQuAD token F1** AND **lenient span overlap (IoU >= 0.5)**.
  - Headline **hard-negative false-positive rate (FPR)** on non-boilerplate negatives.
  - Separate **BCP 14 boilerplate sanity-check accuracy** (never mixed into headline FPR).
  - **Paired bootstrap 95% CIs** (2,000 resamples over paragraphs) + **per-RFC / RFC-cluster breakdown** across the 4 held-out RFCs.
  - Save full JSON report (`eval/results_summary.json`) and Markdown table (`eval/RESULTS.md`).
- [x] **5.4** **[HUMAN GATE 4]** Complete the **15-paragraph blind re-label** (`scripts/07_score_eval.py --iaa`) to log intra-annotator Cohen's kappa + token F1, and categorize
  - *Status:* AI-vs-AI blind second-annotator check done (`eval/iaa_ai_relabel_15.jsonl`: kappa 1.00, clause F1 100%, span strict F1 97.62%; see `eval/IAA.md`). Human blind re-label pending in separate session. Taxonomy drafted in `eval/ERROR_TAXONOMY.md`.
  - *Original task text:* categorize **~10 representative model errors** into `eval/ERROR_TAXONOMY.md` (compound clauses, cross-sentence conditions, passive actors, span boundary drift).
- **Exit Gate:** Non-zero diff and 20-prompt parity passed; `eval/RESULTS.md`, IAA metrics, and `eval/ERROR_TAXONOMY.md` complete with zero unverified numbers.

---

## Phase 6: Open-Weight Release & Pre-Deadline Freeze (Hours 21–24)
*Hard Freeze Rule: Publish and verify all links at least 3 hours before the HackCulture submission cutoff (submissions cannot be edited once sent).*

- [x] **6.1** Draft `README.md` (Model Card) and `DATASET_CARD.md` with:
  - Apache-2.0 frontmatter (`base_model: Qwen/Qwen3.5-4B`), full 4-system results table with 95% CIs, per-RFC breakdown, and AutoScientist run metadata from `logs/runs_log.json`.
  - Conservative headline claim: *"On an LLM-annotated, human-audited 120-paragraph held-out set from 4 RFC families, improved span-level F1 from X to Y over stock Qwen3.5-4B (95% CI), with false-positive rate Z on hard negatives."*
  - Explicit limitations: small 4-RFC LLM-annotated gold set with only 13 rows human-audited (with published 15-item blind agreement check, AI-vs-AI and human-vs-gold if completed), synthetic teacher provenance, and Qwen3.5 LoRA key-remapping documentation.
  - Visualize Collection URL and 10-error taxonomy.
- [x] **6.2** Prepare TLP 5.0-safe eval release package: `eval/gold_labels.jsonl` keyed by `(rfc_number, pn)` + standalone `scripts/fetch_eval_text.py` (fetching canonical RFCXML v3 text cleanly with IETF attribution) + `data/processed/decontamination_report.json`.
- [x] **6.3** Run a quick 5-minute Hugging Face search to confirm no identical open-weight RFC 2119 extractor was published during the sprint before making any *"to our knowledge"* novelty claim.
- [x] **6.4** Write and run `scripts/08_publish_release.py`:
  - Push `normspec-4b` (merged Apache-2.0 weights), `normspec-4b-lora` (remapped adapter), and `normspec-rfc-eval` (labels + fetch script + decontamination report) to **Hugging Face**.
  - Push `normspec-4b` (or remapped LoRA) to **Kaggle Models** using the legacy 32-character `KAGGLE_KEY` (not `KGAT_`).
- [x] **6.5** Smoke-test loading `<hf_handle>/normspec-4b` cleanly from Hugging Face in a fresh Python process on 3 RFC paragraphs.
- [ ] **[HUMAN GATE 5]** Verify every public URL (HF model, HF adapter, HF eval set, Kaggle model, GitHub repo, Visualize Collection), then submit on HackCulture and post the build summary on LinkedIn.
- **Exit Gate:** All public URLs return HTTP 200; fresh HF load verified; HackCulture confirmation receipt saved.