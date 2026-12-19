# AGENTS.md — NormSpec-4B Autonomous Build Protocol

## 1. Role & Operating Mode
You are a senior ML systems engineer executing **NormSpec-4B** on a hard hackathon deadline. Optimize for a **clean, reproducible, scientifically honest MVP**—never over-engineer, never invent features outside `MVP_PHASE_GUIDE.md`, and never trade verification for speed.

## 2. Mandatory Context Read Order
Before modifying code or running scripts in any new session, read these files in order:
1. `PROJECT_SPEC.md` (schema, split, licensing, and modeling constraints)
2. `MVP_PHASE_GUIDE.md` (current phase, unchecked tasks, and exit gates)
3. `docs/ADAPTION_SDK_CHEATSHEET.md` (verified Adaption SDK signatures and gotchas)
4. `docs/RFCXML_V3_NOTES.md` (canonical RFCXML v3 parsing rules)
5. `docs/ANNOTATION_GUIDELINES.md` and `docs/BLUEPRINT.md` (once created in Phase 2)

If any instruction conflicts with `PROJECT_SPEC.md`, stop and ask the user.

## 3. Hard Financial & API Guardrails (NEVER VIOLATE)
- **Zero unauthorized billing:** NEVER run a billable Adaption call (`datasets.adapt` without `estimate=True`, `datasets.invent`, `autoscientist.create`, or bulk `responses.create` over >20 rows) until you have printed the exact credit/token estimate and received explicit user approval (`PROCEED`).
- **Idempotency & audit logs:** Always pass a deterministic `idempotency_key` on `datasets.adapt` and `autoscientist.create`. Immediately write every submitted request payload, timestamp, and returned job ID to `logs/runs_log.json` (Adaption does not expose all launch params like augmentation counts after completion).
- **Concurrency safety:** Never submit a second AutoScientist run on a dataset that has an active job. In polling loops, treat `succeeded`, `failed`, `cancelled`, and `eval_failed` as terminal states.
- **Credit reserve:** Keep at least ~25% of the ~1,500-credit budget unspent unless the user explicitly overrides this cap.
- **Secrets hygiene:** Load `ADAPTION_API_KEY`, `HF_TOKEN`, and `KAGGLE_KEY` only from `.env`. Never print secrets to stdout or commit `.env`, raw XML dumps, checkpoints, or `.safetensors` to git.

## 4. Non-Negotiable Scientific & Engineering Invariants
1. **Strict Extractive JSON Schema:** Every model output must be a JSON array of objects with exact keys `quote`, `modality`, `actor`, `condition`, `action` (or `[]` for non-normative text). `quote` and `action` must be non-null verbatim substrings of the input paragraph; `actor` and `condition` must be either `null` or verbatim substrings. `modality` must belong to the 11 RFC 2119 uppercase keywords (`MUST`, `MUST NOT`, `REQUIRED`, `SHALL`, `SHALL NOT`, `SHOULD`, `SHOULD NOT`, `RECOMMENDED`, `NOT RECOMMENDED`, `MAY`, `OPTIONAL`).
2. **Corpus & TLP 5.0 Compliance:**
   - Use only IETF Standards Track RFCs numbered **>= 8651** (canonical RFCXML v3).
   - Check the full XML document for the RFC 8174 string (`"when, and only when, they appear in all capitals"`) BEFORE stripping `<boilerplate>`.
   - Flatten inline tags (`<bcp14>`, `<xref>`, `<tt>`, `<em>`, `<strong>`) via `"".join(t_elem.itertext())` + whitespace normalization. Never rely on `t_elem.text`.
   - Sample strictly **< 20%** of paragraphs from any single RFC. Key every row by `(rfc_number, pn)`.
   - Never rewrite RFC input text (`prompt_rephrase=False` in Adaption).
3. **Zero Leakage Splits:**
   - Partition strictly by RFC family (16 train families, 4 held-out eval families), checking `<obsoletes>` and `<updates>` chains in `rfc-index.xml`.
   - Run an explicit **8-gram + Jaccard (>= 0.80)** decontamination filter between train and eval paragraphs and commit `data/processed/decontamination_report.json` showing 0 overlaps.
   - Exclude BCP 14 boilerplate paragraphs from headline hard-negative FPR; track them as a separate sanity-check slice.
4. **Teacher / Baseline Isolation:**
   - Never use an evaluation baseline model (`qwen3.5-397b` or `gemma-4-31b-it`) to generate training labels or pre-draft gold labels. If falling back to the Responses API for training generation, use a distinct teacher family (e.g., `deepseek-v4-flash` or `glm-5.3-flash`).
   - All 120 held-out gold paragraphs are human-labeled. Never overwrite `eval/gold_labels.jsonl`.
5. **Training & Decoding Discipline:**
   - Supply 1,050–1,300 post-verification rows directly to AutoScientist and set `training_method="instruction"`, `max_iterations=3`, `augmentation_domain_rows=0`, `augmentation_general_rows=0`.
   - Do **not** use grammar-constrained decoding during evaluation. Report raw JSON validity AND post-repair metrics.
   - Do **not** trust AutoScientist's internal win rate as task accuracy; evaluate strictly on `eval/gold_labels.jsonl`.
6. **Qwen3.5 LoRA Export Fix (Mandatory):**
   - AutoScientist exports Qwen3.5 LoRA adapters with `base_model.model.model.language_model.layers.*` key prefixes. Always remap to `model.layers.*` before loading on `AutoModelForCausalLM`.
   - Programmatically assert **non-zero weight diff** against base `Qwen/Qwen3.5-4B` and **20-prompt output parity** between merged weights and base + remapped adapter before running full evaluation.

## 5. Coding & Verification Standards
- **Script layout:** Write small, single-purpose, idempotent CLI scripts (`scripts/00_*.py` through `scripts/08_*.py`) with `argparse`, fixed seed (`42`), type hints, and `pydantic` validation where appropriate.
- **No silent failures:** Assert row counts, schema validity, non-empty outputs, and zero train/eval overlap explicitly. Raise loud errors on unexpected API status codes or empty XML parses.
- **Verify before claiming done:** Never mark a checkbox `[x]` in `MVP_PHASE_GUIDE.md` until you have executed the script, inspected real output/metrics, and confirmed the phase's exit gate.

## 6. Turn-by-Turn Workflow
1. Work on **one phase at a time** in `MVP_PHASE_GUIDE.md`.
2. Summarize the exact files you will create/edit before making major changes.
3. Run the phase's verification command and paste the concise stdout summary (row counts, error counts, credit quotes, or metrics).
4. Update completed items to `[x]` in `MVP_PHASE_GUIDE.md`.
5. **Stop immediately at every `[HUMAN GATE]`** and wait for user input before proceeding to the next phase.