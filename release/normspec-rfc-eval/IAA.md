# Gold-Set Provenance & Agreement Check

## Provenance of `eval/gold_labels.jsonl` (read before citing results)
- All 124 rows (120 eval + 4 BCP 14 boilerplate sanity) were **annotated by an LLM agent** (Antigravity session; model setting at labeling time: Gemini Neon), reading each paragraph and following `docs/ANNOTATION_GUIDELINES.md`. No regex/heuristic labeler and no Adaption API calls were used.
- The annotator is distinct from the training teacher (`deepseek-v4.1-flash-1017`) and from the hosted baseline (`qwen3.5-397b` / `gemma-4-31b-it`).
- **Human audit:** the project author reviewed the 13 most ambiguous rows (condition/action splits, inanimate actors vs passive `actor: null`, pronoun resolution, `REQUIRED`, 4-clause compound) and accepted all calls. The remaining 111 rows were **not** individually human-reviewed.
- Verification: `scripts/02_verify_labels.py` → 124/124 pass, 0 failures.

Correct description: **"LLM-annotated, human-audited (13 borderline rows) gold set"** — not "hand-labeled".

## Blind second-annotator agreement (AI vs AI)
- Sample: 15 stratified rows from `eval/eval_unlabeled.jsonl` (9 normative / 4 lowercase-trap / 2 other), seed 42, shuffled, no gold or bucket shown.
- Second annotator: a fresh subagent with no access to gold, predictions, results, or the labeling conversation (model setting: Claude Opus 5.5). Output: `eval/iaa_ai_relabel_15.jsonl` (15/15 pass verifier).
- Command: `python scripts/07_score_eval.py --iaa eval/iaa_ai_relabel_15.jsonl` (the script prints the header "Intra-Annotator Agreement"; this run is actually **inter-annotator, AI-vs-AI**).

| Metric | Value |
|---|---|
| Binary normative-vs-`[]` Cohen's kappa | 1.0000 (raw agreement 100.0%) |
| Clause F1 | 100.0% |
| Span strict F1 | 97.62% |
| Span lenient F1 | 97.62% |
| Field-level disagreements | 1 / 70 fields (14 clauses × 5 fields) |

Only disagreement: `9449::section-6.2-3` `actor` — gold resolves the pronoun to `"the token_type member"`, second annotator kept the literal `"it"`.

## Limitations
- This is **not human reliability**. Two LLM annotators following the same written guideline are likely to share systematic biases, so agreement is an upper bound on what a human-vs-gold check would show.
- Span-level human blind re-labeling remains optional/pending if a human-vs-gold IAA figure is desired before final submission.
