# HackCulture & LinkedIn Submission Copy — NormSpec-4B

All numbers below match `eval/RESULTS.md` and `eval/results_summary.json` (2,000 paired bootstrap resamples, 0 placeholders, 0 overclaims).

---

## 1. HackCulture Form — Project Title * (Required)

```text
NormSpec-4B: Extractive RFC 2119/8174 Normative Requirement Extractor
```

---

## 2. HackCulture Form — Briefly describe your idea * (Required)

```text
NormSpec-4B is an Apache-2.0 4B model (LoRA fine-tuned on Qwen/Qwen3.5-4B via Adaption AutoScientist; live Adaption interface: https://normspec-4b.adaptionlabs.app) that extracts structured RFC 2119/8174 normative requirements (quote, modality, actor, condition, action) as strict verbatim JSON from IETF RFCXML v3 paragraphs without grammar-constrained decoding. Built with Adaption Blueprint, Responses API (deepseek-v4.1-flash-1017 teacher + deterministic span verifier: 1,551 verified rows, 31.0% hard negatives), Visualize (dataset d3150a05-16dd-4108-b9ae-559973af6347), and AutoScientist (Run a8ec5bd9-16fb-4a8c-ad71-25d03dc71791, 256/256 Qwen3.5 LoRA keys remapped, 20/20 merge parity) across 16 disjoint RFC 8651+ families (0 shared 8-grams with eval).

On an LLM-annotated, human-audited (13 borderline rows) 120-paragraph held-out benchmark across 4 disjoint RFC families (RFC 9000, 9110, 9421, 9449; blind 15-row LLM-vs-LLM consistency check: kappa=1.00, 97.6% Span Strict F1), NormSpec-4B improved Span Strict F1 from 33.7 to 86.7 (+53.0, 95% paired bootstrap CI [+42.6, +63.6]), Clause F1 from 49.1 to 96.6 (+47.6, CI [+35.4, +61.5]), and raw JSON validity from 88.3% to 100.0% over stock Qwen/Qwen3.5-4B, with a 6.7% hard-negative false-positive rate (3/45 lowercase traps; 4/4 BCP 14 boilerplate accuracy). Against hosted qwen3.5-397b under a fixed 6,144-token output cap, NormSpec-4B eliminates thinking-budget exhaustion (100.0% vs. 87.5% valid JSON; +12.5 Span Strict F1 [+3.6, +21.1]), while 397B keeps 0.0% hard-negative FPR and matches on its 105 valid-JSON rows (86.7 Span Strict). Against a deterministic RFC 2119 regex floor, regex leads on keyword-driven Clause F1 (99.0 vs. 96.6, CI [-4.7, -0.5]) and 0.0% FPR, while NormSpec-4B matches overall Span Strict F1 (86.7 vs. 86.8, CI [-4.5, +4.1]) with directional gains on Active Actor (92.7 vs. 86.3) and Action (92.9 vs. 89.9) spans.
```

---

## 3. Public Release Links (Verify HTTP 200 in Incognito Before Submitting)

- **Live Adaption Interface:** https://normspec-4b.adaptionlabs.app
- **Hugging Face Model (Merged Apache-2.0):** https://huggingface.co/pkaniska3000/normspec-4b
- **Hugging Face LoRA Adapter (Remapped PEFT):** https://huggingface.co/pkaniska3000/normspec-4b-lora
- **Hugging Face Eval Benchmark (TLP 5.0-safe):** https://huggingface.co/datasets/pkaniska3000/normspec-rfc-eval
- **Kaggle Model (Remapped LoRA, Apache-2.0):** https://www.kaggle.com/models/kaniskapraba007/normspec-4b
- **GitHub Repository:** `https://github.com/<YOUR_GITHUB_HANDLE>/normspec-4b`
- **Adaption Visualize Dataset ID:** `d3150a05-16dd-4108-b9ae-559973af6347` *(paste your saved public Visualize Collection URL into the form if sharing externally)*

---

## 4. LinkedIn Build Post (Copy-Paste Ready)

```text
Built and open-sourced NormSpec-4B (Apache-2.0) for the Adaption × HackCulture sprint: a 4B model fine-tuned on Qwen/Qwen3.5-4B with Adaption AutoScientist to extract structured RFC 2119 / RFC 8174 normative requirements (quote, modality, actor, condition, action) as verbatim JSON from IETF RFCXML v3 specifications—with zero grammar-constrained decoding.

How we built it on Adaption:
• Corpus & Hygiene: 16 training RFCXML v3 families (RFC 8651+, <20% TLP 5.0 sampling cap) strictly decontaminated (0 shared 8-grams) against 4 held-out evaluation families (RFC 9000 QUIC, RFC 9110 HTTP, RFC 9421 HTTP Signatures, RFC 9449 OAuth DPoP).
• Verifier-Gated Synthetic Data: Generated labels via Adaption Responses API (deepseek-v4.1-flash-1017, isolated from Qwen baselines) + a deterministic verbatim-substring & span-boundary gate -> 1,551 verified rows (31% hard negatives), audited in Adaption Visualize and trained via AutoScientist LoRA.
• Engineering Catch: Remapped 256/256 Qwen3.5 VLM-prefixed LoRA keys (`model.language_model.layers.*` -> `model.layers.*`) for clean AutoModelForCausalLM loading, verified with 20/20 greedy merge parity.

Results on our 120-paragraph held-out eval set (LLM-annotated, human-audited on 13 borderline rows; 2,000 paired bootstrap resamples):
• vs. Stock Qwen3.5-4B: Span Strict F1 jumped 33.7 -> 86.7 (+53.0, 95% CI [+42.6, +63.6]), Clause F1 49.1 -> 96.6 (+47.6, CI [+35.4, +61.5]), and Raw JSON validity 88.3% -> 100.0%.
• vs. Hosted Qwen3.5-397B (fixed 6,144-token budget): Eliminated reasoning-budget exhaustion (100.0% vs. 87.5% valid JSON; 15/15 397B failures burned all 6,144 thinking tokens) for +12.5 unconditional Span Strict F1 [+3.6, +21.1] and +22.4 Active Actor F1 [+7.7, +35.7], while 397B held 0.0% hard-negative FPR and matched 86.7 Span Strict on its 105 valid rows.
• vs. Deterministic Regex Floor: Keyword regex rightly wins Clause F1 (99.0 vs. 96.6) and 0.0% FPR, while NormSpec-4B matches overall Span Strict F1 (86.7 vs. 86.8) with directional gains on Active Actor (92.7 vs. 86.3) and Action (92.9 vs. 89.9) boundaries—making a regex pre-filter + 4B extractor complementary.
• Honest tradeoffs: Fine-tuning raised lowercase hard-negative FPR from 0.0% to 6.7% (3/45 traps, mostly lowercase "is required to"), and passive-voice `actor: null` accuracy is 52.4% (11/21).

Open weights, live Adaption interface, remapped LoRA, Kaggle Model, and TLP 5.0-compliant eval set + scorer:
🔗 Live Adaption App: https://normspec-4b.adaptionlabs.app
🔗 HF Model (Merged 4B): https://huggingface.co/pkaniska3000/normspec-4b
🔗 HF LoRA Adapter: https://huggingface.co/pkaniska3000/normspec-4b-lora
🔗 Kaggle Model: https://www.kaggle.com/models/kaniskapraba007/normspec-4b
🔗 Eval Benchmark: https://huggingface.co/datasets/pkaniska3000/normspec-rfc-eval
🔗 Code & Scorer: https://github.com/<YOUR_GITHUB_HANDLE>/normspec-4b

#Adaption #HackCulture #OpenSourceAI #NLP #IETF #RFC #Qwen #MachineLearning
```
