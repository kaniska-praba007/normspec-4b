# NormSpec-4B Evaluation Results

Evaluated on **120** held-out RFC paragraphs (RFC 9110, 9000, 9449, 9421) with **2000** paired bootstrap resamples (95% CIs). BCP 14 boilerplate (4 rows) is tracked strictly separately.

## Headline Comparison

| System | Raw JSON % | Repaired JSON % | Clause F1 (95% CI) | Span Strict F1 (95% CI) | Span Lenient IoU>=0.5 (95% CI) | Hard-Neg FPR % (95% CI) | Boilerplate Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Regex Floor | 100.0% | 100.0% | 99.0 (96.9–100.0) | 86.8 (83.4–90.3) | 85.8 (81.9–89.6) | 0.0% (0.0–0.0) | 4/4 (100%) |
| Qwen3.5-4B (Base) | 88.3% | 88.3% | 49.1 (36.0–60.4) | 33.7 (24.4–42.6) | 30.6 (21.7–39.6) | 0.0% (0.0–0.0) | 4/4 (100%) |
| Qwen3.5-397B (Hosted) | 87.5% | 87.5% | 83.3 (74.7–91.0) | 74.2 (65.8–82.5) | 73.3 (64.6–82.0) | 0.0% (0.0–0.0) | 4/4 (100%) |
| NormSpec-4B (Ours) | 100.0% | 100.0% | 96.6 (93.5–99.0) | 86.7 (81.8–91.2) | 86.6 (81.5–91.2) | 6.7% (0.0–14.8) | 4/4 (100%) |

## Per-Field Deterministic Scores (Strict Token F1 / Lenient IoU >= 0.5)

| System | Actor Strict | Actor Lenient | Condition Strict | Condition Lenient | Action Strict | Action Lenient |
|---|---:|---:|---:|---:|---:|---:|
| Regex Floor | 83.3 | 83.5 | 87.4 | 87.4 | 89.9 | 86.4 |
| Qwen3.5-4B (Base) | 41.4 | 40.2 | 22.3 | 22.6 | 37.4 | 28.9 |
| Qwen3.5-397B (Hosted) | 68.5 | 67.8 | 73.3 | 73.3 | 80.8 | 78.9 |
| NormSpec-4B (Ours) | 84.1 | 84.1 | 83.1 | 83.1 | 92.9 | 92.8 |

## Hard Linguistic Slices (No `null == null` Inflation)

| System | Cond Det P / R / F1 | Non-Null Cond Tok F1 (n=20) | Passive Actor Null Acc (n=21) | Active Actor Strict F1 (n=82) | Multi-Clause Para F1 (n=20) |
|---|---:|---:|---:|---:|---:|
| Regex Floor | 66.7 / 80.0 / 72.7 | 80.0 | 71.4% (matched: 71.4%) | 86.3 | 97.9 |
| Qwen3.5-4B (Base) | 15.2 / 25.0 / 18.9 | 23.5 | 0.0% (matched: 0.0%) | 40.1 | 54.0 |
| Qwen3.5-397B (Hosted) | 65.4 / 85.0 / 73.9 | 85.0 | 19.1% (matched: 30.8%) | 70.3 | 71.8 |
| NormSpec-4B (Ours) | 56.7 / 85.0 / 68.0 | 85.0 | 52.4% (matched: 52.4%) | 92.7 | 95.7 |

> **Note on slice sample sizes:** Small evaluation slices (`n=20` non-null condition clauses, `n=21` passive-actor clauses, `n=20` multi-clause paragraphs, `n=45` non-boilerplate hard negatives, `n=4` BCP 14 boilerplate sanity rows) carry wider uncertainty and should be interpreted as **directional** alongside their 95% bootstrap confidence intervals.

## Paired Bootstrap Delta: NormSpec-4B minus Stock Qwen3.5-4B (2,000 resamples)

| Metric | Stock 4B | NormSpec-4B | Delta | 95% CI | CI Excludes 0? |
|---|---:|---:|---:|---:|:---:|
| Clause F1 | 49.1 | 96.6 | +47.6 | [+35.4, +61.5] | **YES** |
| Span Strict F1 | 33.7 | 86.7 | +53.0 | [+42.6, +63.6] | **YES** |
| Span Lenient F1 (IoU>=0.5) | 30.6 | 86.6 | +56.0 | [+45.5, +66.1] | **YES** |
| Hard-Neg FPR % (lower is better) | 0.0 | 6.7 | +6.7 | [+0.0, +14.8] | no |
| Action Strict F1 | 37.4 | 92.9 | +55.5 | [+45.0, +66.8] | **YES** |
| Condition Det F1 | 18.9 | 68.0 | +49.1 | [+25.0, +71.4] | **YES** |
| Non-Null Cond Tok F1 (n=20, directional) | 23.5 | 85.0 | +61.5 | [+30.1, +88.9] | **YES** |
| Passive Actor Null Acc (n=21, directional) | 0.0 | 52.4 | +52.4 | [+27.8, +73.7] | **YES** |
| Active Actor Strict F1 (n=82) | 40.1 | 92.7 | +52.6 | [+38.2, +67.0] | **YES** |
| Multi-Clause Para F1 (n=20, directional) | 54.0 | 95.7 | +41.7 | [+20.6, +66.7] | **YES** |

## Paired Bootstrap Delta: NormSpec-4B minus Regex Floor (2,000 resamples)

| Metric | Regex Floor | NormSpec-4B | Delta | 95% CI | CI Excludes 0? |
|---|---:|---:|---:|---:|:---:|
| Clause F1 | 99.0 | 96.6 | -2.4 | [-4.7, -0.5] | **YES** |
| Span Strict F1 | 86.8 | 86.7 | -0.2 | [-4.5, +4.1] | no |
| Span Lenient F1 (IoU>=0.5) | 85.8 | 86.6 | +0.9 | [-3.7, +5.2] | no |
| Hard-Neg FPR % (lower is better) | 0.0 | 6.7 | +6.7 | [+0.0, +14.8] | no |
| Action Strict F1 | 89.9 | 92.9 | +3.1 | [-0.7, +6.8] | no |
| Condition Det F1 | 72.7 | 68.0 | -4.7 | [-21.9, +11.3] | no |
| Non-Null Cond Tok F1 (n=20, directional) | 80.0 | 85.0 | +5.0 | [-11.8, +23.1] | no |
| Passive Actor Null Acc (n=21, directional) | 71.4 | 52.4 | -19.1 | [-55.0, +15.8] | no |
| Active Actor Strict F1 (n=82) | 86.3 | 92.7 | +6.3 | [-3.7, +17.8] | no |
| Multi-Clause Para F1 (n=20, directional) | 97.9 | 95.7 | -2.2 | [-5.6, +0.0] | no |

## Paired Bootstrap Delta: NormSpec-4B minus Qwen3.5-397B Hosted (2,000 resamples)

| Metric | Qwen3.5-397B | NormSpec-4B | Delta | 95% CI | CI Excludes 0? |
|---|---:|---:|---:|---:|:---:|
| Clause F1 | 83.3 | 96.6 | +13.3 | [+5.0, +22.3] | **YES** |
| Span Strict F1 | 74.2 | 86.7 | +12.5 | [+3.6, +21.1] | **YES** |
| Span Lenient F1 (IoU>=0.5) | 73.3 | 86.6 | +13.3 | [+4.0, +22.2] | **YES** |
| Hard-Neg FPR % (lower is better) | 0.0 | 6.7 | +6.7 | [+0.0, +14.8] | no |
| Action Strict F1 | 80.8 | 92.9 | +12.2 | [+3.5, +21.1] | **YES** |
| Condition Det F1 | 73.9 | 68.0 | -5.9 | [-25.8, +12.1] | no |
| Non-Null Cond Tok F1 (n=20, directional) | 85.0 | 85.0 | +0.0 | [-20.0, +19.2] | no |
| Passive Actor Null Acc (n=21, directional) | 19.1 | 52.4 | +33.3 | [+0.0, +61.3] | no |
| Active Actor Strict F1 (n=82) | 70.3 | 92.7 | +22.4 | [+7.7, +35.7] | **YES** |
| Multi-Clause Para F1 (n=20, directional) | 71.8 | 95.7 | +23.9 | [+6.7, +45.1] | **YES** |

## Per-RFC Breakdown (Clause F1 / Span Strict F1 / Hard-Neg FPR %)

| System | RFC 9000 (QUIC) | RFC 9110 (HTTP) | RFC 9421 (HTTP Sig) | RFC 9449 (DPoP) |
|---|---|---|---|---|
| Regex Floor | 100.0 / 90.9 / 0.0% | 96.4 / 81.1 / 0.0% | 100.0 / 86.0 / 0.0% | 100.0 / 91.3 / 0.0% |
| Qwen3.5-4B (Base) | 66.7 / 52.8 / 0.0% | 68.1 / 45.8 / 0.0% | 19.5 / 7.8 / 0.0% | 30.8 / 19.6 / 0.0% |
| Qwen3.5-397B (Hosted) | 93.6 / 89.4 / 0.0% | 88.0 / 73.7 / 0.0% | 65.3 / 57.1 / 0.0% | 88.2 / 78.4 / 0.0% |
| NormSpec-4B (Ours) | 98.0 / 87.8 / 8.3% | 94.5 / 88.0 / 0.0% | 98.4 / 84.2 / 7.7% | 94.7 / 87.3 / 11.1% |
