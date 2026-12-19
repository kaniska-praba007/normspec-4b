"""Phase 5A.2 / 5.3 — Deterministic evaluation scorer with paired bootstrap 95% CIs & per-RFC breakdown.

Usage:
  python scripts/07_score_eval.py
  python scripts/07_score_eval.py --iaa eval/iaa_relabel_15.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
GOLD_PATH = ROOT / "eval" / "gold_labels.jsonl"
SUMMARY_JSON = ROOT / "eval" / "results_summary.json"
RESULTS_MD = ROOT / "eval" / "RESULTS.md"
SEED = 42
N_BOOT = 2000

SYSTEM_FILES = [
    ("Regex Floor", ROOT / "eval" / "preds_regex.jsonl"),
    ("Qwen3.5-4B (Base)", ROOT / "eval" / "preds_base_4b.jsonl"),
    ("Qwen3.5-397B (Hosted)", ROOT / "eval" / "preds_hosted_large.jsonl"),
    ("NormSpec-4B (Ours)", ROOT / "eval" / "preds_normspec_4b.jsonl"),
]

MODALITIES = {
    "MUST", "MUST NOT", "REQUIRED", "SHALL", "SHALL NOT", "SHOULD", "SHOULD NOT",
    "RECOMMENDED", "NOT RECOMMENDED", "MAY", "OPTIONAL",
}
KEYS = ("quote", "modality", "actor", "condition", "action")
FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.S | re.I)


def norm_toks(s: str | None) -> list[str]:
    if not s:
        return []
    return re.findall(r"[a-z0-9]+", s.lower())


def squad_f1(g: str | None, p: str | None) -> float:
    if g is None and p is None:
        return 1.0
    if g is None or p is None:
        return 0.0
    gt, pt = norm_toks(g), norm_toks(p)
    if not gt and not pt:
        return 1.0
    if not gt or not pt:
        return 0.0
    common = sum((Counter(gt) & Counter(pt)).values())
    if common == 0:
        return 0.0
    prec = common / len(pt)
    rec = common / len(gt)
    return 2.0 * prec * rec / (prec + rec)


def span_iou_ge_05(g: str | None, p: str | None) -> float:
    if g is None and p is None:
        return 1.0
    if g is None or p is None:
        return 0.0
    gs, ps = set(norm_toks(g)), set(norm_toks(p))
    if not gs and not ps:
        return 1.0
    if not gs or not ps:
        return 0.0
    iou = len(gs & ps) / len(gs | ps)
    return 1.0 if iou >= 0.5 else 0.0


def _valid_clause_list(obj: Any) -> list[dict[str, Any]] | None:
    if not isinstance(obj, list):
        return None
    out: list[dict[str, Any]] = []
    for item in obj:
        if not isinstance(item, dict):
            return None
        if not all(k in item for k in KEYS):
            return None
        out.append(
            {
                "quote": item.get("quote") if isinstance(item.get("quote"), str) else None,
                "modality": str(item.get("modality", "")).strip(),
                "actor": item.get("actor") if isinstance(item.get("actor"), str) and item.get("actor").strip() else None,
                "condition": item.get("condition") if isinstance(item.get("condition"), str) and item.get("condition").strip() else None,
                "action": item.get("action") if isinstance(item.get("action"), str) else None,
            }
        )
    return out


def parse_raw_and_repaired(raw_text: str) -> tuple[bool, bool, list[dict[str, Any]]]:
    s = (raw_text or "").strip()
    # 1. Raw JSON validity (strict, zero repair)
    raw_valid = False
    try:
        parsed = _valid_clause_list(json.loads(s))
        if parsed is not None:
            return True, True, parsed
    except Exception:
        pass

    # 2. Deterministic repair: strip markdown fence or extract outermost [...]
    candidates = []
    m = FENCE_RE.search(s)
    if m:
        candidates.append(m.group(1).strip())
    i, j = s.find("["), s.rfind("]")
    if i != -1 and j > i:
        candidates.append(s[i : j + 1].strip())
    for cand in candidates:
        try:
            parsed = _valid_clause_list(json.loads(cand))
            if parsed is not None:
                return raw_valid, True, parsed
        except Exception:
            continue
    return False, False, []


def match_clauses(gold: list[dict[str, Any]], pred: list[dict[str, Any]]) -> list[tuple[int, int]]:
    if not gold or not pred:
        return []
    cost = np.full((len(gold), len(pred)), 1e6, dtype=float)
    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            if g["modality"] != p["modality"]:
                continue
            qf1 = squad_f1(g["quote"], p["quote"])
            if qf1 < 0.5:
                continue
            af1 = squad_f1(g["action"], p["action"])
            cost[i, j] = -(qf1 + 0.5 * af1)
    ri, ci = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(ri, ci) if cost[i, j] < 0.0]


def score_paragraph(gold_clauses: list[dict[str, Any]], raw_completion: str) -> dict[str, Any]:
    raw_ok, rep_ok, pred_clauses = parse_raw_and_repaired(raw_completion)
    pairs = match_clauses(gold_clauses, pred_clauses) if rep_ok else []
    tp = len(pairs)
    n_g = len(gold_clauses)
    n_p = len(pred_clauses) if rep_ok else 0

    strict_sums = {f: 0.0 for f in ("actor", "condition", "action")}
    lenient_sums = {f: 0.0 for f in ("actor", "condition", "action")}
    for i, j in pairs:
        g, p = gold_clauses[i], pred_clauses[j]
        for f in ("actor", "condition", "action"):
            strict_sums[f] += squad_f1(g[f], p[f])
            lenient_sums[f] += span_iou_ge_05(g[f], p[f])

    is_empty_gold = n_g == 0
    # On empty gold: FP if invalid JSON OR predicted non-empty list
    empty_fp = (not rep_ok) or (n_p > 0) if is_empty_gold else False

    # Hard linguistic slice stats (strip out null==null inflation)
    matched_g_to_p = {i: j for i, j in pairs}
    matched_p_to_g = {j: i for i, j in pairs}

    cond_gold_n = 0
    cond_pred_n = sum(1 for p in pred_clauses if p["condition"] is not None) if rep_ok else 0
    cond_det_tp = 0
    cond_nonnull_f1_sum = 0.0

    passive_gold_n = 0
    passive_correct = 0
    passive_matched_n = 0

    active_gold_n = 0
    active_f1_sum = 0.0

    for i, g in enumerate(gold_clauses):
        p = pred_clauses[matched_g_to_p[i]] if i in matched_g_to_p else None
        if g["condition"] is not None:
            cond_gold_n += 1
            if p is not None and p["condition"] is not None:
                cond_det_tp += 1
                cond_nonnull_f1_sum += squad_f1(g["condition"], p["condition"])
        if g["actor"] is None:
            passive_gold_n += 1
            if p is not None:
                passive_matched_n += 1
                if p["actor"] is None:
                    passive_correct += 1
        else:
            active_gold_n += 1
            if p is not None and p["actor"] is not None:
                active_f1_sum += squad_f1(g["actor"], p["actor"])

    return {
        "raw_ok": raw_ok,
        "rep_ok": rep_ok,
        "n_gold": n_g,
        "n_pred": n_p,
        "tp": tp,
        "strict_sums": strict_sums,
        "lenient_sums": lenient_sums,
        "is_empty_gold": is_empty_gold,
        "empty_fp": empty_fp,
        "cond_gold_n": cond_gold_n,
        "cond_pred_n": cond_pred_n,
        "cond_det_tp": cond_det_tp,
        "cond_nonnull_f1_sum": cond_nonnull_f1_sum,
        "passive_gold_n": passive_gold_n,
        "passive_matched_n": passive_matched_n,
        "passive_correct": passive_correct,
        "active_gold_n": active_gold_n,
        "active_f1_sum": active_f1_sum,
    }


def aggregate_metrics(per_row: list[dict[str, Any]]) -> dict[str, float]:
    n = len(per_row)
    raw_rate = 100.0 * sum(r["raw_ok"] for r in per_row) / max(n, 1)
    rep_rate = 100.0 * sum(r["rep_ok"] for r in per_row) / max(n, 1)
    tp = sum(r["tp"] for r in per_row)
    ng = sum(r["n_gold"] for r in per_row)
    np_ = sum(r["n_pred"] for r in per_row)
    clause_p = tp / np_ if np_ else (1.0 if ng == 0 else 0.0)
    clause_r = tp / ng if ng else (1.0 if np_ == 0 else 0.0)
    clause_f1 = (2.0 * tp / (ng + np_)) if (ng + np_) else 1.0

    denom = ng + np_
    out: dict[str, float] = {
        "raw_json_valid_pct": round(raw_rate, 2),
        "repaired_json_valid_pct": round(rep_rate, 2),
        "clause_p": round(100.0 * clause_p, 2),
        "clause_r": round(100.0 * clause_r, 2),
        "clause_f1": round(100.0 * clause_f1, 2),
    }
    strict_all, lenient_all = [], []
    for f in ("actor", "condition", "action"):
        ss = sum(r["strict_sums"][f] for r in per_row)
        ls = sum(r["lenient_sums"][f] for r in per_row)
        sf1 = (2.0 * ss / denom) if denom else 1.0
        lf1 = (2.0 * ls / denom) if denom else 1.0
        strict_all.append(sf1)
        lenient_all.append(lf1)
        out[f"{f}_strict_f1"] = round(100.0 * sf1, 2)
        out[f"{f}_lenient_f1"] = round(100.0 * lf1, 2)
        out[f"{f}_matched_strict"] = round(100.0 * (ss / tp), 2) if tp else 0.0
        out[f"{f}_matched_lenient"] = round(100.0 * (ls / tp), 2) if tp else 0.0

    out["span_strict_f1"] = round(100.0 * float(np.mean(strict_all)), 2)
    out["span_lenient_f1"] = round(100.0 * float(np.mean(lenient_all)), 2)

    negs = [r for r in per_row if r["is_empty_gold"]]
    out["n_hard_neg"] = len(negs)
    out["hard_neg_fpr_pct"] = round(100.0 * sum(r["empty_fp"] for r in negs) / max(len(negs), 1), 2)

    # Hard linguistic slices (no null==null inflation)
    cg = sum(r["cond_gold_n"] for r in per_row)
    cp = sum(r["cond_pred_n"] for r in per_row)
    ctp = sum(r["cond_det_tp"] for r in per_row)
    c_prec = ctp / cp if cp else 0.0
    c_rec = ctp / cg if cg else 0.0
    c_f1 = (2.0 * ctp / (cg + cp)) if (cg + cp) else 1.0
    out["n_cond_gold"] = cg
    out["cond_det_p"] = round(100.0 * c_prec, 2)
    out["cond_det_r"] = round(100.0 * c_rec, 2)
    out["cond_det_f1"] = round(100.0 * c_f1, 2)
    out["cond_nonnull_tok_f1"] = round(100.0 * sum(r["cond_nonnull_f1_sum"] for r in per_row) / max(cg, 1), 2)

    pg = sum(r["passive_gold_n"] for r in per_row)
    pm = sum(r["passive_matched_n"] for r in per_row)
    pc = sum(r["passive_correct"] for r in per_row)
    out["n_passive_gold"] = pg
    out["passive_actor_acc"] = round(100.0 * pc / max(pg, 1), 2)
    out["passive_actor_matched_acc"] = round(100.0 * pc / max(pm, 1), 2)

    ag = sum(r["active_gold_n"] for r in per_row)
    out["n_active_gold"] = ag
    out["active_actor_strict_f1"] = round(100.0 * sum(r["active_f1_sum"] for r in per_row) / max(ag, 1), 2)

    mc = [r for r in per_row if r["n_gold"] >= 2]
    mc_tp = sum(r["tp"] for r in mc)
    mc_ng = sum(r["n_gold"] for r in mc)
    mc_np = sum(r["n_pred"] for r in mc)
    out["n_multiclause_paras"] = len(mc)
    out["multiclause_clause_f1"] = round(100.0 * (2.0 * mc_tp / (mc_ng + mc_np)) if (mc_ng + mc_np) else 0.0, 2)
    return out


def bootstrap_ci(per_row: list[dict[str, Any]], keys: list[str], n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(per_row)
    vals: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = [per_row[int(i)] for i in idx]
        m = aggregate_metrics(sample)
        for k in keys:
            vals[k].append(m[k])
    return {k: [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)] for k, v in vals.items()}


def paired_delta_ci(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    keys: list[str],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(rows_a)
    deltas: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ma = aggregate_metrics([rows_a[int(i)] for i in idx])
        mb = aggregate_metrics([rows_b[int(i)] for i in idx])
        for k in keys:
            deltas[k].append(ma[k] - mb[k])
    return {k: [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)] for k, v in deltas.items()}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_iaa(gold_map: dict[tuple[int, str], dict[str, Any]], iaa_path: Path) -> None:
    relabels = load_jsonl(iaa_path)
    assert relabels, f"Empty IAA file {iaa_path}"
    y1, y2, rows = [], [], []
    for r in relabels:
        key = (r["rfc_number"], r["pn"])
        g = gold_map[key]
        g_clauses = json.loads(g["completion"])
        p_raw = r.get("completion") or r.get("raw_completion") or "[]"
        _, _, p_clauses = parse_raw_and_repaired(p_raw)
        y1.append(1 if g_clauses else 0)
        y2.append(1 if p_clauses else 0)
        rows.append(score_paragraph(g_clauses, p_raw))
    # Cohen's kappa on binary normative vs empty
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / n
    p1 = sum(y1) / n
    p2 = sum(y2) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    kappa = (po - pe) / (1 - pe) if pe < 1.0 else 1.0
    m = aggregate_metrics(rows)
    print(f"=== Intra-Annotator Agreement ({n} paragraphs) ===")
    print(f"  Binary normative Cohen's kappa: {kappa:.4f} (raw agreement={100*po:.1f}%)")
    print(f"  Clause F1: {m['clause_f1']}% | Span Strict F1: {m['span_strict_f1']}% | Span Lenient F1: {m['span_lenient_f1']}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(GOLD_PATH))
    ap.add_argument("--iaa", default=None, help="Optional 15-paragraph blind re-label JSONL")
    args = ap.parse_args()

    gold_rows = load_jsonl(Path(args.gold))
    eval_gold = [r for r in gold_rows if r.get("split") == "eval"]
    sanity_gold = [r for r in gold_rows if r.get("split") == "boilerplate_sanity"]
    assert len(eval_gold) == 120, f"Expected 120 eval gold rows, got {len(eval_gold)}"
    assert len(sanity_gold) == 4, f"Expected 4 boilerplate_sanity gold rows, got {len(sanity_gold)}"
    gold_map = {(r["rfc_number"], r["pn"]): r for r in gold_rows}

    if args.iaa:
        run_iaa(gold_map, Path(args.iaa))
        return

    ci_keys = ["clause_f1", "span_strict_f1", "span_lenient_f1", "hard_neg_fpr_pct"]
    summary: dict[str, Any] = {
        "n_eval": len(eval_gold),
        "n_boilerplate_sanity": len(sanity_gold),
        "bootstrap_resamples": N_BOOT,
        "systems": {},
        "paired_deltas": {},
    }
    per_sys_rows: dict[str, list[dict[str, Any]]] = {}

    for name, path in SYSTEM_FILES:
        if not path.exists():
            continue
        preds = load_jsonl(path)
        pred_map = {(r["rfc_number"], r["pn"]): r["raw_completion"] for r in preds}
        eval_scores = []
        by_rfc: dict[int, list[dict[str, Any]]] = {}
        for g in eval_gold:
            key = (g["rfc_number"], g["pn"])
            assert key in pred_map, f"{path} missing key {key}"
            sc = score_paragraph(json.loads(g["completion"]), pred_map[key])
            eval_scores.append(sc)
            by_rfc.setdefault(g["rfc_number"], []).append(sc)

        sanity_ok = 0
        for g in sanity_gold:
            key = (g["rfc_number"], g["pn"])
            assert key in pred_map, f"{path} missing sanity key {key}"
            _, rep_ok, parsed = parse_raw_and_repaired(pred_map[key])
            if rep_ok and len(parsed) == 0:
                sanity_ok += 1

        metrics = aggregate_metrics(eval_scores)
        cis = bootstrap_ci(eval_scores, ci_keys)
        rfc_breakdown = {str(rfc): aggregate_metrics(rlist) for rfc, rlist in sorted(by_rfc.items())}
        summary["systems"][name] = {
            "preds_file": str(path.relative_to(ROOT)),
            "metrics": metrics,
            "ci_95": cis,
            "boilerplate_sanity_acc_pct": round(100.0 * sanity_ok / len(sanity_gold), 2),
            "boilerplate_sanity_passed": f"{sanity_ok}/{len(sanity_gold)}",
            "per_rfc": rfc_breakdown,
        }
        per_sys_rows[name] = eval_scores

    delta_keys = [
        "clause_f1",
        "span_strict_f1",
        "span_lenient_f1",
        "hard_neg_fpr_pct",
        "action_strict_f1",
        "cond_det_f1",
        "cond_nonnull_tok_f1",
        "passive_actor_acc",
        "active_actor_strict_f1",
        "multiclause_clause_f1",
    ]

    def _build_delta_table(ref_name: str, ref_col: str) -> dict[str, Any]:
        m_ns = summary["systems"]["NormSpec-4B (Ours)"]["metrics"]
        m_ref = summary["systems"][ref_name]["metrics"]
        dci = paired_delta_ci(per_sys_rows["NormSpec-4B (Ours)"], per_sys_rows[ref_name], delta_keys)
        return {
            k: {
                "normspec": m_ns[k],
                ref_col: m_ref[k],
                "delta": round(m_ns[k] - m_ref[k], 2),
                "ci_95": dci[k],
                "excludes_zero": (dci[k][0] > 0.0) or (dci[k][1] < 0.0),
            }
            for k in delta_keys
        }

    # Paired bootstrap deltas against all 3 reference systems
    if "NormSpec-4B (Ours)" in per_sys_rows:
        if "Qwen3.5-4B (Base)" in per_sys_rows:
            summary["paired_deltas"]["NormSpec-4B_minus_Base4B"] = _build_delta_table("Qwen3.5-4B (Base)", "base_4b")
        if "Regex Floor" in per_sys_rows:
            summary["paired_deltas"]["NormSpec-4B_minus_Regex"] = _build_delta_table("Regex Floor", "regex")
        if "Qwen3.5-397B (Hosted)" in per_sys_rows:
            summary["paired_deltas"]["NormSpec-4B_minus_Hosted397B"] = _build_delta_table("Qwen3.5-397B (Hosted)", "hosted_397b")
    if "Qwen3.5-397B (Hosted)" in per_sys_rows and "Regex Floor" in per_sys_rows:
        summary["paired_deltas"]["Hosted397B_minus_Regex"] = paired_delta_ci(
            per_sys_rows["Qwen3.5-397B (Hosted)"], per_sys_rows["Regex Floor"], ci_keys
        )

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build Markdown report
    lines = [
        "# NormSpec-4B Evaluation Results",
        "",
        f"Evaluated on **120** held-out RFC paragraphs (RFC 9110, 9000, 9449, 9421) with **{N_BOOT}** paired bootstrap resamples (95% CIs). "
        "BCP 14 boilerplate (4 rows) is tracked strictly separately.",
        "",
        "## Headline Comparison",
        "",
        "| System | Raw JSON % | Repaired JSON % | Clause F1 (95% CI) | Span Strict F1 (95% CI) | Span Lenient IoU>=0.5 (95% CI) | Hard-Neg FPR % (95% CI) | Boilerplate Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in summary["systems"].items():
        m, ci = d["metrics"], d["ci_95"]
        lines.append(
            f"| {name} | {m['raw_json_valid_pct']:.1f}% | {m['repaired_json_valid_pct']:.1f}% "
            f"| {m['clause_f1']:.1f} ({ci['clause_f1'][0]:.1f}–{ci['clause_f1'][1]:.1f}) "
            f"| {m['span_strict_f1']:.1f} ({ci['span_strict_f1'][0]:.1f}–{ci['span_strict_f1'][1]:.1f}) "
            f"| {m['span_lenient_f1']:.1f} ({ci['span_lenient_f1'][0]:.1f}–{ci['span_lenient_f1'][1]:.1f}) "
            f"| {m['hard_neg_fpr_pct']:.1f}% ({ci['hard_neg_fpr_pct'][0]:.1f}–{ci['hard_neg_fpr_pct'][1]:.1f}) "
            f"| {d['boilerplate_sanity_passed']} ({d['boilerplate_sanity_acc_pct']:.0f}%) |"
        )

    lines += [
        "",
        "## Per-Field Deterministic Scores (Strict Token F1 / Lenient IoU >= 0.5)",
        "",
        "| System | Actor Strict | Actor Lenient | Condition Strict | Condition Lenient | Action Strict | Action Lenient |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in summary["systems"].items():
        m = d["metrics"]
        lines.append(
            f"| {name} | {m['actor_strict_f1']:.1f} | {m['actor_lenient_f1']:.1f} "
            f"| {m['condition_strict_f1']:.1f} | {m['condition_lenient_f1']:.1f} "
            f"| {m['action_strict_f1']:.1f} | {m['action_lenient_f1']:.1f} |"
        )

    lines += [
        "",
        "## Hard Linguistic Slices (No `null == null` Inflation)",
        "",
        "| System | Cond Det P / R / F1 | Non-Null Cond Tok F1 (n=20) | Passive Actor Null Acc (n=21) | Active Actor Strict F1 (n=82) | Multi-Clause Para F1 (n=20) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, d in summary["systems"].items():
        m = d["metrics"]
        lines.append(
            f"| {name} | {m['cond_det_p']:.1f} / {m['cond_det_r']:.1f} / {m['cond_det_f1']:.1f} "
            f"| {m['cond_nonnull_tok_f1']:.1f} "
            f"| {m['passive_actor_acc']:.1f}% (matched: {m['passive_actor_matched_acc']:.1f}%) "
            f"| {m['active_actor_strict_f1']:.1f} "
            f"| {m['multiclause_clause_f1']:.1f} |"
        )

    lines += [
        "",
        "> **Note on slice sample sizes:** Small evaluation slices (`n=20` non-null condition clauses, `n=21` passive-actor clauses, "
        "`n=20` multi-clause paragraphs, `n=45` non-boilerplate hard negatives, `n=4` BCP 14 boilerplate sanity rows) carry wider "
        "uncertainty and should be interpreted as **directional** alongside their 95% bootstrap confidence intervals.",
    ]

    label_map = {
        "clause_f1": "Clause F1",
        "span_strict_f1": "Span Strict F1",
        "span_lenient_f1": "Span Lenient F1 (IoU>=0.5)",
        "hard_neg_fpr_pct": "Hard-Neg FPR % (lower is better)",
        "action_strict_f1": "Action Strict F1",
        "cond_det_f1": "Condition Det F1",
        "cond_nonnull_tok_f1": "Non-Null Cond Tok F1 (n=20, directional)",
        "passive_actor_acc": "Passive Actor Null Acc (n=21, directional)",
        "active_actor_strict_f1": "Active Actor Strict F1 (n=82)",
        "multiclause_clause_f1": "Multi-Clause Para F1 (n=20, directional)",
    }

    for dkey, title, col_label, ref_col in [
        ("NormSpec-4B_minus_Base4B", "Paired Bootstrap Delta: NormSpec-4B minus Stock Qwen3.5-4B (2,000 resamples)", "Stock 4B", "base_4b"),
        ("NormSpec-4B_minus_Regex", "Paired Bootstrap Delta: NormSpec-4B minus Regex Floor (2,000 resamples)", "Regex Floor", "regex"),
        ("NormSpec-4B_minus_Hosted397B", "Paired Bootstrap Delta: NormSpec-4B minus Qwen3.5-397B Hosted (2,000 resamples)", "Qwen3.5-397B", "hosted_397b"),
    ]:
        if dkey in summary["paired_deltas"]:
            lines += [
                "",
                f"## {title}",
                "",
                f"| Metric | {col_label} | NormSpec-4B | Delta | 95% CI | CI Excludes 0? |",
                "|---|---:|---:|---:|---:|:---:|",
            ]
            for k, v in summary["paired_deltas"][dkey].items():
                sig = "**YES**" if v["excludes_zero"] else "no"
                lines.append(
                    f"| {label_map.get(k, k)} | {v[ref_col]:.1f} | {v['normspec']:.1f} "
                    f"| {v['delta']:+.1f} | [{v['ci_95'][0]:+.1f}, {v['ci_95'][1]:+.1f}] | {sig} |"
                )

    lines += [
        "",
        "## Per-RFC Breakdown (Clause F1 / Span Strict F1 / Hard-Neg FPR %)",
        "",
        "| System | RFC 9000 (QUIC) | RFC 9110 (HTTP) | RFC 9421 (HTTP Sig) | RFC 9449 (DPoP) |",
        "|---|---|---|---|---|",
    ]
    for name, d in summary["systems"].items():
        cells = []
        for rfc in ("9000", "9110", "9421", "9449"):
            rm = d["per_rfc"][rfc]
            cells.append(f"{rm['clause_f1']:.1f} / {rm['span_strict_f1']:.1f} / {rm['hard_neg_fpr_pct']:.1f}%")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    md = "\n".join(lines) + "\n"
    RESULTS_MD.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved {SUMMARY_JSON} and {RESULTS_MD}")


if __name__ == "__main__":
    main()
