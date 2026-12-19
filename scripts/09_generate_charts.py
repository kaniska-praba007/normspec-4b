"""Zero-dependency high-DPI PNG chart generator reading directly from eval/results_summary.json.

Uses Windows built-in .NET System.Drawing (GDI+ HighQuality anti-aliasing + Segoe UI typography)
so zero external plotting wheels are required.

Outputs (2x Retina / 300-DPI class PNGs):
  docs/figures/headline_comparison.png
  docs/figures/paired_deltas_forest.png
  docs/figures/per_rfc_and_slices.png
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "eval" / "results_summary.json"
FIG_DIR = ROOT / "docs" / "figures"

COLORS = {
    "Qwen3.5-4B (Base)": "#94a3b8",
    "Qwen3.5-397B (Hosted)": "#f59e0b",
    "Regex Floor": "#475569",
    "NormSpec-4B (Ours)": "#0284c7",
}
SHORT_NAMES = {
    "Qwen3.5-4B (Base)": "Stock Qwen3.5-4B",
    "Qwen3.5-397B (Hosted)": "Qwen3.5-397B (6,144-tok cap)",
    "Regex Floor": "Regex + Clause Floor",
    "NormSpec-4B (Ours)": "NormSpec-4B (Ours, 4B)",
}
ORDER = [
    "Qwen3.5-4B (Base)",
    "Qwen3.5-397B (Hosted)",
    "Regex Floor",
    "NormSpec-4B (Ours)",
]

PS_RENDERER = r"""
param([string]$SpecPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$spec = Get-Content -Raw -Encoding UTF8 $SpecPath | ConvertFrom-Json
foreach ($canvas in $spec.canvases) {
    $bmp = New-Object System.Drawing.Bitmap([int]$canvas.width, [int]$canvas.height)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::ClearTypeGridFit
    $g.Clear([System.Drawing.ColorTranslator]::FromHtml($canvas.bg))

    $sfCenter = New-Object System.Drawing.StringFormat
    $sfCenter.Alignment = [System.Drawing.StringAlignment]::Center
    $sfCenter.LineAlignment = [System.Drawing.StringAlignment]::Center

    $sfLeft = New-Object System.Drawing.StringFormat
    $sfLeft.Alignment = [System.Drawing.StringAlignment]::Near
    $sfLeft.LineAlignment = [System.Drawing.StringAlignment]::Center

    $sfRight = New-Object System.Drawing.StringFormat
    $sfRight.Alignment = [System.Drawing.StringAlignment]::Far
    $sfRight.LineAlignment = [System.Drawing.StringAlignment]::Center

    foreach ($op in $canvas.ops) {
        $col = [System.Drawing.ColorTranslator]::FromHtml($op.color)
        if ($op.kind -eq 'rect') {
            $b = New-Object System.Drawing.SolidBrush($col)
            $g.FillRectangle($b, [float]$op.x, [float]$op.y, [float]$op.w, [float]$op.h)
            $b.Dispose()
            if ($op.border) {
                $p = New-Object System.Drawing.Pen([System.Drawing.ColorTranslator]::FromHtml($op.border), [float]$op.bw)
                $g.DrawRectangle($p, [float]$op.x, [float]$op.y, [float]$op.w, [float]$op.h)
                $p.Dispose()
            }
        }
        elseif ($op.kind -eq 'line') {
            $p = New-Object System.Drawing.Pen($col, [float]$op.lw)
            if ($op.dashed) { $p.DashStyle = [System.Drawing.Drawing2D.DashStyle]::Dash }
            $g.DrawLine($p, [float]$op.x1, [float]$op.y1, [float]$op.x2, [float]$op.y2)
            $p.Dispose()
        }
        elseif ($op.kind -eq 'circle') {
            $r = [float]$op.r
            if ($op.fill) {
                $fb = New-Object System.Drawing.SolidBrush([System.Drawing.ColorTranslator]::FromHtml($op.fill))
                $g.FillEllipse($fb, [float]($op.cx - $r), [float]($op.cy - $r), [float](2*$r), [float](2*$r))
                $fb.Dispose()
            }
            $p = New-Object System.Drawing.Pen($col, [float]$op.lw)
            $g.DrawEllipse($p, [float]($op.cx - $r), [float]($op.cy - $r), [float](2*$r), [float](2*$r))
            $p.Dispose()
        }
        elseif ($op.kind -eq 'text') {
            $style = [System.Drawing.FontStyle]::Regular
            if ($op.bold) { $style = [System.Drawing.FontStyle]::Bold }
            $font = New-Object System.Drawing.Font('Segoe UI', [float]$op.size, $style, [System.Drawing.GraphicsUnit]::Pixel)
            $b = New-Object System.Drawing.SolidBrush($col)
            $sf = $sfCenter
            if ($op.align -eq 'left') { $sf = $sfLeft }
            elseif ($op.align -eq 'right') { $sf = $sfRight }
            $pt = New-Object System.Drawing.PointF([float]$op.x, [float]$op.y)
            $g.DrawString([string]$op.text, $font, $b, $pt, $sf)
            $b.Dispose()
            $font.Dispose()
        }
    }
    $g.Dispose()
    $bmp.Save([string]$canvas.out, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
}
"""


def add_legend(ops: list[dict[str, Any]], cx: float, y: float) -> None:
    items = [(COLORS[k], SHORT_NAMES[k]) for k in ORDER]
    total_w = 1160.0
    start_x = cx - total_w / 2.0
    ops.append({"kind": "rect", "x": start_x - 20, "y": y - 22, "w": total_w + 40, "h": 44, "color": "#f8fafc", "border": "#cbd5e1", "bw": 1.5})
    xs = [start_x + 10, start_x + 250, start_x + 585, start_x + 870]
    for (col, label), ix in zip(items, xs):
        ops.append({"kind": "rect", "x": ix, "y": y - 9, "w": 24, "h": 18, "color": col})
        ops.append({"kind": "text", "x": ix + 32, "y": y, "text": label, "size": 18, "bold": "Ours" in label, "color": "#0f172a", "align": "left"})


def build_headline_canvas(data: dict[str, Any]) -> dict[str, Any]:
    W, H = 2200, 1060
    ops: list[dict[str, Any]] = []
    ops.append({"kind": "text", "x": W / 2, "y": 44, "text": "NormSpec-4B: Held-Out RFCXML v3 Extraction Benchmark (120 Paragraphs, 4 Disjoint RFC Families)", "size": 30, "bold": True, "color": "#0f172a", "align": "center"})
    ops.append({"kind": "text", "x": W / 2, "y": 84, "text": "Greedy decoding, zero grammar constraints  |  Whiskers: 2,000-resample 95% bootstrap CIs  |  Hard-Neg FPR: 0.0% (baselines) vs. 6.7% (NormSpec-4B, 3/45 traps)", "size": 18.5, "bold": False, "color": "#475569", "align": "center"})
    add_legend(ops, W / 2, 138)

    left, right, top, bottom = 140.0, W - 70.0, 210.0, H - 135.0
    plot_h = bottom - top

    def y_of(val: float) -> float:
        return bottom - (val / 110.0) * plot_h

    for yv in (0, 20, 40, 60, 80, 100):
        yy = y_of(yv)
        ops.append({"kind": "line", "x1": left, "y1": yy, "x2": right, "y2": yy, "color": "#cbd5e1" if yv == 0 else "#e2e8f0", "lw": 1.8 if yv == 0 else 1.3, "dashed": yv != 0})
        ops.append({"kind": "text", "x": left - 16, "y": yy, "text": f"{yv}%", "size": 18, "bold": False, "color": "#475569", "align": "right"})
    ops.append({"kind": "line", "x1": left, "y1": top, "x2": left, "y2": bottom, "color": "#94a3b8", "lw": 1.8, "dashed": False})

    metrics = [
        ("raw_json_valid_pct", "Raw JSON Validity", "(% Valid Output)", None),
        ("clause_f1", "Clause F1", "(with 95% CI)", "clause_f1"),
        ("span_strict_f1", "Span Strict F1", "(with 95% CI)", "span_strict_f1"),
        ("active_actor_strict_f1", "Active Actor F1", "(n = 82 Clauses)", None),
        ("action_strict_f1", "Action Strict F1", "(All Clauses)", None),
    ]
    group_w = (right - left) / len(metrics)
    bar_w = 66.0
    gap = 8.0

    for gi, (mk, l1, l2, ci_k) in enumerate(metrics):
        gx = left + (gi + 0.5) * group_w
        ops.append({"kind": "text", "x": gx, "y": bottom + 34, "text": l1, "size": 21, "bold": True, "color": "#0f172a", "align": "center"})
        ops.append({"kind": "text", "x": gx, "y": bottom + 62, "text": l2, "size": 17, "bold": False, "color": "#64748b", "align": "center"})

        total_bw = 4 * bar_w + 3 * gap
        sx = gx - total_bw / 2.0
        for bi, sys_key in enumerate(ORDER):
            s = data["systems"][sys_key]
            v = float(s["metrics"][mk])
            bx = sx + bi * (bar_w + gap)
            by = y_of(v)
            bh = bottom - by
            ops.append({"kind": "rect", "x": bx, "y": by, "w": bar_w, "h": bh, "color": COLORS[sys_key]})

            label_y = by - 16
            if ci_k and ci_k in s["ci_95"]:
                lo, hi = s["ci_95"][ci_k]
                ylo, yhi = y_of(lo), y_of(hi)
                cx = bx + bar_w / 2.0
                ops.append({"kind": "line", "x1": cx, "y1": ylo, "x2": cx, "y2": yhi, "color": "#0f172a", "lw": 2.4, "dashed": False})
                ops.append({"kind": "line", "x1": cx - 9, "y1": ylo, "x2": cx + 9, "y2": ylo, "color": "#0f172a", "lw": 2.4, "dashed": False})
                ops.append({"kind": "line", "x1": cx - 9, "y1": yhi, "x2": cx + 9, "y2": yhi, "color": "#0f172a", "lw": 2.4, "dashed": False})
                label_y = yhi - 16

            ops.append({"kind": "text", "x": bx + bar_w / 2.0, "y": label_y, "text": f"{v:.1f}", "size": 17.5, "bold": sys_key == "NormSpec-4B (Ours)", "color": "#0f172a", "align": "center"})

    return {"width": W, "height": H, "bg": "#ffffff", "out": str(FIG_DIR / "headline_comparison.png"), "ops": ops}


def build_forest_canvas(data: dict[str, Any]) -> dict[str, Any]:
    W, H = 2400, 1080
    ops: list[dict[str, Any]] = []
    ops.append({"kind": "text", "x": W / 2, "y": 44, "text": "Paired Bootstrap 95% Confidence Intervals (2,000 Resamples Over 120 Held-Out Paragraphs)", "size": 30, "bold": True, "color": "#0f172a", "align": "center"})
    ops.append({"kind": "text", "x": W / 2, "y": 84, "text": "Filled circles = 95% CI excludes 0   |   Open circles = 95% CI includes/touches 0   |   *Small slices (n=20, n=21) are directional", "size": 19, "bold": False, "color": "#475569", "align": "center"})

    rows_spec = [
        ("clause_f1", "Clause F1"),
        ("span_strict_f1", "Span Strict F1"),
        ("span_lenient_f1", "Span Lenient (IoU >= 0.5)"),
        ("action_strict_f1", "Action Strict F1"),
        ("active_actor_strict_f1", "Active Actor F1 (n=82)"),
        ("passive_actor_acc", "Passive Actor Null (n=21*)"),
        ("cond_det_f1", "Condition Det F1"),
        ("cond_nonnull_tok_f1", "Non-Null Cond Tok F1 (n=20*)"),
        ("multiclause_clause_f1", "Multi-Clause Para F1 (n=20*)"),
        ("hard_neg_fpr_pct", "Hard-Neg FPR % (lower better)"),
    ]
    panels = [
        ("NormSpec-4B_minus_Base4B", "NormSpec-4B minus Stock 4B", "(Base-Model Fine-Tuning Lift)", -20.0, 102.0, [-20, 0, 20, 40, 60, 80]),
        ("NormSpec-4B_minus_Hosted397B", "NormSpec-4B minus Qwen3.5-397B", "(Fixed 6,144-Token Output Budget)", -35.0, 76.0, [-20, 0, 20, 40, 60]),
        ("NormSpec-4B_minus_Regex", "NormSpec-4B minus Regex Floor", "(Keyword Detection vs. Semantic Spans)", -64.0, 38.0, [-60, -40, -20, 0, 20]),
    ]

    label_col_w = 360.0
    top, bottom = 195.0, H - 105.0
    row_h = (bottom - top) / len(rows_spec)
    panel_gap = 45.0
    avail_w = W - label_col_w - 70.0 - 2 * panel_gap
    pw = avail_w / 3.0

    for ri, (_, rlabel) in enumerate(rows_spec):
        ry = top + (ri + 0.5) * row_h
        if ri % 2 == 0:
            ops.append({"kind": "rect", "x": 30, "y": ry - row_h / 2, "w": W - 60, "h": row_h, "color": "#f8fafc"})
        ops.append({"kind": "text", "x": label_col_w - 18, "y": ry, "text": rlabel, "size": 19.5, "bold": True, "color": "#0f172a", "align": "right"})

    for pi, (dkey, t1, t2, vmin, vmax, ticks) in enumerate(panels):
        px0 = label_col_w + pi * (pw + panel_gap)
        px1 = px0 + pw
        ops.append({"kind": "text", "x": (px0 + px1) / 2, "y": 135, "text": t1, "size": 22, "bold": True, "color": "#0f172a", "align": "center"})
        ops.append({"kind": "text", "x": (px0 + px1) / 2, "y": 164, "text": t2, "size": 17.5, "bold": False, "color": "#64748b", "align": "center"})
        ops.append({"kind": "rect", "x": px0, "y": top, "w": pw, "h": bottom - top, "color": "#00000000", "border": "#cbd5e1", "bw": 1.5})

        def x_of(v: float) -> float:
            return px0 + ((v - vmin) / (vmax - vmin)) * pw

        for tk in ticks:
            tx = x_of(float(tk))
            is_zero = tk == 0
            ops.append({"kind": "line", "x1": tx, "y1": top, "x2": tx, "y2": bottom, "color": "#475569" if is_zero else "#e2e8f0", "lw": 2.2 if is_zero else 1.2, "dashed": True})
            ops.append({"kind": "text", "x": tx, "y": bottom + 26, "text": f"{tk:+d}" if tk != 0 else "0", "size": 17, "bold": is_zero, "color": "#334155", "align": "center"})
        ops.append({"kind": "text", "x": (px0 + px1) / 2, "y": bottom + 60, "text": "Paired Delta (percentage points)", "size": 17.5, "bold": False, "color": "#475569", "align": "center"})

        dmap = data["paired_deltas"][dkey]
        for ri, (mk, _) in enumerate(rows_spec):
            ry = top + (ri + 0.5) * row_h
            e = dmap[mk]
            delta = float(e["delta"])
            lo, hi = float(e["ci_95"][0]), float(e["ci_95"][1])
            sig = bool(e["excludes_zero"])
            if mk == "hard_neg_fpr_pct":
                col = "#dc2626" if delta > 0 else "#16a34a"
            else:
                col = "#0284c7" if (sig and delta > 0) else ("#d97706" if (sig and delta < 0) else "#64748b")

            xlo, xhi, xd = x_of(lo), x_of(hi), x_of(delta)
            ops.append({"kind": "line", "x1": xlo, "y1": ry, "x2": xhi, "y2": ry, "color": col, "lw": 3.6, "dashed": False})
            ops.append({"kind": "line", "x1": xlo, "y1": ry - 7, "x2": xlo, "y2": ry + 7, "color": col, "lw": 2.4, "dashed": False})
            ops.append({"kind": "line", "x1": xhi, "y1": ry - 7, "x2": xhi, "y2": ry + 7, "color": col, "lw": 2.4, "dashed": False})
            ops.append({"kind": "circle", "cx": xd, "cy": ry, "r": 7.5, "color": col, "fill": col if sig else "#ffffff", "lw": 2.8})
            ops.append({"kind": "text", "x": min(xhi + 10, px1 - 58), "y": ry, "text": f"{delta:+.1f}", "size": 17, "bold": sig, "color": col, "align": "left"})

    return {"width": W, "height": H, "bg": "#ffffff", "out": str(FIG_DIR / "paired_deltas_forest.png"), "ops": ops}


def build_per_rfc_and_slices_canvas(data: dict[str, Any]) -> dict[str, Any]:
    W, H = 2400, 1040
    ops: list[dict[str, Any]] = []
    ops.append({"kind": "text", "x": W / 2, "y": 44, "text": "Unseen Protocol Generalization & Hard Linguistic Slices (No null == null Inflation)", "size": 30, "bold": True, "color": "#0f172a", "align": "center"})
    add_legend(ops, W / 2, 108)

    top, bottom = 215.0, H - 145.0
    plot_h = bottom - top

    def draw_grouped_panel(px0: float, px1: float, title: str, groups: list[tuple[str, str, dict[str, float]]]) -> None:
        ops.append({"kind": "text", "x": (px0 + px1) / 2, "y": 172, "text": title, "size": 23, "bold": True, "color": "#0f172a", "align": "center"})

        def y_of(v: float) -> float:
            return bottom - (v / 108.0) * plot_h

        for yv in (0, 20, 40, 60, 80, 100):
            yy = y_of(yv)
            ops.append({"kind": "line", "x1": px0, "y1": yy, "x2": px1, "y2": yy, "color": "#cbd5e1" if yv == 0 else "#e2e8f0", "lw": 1.8 if yv == 0 else 1.2, "dashed": yv != 0})
            ops.append({"kind": "text", "x": px0 - 14, "y": yy, "text": f"{yv}%", "size": 17, "bold": False, "color": "#475569", "align": "right"})
        ops.append({"kind": "line", "x1": px0, "y1": top, "x2": px0, "y2": bottom, "color": "#94a3b8", "lw": 1.8, "dashed": False})

        gw = (px1 - px0) / len(groups)
        bw, gap = 46.0, 6.0
        for gi, (l1, l2, vals_by_sys) in enumerate(groups):
            gx = px0 + (gi + 0.5) * gw
            ops.append({"kind": "text", "x": gx, "y": bottom + 32, "text": l1, "size": 19.5, "bold": True, "color": "#0f172a", "align": "center"})
            ops.append({"kind": "text", "x": gx, "y": bottom + 58, "text": l2, "size": 16.5, "bold": False, "color": "#64748b", "align": "center"})
            sx = gx - (4 * bw + 3 * gap) / 2.0
            for bi, sys_key in enumerate(ORDER):
                v = float(vals_by_sys[sys_key])
                bx = sx + bi * (bw + gap)
                by = y_of(v)
                ops.append({"kind": "rect", "x": bx, "y": by, "w": bw, "h": max(2.0, bottom - by), "color": COLORS[sys_key]})
                ops.append({"kind": "text", "x": bx + bw / 2.0, "y": by - 14, "text": f"{v:.1f}", "size": 16, "bold": sys_key == "NormSpec-4B (Ours)", "color": "#0f172a", "align": "center"})

    rfc_groups = [
        ("RFC 9000", "(QUIC, n=32)", {s: data["systems"][s]["per_rfc"]["9000"]["span_strict_f1"] for s in ORDER}),
        ("RFC 9110", "(HTTP, n=32)", {s: data["systems"][s]["per_rfc"]["9110"]["span_strict_f1"] for s in ORDER}),
        ("RFC 9421", "(HTTP Sig, n=32)", {s: data["systems"][s]["per_rfc"]["9421"]["span_strict_f1"] for s in ORDER}),
        ("RFC 9449", "(OAuth DPoP, n=24)", {s: data["systems"][s]["per_rfc"]["9449"]["span_strict_f1"] for s in ORDER}),
    ]
    slice_groups = [
        ("Non-Null Cond", "Token F1 (n=20*)", {s: data["systems"][s]["metrics"]["cond_nonnull_tok_f1"] for s in ORDER}),
        ("Passive Actor", "Null Acc (n=21*)", {s: data["systems"][s]["metrics"]["passive_actor_acc"] for s in ORDER}),
        ("Active Actor", "Strict F1 (n=82)", {s: data["systems"][s]["metrics"]["active_actor_strict_f1"] for s in ORDER}),
        ("Multi-Clause", "Para F1 (n=20*)", {s: data["systems"][s]["metrics"]["multiclause_clause_f1"] for s in ORDER}),
    ]

    draw_grouped_panel(115.0, 1140.0, "A. Span Strict F1 Across 4 Held-Out Protocol Families", rfc_groups)
    draw_grouped_panel(1290.0, 2335.0, "B. Hard Linguistic Slices (Zero Null-Match Inflation)", slice_groups)
    ops.append({"kind": "text", "x": W / 2, "y": H - 28, "text": "*Small evaluation slices (n=20, n=21) carry wider uncertainty and are directional; see paired bootstrap 95% CIs.", "size": 17.5, "bold": False, "color": "#475569", "align": "center"})

    return {"width": W, "height": H, "bg": "#ffffff", "out": str(FIG_DIR / "per_rfc_and_slices.png"), "ops": ops}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    spec = {
        "canvases": [
            build_headline_canvas(data),
            build_forest_canvas(data),
            build_per_rfc_and_slices_canvas(data),
        ]
    }
    with tempfile.TemporaryDirectory() as td:
        spec_file = Path(td) / "spec.json"
        ps_file = Path(td) / "render.ps1"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        ps_file.write_text(PS_RENDERER, encoding="utf-8")
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file), "-SpecPath", str(spec_file)],
            check=True,
        )

    for c in spec["canvases"]:
        p = Path(c["out"])
        assert p.exists() and p.stat().st_size > 10_000, f"Failed to render {p}"
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
