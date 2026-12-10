#!/usr/bin/env python3
"""Dependency-free (Pillow) MA100 plots for the P9-G revised G1 runs.

Produces PNGs with the same names as plot_p9g_revised.py so report links
stay stable even when matplotlib is unavailable.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLORS = {"dqn": (31, 119, 180), "sac": (255, 127, 14), "ppo": (44, 160, 44)}
STYLE_DASH = {"G1-A": None, "G1-B": [12, 8]}
METRICS = [
    ("reward", "Episode reward (MA100)", "reward_ma100", 0.0),
    ("success", "Train SR (MA100, %)", "sr_ma100", 100.0),
    ("d_sum_ms", "Cumulative E2E delay ms (MA100)", "e2e_ms_ma100", 0.0),
    ("latency_regret_mean", "Latency regret ms (MA100)", "regret_ma100", 0.0),
    ("g_ref", "Unified reference reward (MA100)", "gref_ma100", 0.0),
]
ALGOS = ("dqn", "sac", "ppo")
W, H = 1400, 560
L, R, T, B = 90, 40, 40, 70


def load(p):
    rows = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def ma100(vals):
    out = []
    for i in range(len(vals)):
        seg = [v for v in vals[max(0, i - 99):i + 1] if v is not None]
        out.append(sum(seg) / len(seg) if len(seg) >= 20 else None)
    return out


def series(rows, col):
    ep = [r["episode"] for r in rows]
    vals = [None if r.get(col) is None else float(r[col]) for r in rows]
    if col == "success":
        vals = [None if v is None else v * 100.0 for v in vals]
    return ep, ma100(vals)


def draw_chart(out, title, ylab, curves, ymin=None, ymax=None):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=17)
        small = ImageFont.load_default(size=14)
    except TypeError:
        font = small = ImageFont.load_default()
    px0, py0, px1, py1 = L, T, W - R, H - B
    allv = [v for c in curves for v in c[2] if v is not None]
    if not allv:
        img.save(out); return
    lo = min(allv) if ymin is None else ymin
    hi = max(allv) if ymax is None else ymax
    if hi <= lo:
        hi = lo + 1.0
    pad = (hi - lo) * 0.08
    lo -= pad; hi += pad
    d.rectangle([px0, py0, px1, py1], outline=(60, 60, 60))
    for k in range(6):
        y = py1 - (py1 - py0) * k / 5.0
        val = lo + (hi - lo) * k / 5.0
        d.line([px0, y, px1, y], fill=(230, 230, 230))
        d.text((8, y - 8), f"{val:.2f}", fill=(50, 50, 50), font=small)
    epmax = max((max(c[1]) for c in curves if c[1]), default=4000)
    for k in range(6):
        x = px0 + (px1 - px0) * k / 5.0
        val = epmax * k / 5.0
        d.text((x - 18, py1 + 8), f"{int(val)}", fill=(50, 50, 50), font=small)
    d.text((W // 2 - 60, H - 26), "Episode", fill=(30, 30, 30), font=font)
    d.text((8, 10), title, fill=(20, 20, 20), font=font)
    d.text((8, 32), ylab, fill=(80, 80, 80), font=small)
    lx = px0 + 20
    for label, ep, ys, color, dash in curves:
        pts = []
        for e, v in zip(ep, ys):
            if v is None:
                continue
            x = px0 + (px1 - px0) * (e / epmax if epmax else 0)
            y = py1 - (py1 - py0) * ((v - lo) / (hi - lo))
            pts.append((x, y))
        if not pts:
            continue
        if dash:
            # simple dashed: draw every other segment
            for i in range(0, len(pts) - 1, 2):
                d.line([pts[i], pts[i + 1]], fill=color, width=3)
        else:
            d.line(pts, fill=color, width=3)
        d.rectangle([lx, py1 + 30, lx + 26, py1 + 38], fill=color)
        d.text((lx + 32, py1 + 26), label, fill=(40, 40, 40), font=small)
        lx += 220
    img.save(out)


def main():
    root = Path(__file__).resolve().parents[1] / "runs"
    out = Path(__file__).resolve().parents[1] / "reports/plots/g1_dqn_sac"
    out.mkdir(parents=True, exist_ok=True)
    groups = ["G1-A", "G1-B"]
    algos = ["dqn", "sac"]
    data = {(g, a): load(root / g / a / "history.jsonl") for g in groups for a in algos}
    for g in groups:
        for col, ylab, stem, _ in METRICS:
            curves = []
            for a in algos:
                ep, ys = series(data[(g, a)], col)
                if ep:
                    curves.append((a.upper(), ep, ys, COLORS[a], STYLE_DASH.get(g)))
            draw_chart(out / f"{g}_{stem}.png", f"{g} — {ylab}", ylab, curves)
        # 3-panel summary (stacked)
        imgs = [Image.open(out / f"{g}_{stem}.png")
                for _, _, stem, _ in METRICS[:3]]
        combo = Image.new("RGB", (W, H * 3), "white")
        for i, im in enumerate(imgs):
            combo.paste(im, (0, i * H))
        combo.save(out / f"{g}_summary_3panel.png")
    for col, ylab, stem, _ in METRICS:
        curves = []
        for g in groups:
            for a in algos:
                ep, ys = series(data[(g, a)], col)
                if ep:
                    curves.append((f"{g}-{a.upper()}", ep, ys, COLORS[a],
                                   STYLE_DASH.get(g)))
        draw_chart(out / f"cross_{stem}.png", f"A/B — {ylab}", ylab, curves)
    print("wrote", out)


if __name__ == "__main__":
    main()
