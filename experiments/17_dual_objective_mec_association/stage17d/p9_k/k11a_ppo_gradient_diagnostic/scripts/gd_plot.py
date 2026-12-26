#!/usr/bin/env python3
"""Figures 1-7 for K11-A-PPO-Gradient-Diagnostic with source CSVs (PNG>=300dpi + PDF)."""
from __future__ import annotations
import csv, gzip, json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import gd_common as gd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = ROOT / "data"; PLOTS = ROOT / "plots"; SRC = PLOTS / "source"
PLOTS.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
BLUE = "#0072B2"; ORANGE = "#D55E00"; GREEN = "#009E73"; PURPLE = "#CC79A7"; SKY = "#56B4E9"; GRAY = "#666666"


def style():
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
                         "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "axes.grid": True, "grid.color": "#DCDCDC",
                         "grid.linewidth": 0.5, "axes.edgecolor": "#555555", "lines.linestyle": "-"})


def rcsv(name):
    p = DATA / name
    if not p.exists(): return []
    opener = gzip.open if str(name).endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8", errors="replace", newline="") as f:
        return list(csv.DictReader(f))


def f(x, d=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan"): return d
        v = float(x); return v if math.isfinite(v) else d
    except Exception: return d


def save(fig, base, src_rows=None, src_name=None):
    png = PLOTS / f"{base}.png"; pdf = PLOTS / f"{base}.pdf"
    fig.savefig(png, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white"); plt.close(fig)
    if src_rows is not None and src_name:
        gd.write_csv(SRC / src_name, src_rows)
    return {"png": str(png), "pdf": str(pdf), "png_bytes": png.stat().st_size, "pdf_bytes": pdf.stat().st_size}


def m100_series(rows, rew_key, succ_key, lat_key, n=100):
    out = []; rq = []; sq = []; lq = []
    for r in rows:
        ep = int(r["episode"]); rew = f(r.get(rew_key), 0.0); succ = str(r.get(succ_key)).lower() in ("true", "1", "1.0")
        lat = f(r.get(lat_key)) if succ else None
        rq.append(rew); sq.append(1.0 if succ else 0.0); lq.append(lat)
        if len(rq) > n: rq.pop(0); sq.pop(0); lq.pop(0)
        if ep >= n and len(rq) == n:
            lats = [x for x in lq if x is not None]
            out.append({"episode": ep, "reward_m100": sum(rq) / n, "sr_m100": 100.0 * sum(sq) / n,
                        "latency_m100_ms": (sum(lats) / len(lats)) if lats else None})
    return out


def main():
    style()
    s = gd.read_json(DATA / "analysis_summary.json", {}) or {}
    manifest = {"time": gd.now_bjt(), "experiment": "K11-A-PPO-Gradient-Diagnostic", "dpi": 320,
                "style": "white background; unified DejaVu Sans; PNG>=300dpi + PDF + source CSV",
                "figures": {}}
    # ---------- Fig1 reproduction consistency 1x3 ----------
    rep = rcsv("reproduction_consistency.csv")
    rep_n = m100_series(rep, "new_reward", "new_success", "new_latency_ms")
    rep_h = m100_series(rep, "hist_reward", "hist_success", "hist_latency_ms")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.1))
    fig1_src = []
    for i, (key, title, ylab) in enumerate((("reward_m100", "(a) Reward M100", "Reward M100"),
                                            ("sr_m100", "(b) Success Rate M100", "SR M100 (%)"),
                                            ("latency_m100_ms", "(c) Successful Avg Latency M100", "Latency (ms)"))):
        ax = axes[i]
        for series, lab, col in ((rep_h, "Historical Original PPO", GRAY), (rep_n, "Reproduced New (5000 ep)", BLUE)):
            pts = [(m["episode"], m[key]) for m in series if m[key] is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.25, label=lab)
        ax.set_title(title); ax.set_xlabel("Episode"); ax.set_ylabel(ylab); ax.set_xlim(0, 5000)
        if key == "reward_m100": ax.set_ylim(0.5, 1.0)
        if key == "sr_m100": ax.set_ylim(0, 100)
        ax.legend(loc="lower right")
    for m in rep_n: fig1_src.append({"series": "reproduced_new", **m})
    for m in rep_h: fig1_src.append({"series": "historical_original", **m})
    fig.suptitle("K11-A-PPO-Gradient-Diagnostic: Reproduction Consistency (Historical Original vs New 5000-episode Run)", y=1.02)
    fig.tight_layout(); manifest["figures"]["fig1_reproduction_consistency_1x3"] = save(fig, "fig1_reproduction_consistency_1x3", fig1_src, "fig1_source.csv")
    # zoom reward
    vals = [m["reward_m100"] for m in rep_n + rep_h if m["reward_m100"] is not None]
    zlo, zhi = min(vals) - 0.01, max(vals) + 0.01
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for series, lab, col in ((rep_h, "Historical Original PPO", GRAY), (rep_n, "Reproduced New (5000 ep)", BLUE)):
        pts = [(m["episode"], m["reward_m100"]) for m in series if m["reward_m100"] is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.4, label=lab)
    ax.set_xlim(0, 5000); ax.set_ylim(max(0.0, zlo), min(1.0, zhi)); ax.set_xlabel("Episode"); ax.set_ylabel("Reward M100")
    ax.set_title("Reproduction Consistency: Reward M100 Zoom (0-5000 episodes)"); ax.legend()
    fig.tight_layout(); manifest["figures"]["fig1b_reproduction_reward_zoom"] = save(fig, "fig1b_reproduction_reward_zoom")

    # ---------- Fig2 gradient direction 2x3 ----------
    raw = rcsv("gradient_minibatch_stats.csv.gz")
    cos = [f(r.get("cos_SL")) for r in raw if f(r.get("cos_SL")) is not None]
    ph = [r for r in rcsv("gradient_conflict_by_phase.csv") if r.get("phase_window") in ("1-500", "501-1000", "1001-1500", "1501-2000", "2001-2500", "2501-3000", "3001-3500", "3501-4000", "4001-4500", "4501-5000")]
    ep = rcsv("gradient_conflict_by_epoch.csv")
    lay = [r for r in rcsv("gradient_conflict_by_layer.csv") if r.get("layer_group") in ("shared_body", "actor_head", "critic_head")]
    ov = s.get("overall", {})
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.3))
    ax = axes[0, 0]
    ax.hist(cos, bins=50, color=BLUE, alpha=0.8, edgecolor="white")
    for x, lab in [(-0.5, "strong conflict"), (0.0, "0"), (0.5, "strong aligned")]:
        ax.axvline(x, color=ORANGE if x == 0 else GRAY, lw=0.9, ls="-")
    ax.set_title("(a) cos(g_S, g_L) distribution"); ax.set_xlabel("cos_SL"); ax.set_ylabel("Minibatch count")
    ax = axes[0, 1]
    cats = [("strong_conflict", ov.get("n_strong_conflict", 0), "#B2182B"), ("weak_conflict", ov.get("n_weak_conflict", 0), ORANGE),
            ("weak_aligned", ov.get("n_weak_aligned", 0), SKY), ("strong_aligned", ov.get("n_strong_aligned", 0), BLUE)]
    ax.bar([c[0] for c in cats], [c[1] for c in cats], color=[c[2] for c in cats])
    ax.set_title("(b) Conflict categories (valid minibatches)"); ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=20)
    ax = axes[0, 2]
    xs = [r["phase_window"] for r in ph]; ys = [100 * f(r.get("conflict_frac_valid"), 0) for r in ph]
    ax.plot(xs, ys, marker="o", ms=4, color=BLUE)
    ax.set_title("(c) Conflict fraction by 500-episode window"); ax.set_ylabel("Conflict fraction (%)"); ax.tick_params(axis="x", rotation=45)
    ax = axes[1, 0]
    xe = [str(r["ppo_epoch"]) for r in ep]; ye = [100 * f(r.get("conflict_frac_valid"), 0) for r in ep]
    ax.plot(xe, ye, marker="o", ms=5, color=BLUE); ax.set_title("(d) Conflict by PPO epoch"); ax.set_xlabel("PPO epoch"); ax.set_ylabel("Conflict fraction (%)")
    ax = axes[1, 1]
    xl = [r["layer_group"] for r in lay]; yl = [100 * (f(r.get("conflict_frac_valid"), 0) or 0) for r in lay]
    ax.bar(xl, yl, color=[GREEN, PURPLE, GRAY]); ax.set_title("(e) Conflict by shared/actor bodies"); ax.set_ylabel("Conflict fraction (%)"); ax.tick_params(axis="x", rotation=15)
    ax = axes[1, 2]
    # conflict vs clip fraction bins using raw
    bins = [(0, 0), (0, 0.05), (0.05, 0.1), (0.1, 0.25), (0.25, 1.0)]
    labels = ["0", "(0,0.05]", "(0.05,0.1]", "(0.1,0.25]", ">0.25"]
    fr = []
    for a, b in bins:
        sub = [r for r in raw if (a == 0 and b == 0 and (f(r.get("clip_fraction"), 0) or 0) == 0) or (not (a == 0 and b == 0) and a < (f(r.get("clip_fraction"), 0) or 0) <= b)]
        cs = [f(r.get("cos_SL")) for r in sub if f(r.get("cos_SL")) is not None]
        fr.append(100 * sum(1 for c in cs if c < 0) / len(cs) if cs else 0)
    ax.bar(labels, fr, color=SKY); ax.set_title("(f) Conflict fraction by clip_fraction bin"); ax.set_ylabel("Conflict fraction (%)"); ax.tick_params(axis="x", rotation=15)
    fig.suptitle("K11-A-PPO-Gradient-Diagnostic: Gradient Direction & Dual-Objective Conflict", y=1.0); fig.tight_layout()
    manifest["figures"]["fig2_gradient_direction_2x3"] = save(fig, "fig2_gradient_direction_2x3", [{"phase_window": r["phase_window"], "conflict_frac_valid": r.get("conflict_frac_valid"), "cos_mean": r.get("cos_mean"), "cos_median": r.get("cos_median")} for r in ph], "fig2_source.csv")

    # ---------- Fig3 scale/validity 2x3 ----------
    sc = {r["metric"]: r for r in rcsv("gradient_scale_stats.csv")}
    thr = rcsv("nearzero_threshold_sensitivity.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.3))
    ax = axes[0, 0]
    metrics = ["norm_gS", "norm_gL", "weighted_norm_gS", "weighted_norm_gL", "norm_joint"]
    med = [f(sc.get(m, {}).get("median"), 0) for m in metrics]
    p10 = [f(sc.get(m, {}).get("p10"), 0) for m in metrics]; p90 = [f(sc.get(m, {}).get("p90"), 0) for m in metrics]
    x = np.arange(len(metrics)); ax.bar(x, med, color=BLUE, alpha=0.8)
    ax.errorbar(x, med, yerr=[np.array(med) - np.array(p10), np.array(p90) - np.array(med)], fmt="none", ecolor=ORANGE, capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(["||gS||", "||gL||", "0.1||gS||", "0.9||gL||", "||gjoint||"], rotation=15)
    ax.set_yscale("log"); ax.set_title("(a) Gradient norms (median, P10-P90)")
    ax = axes[0, 1]
    rg = [f(r.get("R_grad_weighted")) for r in raw if f(r.get("R_grad_weighted")) is not None]
    ax.hist(np.log10([max(x, 1e-12) for x in rg]), bins=50, color=GREEN, alpha=0.8)
    ax.axvline(0, color=ORANGE, lw=0.9); ax.set_title("(b) log10 R_grad = 0.9||gL||/(0.1||gS||)"); ax.set_xlabel("log10 R_grad")
    ax = axes[0, 2]
    dom = s.get("scale_dominance", {})
    names = ["latency>1", "latency>2", "latency>5", "success<1", "0.5<=R<=2"]
    keys = ["latency_dominant_ratio_gt1", "latency_gt2_ratio", "latency_gt5_ratio", "success_dominant_ratio_lt1", "similar_scale_0.5_2_ratio"]
    ax.bar(names, [100 * f(dom.get(k), 0) for k in keys], color=ORANGE); ax.set_title("(c) Scale dominance categories"); ax.set_ylabel("Percent (%)"); ax.tick_params(axis="x", rotation=20)
    ax = axes[1, 0]
    cc = [f(r.get("cancellation_ratio")) for r in raw if f(r.get("cancellation_ratio")) is not None and f(r.get("cos_SL"), 0) < 0]
    cn = [f(r.get("cancellation_ratio")) for r in raw if f(r.get("cancellation_ratio")) is not None and f(r.get("cos_SL"), 0) >= 0]
    ax.hist(cc, bins=40, alpha=0.7, label="conflict", color=ORANGE); ax.hist(cn, bins=40, alpha=0.55, label="non-conflict", color=BLUE)
    ax.set_title("(d) Cancellation C by conflict status"); ax.set_xlabel("C = ||gjoint||/(0.1||gS||+0.9||gL||)"); ax.legend()
    ax = axes[1, 1]
    ax.plot([r["threshold"] for r in thr], [f(r.get("n_valid"), 0) for r in thr], marker="o", color=BLUE, label="valid (both > thr)")
    ax.plot([r["threshold"] for r in thr], [f(r.get("n_zero_success"), 0) for r in thr], marker="s", color=ORANGE, label="zero success")
    ax.plot([r["threshold"] for r in thr], [f(r.get("n_zero_latency"), 0) for r in thr], marker="^", color=GREEN, label="zero latency")
    ax.set_xscale("log"); ax.set_title("(e) Near-zero threshold sensitivity"); ax.set_xlabel("threshold"); ax.set_ylabel("Minibatches"); ax.legend()
    ax = axes[1, 2]
    ds = {r["metric"]: r for r in rcsv("decomposition_sensitivity.csv")}
    labels = ["cos_SL M1", "cos_SL M2", "neg frac M1", "neg frac M2", "R_grad M1", "R_grad M2"]
    vals2 = [f(ds.get("cos_SL", {}).get("mean"), 0), f(ds.get("cos_SL_m2", {}).get("mean"), 0),
             f(ds.get("cos_SL", {}).get("negative_frac"), 0), f(ds.get("cos_SL_m2", {}).get("negative_frac"), 0),
             f(ds.get("R_grad_M1_median", {}).get("median"), 0), f(ds.get("R_grad_M2_median", {}).get("median"), 0)]
    ax.bar(labels, vals2, color=[BLUE, PURPLE, BLUE, PURPLE, BLUE, PURPLE]); ax.axhline(0, color="#555555", lw=0.6)
    ax.set_title("(f) M1 vs M2 decomposition sensitivity"); ax.tick_params(axis="x", rotation=30)
    fig.suptitle("K11-A-PPO-Gradient-Diagnostic: Gradient Scale, Near-Zero Validity & Decomposition Sensitivity", y=1.0); fig.tight_layout()
    manifest["figures"]["fig3_scale_validity_2x3"] = save(fig, "fig3_scale_validity_2x3", [{"metric": r["metric"], "median": r.get("median"), "p10": r.get("p10"), "p90": r.get("p90")} for r in rcsv("gradient_scale_stats.csv")], "fig3_source.csv")

    # ---------- Fig4 actual Adam update 2x3 ----------
    ut = rcsv("actual_update_behavior.csv"); utp = rcsv("actual_update_types_by_phase_epoch.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.3))
    ax = axes[0, 0]
    names = [r["actual_update_type"].replace("Type_", "").replace("_latency_up_success_down", "III").replace("_success_up_latency_down", "II").replace("_good_both", "I").replace("_bad_both", "IV") for r in ut]
    ax.bar(names, [f(r.get("fraction_all"), 0) * 100 for r in ut], color=[BLUE, GREEN, ORANGE, PURPLE][:len(ut)])
    ax.set_title("(a) Actual Adam update types (all 11208 MBs)"); ax.set_ylabel("Percent (%)")
    ax = axes[0, 1]
    for r in ut:
        ax.scatter(f(r.get("I_S_median"), 0), f(r.get("I_L_median"), 0), s=60, label=r["actual_update_type"].split("_")[1])
    ax.axhline(0, color="#555", lw=0.6); ax.axvline(0, color="#555", lw=0.6); ax.set_xlabel("I_S median"); ax.set_ylabel("I_L median")
    ax.set_title("(b) Median first-order inner products by type"); ax.legend(fontsize=6)
    ax = axes[0, 2]
    rows = [r for r in utp if r.get("group_type") == "phase_window"]
    ax.plot([r["group"] for r in rows], [100 * f(r.get("type_III_frac"), 0) for r in rows], marker="o", color=ORANGE)
    ax.set_title("(c) Type III fraction by 500-episode window"); ax.set_ylabel("Type III (%)"); ax.tick_params(axis="x", rotation=45)
    ax = axes[1, 0]
    rows = [r for r in utp if r.get("group_type") == "ppo_epoch"]
    ax.plot([r["group"] for r in rows], [100 * f(r.get("type_III_frac"), 0) for r in rows], marker="o", color=ORANGE)
    ax.set_title("(d) Type III fraction by PPO epoch"); ax.set_xlabel("PPO epoch"); ax.set_ylabel("Type III (%)")
    ax = axes[1, 1]
    iS = [f(r.get("dot_success_actual_update")) for r in raw if f(r.get("dot_success_actual_update")) is not None]
    iL = [f(r.get("dot_latency_actual_update")) for r in raw if f(r.get("dot_latency_actual_update")) is not None]
    ax.hist(iS, bins=50, alpha=0.65, label="I_S", color=BLUE); ax.hist(iL, bins=50, alpha=0.65, label="I_L", color=ORANGE)
    ax.axvline(0, color="#555", lw=0.6); ax.set_title("(e) I_S and I_L distributions (MB-level)"); ax.set_xlabel("dot(g, delta_theta)"); ax.legend()
    ax = axes[1, 2]
    rows = [r for r in utp if r.get("group_type") == "phase_group"]
    ax.bar([r["group"] for r in rows], [100 * f(r.get("type_III_frac"), 0) for r in rows], color=ORANGE)
    ax.set_title("(f) Type III fraction by Early/Mid/Late"); ax.set_ylabel("Type III (%)"); ax.tick_params(axis="x", rotation=15)
    fig.suptitle("K11-A-PPO-Gradient-Diagnostic: Actual Adam Parameter-Update Directions", y=1.0); fig.tight_layout()
    manifest["figures"]["fig4_actual_update_2x3"] = save(fig, "fig4_actual_update_2x3", ut, "fig4_source.csv")

    # ---------- Fig5 shared network gradient interference ----------
    sh = rcsv("shared_gradient_interference.csv")
    so = next((r for r in sh if r.get("group_type") == "overall"), {})
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.3))
    ax = axes[0, 0]
    for key, lab, col in (("policy_critic_cos", "cos(policy,value)", BLUE), ("policy_entropy_cos", "cos(policy,entropy)", GREEN),
                          ("success_critic_cos", "cos(gS,value)", ORANGE), ("latency_critic_cos", "cos(gL,value)", PURPLE)):
        arr = [f(r.get(key)) for r in raw if f(r.get(key)) is not None]
        ax.hist(arr, bins=50, alpha=0.45, label=lab, color=col)
    ax.axvline(0, color="#555", lw=0.6); ax.set_title("(a) Policy/Value/Entropy gradient cosines (full vector)"); ax.legend(fontsize=6)
    ax = axes[0, 1]
    ax.bar(["policy-value", "policy-entropy", "gS-value", "gL-value"], [f(so.get(k), 0) for k in ("cos_policy_critic_mean", "cos_policy_entropy_mean", "cos_success_critic_mean", "cos_latency_critic_mean")], color=[BLUE, GREEN, ORANGE, PURPLE])
    ax.axhline(0, color="#555", lw=0.6); ax.set_title("(b) Mean shared gradient cosines"); ax.tick_params(axis="x", rotation=15)
    ax = axes[0, 2]
    rows = [r for r in sh if r.get("group_type") == "phase_window"]
    for key, lab, col in (("policy_critic_cos_mean", "policy-value", BLUE), ("cos_success_critic_mean", "gS-value", ORANGE), ("cos_latency_critic_mean", "gL-value", PURPLE)):
        ax.plot([r["group"] for r in rows], [f(r.get(key), 0) for r in rows], marker="o", ms=3, label=lab, color=col)
    ax.axhline(0, color="#555", lw=0.6); ax.set_title("(c) Shared cosines by 500-episode window"); ax.tick_params(axis="x", rotation=45); ax.legend(fontsize=6)
    ax = axes[1, 0]
    ax.bar(["actor||g||", "value||g||", "entropy||g||"], [f(so.get(k), 0) for k in ("actor_grad_norm_median", "value_grad_norm_median", "entropy_grad_norm_median")], color=[BLUE, PURPLE, GREEN])
    ax.set_title("(d) Gradient norm medians by component"); ax.set_ylabel("Median norm"); ax.tick_params(axis="x", rotation=15)
    ax = axes[1, 1]
    ax.bar(["clip trigger frac", "clip_fraction mean", "active clipped branch", "critic/actor norm ratio"], [100 * f(so.get(k), 0) for k in ("clip_trigger_frac", "clip_fraction_mean", "grad_norm_original_task_median", "critic_actor_norm_ratio_median")][:2] + [f(s.get("overall", {}).get("active_clipped_branch_mean"), 0) * 100, 100 * f(so.get("critic_actor_norm_ratio_median"), 0)], color=[ORANGE, SKY, GRAY, PURPLE])
    ax.set_title("(e) Clip / ratio / critic-to-actor ratio (%)"); ax.tick_params(axis="x", rotation=20)
    ax = axes[1, 2]
    rows = [r for r in sh if r.get("group_type") == "ppo_epoch"]
    ax.plot([r["group"] for r in rows], [100 * f(r.get("clip_trigger_frac"), 0) for r in rows], marker="o", color=ORANGE, label="clip trigger %")
    ax.plot([r["group"] for r in rows], [f(r.get("clip_fraction_mean"), 0) * 100 for r in rows], marker="s", color=BLUE, label="clip fraction %")
    ax.set_title("(f) Clip behavior by PPO epoch"); ax.set_xlabel("PPO epoch"); ax.set_ylabel("Percent (%)"); ax.legend()
    fig.suptitle("K11-A-PPO-Gradient-Diagnostic: Shared Actor-Critic Gradient Interference & PPO-Clip Behavior", y=1.0); fig.tight_layout()
    manifest["figures"]["fig5_shared_gradient_interference"] = save(fig, "fig5_shared_gradient_interference", sh, "fig5_source.csv")

    # ---------- Fig6 credit assignment 6 panels ----------
    cp = rcsv("credit_assignment_by_progress.csv"); cr = rcsv("credit_assignment_by_remaining.csv")
    cf = rcsv("credit_assignment_success_failure.csv"); ct = rcsv("credit_assignment_by_task_length.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.3))
    ax = axes[0, 0]
    ax.bar([r["group"] for r in cp], [f(r.get("mean_abs_advS"), 0) for r in cp], color=BLUE); ax.set_title("(a) Mean |A_S| by navigation progress"); ax.set_ylabel("|A_S|"); ax.tick_params(axis="x", rotation=20)
    ax = axes[0, 1]
    ax.bar([r["group"] for r in cp], [f(r.get("mean_abs_advL"), 0) for r in cp], color=ORANGE); ax.set_title("(b) Mean |A_L| by navigation progress"); ax.set_ylabel("|A_L|"); ax.tick_params(axis="x", rotation=20)
    ax = axes[0, 2]
    order = ["1-10", "11-25", "26-50", "51-100", "100+"]
    crs = sorted(cr, key=lambda r: order.index(r["group"]) if r["group"] in order else 99)
    ax.bar([r["group"] for r in crs], [f(r.get("mean_abs_advS"), 0) for r in crs], color=BLUE, label="mean |A_S|")
    ax.plot([r["group"] for r in crs], [f(r.get("mean_lambda_pow_remaining"), 0) for r in crs], marker="o", color=ORANGE, label="0.99^remaining")
    ax.set_title("(c) Credit magnitude & GAE decay by remaining steps"); ax.legend(fontsize=6); ax.set_ylabel("Magnitude")
    ax = axes[1, 0]
    ax.bar([r["group"] for r in cf], [f(r.get("mean_abs_advS"), 0) for r in cf], color=BLUE, alpha=0.8, label="mean |A_S|")
    ax.bar([r["group"] for r in cf], [f(r.get("mean_abs_advL"), 0) for r in cf], color=ORANGE, alpha=0.6, label="mean |A_L|")
    ax.set_title("(d) Success vs failure episode credit magnitudes"); ax.set_ylabel("Magnitude"); ax.legend(fontsize=6)
    ax = axes[1, 1]
    ax.bar([r["group"] for r in ct], [f(r.get("mean_abs_advS"), 0) for r in ct], color=BLUE); ax.set_title("(e) Credit magnitude by task length"); ax.set_ylabel("mean |A_S|"); ax.tick_params(axis="x", rotation=20)
    ax = axes[1, 2]
    ax.scatter([f(r.get("mean_lambda_pow_remaining"), 0) for r in crs], [f(r.get("mean_abs_advS"), 0) for r in crs], color=BLUE, s=50)
    for r in crs: ax.annotate(r["group"], (f(r.get("mean_lambda_pow_remaining"), 0), f(r.get("mean_abs_advS"), 0)), fontsize=6)
    ax.set_title("(f) Actual |A_S| vs theoretical 0.99^remaining"); ax.set_xlabel("mean 0.99^remaining"); ax.set_ylabel("mean |A_S|")
    fig.suptitle("K11-A-PPO-Gradient-Diagnostic: Credit Assignment — Sparse Reward/GAE, Progress, Remaining Steps, Success/Failure, Task Length", y=1.0); fig.tight_layout()
    manifest["figures"]["fig6_credit_assignment_2x3"] = save(fig, "fig6_credit_assignment_2x3", cp, "fig6_source_progress.csv")
    gd.write_csv(SRC / "fig6_source_remaining.csv", cr); gd.write_csv(SRC / "fig6_source_success_failure.csv", cf); gd.write_csv(SRC / "fig6_source_task_length.csv", ct)

    # ---------- Fig7 offline / shadow projection 2x3 ----------
    pr = rcsv("projection_simulation_summary.csv"); proj = [r for r in raw if r.get("projection_triggered") in (True, "True", "true", "1")]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.3))
    fig.suptitle("K11-A-PPO-Gradient-Diagnostic: Offline / Shadow Update Simulation — Asymmetric Success-Protective Gradient Projection", y=1.0, fontsize=11, fontweight="bold")
    ax = axes[0, 0]
    ax.bar(["all", "triggered", "not triggered"], [f(pr[0].get("trigger_ratio"), 0) * 100, 100.0, 0.0], color=[BLUE, ORANGE, GRAY])
    ax.set_title("(a) Projection trigger ratio (offline only)"); ax.set_ylabel("Percent (%)")
    ax = axes[0, 1]
    before = [f(r.get("cos_SL")) for r in proj if f(r.get("cos_SL")) is not None]
    after = [f(r.get("cos_SL_after_projection")) for r in proj if f(r.get("cos_SL_after_projection")) is not None]
    ax.hist(before, bins=40, alpha=0.6, label="before projection", color=ORANGE); ax.hist(after, bins=40, alpha=0.6, label="after projection", color=BLUE)
    ax.set_title("(b) Triggered cos_SL before vs after projection"); ax.set_xlabel("cos_SL"); ax.legend()
    ax = axes[0, 2]
    ax.hist([f(r.get("projection_grad_change_ratio")) for r in proj if f(r.get("projection_grad_change_ratio")) is not None], bins=40, color=GREEN, alpha=0.85)
    ax.set_title("(c) Projected gradient change ratio (triggered)"); ax.set_xlabel("||g_proj - g_joint|| / ||g_joint||")
    ax = axes[1, 0]
    trg = next((r for r in pr if r.get("subset") == "projection_triggered"), {})
    names = ["projected_success_improvement", "projected_latency_change", "projected_joint_change"]
    ax.bar(names, [f(trg.get(k.replace("projected_success_improvement", "projected_success_improvement_median").replace("projected_latency_change", "projected_latency_change_median").replace("projected_joint_change", "projected_joint_change_median")), 0) for k in names], color=[BLUE, ORANGE, GREEN])
    ax.axhline(0, color="#555", lw=0.6); ax.set_title("(d) Shadow objective changes (median, triggered)"); ax.tick_params(axis="x", rotation=25)
    ax = axes[1, 1]
    xs = [f(r.get("dot_success_shadow_orig")) for r in proj if f(r.get("dot_success_shadow_orig")) is not None and f(r.get("dot_success_shadow_projected")) is not None]
    ys = [f(r.get("dot_success_shadow_projected")) for r in proj if f(r.get("dot_success_shadow_orig")) is not None and f(r.get("dot_success_shadow_projected")) is not None]
    ax.scatter(xs, ys, s=5, alpha=0.25, color=BLUE)
    lim = [min(xs + ys), max(xs + ys)] if xs else [0, 1]; ax.plot(lim, lim, color=ORANGE, lw=0.8)
    ax.set_title("(e) Shadow I_S: original vs projected"); ax.set_xlabel("I_S shadow original"); ax.set_ylabel("I_S shadow projected")
    ax = axes[1, 2]
    ax.bar(["original", "projected"], [100 * sum(1 for r in proj if f(r.get("dot_success_shadow_orig"), 0) < 0) / max(1, len(proj)), 100 * sum(1 for r in proj if f(r.get("dot_success_shadow_projected"), 0) < 0) / max(1, len(proj))], color=[GRAY, BLUE])
    ax.set_title("(f) Triggered MBs with negative shadow I_S (%)"); ax.set_ylabel("Percent (%)")
    fig.tight_layout()
    manifest["figures"]["fig7_offline_shadow_projection_2x3"] = save(fig, "fig7_offline_shadow_projection_2x3", pr, "fig7_source.csv")

    manifest["source_csvs"] = sorted(str(p) for p in SRC.glob("fig*_source*.csv"))
    manifest["figures_offline_marked"] = {"fig7": "Offline / Shadow Update Simulation"}
    gd.write_json_atomic(PLOTS / "plots_manifest.json", manifest)
    gd.write_json_atomic(DATA / "plots_done.json", {"ok": True, "time": gd.now_bjt(), "n_figures": len(manifest["figures"]),
                                                    "figures": list(manifest["figures"].keys())})
    print(json.dumps({"ok": True, "time": gd.now_bjt(), "figures": list(manifest["figures"].keys())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
