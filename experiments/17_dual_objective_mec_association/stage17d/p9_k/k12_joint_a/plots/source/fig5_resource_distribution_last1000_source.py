#!/usr/bin/env python3
"""Final Figures 1-10 for K12-Joint-A; PNG 300dpi + PDF + source CSV + reproducible script."""
from __future__ import annotations
import argparse, csv, gzip, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_export as je
import j_action as ja
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ALGOS = jc.ALGO_IDS
LABEL = jc.ALGO_LABEL
TARGET = int(jc.TARGET_EPISODES)
LAST1000_START = TARGET - 999
N_WINDOWS = TARGET // 500
COL = {"ppo": "#1F4E79", "sac": "#2E8B57", "ddqn": "#6A3D9A", "ddpg": "#C2185B", "dqn": "#E67E22", "td3": "#5F7A8A"}
COL_LABEL = {LABEL[a]: COL[a] for a in ALGOS}
FILL = {"fixed": "#B8C4CE", "joint": "#1F4E79"}
ORDER = ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]
MAN = []
def save_fig(fig, figid, stem, csvs):
    jc.PLOTS.mkdir(parents=True, exist_ok=True); jc.SRC.mkdir(parents=True, exist_ok=True)
    png = jc.PLOTS / f"{stem}.png"; pdf = jc.PLOTS / f"{stem}.pdf"; src = jc.SRC / f"{stem}_source.py"
    fig.savefig(png, dpi=300); fig.savefig(pdf); plt.close(fig)
    shutil.copyfile(__file__, src)
    MAN.append({"figure": figid, "stem": stem, "png": str(png), "pdf": str(pdf),
                "source_csv": [str(x) for x in csvs], "source_script": str(src), "dpi": 300, "time": jc.now_bjt()})

def wcsv(name, rows):
    p = jc.SRC / name; p.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        jc.write_csv(p, rows, fieldnames=list(rows[0].keys()))
    else:
        p.write_text("", encoding="utf-8")
    return p

def style(ax, title, xlab, ylab):
    ax.set_facecolor("white"); ax.grid(True, color="#dddddd", linewidth=0.7, alpha=0.9)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if title: ax.set_title(title, fontsize=13)
    if xlab: ax.set_xlabel(xlab, fontsize=11)
    if ylab: ax.set_ylabel(ylab, fontsize=11)
    ax.tick_params(labelsize=9)

def setup():
    plt.rcParams.update({"axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.7,
                         "font.size": 10, "axes.titlesize": 13, "axes.labelsize": 11,
                         "legend.fontsize": 9, "figure.titlesize": 15, "savefig.bbox": "tight",
                         "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 2.4})

def old_curves(aid):
    rows = je.old_baseline_metrics(aid)
    eps, c = je.rolling_series(rows, (100, 150, 200))
    return rows, eps, c
def new_curves(aid):
    rows = je.load_rows(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"]))
    eps, c = je.rolling_series(rows, (100, 150, 200))
    return rows, eps, c

def reward_range_extra(epss_curves, stem, rows_csv, fig_builder, vals):
    if vals and (min(vals) < 0.5 - 1e-12 or max(vals) > 0.8 + 1e-12):
        fig = fig_builder(True)
        save_fig(fig, stem + "_fullrange", stem + "_fullrange", rows_csv)

def main():
    setup(); jc.ensure_dirs()
    old = {a: old_curves(a) for a in ALGOS}; new = {a: new_curves(a) for a in ALGOS}
    # ---------- Figure 1 ----------
    def make_fig1(full=False, data_override=None):
        fig, axes = plt.subplots(2, 3, figsize=(20, 10.5), sharex=True)
        rows_csv = []
        src = data_override or {"old": old, "new": new}
        for row_i, (scale, label, data) in enumerate([("Old", "Fixed Resources (1000x6 historical)", src["old"]), ("New", "Joint Optimization (1000x6)", src["new"])]):
            for aid in ALGOS:
                rows, eps, curves = data[aid]
                for W, ax in zip((100, 150, 200), axes[row_i]):
                    xs = [eps[i] for i, v in enumerate(curves[W]["reward"]) if v is not None]
                    ys = [v for v in curves[W]["reward"] if v is not None]
                    ax.plot(xs, ys, color=COL[aid], linewidth=2.4, label=LABEL[aid])
                    if row_i == 1:
                        pass
        for W, ax in zip((100, 150, 200), axes[0]):
            style(ax, f"Fixed Resources — Reward M{W}", "", "Reward")
            ax.set_xlim(0, 6000)
            if not full: ax.set_ylim(0.5, 0.8)
            ax.legend(loc="best", frameon=False, ncol=2)
        for W, ax in zip((100, 150, 200), axes[1]):
            style(ax, f"Joint Optimization — Reward M{W}", "Episode", "Reward")
            ax.set_xlim(0, 6000)
            if not full: ax.set_ylim(0.5, 0.8)
            ax.legend(loc="best", frameon=False, ncol=2)
        fig.suptitle("Figure 1. Training reward convergence: old fixed-resource vs K12-Joint-A (strict M100/M150/M200)" + (" — FULL Y RANGE" if full else ""), y=0.995)
        fig.tight_layout()
        return fig
    # source csv
    rows_f1 = []
    for scale, data in [("Fixed_Old", old), ("Joint_New", new)]:
        for aid in ALGOS:
            rows, eps, curves = data[aid]
            for i, ep in enumerate(eps):
                rows_f1.append({"configuration": scale, "algorithm": LABEL[aid], "episode": ep,
                                "reward_m100": curves[100]["reward"][i], "reward_m150": curves[150]["reward"][i],
                                "reward_m200": curves[200]["reward"][i]})
    c_f1 = wcsv("fig1_training_reward_old_vs_new_source.csv", rows_f1)
    vals1 = [v for r in rows_f1 for k in ("reward_m100", "reward_m150", "reward_m200") if (v := r[k]) is not None]
    save_fig(make_fig1(False), "Figure1", "fig1_training_reward_old_vs_new_m100_m150_m200", [c_f1])
    if vals1 and (min(vals1) < 0.5 or max(vals1) > 0.8):
        save_fig(make_fig1(True), "Figure1_fullrange", "fig1_training_reward_old_vs_new_m100_m150_m200_fullrange", [c_f1])
    # ---------- Figure 2 ----------
    def make_fig2(full_reward=False):
        fig, axes = plt.subplots(2, 3, figsize=(20, 10.5), sharex=True)
        glat = []
        for _d in (old, new):
            for _a in ALGOS:
                _r, _e, _c = _d[_a]
                glat += [v for v in _c[200]["lat"] if v is not None]
        lat_ymax = max(350.0, (max(glat) * 1.05 if glat else 350.0))
        for row_i, (label, data) in enumerate([("Fixed Resources", old), ("Joint Optimization", new)]):
            for aid in ALGOS:
                rows, eps, curves = data[aid]
                for key, ax, ylab in [("sr", axes[row_i, 1], "Success Rate"), ("lat", axes[row_i, 2], "Successful-task avg single-step latency (ms)")]:
                    xs = [eps[i] for i, v in enumerate(curves[200][key]) if v is not None]
                    ys = [v for v in curves[200][key] if v is not None]
                    ax.plot(xs, ys, color=COL[aid], linewidth=2.4, label=LABEL[aid])
                xs = [eps[i] for i, v in enumerate(curves[200]["reward"]) if v is not None]
                ys = [v for v in curves[200]["reward"] if v is not None]
                axes[row_i, 0].plot(xs, ys, color=COL[aid], linewidth=2.4, label=LABEL[aid])
        for row_i in range(2):
            style(axes[row_i, 0], f"{['Fixed Resources','Joint Optimization'][row_i]} — Reward M200", "", "Reward")
            if not full_reward: axes[row_i, 0].set_ylim(0.5, 0.8)
            style(axes[row_i, 1], f"{['Fixed Resources','Joint Optimization'][row_i]} — SR M200", "", "SR")
            axes[row_i, 1].set_ylim(0, 1)
            style(axes[row_i, 2], f"{['Fixed Resources','Joint Optimization'][row_i]} — Latency M200", "Episode", "ms")
            axes[row_i, 2].set_ylim(0, lat_ymax)
            for ax in axes[row_i]:
                ax.set_xlim(0, 6000); ax.legend(loc="best", frameon=False, ncol=2)
        fig.suptitle("Figure 2. Training dual-objective metrics M200: fixed vs joint" + (" — FULL REWARD Y RANGE" if full_reward else ""), y=0.995)
        fig.tight_layout(); return fig
    rows_f2 = []
    for scale, data in [("Fixed_Old", old), ("Joint_New", new)]:
        for aid in ALGOS:
            rows, eps, curves = data[aid]
            for i, ep in enumerate(eps):
                rows_f2.append({"configuration": scale, "algorithm": LABEL[aid], "episode": ep,
                                "reward_m200": curves[200]["reward"][i], "sr_m200": curves[200]["sr"][i],
                                "latency_m200": curves[200]["lat"][i]})
    c_f2 = wcsv("fig2_dual_objective_old_vs_new_source.csv", rows_f2)
    vals2 = [r["reward_m200"] for r in rows_f2 if r["reward_m200"] is not None]
    save_fig(make_fig2(False), "Figure2", "fig2_dual_objective_training_old_vs_new", [c_f2])
    if vals2 and (min(vals2) < 0.5 or max(vals2) > 0.8):
        save_fig(make_fig2(True), "Figure2_fullrange", "fig2_dual_objective_training_old_vs_new_fullrange", [c_f2])
    # ---------- Figure 3 ----------
    fig, axes = plt.subplots(2, 3, figsize=(20, 10.5), sharex=True)
    rows_f3 = []
    for aid in ALGOS:
        rows, eps, curves = new[aid]
        for W, ax in zip((100, 150, 200), axes[0]):
            xs = [eps[i] for i, v in enumerate(curves[W]["power"]) if v is not None]
            ys = [v for v in curves[W]["power"] if v is not None]
            ax.plot(xs, ys, color=COL[aid], linewidth=2.4, label=LABEL[aid])
        for W, ax in zip((100, 150, 200), axes[1]):
            xs = [eps[i] for i, v in enumerate(curves[W]["bandwidth_hz"]) if v is not None]
            ys = [v / 1e6 for v in curves[W]["bandwidth_hz"] if v is not None]
            ax.plot(xs, ys, color=COL[aid], linewidth=2.4, label=LABEL[aid])
        for i, ep in enumerate(eps):
            rows_f3.append({"episode": ep, "algorithm": LABEL[aid],
                            **{f"power_m{W}_w": curves[W]["power"][i] for W in (100, 150, 200)},
                            **{f"bandwidth_m{W}_mhz": (curves[W]["bandwidth_hz"][i] / 1e6 if curves[W]["bandwidth_hz"][i] is not None else None) for W in (100, 150, 200)}})
    for W, ax in zip((100, 150, 200), axes[0]):
        style(ax, f"Mean Transmit Power M{W}", "", "Power (W)")
        ax.set_xlim(0, 6000); ax.set_ylim(0.05, 0.2)
        ax.axhline(0.1, color="#666666", linewidth=1.2, alpha=0.8)
        ax.text(100, 0.102, "historical fixed 0.1 W", fontsize=8, color="#555555")
        ax.legend(loc="best", frameon=False, ncol=2)
    for W, ax in zip((100, 150, 200), axes[1]):
        style(ax, f"Mean Bandwidth M{W}", "Episode", "Bandwidth (MHz)")
        ax.set_xlim(0, 6000); ax.set_ylim(2, 10)
        ax.axhline(5.0, color="#666666", linewidth=1.2, alpha=0.8)
        ax.text(100, 5.12, "historical fixed 5 MHz", fontsize=8, color="#555555")
        ax.legend(loc="best", frameon=False, ncol=2)
    fig.suptitle("Figure 3. K12-Joint-A resource learning curves (M100/M150/M200; strict rolling windows)", y=0.995)
    fig.tight_layout()
    c_f3 = wcsv("fig3_resource_learning_curves_source.csv", rows_f3)
    save_fig(fig, "Figure3", "fig3_resource_learning_curves_m100_m150_m200", [c_f3])
    # ---------- Figure 4 ----------
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.6))
    rows_f4 = []
    for aid in ALGOS:
        rows, eps, curves = new[aid]
        for key, ax in zip(("power_sat95", "bandwidth_sat95", "joint_sat95"), axes):
            xs = [eps[i] for i, v in enumerate(curves[200][key]) if v is not None]
            ys = [v * 100.0 for v in curves[200][key] if v is not None]
            ax.plot(xs, ys, color=COL[aid], linewidth=2.4, label=LABEL[aid])
        for i, ep in enumerate(eps):
            rows_f4.append({"episode": ep, "algorithm": LABEL[aid],
                            **{f"{k}_m200_pct": (curves[200][k][i] * 100.0 if curves[200][k][i] is not None else None) for k in ("power_sat95", "bandwidth_sat95", "joint_sat95")}})
    for ax, title in zip(axes, ("PowerSat95 M200", "BandwidthSat95 M200", "JointSat95 M200")):
        style(ax, title, "Episode", "Saturation rate (%)"); ax.set_xlim(0, 6000); ax.set_ylim(0, 100); ax.legend(loc="best", frameon=False, ncol=2)
    fig.suptitle("Figure 4. Maximum-resource saturation rates (M200; 0–100%)", y=1.01); fig.tight_layout()
    c_f4 = wcsv("fig4_resource_saturation_m200_source.csv", rows_f4)
    save_fig(fig, "Figure4", "fig4_resource_saturation_curves", [c_f4])
    # ---------- Figure 5 resource distribution last1000 ----------
    fig, axes = plt.subplots(2, 3, figsize=(20, 10.5))
    rows_f5 = []
    for ax, aid in zip(axes.ravel(), ALGOS):
        P_list = []; B_list = []
        sp = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"]) / "steps.jsonl.gz"
        with jc.tolerant_gzip_lines(sp, encoding="utf-8", errors="replace") as f:
            for ln in f:
                if not ln.strip(): continue
                try: r = json.loads(ln)
                except Exception: continue
                if int(r.get("episode", 0)) < LAST1000_START: continue
                P_list.append(float(r["selected_power_w"])); B_list.append(float(r["selected_bandwidth_hz"]) / 1e6)
        P_arr = np.asarray(P_list); B_arr = np.asarray(B_list)
        if aid in ("dqn", "ddqn"):
            xbins = np.asarray(ja.P_SET_W); ybins = np.asarray(ja.B_SET_MHZ)
            H = np.zeros((len(ybins), len(xbins)), np.float64)
            for P, B in zip(P_arr, B_arr):
                i = int(np.argmin(np.abs(xbins - P))); j = int(np.argmin(np.abs(ybins - B))); H[j, i] += 1
            X, Y = np.meshgrid(xbins, ybins)
            im = ax.imshow(H / max(H.sum(), 1), origin="lower", aspect="auto",
                           extent=[0.03, 0.22, 1.5, 10.5], cmap="Blues")
            for j in range(len(ybins)):
                for i in range(len(xbins)):
                    if H[j, i] > 0:
                        ax.text(xbins[i], ybins[j], f"{H[j,i]:.0f}", ha="center", va="center", fontsize=6.5,
                                color="white" if H[j, i] > H.max() * 0.5 else "black")
            for i, x in enumerate(xbins):
                for j, y in enumerate(ybins):
                    rows_f5.append({"algorithm": LABEL[aid], "power_w": x, "bandwidth_mhz": y, "count": H[j, i],
                                    "frequency": H[j, i] / max(H.sum(), 1)})
        else:
            bins_p = np.linspace(0.05, 0.2, 31); bins_b = np.linspace(2, 10, 33)
            H, xe, ye = np.histogram2d(P_arr, B_arr, bins=[bins_p, bins_b])
            im = ax.imshow(H.T / max(H.sum(), 1), origin="lower", aspect="auto",
                           extent=[0.05, 0.2, 2, 10], cmap="Blues")
            for i in range(len(xe) - 1):
                for j in range(len(ye) - 1):
                    if H[i, j] > 0:
                        rows_f5.append({"algorithm": LABEL[aid], "power_w": 0.5 * (xe[i] + xe[i + 1]),
                                        "bandwidth_mhz": 0.5 * (ye[j] + ye[j + 1]), "count": H[i, j],
                                        "frequency": H[i, j] / max(H.sum(), 1)})
        style(ax, f"{LABEL[aid]} (last1000; n={len(P_arr)})", "Transmit power (W)", "Bandwidth (MHz)")
        ax.set_xlim(0.04, 0.21); ax.set_ylim(1.8, 10.2)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="frequency")
    fig.suptitle(f"Figure 5. Resource selection distribution (last 1000 training episodes Ep{LAST1000_START}-{TARGET}; executed actions)", y=0.995); fig.tight_layout()
    c_f5 = wcsv("fig5_resource_distribution_last1000_source.csv", rows_f5)
    save_fig(fig, "Figure5", "fig5_resource_distribution_last1000", [c_f5])
    # ---------- Figure 6 distance ----------
    dist_path = jc.REPORTS / "distance_resource_diagnostics.csv"
    drows = list(csv.DictReader(open(dist_path, encoding="utf-8"))) if dist_path.exists() else []
    groups = ["0-100m", "100-200m", "200-300m", "300-400m", "400-500m"]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.8))
    for aid in ALGOS:
        sub = [r for r in drows if r["algorithm_id"] == aid]
        by = {r["distance_group"]: r for r in sub}
        xs = list(range(len(groups)))
        for key, ax, mul, lab in [("mean_power_w", axes[0], 1.0, "Power (W)"), ("mean_bandwidth_mhz", axes[1], 1.0, "Bandwidth (MHz)"), ("joint_sat95", axes[2], 100.0, "JointSat95 (%)")]:
            ys = [float(by[g][key]) * mul if g in by and by[g].get(key) not in (None, "") else np.nan for g in groups]
            ax.plot(xs, ys, color=COL[aid], linewidth=2.4, marker="o", markersize=5, label=LABEL[aid])
    for ax, title, ylab in [(axes[0], "Mean transmit power vs distance", "Power (W)"), (axes[1], "Mean bandwidth vs distance", "Bandwidth (MHz)"), (axes[2], "JointSat95 vs distance", "JointSat95 (%)")]:
        style(ax, title, "Horizontal distance to selected MEC", ylab); ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, rotation=20); ax.legend(loc="best", frameon=False, ncol=2)
    axes[0].set_ylim(0.04, 0.21); axes[1].set_ylim(1.8, 10.2); axes[2].set_ylim(-2, 102)
    fig.suptitle("Figure 6. Learned resource usage vs communication distance bins (all training steps)", y=1.01); fig.tight_layout()
    c_f6 = wcsv("fig6_resource_vs_distance_source.csv", drows)
    save_fig(fig, "Figure6", "fig6_resource_vs_distance", [c_f6])
    # ---------- Figure 7 MEC concentration heatmaps ----------
    fig, axes = plt.subplots(2, 3, figsize=(20, 10.5))
    win_labels = [f"{1+500*i}-{500*(i+1)}" for i in range(N_WINDOWS)]
    rows_f7 = []
    for ax, aid in zip(axes.ravel(), ALGOS):
        rows = je.load_rows(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"]))
        M = np.zeros((10, N_WINDOWS), np.float64)
        for wi, st in enumerate([1 + 500 * i for i in range(N_WINDOWS)]):
            en = st + 499
            cnt = np.zeros(10)
            for r in rows:
                if st <= int(r["episode"]) <= en:
                    d = r.get("mec_selection_counts")
                    if isinstance(d, str):
                        try: d = json.loads(d)
                        except Exception: d = {}
                    if isinstance(d, dict):
                        for k, v in d.items():
                            try: cnt[int(k)] += float(v)
                            except Exception: pass
            if cnt.sum() > 0: M[:, wi] = cnt / cnt.sum()
            for node in range(10):
                rows_f7.append({"algorithm": LABEL[aid], "window": win_labels[wi], "mec_node": node, "share": M[node, wi]})
        im = ax.imshow(M, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=1)
        style(ax, f"{LABEL[aid]} MEC node selection share", "Training window (episodes)", "MEC node")
        ax.set_xticks(range(N_WINDOWS)); ax.set_xticklabels(win_labels, rotation=45, fontsize=7)
        ax.set_yticks(range(10)); ax.set_yticklabels([str(i) for i in range(10)], fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="share")
    fig.suptitle(f"Figure 7. MEC node selection concentration over {N_WINDOWS} 500-episode windows (target {TARGET})", y=0.995); fig.tight_layout()
    c_f7 = wcsv("fig7_mec_node_concentration_source.csv", rows_f7)
    save_fig(fig, "Figure7", "fig7_mec_selection_concentration", [c_f7])
    # ---------- Figure 8 last500 comparison bars ----------
    comp_path = jc.REPORTS / "fixed_vs_joint_comparison.csv"
    comp = list(csv.DictReader(open(comp_path, encoding="utf-8"))) if comp_path.exists() else []
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    metrics = [("Old_TrainingReward_last500", "New_TrainingReward_last500", "Average Reward (last500)", 5),
               ("Old_SR_percent", "New_SR_percent", "Success Rate (%) (last500)", 2),
               ("Old_L_success_ms", "New_L_success_ms", "Successful-task avg single-step latency (ms, last500)", 2),
               ("Old_training_SLE", "New_training_SLE", "Training SLE (last500)", 4)]
    rows_f8 = []
    x = np.arange(len(ALGOS)); width = 0.36
    for ax, (ok, nk, title, dec) in zip(axes.ravel(), metrics):
        oldv = []; newv = []
        for aid in ORDER:
            r = next((x for x in comp if x["algorithm_id"] == aid), {})
            oldv.append(float(r[ok]) if r.get(ok) not in (None, "") else np.nan)
            newv.append(float(r[nk]) if r.get(nk) not in (None, "") else np.nan)
            rows_f8.append({"algorithm": LABEL[aid], "metric": title, "Fixed_Resources": r.get(ok), "Joint_Optimization": r.get(nk)})
        b1 = ax.bar(x - width / 2, oldv, width, color=FILL["fixed"], label="Fixed Resources")
        b2 = ax.bar(x + width / 2, newv, width, color=[COL[a] for a in ORDER], label="Joint Optimization")
        style(ax, title, "", title)
        ax.set_xticks(x); ax.set_xticklabels([LABEL[a] for a in ORDER], rotation=20)
        ax.legend(loc="best", frameon=False)
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                if math.isfinite(h):
                    ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.{dec}f}", ha="center", va="bottom", fontsize=7.5)
        ax.margins(y=0.14)
    fig.suptitle(f"Figure 8. Last-500-episode (Ep{TARGET-499}-{TARGET}) training metrics: fixed-resource (same-prefix) vs joint optimization (exact values labeled)", y=0.995); fig.tight_layout()
    c_f8 = wcsv("fig8_last500_fixed_vs_joint_source.csv", rows_f8)
    save_fig(fig, "Figure8", "fig8_last500_fixed_vs_joint_bars", [c_f8])
    # ---------- Figure 9 counterfactual ----------
    cf_path = jc.REPORTS / "counterfactual_summary.csv"
    cf = list(csv.DictReader(open(cf_path, encoding="utf-8"))) if cf_path.exists() else []
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    settings = [("A_actual", "Actual learned", "#1F4E79"), ("B_historical_fixed", "Historical Fixed (0.1W,5MHz)", "#2E8B57"),
                ("C_max_fixed", "Maximum Fixed (0.2W,10MHz)", "#C2185B"), ("D_min_fixed", "Minimum Fixed (0.05W,2MHz)", "#E67E22")]
    x = np.arange(len(ORDER)); width = 0.2
    for ax, (key, title) in zip(axes.ravel(), [("mean_uplink_latency_ms", "Uplink latency (ms)"),
                                               ("mean_service_latency_ms", "Service latency (ms)"),
                                               ("mean_transmission_energy_j", "Transmission energy (J)"),
                                               ("mean_total_service_energy_j", "Total service energy (J)")]):
        for si, (sk, slab, scol) in enumerate(settings):
            vals = []
            for aid in ORDER:
                r = next((x for x in cf if x["algorithm_id"] == aid and x["setting"] == sk), {})
                vals.append(float(r[key]) if r.get(key) not in (None, "") else np.nan)
            ax.bar(x + (si - 1.5) * width, vals, width, color=scol, label=slab)
        style(ax, title, "", title.replace("mean_", "Mean ")); ax.set_xticks(x); ax.set_xticklabels([LABEL[a] for a in ORDER], rotation=20)
        ax.legend(loc="best", frameon=False, fontsize=8)
    fig.suptitle("Figure 9. Same-state offline counterfactual analysis — NOT closed-loop evaluation", y=0.995)
    fig.text(0.5, 0.005, "Computed offline by substituting P/B on identical training states; does not represent closed-loop SR or full policy performance.", ha="center", fontsize=10, style="italic")
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    c_f9 = wcsv("fig9_counterfactual_resource_settings_source.csv", cf)
    save_fig(fig, "Figure9", "fig9_counterfactual_latency_energy", [c_f9])
    # ---------- Figure 10 deterministic vs actual saturation ----------
    det_path = jc.REPORTS / "deterministic_offline_resource_audit.csv"
    det = list(csv.DictReader(open(det_path, encoding="utf-8"))) if det_path.exists() else []
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    rows_f10 = []
    for ax, (ak, dk, title) in zip(axes, [("actual_training_last1000_power_sat95", "deterministic_power_sat95", "PowerSat95"),
                                          ("actual_training_last1000_bandwidth_sat95", "deterministic_bandwidth_sat95", "BandwidthSat95"),
                                          ("actual_training_last1000_joint_sat95", "deterministic_joint_sat95", "JointSat95")]):
        av = []; dv = []
        for aid in ORDER:
            r = next((x for x in det if x["algorithm_id"] == aid), {})
            a = float(r[ak]) if r.get(ak) not in (None, "") else np.nan; d = float(r[dk]) if r.get(dk) not in (None, "") else np.nan
            av.append(a * 100 if math.isfinite(a) else np.nan); dv.append(d * 100 if math.isfinite(d) else np.nan)
            rows_f10.append({"algorithm": LABEL[aid], "metric": title, "training_executed_action_pct": av[-1], "deterministic_policy_action_pct": dv[-1]})
        b1 = ax.bar(x - width / 2, av, width, color="#5F7A8A", label="Training executed action")
        b2 = ax.bar(x + width / 2, dv, width, color="#1F4E79", label="Deterministic policy action")
        style(ax, title, "", "Saturation rate (%)"); ax.set_ylim(0, 105); ax.set_xticks(x); ax.set_xticklabels([LABEL[a] for a in ORDER], rotation=20); ax.legend(loc="best", frameon=False)
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                if math.isfinite(h): ax.text(b.get_x() + b.get_width() / 2, h + 1, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("Figure 10. Actual training executed vs deterministic policy resource saturation", y=1.01); fig.tight_layout()
    c_f10 = wcsv("fig10_actual_vs_deterministic_saturation_source.csv", rows_f10)
    save_fig(fig, "Figure10", "fig10_actual_vs_deterministic_saturation", [c_f10])
    jc.write_json_atomic(jc.PLOTS / "plots_manifest.json", {"time": jc.now_bjt(), "figures": MAN,
                                                           "style": {"png_dpi": 300, "pdf": True, "white_background": True,
                                                                     "solid_lines_for_algorithms": True, "line_width": 2.4,
                                                                     "source_csv_and_script": True}})
    print(json.dumps({"ok": True, "figures": len(MAN), "manifest": str(jc.PLOTS / "plots_manifest.json")}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    sys.exit(main())
