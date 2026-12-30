#!/usr/bin/env python3
"""Milestone/final training exports, stage reports and stage curves for K12-Joint-A."""
from __future__ import annotations
import argparse, csv, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_export as je
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALGOS = jc.ALGO_IDS
LABEL = jc.ALGO_LABEL
COL = {"PPO-Joint-A": "#1F4E79", "SAC-Joint-A": "#2E8B57", "DDQN-Joint-A": "#6A3D9A",
       "DDPG-Joint-A": "#C2185B", "DQN-Joint-A": "#E67E22", "TD3-Joint-A": "#5F7A8A"}


def run_dir(aid): return Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])


def export_algo(aid, upto=None):
    rows = je.load_rows(run_dir(aid))
    if upto is not None: rows = [r for r in rows if int(r.get("episode", 0)) <= int(upto)]
    tr_dir = jc.TRAINING / aid; tr_dir.mkdir(parents=True, exist_ok=True)
    p = je.write_history_csv_gz(rows, tr_dir / "history.csv.gz")
    eps, curves = je.rolling_series(rows, windows=(100, 150, 200))
    out_rows = []
    for i, ep in enumerate(eps):
        rr = {"episode": ep}
        for W in (100, 150, 200):
            c = curves[W]
            rr[f"reward_m{W}"] = c["reward"][i]; rr[f"sr_m{W}"] = c["sr"][i]
            rr[f"lat_m{W}"] = c["lat"][i]; rr[f"sle_m{W}"] = c["sle"][i]
            rr[f"power_m{W}"] = c["power"][i]; rr[f"bandwidth_hz_m{W}"] = c["bandwidth_hz"][i]
            rr[f"power_sat95_m{W}"] = c["power_sat95"][i]; rr[f"bandwidth_sat95_m{W}"] = c["bandwidth_sat95"][i]
            rr[f"joint_sat95_m{W}"] = c["joint_sat95"][i]
        out_rows.append(rr)
    if out_rows:
        jc.write_csv(tr_dir / "rolling_windows.csv", out_rows, fieldnames=list(out_rows[0].keys()))
        jc.write_csv(tr_dir / "rolling_windows.csv.gz", out_rows, fieldnames=list(out_rows[0].keys()), gzip_out=True)
    return rows, eps, curves, p


def export_milestone(ms):
    ms = int(ms)
    all_rows = {}
    for aid in ALGOS:
        rows = je.load_rows(run_dir(aid))
        if len(rows) < ms:
            return {"ok": False, "reason": f"{aid} has {len(rows)} < {ms}"}
        all_rows[aid] = rows
    stage_dir = jc.STAGES / f"route_ep{ms}" if False else jc.STAGES / f"stage_ep{ms}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    metrics = []
    for aid in ALGOS:
        rows, eps, curves, hp = export_algo(aid)
        m = je.summarize_window(rows, ms - 499, ms)
        metrics.append({
            "Algorithm": LABEL[aid], "algorithm_id": aid, "stage_episode": ms,
            "window": f"{ms-499}-{ms}", "n": m.get("n"), "Reward_mean": m.get("reward_mean"),
            "Reward_std": m.get("reward_std"), "SR": m.get("sr"), "SR_pct": m.get("sr_pct"),
            "L_success_ms": m.get("L_success_ms"), "SLE_train": m.get("training_sle"),
            "MeanPower_W": m.get("mean_power_w"), "MeanBandwidth_MHz": m.get("mean_bandwidth_mhz"),
            "PowerSat95": m.get("power_sat95"), "BandwidthSat95": m.get("bandwidth_sat95"),
            "JointSat95": m.get("joint_sat95"), "MaxNodeShare": m.get("mean_max_node_share"),
            "ActionEntropy": m.get("mean_action_entropy"),
            "ResourceConstraintActiveRatio": m.get("resource_constraint_active_ratio"),
        })
    jc.write_csv(stage_dir / "stage_metrics.csv", metrics, fieldnames=list(metrics[0].keys()))
    jc.write_csv(jc.DATA / f"stage_ep{ms}_metrics.csv", metrics, fieldnames=list(metrics[0].keys()))
    # plots
    plt.rcParams.update({"axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
                         "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "legend.fontsize": 7.5, "figure.titlesize": 12, "savefig.bbox": "tight"})
    src = jc.SRC; src.mkdir(parents=True, exist_ok=True)
    fig_specs = []
    # Fig A: Reward M100/M150/M200
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), sharey=True)
    csv_rows = []
    for aid in ALGOS:
        rows = all_rows[aid][:ms]; eps, curves = je.rolling_series(rows, (100, 150, 200))
        for W, ax in zip((100, 150, 200), axes):
            xs = [eps[i] for i, v in enumerate(curves[W]["reward"]) if v is not None]
            ys = [v for v in curves[W]["reward"] if v is not None]
            ax.plot(xs, ys, color=COL[LABEL[aid]], linewidth=2.2, label=LABEL[aid])
        for i, ep in enumerate(eps):
            csv_rows.append({"episode": ep, "algorithm": LABEL[aid],
                             **{f"reward_m{W}": curves[W]["reward"][i] for W in (100, 150, 200)}})
    for W, ax in zip((100, 150, 200), axes):
        ax.set_title(f"Reward M{W}"); ax.set_xlabel("Episode"); ax.set_ylabel("Reward")
        ax.set_xlim(0, 6000); ax.set_ylim(0.2, 0.9); ax.legend(loc="best", frameon=False)
    fig.suptitle(f"K12-Joint-A Stage Ep{ms}: Reward M100/M150/M200 (training only)", y=1.02); fig.tight_layout()
    p1 = stage_dir / f"stage_ep{ms}_reward_m100_m150_m200.png"; fig.savefig(p1, dpi=300); fig.savefig(p1.with_suffix(".pdf")); plt.close(fig)
    c1 = jc.write_csv(src / f"stage_ep{ms}_reward_source.csv", csv_rows, fieldnames=list(csv_rows[0].keys()))
    fig_specs.append(p1.name)
    # Fig B: SR/L/SLE M200
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    csv_rows = []
    for aid in ALGOS:
        rows = all_rows[aid][:ms]; eps, curves = je.rolling_series(rows, (200,))
        for key, ax, ylab in (("sr", axes[0], "SR"), ("lat", axes[1], "Successful L (ms)"), ("sle", axes[2], "SLE_train")):
            xs = [eps[i] for i, v in enumerate(curves[200][key]) if v is not None]
            ys = [v for v in curves[200][key] if v is not None]
            ax.plot(xs, ys, color=COL[LABEL[aid]], linewidth=2.2, label=LABEL[aid])
        for i, ep in enumerate(eps):
            csv_rows.append({"episode": ep, "algorithm": LABEL[aid],
                             **{f"{k}_m200": curves[200][k][i] for k in ("sr", "lat", "sle")}})
    axes[0].set_ylim(0, 1); axes[1].set_ylim(0, 350); axes[2].set_ylim(0, 0.8)
    for ax, t in zip(axes, ("SR M200", "Successful-task avg single-step latency M200 (ms)", "Training SLE M200")):
        ax.set_title(t); ax.set_xlabel("Episode"); ax.set_xlim(0, 6000); ax.legend(loc="best", frameon=False)
    fig.suptitle(f"K12-Joint-A Stage Ep{ms}: Training dual-objective metrics M200", y=1.02); fig.tight_layout()
    p2 = stage_dir / f"stage_ep{ms}_sr_latency_sle_m200.png"; fig.savefig(p2, dpi=300); fig.savefig(p2.with_suffix(".pdf")); plt.close(fig)
    c2 = jc.write_csv(src / f"stage_ep{ms}_sr_latency_sle_source.csv", csv_rows, fieldnames=list(csv_rows[0].keys()))
    fig_specs.append(p2.name)
    # Fig C: resources M200
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    csv_rows = []
    for aid in ALGOS:
        rows = all_rows[aid][:ms]; eps, curves = je.rolling_series(rows, (200,))
        for key, ax in (("power", axes[0, 0]), ("bandwidth_hz", axes[0, 1]), ("power_sat95", axes[0, 2]),
                        ("bandwidth_sat95", axes[1, 0]), ("joint_sat95", axes[1, 1])):
            xs = [eps[i] for i, v in enumerate(curves[200][key]) if v is not None]
            ys = [v for v in curves[200][key] if v is not None]
            ax.plot(xs, ys, color=COL[LABEL[aid]], linewidth=2.2, label=LABEL[aid])
        for i, ep in enumerate(eps):
            csv_rows.append({"episode": ep, "algorithm": LABEL[aid],
                             **{f"{k}_m200": curves[200][k][i] for k in ("power", "bandwidth_hz", "power_sat95", "bandwidth_sat95", "joint_sat95")}})
    axes[0, 0].set_ylim(0.04, 0.21); axes[0, 1].set_ylim(1.8, 10.2)
    for ax in (axes[0, 2], axes[1, 0], axes[1, 1]): ax.set_ylim(-0.02, 1.02)
    for ax, t in zip(axes.ravel(), ("Mean transmit power M200 (W)", "Mean bandwidth M200 (Hz)", "PowerSat95 M200",
                                    "BandwidthSat95 M200", "JointSat95 M200", "")):
        if t: ax.set_title(t); ax.set_xlabel("Episode"); ax.set_xlim(0, 6000); ax.legend(loc="best", frameon=False)
    axes[1, 2].axis("off")
    fig.suptitle(f"K12-Joint-A Stage Ep{ms}: Resource usage / saturation M200 (training only)", y=1.01); fig.tight_layout()
    p3 = stage_dir / f"stage_ep{ms}_resource_m200.png"; fig.savefig(p3, dpi=300); fig.savefig(p3.with_suffix(".pdf")); plt.close(fig)
    c3 = jc.write_csv(src / f"stage_ep{ms}_resource_m200_source.csv", csv_rows, fieldnames=list(csv_rows[0].keys()))
    fig_specs.append(p3.name)
    shutil.copyfile(__file__, src / f"j_train_export_ep{ms}_source.py")
    # report
    L = [f"# K12-Joint-A Stage Report — Episode {ms}", "",
         f"- Generated: {jc.now_bjt()}",
         f"- Scope: training-only intermediate milestone; all six algorithms have completed at least {ms} episodes (user-revised target {int(jc.TARGET_EPISODES)} episodes/algorithm; original plan 6000 preserved in config backup).",
         f"- Metrics table uses window Ep{ms-499}–{ms} (500 episodes) per algorithm; no Dev-300/C1/Val-Seen/Val-Unseen/Test.",
         f"- All plots use strict rolling windows (M100/M150/M200) without secondary smoothing; x-axis 0–6000.",
         "", "## Stage metrics (Ep%d–%d)" % (ms - 499, ms), "",
         "| Algorithm | n | Reward | SR% | L_success(ms) | SLE_train | MeanPower(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | Entropy |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fm(x, d=4): return "—" if x is None else f"{float(x):.{d}f}"
    def pm(x): return "—" if x is None else f"{float(x)*100:.2f}%"
    for m in metrics:
        L.append(f"| {m['Algorithm']} | {m['n']} | {fm(m['Reward_mean'])} | {pm(m['SR'])} | {fm(m['L_success_ms'],2)} | {fm(m['SLE_train'])} | {fm(m['MeanPower_W'],4)} | {fm(m['MeanBandwidth_MHz'],3)} | {pm(m['PowerSat95'])} | {pm(m['BandwidthSat95'])} | {pm(m['JointSat95'])} | {fm(m['MaxNodeShare'],3)} | {fm(m['ActionEntropy'],3)} |")
    L += ["", "## Figures", ""] + [f"- `plots/{f}`" for f in fig_specs] + ["",
          "- 未开展任何闭环评测；训练SR/SLE不代表Val-Seen泛化结果。", ""]
    jc.write_text_atomic(stage_dir / "STAGE_REPORT.md", "\n".join(L) + "\n")
    jc.write_text_atomic(jc.REPORTS / f"STAGE_EP{ms}_REPORT.md", "\n".join(L) + "\n")
    jc.write_json_atomic(stage_dir / "STAGE_DONE.json", {"stage_episode": ms, "time": jc.now_bjt(),
                                                         "all_six_ge": True,
                                                         "metrics_csv": str(stage_dir / "stage_metrics.csv"),
                                                         "figures": fig_specs})
    return {"ok": True, "stage_episode": ms, "stage_dir": str(stage_dir)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--milestone", type=int, default=0)
    ap.add_argument("--algorithm", default="")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    jc.ensure_dirs()
    if args.milestone:
        print(json.dumps(export_milestone(args.milestone), ensure_ascii=False))
    elif args.algorithm:
        rows, eps, curves, hp = export_algo(args.algorithm)
        print(json.dumps({"ok": True, "algorithm": args.algorithm, "rows": len(rows), "csv": str(hp)}, ensure_ascii=False))
    elif args.final:
        out = {}
        for aid in ALGOS:
            rows, eps, curves, hp = export_algo(aid)
            out[aid] = {"rows": len(rows), "csv": str(hp)}
        print(json.dumps({"ok": True, "algorithms": out}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    sys.exit(main())
