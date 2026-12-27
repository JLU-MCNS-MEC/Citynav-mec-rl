#!/usr/bin/env python3
"""Stage 2 training results: Ep 5500/6000 stage stats + loss curves."""
from __future__ import annotations

import gzip
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl
import bl_metrics as bm

ALGOS = ["ddqn", "ddpg", "td3", "sac"]
COLORS = bl.CONFIG["figures"]["colors"]


def row_metrics(rows):
    parsed = [bm.parse_row(r) for r in rows]
    n = len(parsed); succ = [p for p in parsed if p["S"]]
    Ls = [p["L"] for p in succ if p["L"] is not None]; Cs = [p["D"] for p in succ]
    act = bm.action_stats(parsed)
    rewards = [p["R"] for p in parsed]
    return {
        "n": n, "n_success": len(succ), "n_failure": n - len(succ),
        "reward_mean": float(sum(rewards) / n), "reward_std": statistics.stdev(rewards) if n > 1 else 0.0,
        "sr_pct": 100.0 * len(succ) / n,
        "success_avg_single_step_latency_ms": (sum(Ls) / len(Ls)) if len(Ls) == len(succ) and Ls else None,
        "success_avg_cumulative_latency_ms": (sum(Cs) / len(Cs)) if Cs else None,
        "training_sle_proxy": sum((p["R"] if p["S"] else 0.0) for p in parsed) / n,
        "max_node_share": act["max_node_share"], "most_selected_mec_node": act["most_selected_mec_node"],
        "high_concentration_task_share": act["single_node_high_concentration_task_share"],
        "episode_mean_max_node_share": act["episode_mean_max_node_share"],
    }


def rolling_loss(rows, field, window=100):
    vals = []
    out = []
    q = []
    s = 0.0; cnt = 0
    for r in rows:
        ep = int(r.get("episode", 0))
        v = bl.fnum(r.get(field))
        q.append(v)
        if v is not None:
            s += v; cnt += 1
        if len(q) > window:
            old = q.pop(0)
            if old is not None:
                s -= old; cnt -= 1
        if ep >= window and len(q) == window:
            out.append((ep, (s / cnt) if cnt > 0 else None))
    return dict(out)


def main():
    bl.ensure_dirs()
    stage_rows = []; loss_m100_rows = []; loss_ep_rows = []
    curves = {}
    for algo in ALGOS:
        rows = bl.read_history(bl.TRAINING / algo / "history.jsonl.gz")
        if len(rows) != 6000:
            raise SystemExit(f"{algo} history rows {len(rows)} != 6000")
        for ep in (5500, 6000):
            sub = [r for r in rows if ep - 499 <= int(r.get("episode", 0)) <= ep]
            m = row_metrics(sub)
            epr = rows[ep - 1]
            stage_rows.append({"algorithm": algo, "label": bl.LABEL[algo], "checkpoint_episode": ep,
                               "window": f"{ep-499}-{ep}", **m,
                               "episode_reward_at_checkpoint": bl.fnum(epr.get("episode_reward")),
                               "episode_success_at_checkpoint": bool(epr.get("success")),
                               "episode_avg_single_step_latency_ms": bl.fnum(epr.get("avg_single_step_latency_ms")),
                               "episode_global_step": epr.get("global_step"),
                               "episode_updates": epr.get("updates"),
                               "episode_learning_rate": epr.get("learning_rate"),
                               "episode_epsilon": epr.get("epsilon"),
                               "episode_sac_alpha": epr.get("sac_alpha")})
        lf = {"q_loss": rolling_loss(rows, "q_loss"), "critic_loss": rolling_loss(rows, "critic_loss"),
              "actor_loss": rolling_loss(rows, "actor_loss"), "gradient_norm": rolling_loss(rows, "gradient_norm"),
              "sac_alpha": rolling_loss(rows, "sac_alpha")}
        curves[algo] = lf
        for ep in range(100, 6001):
            loss_m100_rows.append({"algorithm": algo, "label": bl.LABEL[algo], "episode": ep,
                                   "q_loss_m100": lf["q_loss"].get(ep), "critic_loss_m100": lf["critic_loss"].get(ep),
                                   "actor_loss_m100": lf["actor_loss"].get(ep),
                                   "gradient_norm_m100": lf["gradient_norm"].get(ep),
                                   "sac_alpha_m100": lf["sac_alpha"].get(ep)})
            r = rows[ep - 1]
            loss_ep_rows.append({"algorithm": algo, "episode": ep, "q_loss": r.get("q_loss"),
                                 "actor_loss": r.get("actor_loss"), "critic_loss": r.get("critic_loss"),
                                 "gradient_norm": r.get("gradient_norm"), "td_error": r.get("td_error"),
                                 "entropy": r.get("entropy"), "sac_alpha": r.get("sac_alpha"),
                                 "epsilon": r.get("epsilon"), "exploration_rate": r.get("exploration_rate"),
                                 "updates": r.get("updates", r.get("update_count")),
                                 "update_count": r.get("update_count")})
    bl.write_csv(bl.TRAINING / "stage2_ep5500_6000_results.csv", stage_rows)
    bl.write_csv(bl.TRAINING / "loss_curves_m100.csv", loss_m100_rows)
    bl.write_csv(bl.TRAINING / "loss_curves_per_episode.csv.gz", loss_ep_rows, gzip_out=True)
    # loss plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                         "grid.color": "#D9D9D9", "grid.linewidth": 0.6, "lines.linestyle": "-"})
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.0), sharex=True)
    panels = [("q_loss_m100", "(a) Q / Critic Loss M100 (q_loss)"), ("critic_loss_m100", "(b) Critic Loss M100"),
              ("actor_loss_m100", "(c) Actor/Pi Loss M100"), ("gradient_norm_m100", "(d) Gradient Norm M100")]
    for pi, (key, title) in enumerate(panels):
        ax = axes[pi // 2, pi % 2]
        for algo in ALGOS:
            pts = [(r["episode"], r[key]) for r in loss_m100_rows
                   if r["algorithm"] == algo and r.get(key) is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[algo], lw=1.35, linestyle="-", label=bl.LABEL[algo])
        ax.set_title(title); ax.set_xlim(0, 6000); ax.set_xlabel("Episode")
        ax.set_ylabel("Loss / norm (M100 mean)")
        if pi == 0:
            ax.legend(loc="best", fontsize=8)
    fig.suptitle("K11-A-Baseline-Final Stage 2: Training Loss / Gradient Curves (exact M100 backward windows; solid lines)", y=0.995)
    fig.tight_layout()
    png = bl.TRAINING / "stage2_loss_curves.png"; pdf = bl.TRAINING / "stage2_loss_curves.pdf"
    fig.savefig(png, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # md report
    wm = {}
    import csv
    for r in csv.DictReader(open(bl.DATA / "training_window_metrics.csv")):
        wm[(r["algorithm"], r["window"])] = r
    L = ["# K11-A-Baseline-Final Stage 2 Training Results", "",
         f"- Generated (Beijing): {bl.now_bjt()}",
         "- Scope: four algorithms strict-resumed from Episode 5000 to Episode 6000 (exactly 1000 new episodes each; 4x1000=4000 new episodes); merged real history 1..6000.",
         "- No fresh Episode-0 training; no PPO training; fixed LR 1e-4; epsilon schedule still 4000 episodes; reward/state/action/experts/predictors unchanged.",
         "- LR audit: `LR_CONSISTENCY_AUDIT.md` / `lr_consistency_summary.csv`; detailed per-episode LR records `training/lr_audit_per_episode.csv`; no LR/epsilon deviation.",
         "",
         "## Episode 5500 and Episode 6000 stage results (window = latest 500 episodes ending at each checkpoint)", "",
         "| Algorithm | Checkpoint Ep | Window | Reward Mean | Reward Std | SR | Succ L (ms) | Succ C (ms) | SLE Proxy | Max Node Share | High-Conc Share | Ep reward | Ep L (ms) |",
         "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in stage_rows:
        ep_l = "" if r["episode_avg_single_step_latency_ms"] is None else f"{r['episode_avg_single_step_latency_ms']:.4f}"
        L.append(f"| {r['label']} | {r['checkpoint_episode']} | {r['window']} | {r['reward_mean']:.6f} | {r['reward_std']:.6f} | "
                 f"{r['sr_pct']:.2f}% | {r['success_avg_single_step_latency_ms']:.4f} | {r['success_avg_cumulative_latency_ms']:.2f} | "
                 f"{r['training_sle_proxy']:.6f} | {r['max_node_share']:.4f} | {r['high_concentration_task_share']:.4f} | "
                 f"{r['episode_reward_at_checkpoint']:.4f} | {ep_l} |")
    L += ["", "## Full 1–6000 window metrics (from `data/training_window_metrics.csv`)", "",
          "| Algorithm | Reward | SR | Succ L (ms) | Succ C (ms) | SLE Proxy | Max Node Share | High-Conc Share |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for algo in ALGOS:
        r = wm.get((algo, "1-6000"))
        if r:
            L.append(f"| {bl.LABEL[algo]} | {float(r['reward_mean']):.6f} | {float(r['sr_pct']):.2f}% | "
                     f"{float(r['success_avg_single_step_latency_ms']):.4f} | {float(r['success_avg_cumulative_latency_ms']):.2f} | "
                     f"{float(r['training_sle_proxy']):.6f} | {float(r['max_node_share']):.4f} | "
                     f"{float(r['single_node_high_concentration_task_share']):.4f} |")
    L += ["", "## Loss curves / training artifacts", "",
          "- `training/stage2_loss_curves.png` / `.pdf`: M100 loss/gradient curves for the four algorithms.",
          "- `training/loss_curves_m100.csv`, `training/loss_curves_per_episode.csv.gz`: exact real loss values / M100 backward windows.",
          "- `training/stage2_ep5500_6000_results.csv`: checkpoint Ep5500/Ep6000 stage windows and episode rows.",
          "- `training/<algo>/history.jsonl.gz`: complete merged history Episode 1..6000 (historical 1..5000 byte-identical prefix + real new 5001..6000).",
          "- `training/<algo>/training_audit.json`, `checkpoint_manifest.csv`, `LR_CONSISTENCY_AUDIT.md` root files: strict resume/fixed-LR audits.",
          "- Large checkpoints remain on server under `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/`; only lightweight audit records are committed.",
          ""]
    L[0] = "# K11-A-Baseline-Final Stage 2 Training Results"
    bl.write_text_atomic(bl.TRAINING / "STAGE2_TRAINING_REPORT.md", "\n".join(L))
    bl.write_json_atomic(bl.TRAINING / "stage2_done.json", {"time": bl.now_bjt(), "rows": len(stage_rows),
                                                           "loss_rows": len(loss_m100_rows)})
    print(json.dumps({"stage_rows": len(stage_rows), "loss_m100_rows": len(loss_m100_rows),
                      "loss_per_episode_rows": len(loss_ep_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
