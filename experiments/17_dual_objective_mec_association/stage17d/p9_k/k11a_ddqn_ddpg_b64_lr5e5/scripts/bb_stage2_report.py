#!/usr/bin/env python3
"""Stage2 milestone progress report for K11-A-DDQN-DDPG-B64-LR5e5.

Called when Episode 1000/2000/3000/4000 milestones are reached (can also be
called later; reads rows <= milestone from server history). Produces:
  stages/milestone_ep{N}.json, stages/milestone_ep{N}_windows.csv,
  data/stage2_milestones.csv, reports/STAGE2_PROGRESS_REPORT.md,
  plots/stage2_training_curves.png/pdf, plots/source/stage2_training_curves_source.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb
import bb_metrics as bm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DPI = int(bb.CONFIG["figures"].get("dpi", 320))
STAGES = bb.ROOT / "stages"
COLORS = {"ddqn": "#0072B2", "ddpg": "#D55E00", "ddqn_old": "#56B4E9", "ddpg_old": "#E69F00"}


def load_rows(algo, max_ep):
    rd = Path(bb.TASK_BY_ALGO[algo]["run_dir"])
    rows = []
    with open(rd / "history.jsonl", encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            ep = int(r.get("episode", 0) or 0)
            if 1 <= ep <= max_ep:
                rows.append(r)
    rows.sort(key=lambda r: int(r["episode"]))
    return rows, rd


def rolling(vals, w):
    out = {}; q = deque(); s = 0.0
    for ep, v in vals:
        if v is None or not math.isfinite(float(v)):
            continue
        q.append(float(v)); s += float(v)
        if len(q) > w: s -= q.popleft()
        if len(q) == w:
            out[ep] = s / w
    return out


def metrics(parsed, n_success, Ls, Cs, rewards):
    n = len(parsed); sr = n_success / n if n else None
    L = (sum(Ls) / len(Ls)) if Ls else None; C = (sum(Cs) / len(Cs)) if Cs else None
    return {"n_episodes": n, "n_success": n_success, "n_failure": n - n_success,
            "avg_reward": sum(rewards) / n if n else None,
            "reward_std": statistics.stdev(rewards) if len(rewards) > 1 else (0.0 if rewards else None),
            "sr": sr, "sr_pct": 100.0 * sr if sr is not None else None,
            "success_avg_single_step_latency_ms": L, "success_avg_cumulative_latency_ms": C,
            "training_sle_proxy": (sr * (1.0 - 0.9 * L / 400.0)) if (sr is not None and L is not None) else None}


def window_metric(rows, a, b):
    sub = [r for r in rows if a <= int(r["episode"]) <= b]
    parsed = [bm.parse_row(r) for r in sub]
    succ = [p for p in parsed if p["S"]]
    Ls = [p["L"] for p in succ if p["L"] is not None]
    Cs = [p["D"] for p in succ]
    rewards = [p["R"] for p in parsed]
    m = metrics(parsed, len(succ), Ls, Cs, rewards)
    act = bm.action_stats(parsed) if parsed else {}
    m.update({"window": f"{a}-{b}", "start_episode": a, "end_episode": b,
              "max_node_share": act.get("max_node_share"), "most_selected_mec_node": act.get("most_selected_mec_node"),
              "aggregate_normalized_entropy": act.get("aggregate_normalized_entropy"),
              "high_concentration_task_share": act.get("single_node_high_concentration_task_share")})
    return m


def read_updates(rd, max_ep):
    n = 0; bad_batch = 0; bad_lr = 0; first_batch = None; lrs = set()
    p = rd / "updates.jsonl"
    if not p.exists():
        return {"n_updates": 0, "bad_batch": 0, "bad_lr": 0, "first_batch": None, "lrs": []}
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try:
                u = json.loads(ln)
            except Exception:
                continue
            if int(u.get("episode", 0) or 0) > max_ep: break
            n += 1
            if first_batch is None: first_batch = u.get("batch_size")
            bs = u.get("batch_size")
            if bs != 64: bad_batch += 1
            for opt, arr in (u.get("optimizer_param_group_lrs") or {}).items():
                for lr in arr:
                    lrs.add(round(float(lr), 12))
                    if abs(float(lr) - 5e-5) > 1e-15: bad_lr += 1
    return {"n_updates": n, "bad_batch": bad_batch, "bad_lr": bad_lr, "first_batch": first_batch, "lrs": sorted(lrs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--milestone", type=int, required=True)
    args = ap.parse_args()
    M = int(args.milestone)
    bb.ensure_dirs(); STAGES.mkdir(exist_ok=True)
    snapshot = {"time": bb.now_bjt(), "experiment": bb.EXP, "milestone_episode": M, "algorithms": {}}
    win_rows = []; milestone_rows = []
    curves_src = []
    plot_data = {}
    for algo in bb.ALGO_ORDER:
        rows, rd = load_rows(algo, M)
        if len(rows) < M:
            raise SystemExit(f"{algo}: only {len(rows)} rows <= {M}; milestone not yet reached")
        parsed = [bm.parse_row(r) for r in rows]
        succ = [p for p in parsed if p["S"]]
        Ls = [p["L"] for p in succ if p["L"] is not None]
        Cs = [p["D"] for p in succ]
        rewards = [p["R"] for p in parsed]
        overall = metrics(parsed, len(succ), Ls, Cs, rewards)
        first500 = window_metric(rows, 1, 500) if M >= 500 else None
        last100 = window_metric(rows, M - 99, M)
        last200 = window_metric(rows, max(1, M - 199), M)
        for wm in ([first500] if first500 else []) + [last100, last200]:
            win_rows.append({"algorithm": algo, "milestone": M, **wm})
        # diagnostic means over all rows<=M and last 100
        diag_fields = ["q_value_mean", "q_value_std", "q_value_max", "target_q", "td_error_mean_abs",
                       "q_loss_value", "critic_loss_value", "actor_loss_value",
                       "actor_grad_norm", "critic_grad_norm", "gradient_norm",
                       "actor_logits_std", "actor_max_prob", "actor_entropy", "lr_check_ok"]
        def dm(field, sub):
            vals = []
            for r in sub:
                v = r.get(field)
                if v is None and field == "target_q": v = r.get("target_q_value")
                if isinstance(v, bool): v = 1.0 if v else 0.0
                if isinstance(v, (int, float)) and math.isfinite(float(v)): vals.append(float(v))
            return (sum(vals) / len(vals)) if vals else None
        diag = {f"all_{f}_mean": dm(f, rows) for f in diag_fields}
        diag.update({f"last100_{f}_mean": dm(f, rows[-100:]) for f in diag_fields})
        # action concentration
        act = bm.action_stats(parsed)
        # checkpoints/audit
        ckpt_info = {"last_pt_exists": (rd / "last.pt").exists()}
        if (rd / "last.pt").exists():
            import torch
            try:
                c = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
                ckpt_info.update({"last_pt_episode": c.get("episode"), "batch_size": c.get("batch_size"),
                                  "hidden_dims": c.get("hidden_dims"), "fixed_lr_value": c.get("fixed_lr_value")})
                if (rd / f"stage_{M}.pt").exists():
                    ckpt_info["stage_milestone_exists"] = True
                ckpt_info["optimizer_lrs"] = {k: [pg.get("lr") for pg in v.get("param_groups", [])]
                                              for k, v in (c.get("optimizers") or {}).items()}
            except Exception as e:
                ckpt_info["error"] = f"{type(e).__name__}: {e}"
        upd = read_updates(rd, M)
        audit_files = sorted(rd.glob("audit_ep*.json"))
        snapshot["algorithms"][algo] = {
            "label": bb.LABEL[algo], "rows": len(rows), "first_episode": rows[0]["episode"],
            "last_episode": rows[-1]["episode"], "overall": overall, "first500": first500,
            "last100": last100, "last200": last200, "action_stats": act,
            "diagnostics": diag, "updates_check": upd, "checkpoint": ckpt_info,
            "audit_ep_files": [p.name for p in audit_files],
            "latest_row": {k: rows[-1].get(k) for k in ["episode", "global_step", "success", "episode_reward",
                                                         "epsilon", "learning_rate", "batch_size", "actual_batch_size",
                                                         "critic_updates", "actor_updates", "target_updates",
                                                         "gpu_index", "episode_time_sec"]},
        }
        milestone_rows.append({
            "milestone": M, "algorithm": algo, "rows": len(rows),
            "avg_reward_overall": overall["avg_reward"], "sr_pct_overall": overall["sr_pct"],
            "success_latency_overall_ms": overall["success_avg_single_step_latency_ms"],
            "avg_reward_last100": last100["avg_reward"], "sr_pct_last100": last100["sr_pct"],
            "success_latency_last100_ms": last100["success_avg_single_step_latency_ms"],
            "avg_reward_last200": last200["avg_reward"], "sr_pct_last200": last200["sr_pct"],
            "success_latency_last200_ms": last200["success_avg_single_step_latency_ms"],
            "avg_reward_first500": first500["avg_reward"] if first500 else None,
            "sr_pct_first500": first500["sr_pct"] if first500 else None,
            "max_node_share": act.get("max_node_share"), "most_selected_mec_node": act.get("most_selected_mec_node"),
            "high_concentration_task_share": act.get("single_node_high_concentration_task_share"),
            "n_updates": upd["n_updates"], "bad_batch": upd["bad_batch"], "bad_lr": upd["bad_lr"],
            "last_pt_episode": ckpt_info.get("last_pt_episode"),
        })
        # curves per ep raw diagnostics + exact backward M100 of reward/td/loss
        rw_pts = []; loss_pts = []; td_pts = []; grad_pts = []; agrad_pts = []
        for r in rows:
            ep = int(r["episode"]); p = bm.parse_row(r)
            rw_pts.append((ep, p["R"]))
            ql = r.get("q_loss_value"); cl = r.get("critic_loss_value")
            al = r.get("actor_loss_value")
            loss_pts.append((ep, ql if ql is not None else cl))
            td_pts.append((ep, r.get("td_error_mean_abs")))
            grad_pts.append((ep, r.get("critic_grad_norm") if r.get("critic_grad_norm") is not None else r.get("gradient_norm")))
            agrad_pts.append((ep, r.get("actor_grad_norm")))
            curves_src.append({"algorithm": algo, "episode": ep, "reward": p["R"], "success": 1 if p["S"] else 0,
                               "q_loss_value": ql, "critic_loss_value": cl, "actor_loss_value": al,
                               "td_error_mean_abs": r.get("td_error_mean_abs"), "q_value_mean": r.get("q_value_mean"),
                               "target_q": r.get("target_q_value") if r.get("target_q_value") is not None else r.get("target_q"),
                               "actor_grad_norm": r.get("actor_grad_norm"), "critic_grad_norm": r.get("critic_grad_norm"),
                               "learning_rate": r.get("learning_rate"), "batch_size": r.get("batch_size")})
        plot_data[algo] = {"episodes": [r["episode"] for r in rows],
                           "reward_m100": rolling(rw_pts, 100), "reward_m200": rolling(rw_pts, 200),
                           "loss_m100": rolling(loss_pts, 100), "td_m100": rolling(td_pts, 100),
                           "critic_grad_m100": rolling(grad_pts, 100), "actor_grad_m100": rolling(agrad_pts, 100)}
    # merge stage2_milestones.csv
    ms_path = bb.DATA / "stage2_milestones.csv"
    prev = []
    if ms_path.exists():
        with open(ms_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(float(r.get("milestone", 0))) == M: continue
                prev.append(r)
    new_rows = [{k: ("" if v is None else v) for k, v in r.items()} for r in milestone_rows]
    prev = [r for r in prev]
    all_rows = prev + new_rows
    all_rows.sort(key=lambda r: (int(float(r.get("milestone", 0))), str(r.get("algorithm", ""))))
    if all_rows:
        flds = list(all_rows[0].keys())
        for r in all_rows:
            for k in flds: r.setdefault(k, "")
        bb.write_csv(ms_path, all_rows, fieldnames=flds)
    bb.write_json_atomic(STAGES / f"milestone_ep{M}.json", snapshot)
    if win_rows:
        bb.write_csv(STAGES / f"milestone_ep{M}_windows.csv", win_rows)
    # save source and plot
    if curves_src:
        bb.write_csv(bb.SRC / "stage2_training_curves_source.csv", curves_src)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                         "grid.color": "#D9D9D9", "grid.linewidth": 0.6, "lines.linewidth": 1.4})
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.0), sharex=True)
    for ri, algo in enumerate(bb.ALGO_ORDER):
        d = plot_data[algo]; ep = d["episodes"]
        ax = axes[ri, 0]
        for k, c, lab in [("reward_m100", COLORS[algo], "M100"), ("reward_m200", "#009E73", "M200")]:
            if d[k]: ax.plot(list(d[k].keys()), list(d[k].values()), color=c, label=lab, linestyle="-")
        ax.set_title(f"({chr(97+ri*3)}) {algo.upper()} Reward M100/M200 (ep 1–{M})")
        ax.set_ylabel("Reward"); ax.legend(loc="lower right", fontsize=7.5)
        if ri == 1: ax.set_xlabel("Episode")
        ax = axes[ri, 1]
        if d["loss_m100"]:
            ax.plot(list(d["loss_m100"].keys()), list(d["loss_m100"].values()), color=COLORS[algo], label="Q/Critic loss M100")
        if algo == "ddpg" and d["actor_grad_m100"]:
            pass
        ax.set_title(f"({chr(98+ri*3)}) {algo.upper()} Q/Critic Loss M100")
        ax.set_ylabel("Loss"); ax.legend(loc="best", fontsize=7.5)
        if ri == 1: ax.set_xlabel("Episode")
        ax = axes[ri, 2]
        if d["td_m100"]:
            ax.plot(list(d["td_m100"].keys()), list(d["td_m100"].values()), color=COLORS[algo], label="|TD| M100")
        if d["critic_grad_m100"]:
            ax.plot(list(d["critic_grad_m100"].keys()), list(d["critic_grad_m100"].values()), color="#CC79A7", label="Critic grad M100")
        if algo == "ddpg" and d["actor_grad_m100"]:
            ax.plot(list(d["actor_grad_m100"].keys()), list(d["actor_grad_m100"].values()), color="#E69F00", label="Actor grad M100")
        ax.set_title(f"({chr(99+ri*3)}) {algo.upper()} TD Error / Gradients M100")
        ax.set_ylabel("Value"); ax.legend(loc="best", fontsize=7.0)
        if ri == 1: ax.set_xlabel("Episode")
    fig.suptitle(f"K11-A-DDQN-DDPG-B64-LR5e5 Stage2 Training Progress Snapshot — Episode {M}", y=0.995)
    fig.tight_layout()
    png = bb.PLOTS / "stage2_training_curves.png"; pdf = bb.PLOTS / "stage2_training_curves.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white"); plt.close(fig)
    # write markdown report
    L = ["# K11-A-DDQN-DDPG-B64-LR5e5 — Stage2 Milestone Progress Report", "",
         f"- Generated (Beijing): {bb.now_bjt()}",
         f"- Milestone: **Episode {M} / 5000**", "- Scope: intermediate training progress only; final analysis/plots/audit at Episode 5000.",
         "- Fresh Ep0 seed42; hidden [256,256,256]; batch 64; fixed LR 5e-5 all optimizer param groups; no historical weights/optimizer/replay.", "",
         "## Milestone Snapshot (per algorithm)", "",
         "| Algorithm | Rows ≤ milestone | Overall AvgReward | Overall SR% | Last100 AvgReward | Last100 SR% | Last100 L_succ ms | Last200 AvgReward | Last200 SR% | Max node share | High conc share | Updates | Bad batch | Bad LR | last.pt ep |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for algo in bb.ALGO_ORDER:
        s = snapshot["algorithms"][algo]; o = s["overall"]; l1 = s["last100"]; l2 = s["last200"]; a = s["action_stats"]
        def f(x, n=4): return f"{x:.{n}f}" if isinstance(x, (int, float)) else "—"
        L.append(f"| {s['label']} | {s['rows']} | {f(o['avg_reward'])} | {f(o['sr_pct'],2)} | {f(l1['avg_reward'])} | {f(l1['sr_pct'],2)} | "
                 f"{f(l1['success_avg_single_step_latency_ms'],2)} | {f(l2['avg_reward'])} | {f(l2['sr_pct'],2)} | "
                 f"{f(a.get('max_node_share'))} | {f(a.get('single_node_high_concentration_task_share'))} | "
                 f"{s['updates_check']['n_updates']} | {s['updates_check']['bad_batch']} | {s['updates_check']['bad_lr']} | "
                 f"{s['checkpoint'].get('last_pt_episode')} |")
    L += ["", "## Fixed LR & Batch Verification up to Milestone", ""]
    for algo in bb.ALGO_ORDER:
        s = snapshot["algorithms"][algo]; u = s["updates_check"]
        L.append(f"- **{algo.upper()}**: updates checked={u['n_updates']}, first update batch={u['first_batch']}, bad batch rows={u['bad_batch']}, bad LR rows={u['bad_lr']}, optimizer LRs observed={u['lrs']}, last.pt optimizer LRs={s['checkpoint'].get('optimizer_lrs')}, audit files={s['audit_ep_files']}.")
    L += ["", "## Diagnostic Means (last 100 episodes / all rows ≤ milestone)", ""]
    for algo in bb.ALGO_ORDER:
        s = snapshot["algorithms"][algo]; d = s["diagnostics"]
        L.append(f"- **{algo.upper()}**: last100 |TD|={d.get('last100_td_error_mean_abs_mean')}, Q loss={d.get('last100_q_loss_value_mean')}, critic loss={d.get('last100_critic_loss_value_mean')}, actor loss={d.get('last100_actor_loss_value_mean')}, actor grad={d.get('last100_actor_grad_norm_mean')}, critic grad={d.get('last100_critic_grad_norm_mean')}, Q mean={d.get('last100_q_value_mean_mean')}, target Q={d.get('last100_target_q_mean')}, actor logits std={d.get('last100_actor_logits_std_mean')}, max prob={d.get('last100_actor_max_prob_mean')}, entropy={d.get('last100_actor_entropy_mean')}.")
    L += ["", "## Files", "",
          f"- `stages/milestone_ep{M}.json`, `stages/milestone_ep{M}_windows.csv`",
          "- `data/stage2_milestones.csv` (all recorded milestones)",
          "- `plots/stage2_training_curves.png` / `.pdf` + `plots/source/stage2_training_curves_source.csv`",
          "- Scope note: training metrics only; no Dev-300/C1/Val-Seen/Test evaluation in this experiment.", ""]
    bb.write_text_atomic(bb.REPORTS / "STAGE2_PROGRESS_REPORT.md", "\n".join(L))
    print(json.dumps({"milestone": M, "algorithms": {a: {"rows": snapshot["algorithms"][a]["rows"],
                                                           "last100_reward": snapshot["algorithms"][a]["last100"]["avg_reward"],
                                                           "last100_sr_pct": snapshot["algorithms"][a]["last100"]["sr_pct"]}
                                                     for a in bb.ALGO_ORDER}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
