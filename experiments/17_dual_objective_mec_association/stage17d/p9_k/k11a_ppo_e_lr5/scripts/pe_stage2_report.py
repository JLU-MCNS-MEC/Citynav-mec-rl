#!/usr/bin/env python3
"""Stage2 per-task report: full 6000 history stats, 8-window comparison vs Original, convergence plot."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DPI = int(pc.CONFIG["figures"]["dpi"])
COL = pc.CONFIG["figures"]["colors"]
WINDOWS = [("1-500", 1, 500), ("1001-1500", 1001, 1500), ("2501-3000", 2501, 3000),
           ("3501-4000", 3501, 4000), ("4501-5000", 4501, 5000), ("5001-5500", 5001, 5500),
           ("5501-6000", 5501, 6000), ("5001-6000", 5001, 6000)]


def load(path):
    rows = pc.read_history(path)
    out = sorted([r for r in rows if 1 <= int(r.get("episode", 0) or 0) <= 6000], key=lambda r: int(r["episode"]))
    if [int(r["episode"]) for r in out] != list(range(1, 6001)):
        raise SystemExit(f"history not contiguous 1..6000: {path}")
    return out


def win(rows, a, b):
    sub = [r for r in rows if a <= int(r["episode"]) <= b]
    n = len(sub); succ = [r for r in sub if r.get("success")]
    rew = [float(r.get("episode_reward", r.get("actual_episode_reward", 0.0))) for r in sub]
    Ls = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
    Cs = [float(r.get("cumulative_e2e_ms", 0.0)) for r in succ]
    sr = len(succ) / n
    L = sum(Ls) / len(Ls) if Ls else None; C = sum(Cs) / len(Cs) if Cs else None
    return {"n": n, "avg_reward": sum(rew) / n, "sr_pct": 100 * sr, "L_success_ms": L,
            "C_success_ms": C, "sle_train": (sr * (1 - 0.9 * L / 400.0)) if L is not None else None,
            "reward_std": statistics.stdev(rew) if n > 1 else 0.0}


def rolling(rows, w, key):
    out = {}; q = deque(); s = 0.0; ns = 0; nl = 0
    for r in rows:
        ep = int(r["episode"])
        if key == "reward":
            v = float(r.get("episode_reward", r.get("actual_episode_reward", 0.0))); q.append(v); s += v
            if len(q) > w: s -= q.popleft()
            if ep >= w and len(q) == w: out[ep] = s / w
        elif key == "sr":
            v = 1.0 if r.get("success") else 0.0; q.append(v); s += v
            if len(q) > w: s -= q.popleft()
            if ep >= w and len(q) == w: out[ep] = 100 * s / w
        else:
            ss = 1.0 if r.get("success") else 0.0; q.append(ss); ns += ss
            L = r.get("avg_single_step_latency_ms") if r.get("success") and r.get("avg_single_step_latency_ms") is not None else None
            if L is None: continue
            q2 = deque(maxlen=w)
            # handled via separate lists below (keep simple using queue of L aligned)
    return out


def rolling_cost(rows, w):
    out_r = {}; out_s = {}; out_l = {}
    qr = deque(); srq = deque(); lq = deque(); sr_sum = 0.0; l_sum = 0.0; nl = 0
    for r in rows:
        ep = int(r["episode"])
        v = float(r.get("episode_reward", r.get("actual_episode_reward", 0.0)))
        qr.append(v); out_r[ep] = sum(qr) / len(qr) if len(qr) == w else None
        ss = 1.0 if r.get("success") else 0.0; srq.append(ss); sr_sum += ss
        L = r.get("avg_single_step_latency_ms") if r.get("success") and r.get("avg_single_step_latency_ms") is not None else None
        lq.append(L)
        if L is not None: l_sum += float(L); nl += 1
        if len(srq) > w:
            sr_sum -= srq.popleft(); old = lq.popleft()
            if old is not None: l_sum -= float(old); nl -= 1
        if len(srq) == w and ep >= w:
            out_s[ep] = 100 * sr_sum / w
            out_l[ep] = (l_sum / nl) if nl > 0 else None
    return ({k: v for k, v in out_r.items() if v is not None}, {k: v for k, v in out_s.items() if v is not None},
            {k: v for k, v in out_l.items() if v is not None})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=pc.TASK_ID_ORDER, required=True)
    args = ap.parse_args()
    tid = args.task; t = pc.task_by_id(tid); rd = Path(t["run_dir"])
    new = load(rd / "history.jsonl")
    orig = load(pc.CONFIG["historical_reference"]["original_ppo_6000_history"])
    rows = []
    for wname, a, b in WINDOWS:
        o = win(orig, a, b); n = win(new, a, b)
        rows.append({"window": wname, "orig_reward": o["avg_reward"], "new_reward": n["avg_reward"],
                     "delta_reward": n["avg_reward"] - o["avg_reward"],
                     "orig_sr_pct": o["sr_pct"], "new_sr_pct": n["sr_pct"], "delta_sr_pp": n["sr_pct"] - o["sr_pct"],
                     "orig_L_ms": o["L_success_ms"], "new_L_ms": n["L_success_ms"],
                     "delta_L_ms": (n["L_success_ms"] - o["L_success_ms"]) if (n["L_success_ms"] is not None and o["L_success_ms"] is not None) else None,
                     "orig_C_ms": o["C_success_ms"], "new_C_ms": n["C_success_ms"],
                     "orig_sle_train": o["sle_train"], "new_sle_train": n["sle_train"],
                     "new_reward_std": n["reward_std"]})
    pc.write_csv(pc.DATA / f"stage2_{tid}_windows.csv", rows)
    # curves plot M100/M200 reward, SR M100, latency M100 vs Original
    nr100, ns100, nl100 = rolling_cost(new, 100); nr200, ns200, nl200 = rolling_cost(new, 200)
    or100, os100, ol100 = rolling_cost(orig, 100); or200, os200, ol200 = rolling_cost(orig, 200)
    src = []
    for ep in range(100, 6001):
        src.append({"episode": ep, "task_key": tid, "reward_m100": nr100.get(ep), "reward_m200": nr200.get(ep),
                    "sr_m100_pct": ns100.get(ep), "sr_m200_pct": ns200.get(ep),
                    "latency_m100_ms": nl100.get(ep), "latency_m200_ms": nl200.get(ep),
                    "orig_reward_m100": or100.get(ep), "orig_reward_m200": or200.get(ep),
                    "orig_sr_m100_pct": os100.get(ep), "orig_latency_m100_ms": ol100.get(ep)})
    pc.write_csv(pc.SRC / f"stage2_{tid}_convergence_source.csv", src)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                         "grid.color": "#D9D9D9", "lines.linewidth": 1.5})
    fig, axs = plt.subplots(1, 3, figsize=(18.0, 5.8))
    ax = axs[0]
    ax.plot(list(nr100.keys()), list(nr100.values()), color=COL[tid], label=f"{t['name']} M100")
    ax.plot(list(nr200.keys()), list(nr200.values()), color="#7F7F7F", label=f"{t['name']} M200")
    ax.plot(list(or100.keys()), list(or100.values()), color=COL["original_ppo"], label="Original PPO M100", alpha=0.7)
    ax.set_title("(a) Reward M100/M200"); ax.set_xlabel("Episode"); ax.set_ylabel("Reward"); ax.legend(fontsize=7.5)
    ax = axs[1]
    ax.plot(list(ns100.keys()), list(ns100.values()), color=COL[tid], label=t["name"])
    ax.plot(list(os100.keys()), list(os100.values()), color=COL["original_ppo"], label="Original PPO")
    ax.set_title("(b) SR M100 (%)"); ax.set_xlabel("Episode"); ax.set_ylabel("SR (%)"); ax.legend(fontsize=7.5)
    ax = axs[2]
    ax.plot(list(nl100.keys()), list(nl100.values()), color=COL[tid], label=t["name"])
    ax.plot(list(ol100.keys()), list(ol100.values()), color=COL["original_ppo"], label="Original PPO")
    ax.set_title("(c) Success Mean Step Latency M100 (ms)"); ax.set_xlabel("Episode"); ax.set_ylabel("Latency (ms)"); ax.legend(fontsize=7.5)
    for ax in axs: ax.set_xlim(0, 6000)
    fig.suptitle(f"K11-A-PPO-E-LR5 Stage2 Training Convergence — {t['task_name']} (6000 ep, M100/M200 exact backward windows)", y=1.02)
    fig.tight_layout()
    png = pc.PLOTS / f"stage2_{tid}_convergence.png"; pdf = pc.PLOTS / f"stage2_{tid}_convergence.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", facecolor="white"); fig.savefig(pdf, bbox_inches="tight", facecolor="white"); plt.close(fig)
    # LR5 decision if exists
    dec = pc.read_json(pc.DATA / f"{tid}_lr5_decision.json", {}) if tid != "ppo_e" else None
    L = [f"# {t['task_name']} — Stage2 Training Completion Report", "",
         f"- Generated (Beijing): {pc.now_bjt()}",
         f"- Full training completed: 6000/6000 episodes continuous; fresh Episode 0 seed=42; hidden [256,256]; action 10; lr_mode={t['lr_mode']}; dominance_mask={t['dominance_mask']}.",
         f"- Server run dir: `{rd}`; histories/checkpoint audits: `{pc.ROOT / t['local_dir']}/training_audit.json`, `checkpoint_manifest.csv`; export audit passed (if shown here).",
         f"- Training loss/entropy/KL/clip/grad per-episode logs are in `history.jsonl.gz`; Stage2 convergence plot `plots/stage2_{tid}_convergence.png/pdf` and source `plots/source/stage2_{tid}_convergence_source.csv`.",
         "", "## Window metrics vs Original K11-A PPO (training only; SLE_train auxiliary, not closed-loop)", "",
         "| Window | Orig Reward | New Reward | ΔReward | Orig SR% | New SR% | ΔSR pp | Orig L ms | New L ms | ΔL ms | New SLE_train |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        def f(x, n=4): return f"{x:.{n}f}" if isinstance(x, (int, float)) else "—"
        L.append(f"| {r['window']} | {f(r['orig_reward'])} | {f(r['new_reward'])} | {f(r['delta_reward'])} | {f(r['orig_sr_pct'],2)} | {f(r['new_sr_pct'],2)} | {f(r['delta_sr_pp'],2)} | {f(r['orig_L_ms'],2)} | {f(r['new_L_ms'],2)} | {f(r['delta_L_ms'],2)} | {f(r['new_sle_train'])} |")
    if dec:
        L += ["", "## LR5 closed-loop trigger decision", "",
              f"- qualifies={dec.get('qualifies')}; triggered={dec.get('triggered_conditions')}; report: `{dec.get('report_path')}` (file `{('LR5_DECAY_EVALUATION_DECISION.md' if tid=='ppo_lr5_decay' else 'LR5_FIXED_EVALUATION_DECISION.md')}`)."]
    L += ["", "## Notes", "- Training curves are not closed-loop generalization; all numbers from actual training rows. Full audit and final report generated at Stage4 after evaluations.", ""]
    rpt = pc.REPORTS / f"STAGE2_{tid}_REPORT.md"
    pc.write_text_atomic(rpt, "\n".join(L))
    pc.write_json_atomic(pc.STAGES / f"stage2_{tid}.json", {"time": pc.now_bjt(), "task_key": tid, "task_name": t["task_name"],
                                                             "windows": rows, "lr5_decision": dec,
                                                             "report": str(rpt), "png": str(png), "pdf": str(pdf)})
    print(json.dumps({"task_key": tid, "report": str(rpt), "png": str(png), "windows": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
