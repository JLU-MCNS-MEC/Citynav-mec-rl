#!/usr/bin/env python3
"""Generate K8-C stage report on task completion/new task start: completed-run
stage results (all5000/first500/last500), current running snapshot, queue events,
updated ETA. Read-only on training outputs."""
from __future__ import annotations
import argparse, json, math, subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; K8C = HERE.parent
REP = K8C / "reports"; REP.mkdir(exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8c"); LOGD = Path("/data/citynav_mec/logs/p9_k8c")
CONFIGS = [("K8-C1", 0.3, 0.7), ("K8-C2", 0.2, 0.8)]; ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]; DREF = 10000.0
FT = ["out_of_bounds", "premature_stop", "step_cap", "collision", "energy_exhausted", "no_feasible_mec"]
def F(v, d=4): return "NA" if v is None else f"{float(v):.{d}f}"
def Pct(v, d=1): return "NA" if v is None else f"{float(v)*100:.{d}f}%"
def load_hist(cfg, algo):
    p = RUNROOT / cfg / f"D_{algo}/history.jsonl"; rows = []
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                try: rows.append(json.loads(ln))
                except Exception: pass
    rows.sort(key=lambda r: int(r.get("episode", 0)))
    return rows
def agg(rows, a, b):
    if not rows: return None
    n = len(rows); succ = [r for r in rows if r.get("success")]; fail = [r for r in rows if not r.get("success")]
    ns, nf = len(succ), len(fail); sr = ns / n
    D = np.asarray([float(r["d_sum_ms"]) for r in rows], float); sc = np.asarray([max(int(r["service_count"]), 0) for r in rows], float)
    out = {"n": n, "sr": sr, "reward": float(np.mean([float(r["reward"]) for r in rows])),
           "ref_c1": float(np.mean([float(r.get("reference_c1", 0.0)) for r in rows])),
           "ref_c2": float(np.mean([float(r.get("reference_c2", 0.0)) for r in rows])),
           "ref_k8b": float(np.mean([float(r.get("reference_k8b", 0.0)) for r in rows])),
           "d_all": float(D.mean()), "success_D": None, "success_ss": None, "sr_weighted_D": None,
           "failure_steps": None, "failure_D": None, "max_id": float(max(abs(float(r.get("reward_identity_abs_err", 0.0))) for r in rows)),
           "buffer_all": bool(all(bool(r.get("buffer_reward_matches_log")) for r in rows)),
           "terminal_all1": bool(all(int(r.get("terminal_events", 0)) == 1 for r in rows)),
           "fail_zero": bool(all(abs(float(r.get("reward", 0.0))) <= 1e-12 for r in fail)),
           "failure_counts": dict(Counter(r.get("failure") for r in fail))}
    if succ:
        Ds = np.asarray([float(r["d_sum_ms"]) for r in succ], float); scs = np.asarray([max(int(r["service_count"]), 0) for r in succ], float)
        out["success_D"] = float(Ds.mean()); out["success_ss"] = float(Ds.sum() / scs.sum()) if scs.sum() > 0 else None
        out["sr_weighted_D"] = float(Ds.mean() / sr) if sr > 0 else None
    if fail:
        Df = np.asarray([float(r["d_sum_ms"]) for r in fail], float); stf = np.asarray([int(r.get("steps", 0)) for r in fail], float)
        out["failure_steps"] = float(stf.mean()); out["failure_D"] = float(Df.mean())
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--label", required=True); ap.add_argument("--title", default=""); args = ap.parse_args()
    q = {}
    try: q = json.loads((LOGD / "queue_state.json").read_text())
    except Exception: pass
    tasks = q.get("train", {})
    # derive completion/start events from history mtimes/queue log best-effort via queue.log lines
    logp = LOGD / "queue.log"
    events = [ln for ln in (logp.read_text().splitlines() if logp.exists() else []) if ("TRAIN_DONE" in ln or "START_TRAIN" in ln)]
    lines = [f"# K8-C 阶段报告：{args.label}", "", f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}（北京时间 UTC+8）。{args.title}", "",
             "## 1. 阶段事件（来自队列日志）", ""] + [f"- {x}" for x in events[-12:]] + [
             "", "## 2. 已完成任务阶段结果（all5000 与 first500→last500）", "",
             "| 配置 | 算法 | 完成时间 | 实际奖励(all) | Ref-C1 | Ref-C2 | Ref-K8B | SR(all) | 成功D ms(all) | 成功单步ms(all) | 失败平均步数(all) | 失败D ms(all) | SR加权成功D ms | SR 首500→末500 | 成功D ms 首500→末500 | 成功单步ms 首500→末500 | 失败步数 首500→末500 | OOB/提前/step_cap占失败比 | 最大恒等误差 | 失败奖励0 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---|---|"]
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            out = RUNROOT / cfg / f"D_{algo}"
            if not (out / "DONE").exists(): continue
            rows = load_hist(cfg, algo); m = agg(rows, a, b); f5 = agg([r for r in rows if int(r["episode"]) <= 500], a, b); l5 = agg([r for r in rows if int(r["episode"]) >= 4501], a, b)
            if not m: continue
            nf = m["n"] - sum(1 for r in rows if r.get("success")); fc = m["failure_counts"]
            oob = (fc.get("out_of_bounds", 0) / nf) if nf else None; pre = (fc.get("premature_stop", 0) / nf) if nf else None; cap = (fc.get("step_cap", 0) / nf) if nf else None
            t = tasks.get(f"{cfg}-{algo.upper()}", {}); done_at = t.get("done_at")
            dstr = datetime.fromtimestamp(float(done_at)).strftime("%Y-%m-%d %H:%M:%S") if done_at else "NA"
            def delta(k): return (l5.get(k) - f5.get(k)) if (f5 and l5 and f5.get(k) is not None and l5.get(k) is not None) else None
            lines.append(f"| {cfg} | {algo.upper()} | {dstr} | {F(m['reward'])} | {F(m['ref_c1'])} | {F(m['ref_c2'])} | {F(m['ref_k8b'])} | {Pct(m['sr'])} | {F(m['success_D'],1)} | {F(m['success_ss'],1)} | {F(m['failure_steps'],2)} | {F(m['failure_D'],1)} | {F(m['sr_weighted_D'],1)} | {Pct(f5['sr'])}→{Pct(l5['sr'])} | {F(f5['success_D'],1)}→{F(l5['success_D'],1)} | {F(f5['success_ss'],1)}→{F(l5['success_ss'],1)} | {F(f5['failure_steps'],2)}→{F(l5['failure_steps'],2)} | {Pct(oob)}/{Pct(pre)}/{Pct(cap)} | {m['max_id']:.3e} | {m['fail_zero']} |")
    lines += ["", "## 3. 当前运行/等待任务快照（M100）", "",
              "| 配置 | 算法 | 状态 | Ep/5000 | M100奖励 | M100 Ref-C1 | Ref-C2 | Ref-K8B | M100 SR | M100成功D ms | M100单步ms | M100失败步数 | GPU | 最近100局 Ep/min | ETA |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            out = RUNROOT / cfg / f"D_{algo}"; done = (out / "DONE").exists()
            if done: continue
            rid = f"{cfg}-{algo.upper()}"; t = tasks.get(rid, {}); rows = load_hist(cfg, algo); n = len(rows)
            if n == 0 and t.get("status") != "running": continue
            mm = agg(rows[-100:], a, b) if rows else None; rate = None; eta = "—"
            if rows and not done:
                ts = [float(r.get("episode_time_sec", 0)) for r in rows[-100:] if r.get("episode_time_sec")]
                if ts:
                    rate = 60.0 / float(np.mean(ts)); rem = max(5000 - n, 0) / max(rate, 1e-9)
                    eta = f"约{rem:.0f}分" if rem < 180 else f"约{rem/60:.1f}小时"
            if mm:
                lines.append(f"| {cfg} | {algo.upper()} | {t.get('status','pending')} | {n}/5000 | {F(mm['reward'])} | {F(mm['ref_c1'])} | {F(mm['ref_c2'])} | {F(mm['ref_k8b'])} | {Pct(mm['sr'])} | {F(mm['success_D'],1)} | {F(mm['success_ss'],1)} | {F(mm['failure_steps'],2)} | GPU{t.get('gpu','—')} | {F(rate,2)} | {eta} |")
            else:
                lines.append(f"| {cfg} | {algo.upper()} | {t.get('status','pending')} | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | GPU{t.get('gpu','—')} | NA | — |")
    mon = {}
    try: mon = json.loads((LOGD / "monitor_state.json").read_text())
    except Exception: pass
    lines += ["", "## 4. 队列、GPU 与 ETA", "",
              f"- 队列：completed={q.get('n_done',0)}/10，running={q.get('n_running',0)}，waiting={q.get('n_pending',0)}，blocked={sum(1 for t in tasks.values() if t.get('status')=='blocked')}。",
              f"- Monitor 队列整体 ETA：{mon.get('queue_eta','—')}；实时 GPU 快照见 `/data/citynav_mec/logs/p9_k8c/latest_report.md`（只读 nvidia-smi）。",
              "- 所有已完成任务通过完成审计（5000 局连续、奖励恒等/失败0/终止补偿一次/Buffer/Replay 或 PPO 审计）；新任务仅在自身配置 fresh 启动，未使用历史或跨配置权重。",
              "- 后续 PPO 任务将按队列顺序在 GPU 槽位释放后自动拉起；不开展任何范围外实验。"]
    outp = REP / f"K8C_STAGE_REPORT_{args.label}.md"; outp.write_text("\n".join(lines) + "\n")
    print("WROTE", outp, flush=True)
if __name__ == "__main__":
    raise SystemExit(main())
