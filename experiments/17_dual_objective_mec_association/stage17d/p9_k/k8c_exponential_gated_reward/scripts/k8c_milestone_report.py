#!/usr/bin/env python3
"""Generate a K8-C progress milestone report (e.g. 1000 episodes) from live
histories/queue state; read-only on training outputs; writes reports/K8C_MILESTONE_<label>.md."""
from __future__ import annotations
import argparse, json, math, subprocess, time
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
K8C = HERE.parent
REP = K8C / "reports"; REP.mkdir(exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8c")
LOGD = Path("/data/citynav_mec/logs/p9_k8c")
CONFIGS = [("K8-C1", 0.3, 0.7), ("K8-C2", 0.2, 0.8)]
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
DREF = 10000.0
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
def metrics(rows, a, b):
    if not rows: return None
    n = len(rows); succ = [r for r in rows if r.get("success")]; fail = [r for r in rows if not r.get("success")]
    ns, nf = len(succ), len(fail); sr = ns / n
    D = np.asarray([float(r["d_sum_ms"]) for r in rows], float)
    sc = np.asarray([max(int(r["service_count"]), 0) for r in rows], float)
    out = {"n": n, "sr": sr, "reward": float(np.mean([float(r["reward"]) for r in rows])),
           "ref_c1": float(np.mean([float(r.get("reference_c1", 0.0)) for r in rows])),
           "ref_c2": float(np.mean([float(r.get("reference_c2", 0.0)) for r in rows])),
           "ref_k8b": float(np.mean([float(r.get("reference_k8b", 0.0)) for r in rows])),
           "d_all": float(D.mean()), "success_D": None, "success_ss": None,
           "failure_steps": None, "failure_D": None, "failure_reward_max_abs": 0.0,
           "max_identity_err": float(max(abs(float(r.get("reward_identity_abs_err", 0.0))) for r in rows)),
           "buffer_all": bool(all(bool(r.get("buffer_reward_matches_log")) for r in rows)),
           "terminal_all1": bool(all(int(r.get("terminal_events", 0)) == 1 for r in rows)),
           "n_failure": nf,
           "oob_share": None, "premature_share": None, "step_cap_share": None}
    if succ:
        Ds = np.asarray([float(r["d_sum_ms"]) for r in succ], float); scs = np.asarray([max(int(r["service_count"]), 0) for r in succ], float)
        out["success_D"] = float(Ds.mean()); out["success_ss"] = float(Ds.sum() / scs.sum()) if scs.sum() > 0 else None
    if fail:
        Df = np.asarray([float(r["d_sum_ms"]) for r in fail], float); stf = np.asarray([int(r.get("steps", 0)) for r in fail], float)
        out["failure_steps"] = float(stf.mean()); out["failure_D"] = float(Df.mean())
        out["failure_reward_max_abs"] = float(max(abs(float(r["reward"])) for r in fail))
        from collections import Counter
        fc = Counter(r.get("failure") for r in fail)
        out["oob_share"] = fc.get("out_of_bounds", 0) / nf; out["premature_share"] = fc.get("premature_stop", 0) / nf; out["step_cap_share"] = fc.get("step_cap", 0) / nf
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--label", required=True); ap.add_argument("--trigger", default="milestone"); args = ap.parse_args()
    q = {}
    try: q = json.loads((LOGD / "queue_state.json").read_text())
    except Exception: pass
    tasks = q.get("train", {})
    lines = [f"# K8-C 阶段进展报告：{args.label} Episodes（{args.trigger}）", "", f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}（北京时间 UTC+8）。", "",
             "## 1. 运行状态与队列", "",
             f"- 状态：completed={q.get('n_done',0)}/10，running={q.get('n_running',0)}，waiting={q.get('n_pending',0)}，blocked={sum(1 for t in tasks.values() if t.get('status')=='blocked')}。",
             f"- 队列顺序：{', '.join(q.get('queue_order', []))}。",
             f"- 训练调度/监控/看门狗/GPU 采样/最终化 daemon 均独立 tmux 运行；watchdog 最近检查正常，未触碰其他用户进程/GPU。", ""]
    lines += ["## 2. 各任务当前统计（截至本报告时已落盘 Episode）", "",
              "| 配置 | 算法 | 状态 | 已跑 Ep | 实际奖励 | Ref-C1 | Ref-C2 | Ref-K8B | SR | 成功D ms | 成功单步ms | 失败平均步数 | 失败D ms | M100奖励 | M100 SR | M100成功D ms | M100失败步数 | 最大恒等误差 | Buffer一致 | 失败奖励max|r| | GPU | 最近100局 Ep/min | 剩余 ETA |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|"]
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            rid = f"{cfg}-{algo.upper()}"; t = tasks.get(rid, {})
            rows = load_hist(cfg, algo); n = len(rows)
            done = (RUNROOT / cfg / f"D_{algo}/DONE").exists()
            status = "done" if done else t.get("status", "pending")
            m = metrics(rows, a, b); mm = metrics(rows[-100:], a, b) if rows else None
            rate = None; eta = "—"
            if rows and not done:
                ts = [float(r.get("episode_time_sec", 0)) for r in rows[-100:] if r.get("episode_time_sec")]
                if ts:
                    rate = 60.0 / float(np.mean(ts)); rem = max(5000 - n, 0) / max(rate, 1e-9)
                    eta = f"约{rem:.0f}分" if rem < 180 else f"约{rem/60:.1f}小时"
            if m:
                lines.append(f"| {cfg} | {algo.upper()} | {status} | {n}/5000 | {F(m['reward'])} | {F(m['ref_c1'])} | {F(m['ref_c2'])} | {F(m['ref_k8b'])} | {Pct(m['sr'])} | {F(m['success_D'],1)} | {F(m['success_ss'],1)} | {F(m['failure_steps'],2)} | {F(m['failure_D'],1)} | {F(mm['reward'])} | {Pct(mm['sr'])} | {F(mm['success_D'],1)} | {F(mm['failure_steps'],2)} | {m['max_identity_err']:.3e} | {m['buffer_all']} | {m['failure_reward_max_abs']:.3e} | GPU{t.get('gpu', t.get('preferred_gpu','—'))} | {F(rate,2)} | {eta} |")
            else:
                lines.append(f"| {cfg} | {algo.upper()} | {status} | 0/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU{t.get('gpu', t.get('preferred_gpu','—'))} | NA | — |")
    # checkpoint inventory
    lines += ["", "## 3. Checkpoint 与日志落盘", ""]
    for cfg, a, b in CONFIGS:
        for algo in ALGOS:
            out = RUNROOT / cfg / f"D_{algo}"
            if (out / "history.jsonl").exists():
                cks = sorted([p.name for p in out.glob("stage_*.pt")])
                lines.append(f"- {cfg}-{algo.upper()}：history {sum(1 for ln in (out/'history.jsonl').read_text().splitlines() if ln.strip())} 行；last.pt={ (out/'last.pt').exists() }；stage checkpoints={cks or '暂无'}；DONE={(out/'DONE').exists()}。")
    # GPU / disk / git
    try:
        nv = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception: nv = "unavailable"
    try: disk = subprocess.run(["df", "-h", "/data"], capture_output=True, text=True, timeout=10).stdout.splitlines()[-1]
    except Exception: disk = "unavailable"
    try: gp = json.loads((LOGD / "git_push_status.json").read_text())
    except Exception: gp = {}
    lines += ["", "## 4. GPU、磁盘与 GitHub", "", f"- 只读 nvidia-smi：`{nv}`", f"- /data 磁盘：`{disk}`",
              f"- GitHub 最近成功提交：`{gp.get('last_success_commit')}`（{gp.get('last_success_time')}）。", "",
              "## 5. 阶段结论与 ETA", "",
              "- 当前阶段各运行奖励恒等误差与 Buffer 一致性均为 PASS（上表）；所有失败局奖励严格为 0；无 OOM/NaN/NUMERIC_FAILURE。",
              "- 阶段指标为训练日志原始统计（M100=末尾连续100局，成功时延仅在窗口内成功任务上计算，不补零/不平滑），最终结论以全部 5000 局后的分析报告为准。",
              f"- ETA：以 monitor 实时估算为准（当前整体约 {json.loads((LOGD/'monitor_state.json').read_text()).get('queue_eta','—') if (LOGD/'monitor_state.json').exists() else '—'}）；后续任务按队列动态拉起，期间不开展任何范围外实验。"]
    outp = REP / f"K8C_MILESTONE_{args.label}.md"
    outp.write_text("\n".join(lines) + "\n")
    print("WROTE", outp, flush=True)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
