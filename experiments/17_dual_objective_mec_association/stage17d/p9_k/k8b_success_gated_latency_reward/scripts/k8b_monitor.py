#!/usr/bin/env python3
"""Persistent K8-B monitor: writes latest_report.md / monitor_state.json every 60s."""
from __future__ import annotations
import json, subprocess, time
from datetime import datetime
from pathlib import Path
import numpy as np
LOGD = Path("/data/citynav_mec/logs/p9_k8b"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8b")
ALGOS = [("dqn", "DQN"), ("sac", "SAC"), ("td3", "TD3")]
FINAL = LOGD / "FINAL_K8B_PUBLISHED"
LATEST = LOGD / "latest_report.md"; MONSTATE = LOGD / "monitor_state.json"
U = 80000.0

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def read_hist(a):
    p = RUNROOT / f"D_{a}/history.jsonl"; rows = []
    if p.exists():
        try:
            for ln in p.read_text().splitlines():
                if ln.strip():
                    try: rows.append(json.loads(ln))
                    except Exception: pass
        except Exception: pass
    return rows
def m100(rows, n=100):
    if not rows: return None
    rs = rows[-n:]
    succ = [r for r in rs if r.get("success")]; fail = [r for r in rs if not r.get("success")]
    D = np.asarray([float(r["d_sum_ms"]) for r in rs], float)
    sr = len(succ) / len(rs); davg = float(D.mean())
    out = {"n": len(rs), "sr": sr, "d_avg": davg,
           "reward_k8b": float(np.mean([float(r["reward"]) for r in rs])),
           "ref_k7d": float(np.mean([float(r.get("k7d_reference_reward", 0.0)) for r in rs])),
           "ref_k8a": float(np.mean([float(r.get("k8a_reference_reward", 0.0)) for r in rs])),
           "ref_k8b": float(np.mean([float(r.get("k8b_reference_reward", 0.0)) for r in rs]))}
    if succ:
        Ds = np.asarray([float(r["d_sum_ms"]) for r in succ], float)
        scs = np.asarray([max(int(r["service_count"]), 1) for r in succ], float)
        out["success_D"] = float(Ds.mean())
        out["success_ssr"] = float(Ds.sum() / scs.sum()) if scs.sum() > 0 else None
        out["sr_weighted_success_D"] = float(Ds.mean() / sr) if sr > 0 else None
        out["joint_utility"] = float(sr * (1.0 - Ds.mean() / U))
    else:
        out["success_D"] = None; out["success_ssr"] = None
        out["sr_weighted_success_D"] = None; out["joint_utility"] = 0.0
    if fail:
        out["failure_steps"] = float(np.mean([float(r["steps"]) for r in fail]))
        out["failure_D"] = float(np.mean([float(r["d_sum_ms"]) for r in fail]))
    else:
        out["failure_steps"] = None; out["failure_D"] = None
    return out
def gpu_snap():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout.strip()
        return " | ".join("GPU" + ",".join(x.strip() for x in ln.split(",")) for ln in o.splitlines())
    except Exception as e:
        return f"unavailable: {e}"
def main():
    while True:
        try:
            qst = {}
            try: qst = json.loads((LOGD / "queue_state.json").read_text())
            except Exception: pass
            lines = [f"【K8-B 自动进展汇报｜{nowstr()}】", ""]
            lines.append("当前阶段：" + ("全部完成并已远程验证（FINAL_K8B_PUBLISHED）。" if FINAL.exists()
                                      else "K8-B 三算法训练中（DQN/SAC/TD3，训练-only；Dev-300/Val/DDPG/PPO 不开展）。"))
            lines.append("一、训练进度与核心 M100（最近100局）")
            lines.append("| 算法 | 状态 | Episode/5000 | K8-B奖励M100 | K7-D参考M100 | K8-A参考M100 | K8-B参考M100 | SR M100 | 成功D M100 ms | 成功单步ms | 成功D加权(SR) ms | 失败步数M100 | GPU | Ep/min | ETA |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
            summary = {}
            for a, au in ALGOS:
                rows = read_hist(a); n = len(rows); last = rows[-1] if rows else None
                t = (qst.get("train") or {}).get(a, {})
                done = (RUNROOT / f"D_{a}/DONE").exists()
                status = "done" if done else ("running" if (rows or t.get("status") == "running") else "pending")
                m = m100(rows) if rows else None
                rate = None; eta = "—"
                if rows and not done:
                    secs = [float(r.get("episode_time_sec", 0)) for r in rows[-100:] if r.get("episode_time_sec")]
                    if secs:
                        rate = 60.0 / float(np.mean(secs))
                        rem = max(5000 - n, 0) / max(rate, 1e-9)
                        eta = f"约{rem:.0f}分钟" if rem < 180 else f"约{rem/60:.1f}小时"
                gpu = LOGD / "gpu_history.csv"
                gpu_id = {"dqn": 0, "sac": 1, "td3": 2}[a]
                def f(v, d=4):
                    return "NA" if v is None else f"{v:.{d}f}"
                if m:
                    vals = [m["reward_k8b"], m["ref_k7d"], m["ref_k8a"], m["ref_k8b"], m["sr"]*100,
                            m["success_D"], m["success_ssr"], m["sr_weighted_success_D"], m["failure_steps"]]
                else:
                    vals = [None]*9
                def show(v, d): return "NA" if v is None else f"{v:.{d}f}"
                lines.append(f"| {au} | {status} | {n}/5000 | {show(vals[0],4)} | {show(vals[1],4)} | {show(vals[2],4)} | {show(vals[3],4)} | "
                             f"{'NA' if vals[4] is None else f'{vals[4]:.1f}%'} | {show(vals[5],0)} | {show(vals[6],1)} | {show(vals[7],0)} | {show(vals[8],1)} | "
                             f"GPU{gpu_id} | {'NA' if rate is None else f'{rate:.2f}'} | {eta} |")
                summary[a] = {"n": n, "status": status, "m100": m, "ep_per_min": rate, "eta": eta}
            lines += ["", "提醒：K8-B 平均奖励应等于 SR×成功任务时延联合效用；成功任务时延/SR加权/联合效用窗口无成功时为 NA，不补零。", "",
                      "二、GPU 实时（只读 nvidia-smi: index,used_mib,free_mib,util%）", "- " + gpu_snap(), "",
                      "三、异常检查"]
            anomalies = []
            for a, au in ALGOS:
                out = RUNROOT / f"D_{a}"
                if (out / "NUMERIC_FAILURE.json").exists(): anomalies.append(f"{au}: NUMERIC_FAILURE")
                hp = out / "history.jsonl"
                if hp.exists() and not (out / "DONE").exists():
                    age = time.time() - hp.stat().st_mtime
                    if age > 1200: anomalies.append(f"{au}: history stale {age/60:.1f} min")
            lines.append("- " + ("；".join(anomalies) if anomalies else "无"))
            try:
                df = subprocess.run(["df", "-h", "/data"], capture_output=True, text=True, timeout=10).stdout.splitlines()[-1]
                lines.append("磁盘：" + " ".join(df.split()))
            except Exception: pass
            pstat = {}
            try: pstat = json.loads((LOGD / "git_push_status.json").read_text())
            except Exception: pass
            lines.append(f"GitHub：last_success={pstat.get('last_success')} commit={pstat.get('last_success_commit','无')} time={pstat.get('last_success_time','—')}")
            lines.append(f"heartbeat={time.time():.0f}")
            LATEST.write_text("\n".join(lines) + "\n")
            MONSTATE.write_text(json.dumps({"heartbeat": time.time(), "heartbeat_iso": nowstr(),
                                            "last_report_iso": nowstr(), "summary": summary}, indent=1))
        except Exception as e:
            try:
                with open(LOGD / "monitor_errors.log", "a") as f: f.write(f"[{nowstr()}] {type(e).__name__}: {e}\n")
            except Exception: pass
        time.sleep(60)

if __name__ == "__main__":
    main()
