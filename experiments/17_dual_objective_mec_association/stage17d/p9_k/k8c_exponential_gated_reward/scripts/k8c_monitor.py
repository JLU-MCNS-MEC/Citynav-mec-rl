#!/usr/bin/env python3
"""Persistent K8-C monitor: writes latest_report.md / monitor_state.json every 60s
for 10 runs (K8-C1/K8-C2 x DQN/SAC/TD3/DDPG/PPO)."""
from __future__ import annotations
import json, math, subprocess, time
from datetime import datetime
from pathlib import Path
import numpy as np

LOGD = Path("/data/citynav_mec/logs/p9_k8c"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8c")
CONFIGS = [("K8-C1", 0.3, 0.7), ("K8-C2", 0.2, 0.8)]
ALGOS = [("dqn", "DQN"), ("sac", "SAC"), ("td3", "TD3"), ("ddpg", "DDPG"), ("ppo", "PPO")]
FINAL = LOGD / "FINAL_K8C_PUBLISHED"
LATEST = LOGD / "latest_report.md"; MONSTATE = LOGD / "monitor_state.json"
DREF = 10000.0

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def read_hist(cfg, algo):
    p = RUNROOT / cfg / f"D_{algo}/history.jsonl"; rows = []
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
    exp_s = np.asarray([math.exp(-float(r["d_sum_ms"]) / DREF) for r in succ], float) if succ else None
    out = {"n": len(rs), "sr": sr, "d_avg": davg,
           "reward": float(np.mean([float(r["reward"]) for r in rs])),
           "ref_c1": float(np.mean([float(r.get("reference_c1", r.get("c1_reference_reward", 0.0))) for r in rs])),
           "ref_c2": float(np.mean([float(r.get("reference_c2", r.get("c2_reference_reward", 0.0))) for r in rs])),
           "ref_k8b": float(np.mean([float(r.get("reference_k8b", r.get("k8b_reference_reward", 0.0))) for r in rs])),
           "ref_k7d": float(np.mean([float(r.get("reference_k7d", r.get("k7d_reference_reward", 0.0))) for r in rs])),
           "ref_k8a": float(np.mean([float(r.get("reference_k8a", r.get("k8a_reference_reward", 0.0))) for r in rs])),
           "avg_reward_identity_mean": float(np.mean([float(r.get("reward_identity_expected", 0.0)) for r in rs])),
           "max_identity_abs_err_m100": float(max(abs(float(r.get("reward_identity_abs_err", 0.0))) for r in rs)),
           "sr_exponential_utility": (float(np.mean(exp_s)) if exp_s is not None else None),
           }
    a_r = float(rs[-1].get("alpha", 0.3)); b_r = float(rs[-1].get("beta", 0.7))
    if succ:
        Ds = np.asarray([float(r["d_sum_ms"]) for r in succ], float)
        scs = np.asarray([max(int(r["service_count"]), 1) for r in succ], float)
        out["success_D"] = float(Ds.mean())
        out["success_ssr"] = float(Ds.sum() / scs.sum()) if scs.sum() > 0 else None
        out["sr_weighted_success_D"] = float(Ds.mean() / sr) if sr > 0 else None
        out["reward_formula_from_m100"] = float(sr * (a_r + b_r * float(np.mean(exp_s))))
    else:
        out["success_D"] = None; out["success_ssr"] = None
        out["sr_weighted_success_D"] = None
        out["reward_formula_from_m100"] = None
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
        d = {}
        for ln in o.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 4: d[int(p[0])] = {"used": int(float(p[1])), "free": int(float(p[2])), "util": int(float(p[3]))}
        return d
    except Exception as e:
        return {}

def main():
    while True:
        if FINAL.exists():
            print(f"[{nowstr()}] FINAL_K8C_PUBLISHED exists; monitor exiting", flush=True)
            return 0
        try:
            qst = {}
            try: qst = json.loads((LOGD / "queue_state.json").read_text())
            except Exception: pass
            tasks = qst.get("train", {})
            snap = gpu_snap()
            live_procs = qst.get("live_procs", [])
            own_by_gpu = {}
            for p in live_procs:
                g = p.get("gpu")
                own_by_gpu.setdefault(g, []).append(p["run_id"])
            lines = [f"【K8-C 自动进展汇报｜{nowstr()}】", ""]
            lines.append("当前阶段：" + ("全部完成并已远程验证（FINAL_K8C_PUBLISHED）。" if FINAL.exists()
                                      else "K8-C 两权重×五算法 10 组训练中（训练-only；不做 Dev-300/Val-Seen/Val-Unseen/固定策略/其他权重实验）。"))
            lines.append("一、训练进度与核心 M100（最近100局）")
            lines.append("| 配置 | 算法 | 状态 | Episode/5000 | 实际奖励M100 | Ref-C1 | Ref-C2 | Ref-K8B | SR M100 | 成功D ms | 成功单步ms | 成功D/SR ms | 失败步数 | GPU | Ep/min | ETA |")
            lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
            summary = {}; total_n = 0; total_rate = 0.0; remain_total = 0.0
            anomalies = []
            for ci, (cfg, a, b) in enumerate(CONFIGS):
                if ci > 0: lines.append("")
                for algo, au in ALGOS:
                    rid = f"{cfg}-{au}"
                    rows = read_hist(cfg, algo); n = len(rows); total_n += n
                    t = tasks.get(rid, {})
                    out = RUNROOT / cfg / f"D_{algo}"
                    done = (out / "DONE").exists()
                    status = "done" if done else ("running" if (t.get("status") == "running" or any(p.get("run_id") == rid for p in live_procs)) else ("blocked" if t.get("status") == "blocked" else "pending"))
                    m = m100(rows) if rows else None
                    rate = None; eta = "—"; rem_min = None
                    if rows and not done:
                        secs = [float(r.get("episode_time_sec", 0)) for r in rows[-100:] if r.get("episode_time_sec")]
                        if secs:
                            rate = 60.0 / float(np.mean(secs))
                            rem_min = max(5000 - n, 0) / max(rate, 1e-9)
                            eta = f"约{rem_min:.0f}分" if rem_min < 180 else f"约{rem_min/60:.1f}小时"
                            total_rate += rate; remain_total += max(5000 - n, 0)
                    gpu = t.get("gpu", t.get("preferred_gpu", "—"))
                    def show(v, d): return "NA" if v is None else f"{v:.{d}f}"
                    if m:
                        lines.append(f"| {cfg} | {au} | {status} | {n}/5000 | {show(m['reward'],4)} | {show(m['ref_c1'],4)} | {show(m['ref_c2'],4)} | {show(m['ref_k8b'],4)} | {m['sr']*100:.1f}% | {show(m['success_D'],0)} | {show(m['success_ssr'],1)} | {show(m['sr_weighted_success_D'],0)} | {show(m['failure_steps'],1)} | GPU{gpu} | {show(rate,2)} | {eta} |")
                    else:
                        lines.append(f"| {cfg} | {au} | {status} | {n}/5000 | NA | NA | NA | NA | NA | NA | NA | NA | NA | GPU{gpu} | {'NA' if rate is None else f'{rate:.2f}'} | {eta} |")
                    summary[rid] = {"config": cfg, "algo": au, "alpha": a, "beta": b, "n": n, "status": status,
                                    "gpu": gpu, "m100": m, "ep_per_min": rate, "eta": eta}
                    if (out / "NUMERIC_FAILURE.json").exists():
                        anomalies.append(f"{rid}: NUMERIC_FAILURE")
                    hp = out / "history.jsonl"
                    if status == "running" and hp.exists():
                        age = time.time() - hp.stat().st_mtime
                        if age > 1200: anomalies.append(f"{rid}: history stale {age/60:.1f} min")
                    if status == "blocked": anomalies.append(f"{rid}: BLOCKED {t.get('last_error')}")
            queue_eta = "—"
            if not FINAL.exists():
                # rough aggregate ETA: currently non-done tasks share GPU slots sequentially
                # estimate with measured average throughput per process and 6-slot concurrency
                pending_rem = sum(max(5000 - summary[f"{c}-{au.upper()}"]["n"], 0) for c, _, _ in CONFIGS for au, _ in ALGOS if summary[f"{c}-{au.upper()}"]["status"] != "done")
                active_rates = [v["ep_per_min"] for v in summary.values() if v["ep_per_min"]]
                if active_rates:
                    # conservative: sum remaining / (6 * mean observed single-process rate) while 6 concurrent
                    mean_rate = float(np.mean(active_rates)) * 0.75  # dual-process co-location slowdown allowance measured/updated later
                    rem_min_all = pending_rem / max(6.0 * mean_rate, 1e-9)
                    queue_eta = f"约{rem_min_all:.0f}分钟" if rem_min_all < 180 else f"约{rem_min_all/60:.1f}小时"
                lines.append(f"队列汇总：completed={sum(1 for v in summary.values() if v['status']=='done')}/10, running={sum(1 for v in summary.values() if v['status']=='running')}, waiting={sum(1 for v in summary.values() if v['status']=='pending')}, blocked={sum(1 for v in summary.values() if v['status']=='blocked')}；总完成 Episode={total_n}/50000；整体 ETA {queue_eta}（按实测速度估算，后续更新）。")
            lines += ["", "说明：实际奖励为每局实际 K8-C 奖励的 M100 均值（应等于 SR×[α+β×E(exp(-D/10000)|成功)]，不是 exp(-平均D) 近似）；"
                          "Ref-C1/Ref-C2/Ref-K8B 为逐局统一离线参考奖励 M100；成功D/SR在窗口无成功时为 NA 不补零。", "",
                      "二、GPU 实时（只读 nvidia-smi: index,used_mib,free_mib,util%）"]
            for g in sorted(snap.keys()):
                v = snap[g]
                lines.append(f"- GPU{g}: used={v['used']}MiB free={v['free']}MiB util={v['util']}% | 本实验运行中进程={own_by_gpu.get(g, [])}")
            lines += ["", "三、异常检查"]
            for rid, t in tasks.items():
                if t.get("status") == "running" and not any(p.get("run_id") == rid for p in live_procs):
                    anomalies.append(f"{rid}: state running but no live process")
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
                                            "last_report_iso": nowstr(), "summary": summary,
                                            "gpu": snap, "queue_eta": queue_eta,
                                            "total_episodes": total_n, "anomalies": anomalies}, indent=1))
        except Exception as e:
            try:
                with open(LOGD / "monitor_errors.log", "a") as f: f.write(f"[{nowstr()}] {type(e).__name__}: {e}\n")
            except Exception: pass
        time.sleep(60)

if __name__ == "__main__":
    main()
