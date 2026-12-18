#!/usr/bin/env python3
"""Persistent K9 monitor: latest_report.md / monitor_state.json every 60s."""
from __future__ import annotations
import json, math, subprocess, time
from datetime import datetime
from pathlib import Path
import numpy as np
LOGD = Path("/data/citynav_mec/logs/p9_k9"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k9")
CONFIGS = ["K9-A", "K9-B"]; ALGOS = [("dqn", "DQN"), ("ddpg", "DDPG"), ("sac", "SAC")]
FINAL = LOGD / "FINAL_K9_PUBLISHED"; LATEST = LOGD / "latest_report.md"; MONSTATE = LOGD / "monitor_state.json"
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
    succ = [r for r in rs if r.get("success")]
    L = np.asarray([float(r["L_i_ms"]) for r in succ if r.get("L_i_ms") is not None], float)
    Ds = np.asarray([float(r["D_i_ms"]) for r in succ], float)
    out = {"n": len(rs), "n_success": len(succ), "sr": len(succ)/len(rs),
           "reward": float(np.mean([float(r["reward"]) for r in rs])),
           "k9_ref": float(np.mean([float(r["k9_reference_reward"]) for r in rs])),
           "success_single_step_ms": float(L.mean()) if len(L) else None,
           "success_cumulative_D_ms": float(Ds.mean()) if len(succ) else None,
           "failure_steps": (float(np.mean([int(r["steps"]) for r in rs if not r.get("success")])) if len(succ) < len(rs) else None)}
    # pooled supplementary ratio
    if succ:
        sc = sum(int(r.get("T_i", 0)) for r in succ)
        out["success_single_step_pooled_ms"] = float(Ds.sum() / sc) if sc > 0 else None
    else: out["success_single_step_pooled_ms"] = None
    # latest K9-B params
    out["rho"] = rs[-1].get("rho_after_update") if rs[-1].get("rho_after_update") is not None else rs[-1].get("rho_used")
    out["lambda"] = rs[-1].get("lambda_after_update") if rs[-1].get("lambda_after_update") is not None else rs[-1].get("lambda_used")
    out["sr_m100"] = rs[-1].get("sr_m100")
    out["constraint_violation"] = rs[-1].get("constraint_violation")
    return out
def gpu_snap():
    out = {}
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        uuid_idx = {}
        o2 = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        for ln in o2.strip().splitlines():
            p=[x.strip() for x in ln.split(",")]
            if len(p)>=2: uuid_idx[p[1]]=int(p[0])
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 6:
                out[int(p[0])] = {"name": p[1], "total": int(float(p[2])), "used": int(float(p[3])),
                                  "free": int(float(p[4])), "util": int(float(p[5])), "apps": []}
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        for ln in apps.strip().splitlines():
            p=[x.strip() for x in ln.split(",")]
            if len(p)>=4 and p[0] in uuid_idx:
                out[uuid_idx[p[0]]].setdefault("apps",[]).append({"pid": int(p[1]), "name": p[2], "mib": int(float(p[3]))})
    except Exception: pass
    return out
def sys_stats():
    try:
        la = open("/proc/loadavg").read().split()[:3]
        mi = {}
        for ln in open("/proc/meminfo"):
            if ":" in ln:
                k, v = ln.split(":", 1); mi[k] = v.strip()
        return {"loadavg": la, "mem_total": mi.get("MemTotal"), "mem_available": mi.get("MemAvailable")}
    except Exception as e:
        return {"error": str(e)}
def main():
    while True:
        if FINAL.exists():
            print(f"[{nowstr()}] FINAL_K9_PUBLISHED exists; monitor exiting", flush=True); return 0
        try:
            q = {}
            try: q = json.loads((LOGD / "queue_state.json").read_text())
            except Exception: pass
            tasks = q.get("train", {}); snap = gpu_snap(); live = q.get("live_procs", [])
            own_by_gpu = {}; own_pids = set()
            for p in live:
                own_by_gpu.setdefault(p.get("gpu"), []).append(p["run_id"]); own_pids.add(int(p["pid"]))
            lines = [f"【K9 自动进展汇报｜{nowstr()}】", "",
                     "当前阶段：" + ("全部完成并已远端验证（FINAL_K9_PUBLISHED）。" if FINAL.exists()
                                 else "K9-A/K9-B × DQN/DDPG/SAC 六组训练中（训练-only；不做 Dev-300/Val-Seen/Val-Unseen/固定策略/TD3/PPO/其他权重）。"),
                     "", "一、训练进展（M100 = 最近100局；成功单步时延 = 先算每条成功任务 L_i=D_i/T_i 再对成功任务等权平均）", "",
                     "| 实验 | 当前Episode | 完成比例 | M100奖励 | M100统一参考 | M100 SR | M100成功单步时延ms | M100成功累积时延ms | 状态 | GPU |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
            summary = {}; total_n = 0; remain_min = []; done_n = 0; running_n = 0; pending_n = 0; blocked_n = 0
            for cfg in CONFIGS:
                for algo, au in ALGOS:
                    rid = f"{cfg}-{au}"; rows = read_hist(cfg, algo); n = len(rows); total_n += n
                    out = RUNROOT / cfg / f"D_{algo}"; done = (out / "DONE").exists()
                    t = tasks.get(rid, {})
                    status = "done" if done else t.get("status", "pending")
                    if status == "done": done_n += 1
                    elif status == "running": running_n += 1
                    elif status == "blocked": blocked_n += 1
                    else: pending_n += 1
                    m = m100(rows) if rows else None
                    rate = None; eta = "—"; rem_min = None
                    if rows and not done:
                        secs = [float(r.get("episode_time_sec", 0)) for r in rows[-100:] if r.get("episode_time_sec")]
                        if secs:
                            mean_s = float(np.mean(secs)); rate = 60.0/mean_s
                            rem_min = max(5000-n, 0)/max(rate, 1e-9); remain_min.append(rem_min)
                            eta = f"{rem_min:.0f}min"
                    gpu = t.get("gpu", t.get("preferred_gpu", "—"))
                    def F(v, d=4): return "NA" if v is None else f"{float(v):.{d}f}"
                    if m:
                        lines.append(f"| {rid} | {n}/5000 | {100.0*n/5000:.1f}% | {F(m['reward'])} | {F(m['k9_ref'])} | {m['sr']*100:.1f}% | {F(m['success_single_step_ms'],1)} | {F(m['success_cumulative_D_ms'],1)} | {status} | GPU{gpu} |")
                    else:
                        lines.append(f"| {rid} | {n}/5000 | {100.0*n/5000:.1f}% | NA | NA | NA | NA | NA | {status} | GPU{gpu} |")
                    summary[rid] = {"config": cfg, "algo": au, "n": n, "status": status, "gpu": gpu,
                                    "m100": m, "ep_per_min": rate, "eta_min": rem_min, "eta": eta}
                    if (out / "NUMERIC_FAILURE.json").exists(): summary[rid]["anomaly"] = "NUMERIC_FAILURE"
                    hp = out / "history.jsonl"
                    if status == "running" and hp.exists():
                        age = time.time() - hp.stat().st_mtime
                        if age > 1200: summary[rid]["anomaly"] = f"history stale {age/60:.1f}min"
                    if cfg == "K9-B" and rows:
                        lr = rows[-1]
                        rho = lr.get("rho_after_update") if lr.get("rho_after_update") is not None else lr.get("rho_used")
                        lam = lr.get("lambda_after_update") if lr.get("lambda_after_update") is not None else lr.get("lambda_used")
                        sr100 = lr.get("sr_m100"); cv = lr.get("constraint_violation")
                        summary[rid]["k9b_params"] = {"rho": rho, "lambda": lam, "sr_m100": sr100,
                                                      "constraint_violation": cv, "satisfied": (sr100 is not None and sr100 >= 0.5),
                                                      "negative_success_reward": bool(lr.get("negative_success_training_reward"))}
                lines.append("")
            # remove extra blank between configs? fine keep one
            lines.append("二、K9-B 动态参数与 SR 约束状态（每100局更新 λ、ρ）")
            lines.append("")
            lines.append("| 实验 | ρ | λ | 当前M100 SR | 约束违反程度 max(0,0.5-SR) | 是否满足SR≥50% | 最近一局成功训练奖励是否为负 |")
            lines.append("|---|---:|---:|---:|---:|---|---|")
            for rid, v in summary.items():
                if not rid.startswith("K9-B"): continue
                kp = v.get("k9b_params") or {}
                def F(vv, d=4): return "NA" if vv is None else f"{float(vv):.{d}f}"
                if kp:
                    sr_s = "NA" if kp.get("sr_m100") is None else f"{float(kp['sr_m100'])*100:.1f}%"
                    lines.append(f"| {rid} | {F(kp.get('rho'))} | {F(kp.get('lambda'))} | {sr_s} | {F(kp.get('constraint_violation'))} | {kp.get('satisfied')} | {kp.get('negative_success_reward')} |")
                else:
                    lines.append(f"| {rid} | NA | NA | NA | NA | NA | NA |")
            lines += ["", "三、GPU / CPU / 内存与资源竞争（只读）", ""]
            for g in sorted(snap.keys()):
                v = snap[g]
                foreign = [a for a in v.get("apps", []) if a["pid"] not in own_pids]
                lines.append(f"- GPU{g} ({v['name']}): util={v['util']}% used={v['used']}MiB / total={v['total']}MiB free={v['free']}MiB | 本项目进程={own_by_gpu.get(g, [])} | 其他用户/系统GPU进程={[(a['pid'], a['name'], a['mib']) for a in foreign]}")
            try:
                own_info = {}
                if own_pids:
                    psout = subprocess.run(["ps", "-o", "pid,pcpu,rss,etime,args", "-p", ",".join(str(x) for x in sorted(own_pids))],
                                           capture_output=True, text=True, timeout=15).stdout.strip().splitlines()
                    own_info["ps"] = psout[1:]
                ss = sys_stats()
                lines.append(f"- CPU/内存：loadavg(1/5/15m)={ss.get('loadavg')}；MemAvailable={ss.get('mem_available')} / MemTotal={ss.get('mem_total')}；本项目训练进程：")
                for ln in own_info.get("ps", []): lines.append(f"  - {ln[:200]}")
            except Exception as e: lines.append(f"- CPU/mem unavailable: {e}")
            # stall/idle checks
            idle_flags = []
            for g, v in snap.items():
                own = own_by_gpu.get(g, [])
                if own and v["util"] < 5: idle_flags.append(f"GPU{g} util {v['util']}% with {own}")
            lines += ["", f"队列：completed={done_n}/6, running={running_n}, waiting={pending_n}, blocked={blocked_n}；总完成Episode={total_n}/30000（{100.0*total_n/30000:.1f}%）。"]
            if remain_min:
                overall = max(remain_min)
                lines.append(f"整体训练 ETA：约{overall:.0f}分钟（以最慢运行任务估计；{overall/60:.1f}小时）；之后分析/绘图/报告/GitHub推送约30–60分钟。")
            else:
                lines.append("整体训练 ETA：—（无运行中任务或全部完成）。")
            lines.append("GPU空闲/停滞检查：" + ("；".join(idle_flags) if idle_flags else "无本项目进程的GPU低利用率空闲（仅可能为已完成后的空闲GPU或外部用户占用）"))
            # anomalies
            anomalies = []
            for rid, v in summary.items():
                if v.get("anomaly"): anomalies.append(f"{rid}: {v['anomaly']}")
                if v.get("status") == "blocked": anomalies.append(f"{rid}: BLOCKED")
            for rid, t in tasks.items():
                if t.get("status") == "running" and not any(p.get("run_id") == rid for p in live):
                    anomalies.append(f"{rid}: state running but no live process")
            lines.append("异常检查：" + ("；".join(anomalies) if anomalies else "无"))
            try:
                df = subprocess.run(["df", "-h", "/data"], capture_output=True, text=True, timeout=10).stdout.splitlines()[-1]
                lines.append("磁盘：" + " ".join(df.split()))
            except Exception: pass
            try: pstat = json.loads((LOGD / "git_push_status.json").read_text())
            except Exception: pstat = {}
            lines.append(f"GitHub：last_success={pstat.get('last_success')} commit={pstat.get('last_success_commit','无')} time={pstat.get('last_success_time','—')}")
            lines.append(f"heartbeat={time.time():.0f}")
            LATEST.write_text("\n".join(lines) + "\n")
            MONSTATE.write_text(json.dumps({"heartbeat": time.time(), "heartbeat_iso": nowstr(), "last_report_iso": nowstr(),
                                            "summary": summary, "gpu": {str(k): {kk: vv for kk, vv in v.items() if kk != 'apps'} for k, v in snap.items()},
                                            "own_by_gpu": {str(k): v for k, v in own_by_gpu.items()},
                                            "total_episodes": total_n, "done_count": done_n, "running_count": running_n,
                                            "pending_count": pending_n, "blocked_count": blocked_n, "anomalies": anomalies}, indent=1))
        except Exception as e:
            try:
                with open(LOGD / "monitor_errors.log", "a") as f: f.write(f"[{nowstr()}] {type(e).__name__}: {e}\n")
            except Exception: pass
        time.sleep(60)
if __name__ == "__main__":
    main()
