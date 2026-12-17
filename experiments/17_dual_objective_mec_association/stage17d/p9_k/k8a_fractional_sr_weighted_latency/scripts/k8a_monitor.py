#!/usr/bin/env python3
"""Persistent K8-A progress monitor: writes latest_report.md / monitor_state.json."""
from __future__ import annotations

import json
import os
import subprocess
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import numpy as np

LOGD = Path("/data/citynav_mec/logs/p9_k8a")
ALGOS = ["dqn", "sac", "td3"]
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
EVALROOT = Path("/data/citynav_mec/runs/p9_k/k8a_eval")
QUEUE_STATE = LOGD / "queue_state.json"
LATEST = LOGD / "latest_report.md"
MONSTATE = LOGD / "monitor_state.json"
FINAL = LOGD / "FINAL_K8A_PUBLISHED"
LOGD.mkdir(parents=True, exist_ok=True)


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def gpu_snap():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        return o.strip()
    except Exception as e:
        return f"unavailable: {e}"


def read_hist(algo):
    p = RUNROOT / f"D_{algo}" / "history.jsonl"
    rows = []
    if p.exists():
        try:
            with open(p) as f:
                for ln in f:
                    if ln.strip():
                        try:
                            rows.append(json.loads(ln))
                        except Exception:
                            pass
        except Exception:
            pass
    return rows


def m100(rows, n=100):
    if not rows:
        return None
    rs = rows[-n:]
    succ = [r for r in rs if r.get("success")]
    fail = [r for r in rs if not r.get("success")]
    D = np.asarray([float(r["d_sum_ms"]) for r in rs], float)
    S = np.asarray([1.0 if r.get("success") else 0.0 for r in rs], float)
    sr = float(S.mean())
    d_avg = float(D.mean())
    out = {
        "n": len(rs), "sr": sr, "d_avg": d_avg,
        "sr_weighted_e2e": (d_avg / sr) if sr > 0 else None,
        "reward_actual": float(np.mean([float(r["reward"]) for r in rs])),
        "reward_k7d": float(np.mean([float(r.get("k7d_reference_reward", 0.0)) for r in rs])),
        "reward_k8a": float(np.mean([float(r.get("k8a_reference_reward", 0.0)) for r in rs])),
        "n_success": len(succ), "n_failure": len(fail),
    }
    if succ:
        Ds = np.asarray([float(r["d_sum_ms"]) for r in succ], float)
        scs = np.asarray([float(r["service_count"]) for r in succ], float)
        out["success_mean_D"] = float(Ds.mean())
        out["success_step_lat_ratio"] = float(Ds.sum() / scs.sum()) if scs.sum() > 0 else None
        out["success_step_lat_taskmean"] = float(np.mean(Ds / np.maximum(scs, 1.0)))
    if fail:
        out["failure_mean_steps"] = float(np.mean([float(r["steps"]) for r in fail]))
        out["failure_mean_D"] = float(np.mean([float(r["d_sum_ms"]) for r in fail]))
        out["failure_reward_k7d"] = float(np.mean([float(r.get("k7d_reference_reward", 0.0)) for r in fail]))
        out["failure_reward_k8a"] = float(np.mean([float(r.get("k8a_reference_reward", 0.0)) for r in fail]))
    return out


def block_stats(rows, update_every=500):
    if not rows:
        return None
    last_ep = int(rows[-1]["episode"])
    # current phase window: episodes after last completed update boundary
    start = ((last_ep - 1) // update_every) * update_every + 1
    rs = [r for r in rows if int(r["episode"]) >= start]
    if not rs:
        return None
    succ = [r for r in rs if r.get("success")]
    fail = [r for r in rs if not r.get("success")]
    out = {"phase_start": start, "phase_end": last_ep, "n": len(rs),
           "n_success": len(succ), "n_failure": len(fail)}
    if succ:
        Ds = np.asarray([float(r["d_sum_ms"]) for r in succ], float)
        scs = np.asarray([float(r["service_count"]) for r in succ], float)
        out["success_single_step_ratio_ms"] = float(Ds.sum() / scs.sum())
    if fail:
        out["failure_mean_steps"] = float(np.mean([float(r["steps"]) for r in fail]))
    return out


def main():
    while True:
        try:
            st = load_json(QUEUE_STATE, {}) or {}
            lines = [f"【K8-A 自动进展汇报｜{nowstr()}】", ""]
            lines.append("当前阶段：" + ("全部完成并已远程验证（FINAL_K8A_PUBLISHED）。" if FINAL.exists()
                                      else "训练/评测自动流水线运行中。"))
            # training status
            lines.append("一、训练进度与 M100（最近100局）")
            lines.append("| 算法 | 状态 | Episode/5000 | 当前η | 阶段 | M100实际奖励 | M100 K7-D参考 | M100 K8-A参考 | M100 SR | M100 累积E2E ms | M100 SR加权E2E ms | 当前阶段成功单步ms | 当前阶段失败步数 | ETA |")
            lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            train_summary = {}
            for a in ALGOS:
                rows = read_hist(a)
                t = (st.get("train") or {}).get(a, {})
                n = len(rows)
                last_ep = int(rows[-1]["episode"]) if rows else 0
                eta_now = float(rows[-1].get("eta_after_update", rows[-1].get("eta_used", 25000.0))) if rows else 25000.0
                eta_phase = int((last_ep - 1) // 500 + 1) if last_ep else 0
                m = m100(rows) if rows else None
                b = block_stats(rows)
                rate = None
                eta_sec = "—"
                status = t.get("status", "unknown")
                if status == "done":
                    eta_sec = "已完成"
                elif rows:
                    recent = rows[-100:]
                    secs = [float(r.get("episode_time_sec", 0.0)) for r in recent if r.get("episode_time_sec")]
                    if secs:
                        rate_s = float(np.mean(secs))
                        rem = max(5000 - n, 0)
                        eta_min = rem * rate_s / 60.0
                        eta_sec = f"约{eta_min:.0f}分钟" if eta_min < 180 else f"约{eta_min/60:.1f}小时"
                if status == "blocked":
                    eta_sec = "BLOCKED"
                def fmt(v, d=4, suffix=""):
                    return "N/A" if v is None else f"{v:.{d}f}{suffix}"
                lines.append(
                    f"| {a.upper()} | {status} | {n}/5000 | {eta_now:.1f} | E{eta_phase} | "
                    f"{fmt(m and m['reward_actual'],4)} | {fmt(m and m['reward_k7d'],4)} | "
                    f"{fmt(m and m['reward_k8a'],4)} | {fmt(m and m['sr']*100 if m else None,1,'%')} | "
                    f"{fmt(m and m['d_avg'],0)} | {fmt(m and m['sr_weighted_e2e'],0)} | "
                    f"{fmt(b and b.get('success_single_step_ratio_ms'),1)} | "
                    f"{fmt(b and b.get('failure_mean_steps'),1)} | {eta_sec} |")
                train_summary[a] = {"status": status, "n": n, "eta_true": eta_now,
                                    "m100": m, "block": b, "eta_sec": eta_sec}
            # eval summary
            lines.append("")
            lines.append("二、评测/选择进度")
            jobs = (st.get("eval_jobs") or {})
            dev = [j for j in jobs.values() if j.get("phase") == "dev300"]
            formal = [j for j in jobs.values() if j.get("phase") == "formal"]
            lines.append(f"- Dev-300 jobs：总{len(dev)}，done {sum(1 for j in dev if j.get('status')=='done')}，running {sum(1 for j in dev if j.get('status')=='running')}，pending/waiting {sum(1 for j in dev if j.get('status') in ('pending','waiting_gpu'))}，blocked {sum(1 for j in dev if j.get('status')=='blocked')}。")
            lines.append(f"- Formal Val jobs：总{len(formal)}，done {sum(1 for j in formal if j.get('status')=='done')}，running {sum(1 for j in formal if j.get('status')=='running')}，pending/waiting {sum(1 for j in formal if j.get('status') in ('pending','waiting_gpu'))}，blocked {sum(1 for j in formal if j.get('status')=='blocked')}。")
            sel = st.get("selection") or {}
            lines.append("- 选点：" + "；".join(f"{a}: {sel.get(a,{}).get('status')} ep={sel.get(a,{}).get('selected_episode')}" for a in ALGOS))
            # eta updates current
            lines.append("")
            lines.append("三、η 更新记录（最近）")
            for a in ALGOS:
                p = RUNROOT / f"D_{a}" / "eta_updates.jsonl"
                if p.exists():
                    tail = p.read_text().splitlines()[-1:] or []
                    lines.append(f"- {a}: " + (tail[0][:400] if tail else "无更新"))
                else:
                    lines.append(f"- {a}: 尚无 η 更新（首次更新在 Episode 500 结束后）")
            # GPU / processes
            lines.append("")
            lines.append("四、GPU 使用（只读 nvidia-smi）")
            gs = gpu_snap()
            for gl in gs.splitlines():
                lines.append("- " + gl)
            qsnap = st.get("gpu_snapshot") or {}
            for g, v in qsnap.items():
                if v.get("foreign_mem", 0) > 0:
                    lines.append(f"- GPU{g} 其他用户/系统/非K8A进程显存约 {v['foreign_mem']} MiB（未触碰）。")
            try:
                ps = subprocess.run(["ps", "-eo", "pid,etimes,pcpu,rss,args"],
                                    capture_output=True, text=True, timeout=15).stdout
                ours = [ln.strip() for ln in ps.splitlines()
                        if ("train_p9k8a.py" in ln or "k8a_eval.py" in ln
                            or "k8a_queue.py" in ln or "k8a_monitor.py" in ln
                            or "k8a_watchdog.py" in ln) and "python" in ln]
                lines.append("五、正在运行的 K8-A 进程：")
                for ln in ours[:12]:
                    lines.append("- " + " ".join(ln.split()[:5]))
                if not ours:
                    lines.append("- 无")
            except Exception as e:
                lines.append(f"- ps error {e}")
            # anomalies / git
            lines.append("")
            anomalies = []
            for a in ALGOS:
                out = RUNROOT / f"D_{a}"
                if (out / "NUMERIC_FAILURE.json").exists():
                    anomalies.append(f"{a}: NUMERIC_FAILURE.json")
                if (out / "eta_anomalies.jsonl").exists():
                    n_an = len([x for x in (out / "eta_anomalies.jsonl").read_text().splitlines() if x.strip()])
                    anomalies.append(f"{a}: eta_anomalies={n_an}")
                t = (st.get("train") or {}).get(a, {})
                if t.get("status") == "blocked":
                    anomalies.append(f"{a}: training BLOCKED")
            bad_jobs = [j["id"] for j in jobs.values() if j.get("status") == "blocked"]
            if bad_jobs:
                anomalies.append("blocked eval jobs: " + ",".join(bad_jobs))
            lines.append("六、异常：" + ("；".join(anomalies) if anomalies else "无"))
            pstat = load_json(LOGD / "git_push_status.json", {}) or {}
            lines.append(f"GitHub：本地/最近成功提交 {pstat.get('last_success_commit','无')}（{pstat.get('last_success_time','—')}）；last_success={pstat.get('last_success')}。")
            # disk
            try:
                df = subprocess.run(["df", "-h", "/data"], capture_output=True, text=True,
                                    timeout=10).stdout.splitlines()[-1]
                lines.append("磁盘：" + " ".join(df.split()))
            except Exception:
                pass
            lines.append(f"heartbeat={time.time():.0f}")
            LATEST.write_text("\n".join(lines) + "\n")
            ms = load_json(MONSTATE, {}) or {}
            ms.update({"heartbeat": time.time(), "heartbeat_iso": nowstr(),
                       "last_report_iso": nowstr(), "summary": train_summary})
            MONSTATE.write_text(json.dumps(ms, indent=1))
        except Exception as e:
            try:
                with open(LOGD / "monitor_errors.log", "a") as f:
                    f.write(f"[{nowstr()}] {type(e).__name__}: {e}\n")
            except Exception:
                pass
        time.sleep(60)


if __name__ == "__main__":
    main()
