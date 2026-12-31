#!/usr/bin/env python3
"""K12-Joint-E 30-minute progress reporter.

Reports all 20 requested items (BJT, total episodes/20000, per-algo progress, speed, M200 reward/SR/latency,
mean power/bandwidth, SAC alpha/clamp, DDQN TD/Q range, DDPG-A/B vs original stages, GPU util/mem, waiting
jobs, per-algo & overall ETA, exceptions/recovery, GitHub stages), plus read-only K12-Joint-D progress.
Writes reports/PROGRESS_LATEST.md, data/progress.json, archived copies, logs/progress.log.
"""
from __future__ import annotations
import argparse, gzip, json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

PRIORITY = ["sac_hybrid", "ddqn_branch", "ddpg_a", "ddpg_b"]
LABEL = {"sac_hybrid": "SAC-Hybrid", "ddqn_branch": "DDQN-Branch", "ddpg_a": "DDPG-A", "ddpg_b": "DDPG-B"}
TARGETS = {"sac_hybrid": 4000, "ddqn_branch": 4000, "ddpg_a": 6000, "ddpg_b": 6000}
D_OPS = Path("/data/citynav_mec/runs/p9_k/k12_joint_d/ops/ops_state.json")
BASE_DDPG = Path("/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256/history.jsonl")
STATE_PATH = jc.OPS / "ops_state.json"
PROGRESS_JSON = jc.DATA / "progress.json"
LATEST_MD = jc.REPORTS / "PROGRESS_LATEST.md"
ARCHIVE_DIR = jc.REPORTS / "progress_archive"
LOG_PATH = jc.SERVER_LOG / "reporter.log"
PID_PATH = jc.OPS / "reporter_pid.json"


def now(): return jc.now_bjt()
def log(m):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f: f.write(f"{now()} {m}\n")
    except Exception: pass


def tail_rows(path, n=250):
    try:
        p = Path(path)
        if not p.exists(): return []
        sz = p.stat().st_size
        with open(p, "rb") as f:
            f.seek(max(0, sz - max(250000, n * 5000)))
            lines = f.read().decode("utf-8", "replace").splitlines()
        rows = []
        for ln in reversed(lines):
            ln = ln.strip()
            if not ln: continue
            try: rows.append(json.loads(ln))
            except Exception: continue
            if len(rows) >= n: break
        rows.reverse(); return rows
    except Exception:
        return []


def mean_or_none(vals):
    vals = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    return float(np.mean(vals)) if vals else None


def m200_stats(rows, algo):
    rr = rows[-200:]
    if not rr: return None
    rewards = [r.get("episode_reward", r.get("actual_episode_reward")) for r in rr]
    srs = [1.0 if r.get("success") else 0.0 for r in rr]
    lat_s = [r.get("avg_single_step_latency_ms") for r in rr if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
    Ds = [r.get("cumulative_latency_ms", r.get("D_i_ms")) for r in rr if r.get("success") and r.get("cumulative_latency_ms", r.get("D_i_ms")) is not None]
    Ts = [r.get("T_i", r.get("completed_inference_count")) for r in rr if r.get("success") and r.get("T_i", r.get("completed_inference_count"))]
    D_over_T = mean_or_none([float(d) / float(t) for d, t in zip(Ds, Ts) if t and float(t) > 0])
    powers = [r.get("mean_power_w") for r in rr]
    bws = [r.get("mean_bandwidth_hz") for r in rr]
    out = {"n": len(rr), "reward_mean": mean_or_none(rewards), "sr": float(np.mean(srs)),
           "success_avg_single_step_latency_ms": mean_or_none(lat_s),
           "success_avg_cumulative_latency_ms": mean_or_none(Ds),
           "success_avg_D_over_T_ms": D_over_T,
           "mean_power_w": mean_or_none(powers), "mean_bandwidth_hz": mean_or_none(bws),
           "mean_power_bandwidth_joint_sat95": mean_or_none([r.get("joint_sat95") for r in rr]),
           "mean_mec_concentration": mean_or_none([r.get("max_node_share") for r in rr])}
    if algo == "sac_hybrid":
        out["sac_alpha_mean"] = mean_or_none([r.get("sac_alpha") for r in rr])
        out["sac_alpha_clamp_high_rate"] = mean_or_none([1.0 if r.get("alpha_clamp_high") else 0.0 for r in rr if r.get("alpha_clamp_high") is not None])
        out["sac_alpha_clamp_low_rate"] = mean_or_none([1.0 if r.get("alpha_clamp_low") else 0.0 for r in rr if r.get("alpha_clamp_low") is not None])
        out["sac_entropy_mean"] = mean_or_none([r.get("entropy") for r in rr])
        out["sac_entropy_gap_mean"] = mean_or_none([r.get("entropy_gap") for r in rr])
    if algo == "ddqn_branch":
        out["ddqn_td_error_mean"] = mean_or_none([r.get("td_error") for r in rr])
        out["ddqn_q_action_range_mean"] = mean_or_none([r.get("q_action_range") for r in rr])
        out["ddqn_q_abs_max_mean"] = mean_or_none([r.get("q_abs_max") for r in rr])
        out["ddqn_q_std_mean"] = mean_or_none([r.get("q_std") for r in rr])
        out["ddqn_online_target_mae_feasible_mean"] = mean_or_none([r.get("online_target_mae_feasible") for r in rr])
    if algo in ("ddpg_a", "ddpg_b"):
        out["loss_q_mean"] = mean_or_none([r.get("loss_q") for r in rr])
        out["loss_pi_mean"] = mean_or_none([r.get("loss_pi") for r in rr])
        out["td_error_mean"] = mean_or_none([r.get("td_error") for r in rr])
        if algo == "ddpg_b":
            out["td_error_nav_mean"] = mean_or_none([r.get("td_error_nav") for r in rr])
            out["td_error_lat_mean"] = mean_or_none([r.get("td_error_lat") for r in rr])
    return out


def read_history_all(path):
    rows = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                try: rows.append(json.loads(ln))
                except Exception: continue
    except Exception:
        pass
    return rows


def speed_stats(rows):
    rr = rows[-200:]
    if len(rr) < 2: return None
    # use cumulative_elapsed_sec if available else episode_time_sec
    cs = [r.get("cumulative_elapsed_sec") for r in rr if r.get("cumulative_elapsed_sec") is not None]
    if len(cs) >= 2 and float(cs[-1]) > float(cs[0]):
        dt = float(cs[-1]) - float(cs[0]); n = len(cs) - 1
        return {"basis": "cumulative_elapsed_sec_tail", "ep_per_min": float(n / dt * 60.0), "sec_per_ep": float(dt / n),
                "window": n, "m200_elapsed_sec": dt}
    ts = [r.get("episode_time_sec") for r in rr if r.get("episode_time_sec") is not None]
    if ts:
        m = float(np.mean(ts[-100:]))
        return {"basis": "episode_time_sec_tail", "ep_per_min": float(60.0 / m) if m > 0 else None, "sec_per_ep": m, "window": len(ts)}
    return None


def gpu_status():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        out = []
        for ln in q.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]
            out.append({"index": int(p[0]), "memory_used_mib": float(p[1]), "memory_total_mib": float(p[2]),
                        "memory_free_mib": float(p[3]), "utilization_pct": float(p[4])})
        return out
    except Exception:
        return []


def d_progress_read():
    st = jc.read_json(D_OPS, {}) or {}
    prog = st.get("progress") or {}
    jobs = st.get("jobs") or {}
    running = [{"job": k, "gpu": v.get("gpu"), "completed_tasks": v.get("completed_tasks")} for k, v in jobs.items() if v.get("status") == "running"]
    pending = [k for k, v in jobs.items() if v.get("status") not in ("running", "completed")]
    return {"time": st.get("time"), "progress": prog, "n_running": len(running), "running": running, "pending": pending}


def fmt(v, nd=3, mul=1.0):
    if v is None: return "N/A"
    try: return f"{float(v)*mul:.{nd}f}"
    except Exception: return str(v)


def build_report(prev=None):
    st = jc.read_json(STATE_PATH, {}) or {}
    jobs = st.get("jobs", {})
    gpus = gpu_status()
    dprog_rd = d_progress_read()
    now_ts = time.time()
    prev_d = (prev or {}).get("d_progress") or {}
    d_now = dprog_rd.get("progress") or {}
    d_rate = None
    try:
        if prev and prev_d.get("total_tasks_completed") is not None and prev.get("time_epoch"):
            dt = now_ts - float(prev["time_epoch"]); dd = float(d_now.get("total_tasks_completed", 0)) - float(prev_d.get("total_tasks_completed", 0))
            if dt > 5 and dd >= 0: d_rate = dd / dt * 60.0
    except Exception:
        pass
    d_eta_min = None
    try:
        if d_rate and d_rate > 0:
            rem = float(d_now.get("total_tasks", 12894)) - float(d_now.get("total_tasks_completed", 0))
            d_eta_min = rem / d_rate
    except Exception:
        pass
    algos = {}
    total_done = 0; total_ep = 0
    for a in PRIORITY:
        j = jobs.get(a, {})
        rd = Path(j.get("run_dir", jc.CONFIG["algorithms"][a]["run_dir"]))
        rows = tail_rows(rd / "history.jsonl", 260)
        all_rows = read_history_all(rd / "history.jsonl")
        ep = int(rows[-1].get("episode", 0)) if rows else int(j.get("episode") or 0)
        target = int(TARGETS[a]); total_ep += target; total_done += min(ep, target)
        sp = speed_stats(all_rows if all_rows else rows)
        m200 = m200_stats(rows, a)
        eta_min = None
        if sp and sp.get("ep_per_min") and sp["ep_per_min"] > 0:
            eta_min = max(target - ep, 0) / sp["ep_per_min"]
        algos[a] = {"label": LABEL[a], "status": j.get("status", "pending"), "episode": ep, "target": target,
                    "pct": float(100.0 * ep / target) if target else 0.0, "speed": sp, "m200": m200,
                    "eta_min": eta_min, "gpu": j.get("gpu"), "pid": j.get("pid"), "attempts": j.get("attempts", 0),
                    "yield_count": j.get("yield_count", 0), "resume_count": j.get("resume_count", 0),
                    "last_error": j.get("last_error"), "log_path": j.get("log_path")}
    # waiting jobs / D priority
    waiting = [a for a in PRIORITY if algos[a]["status"] in ("pending", "yielded", "retry")]
    dstat = st.get("d_priority", {})
    # DDPG baseline comparison at matched stage
    base_rows = read_history_all(BASE_DDPG) if BASE_DDPG.exists() else []
    base_cmp = {}
    for a in ("ddpg_a", "ddpg_b"):
        ep = algos[a]["episode"]
        if ep > 0 and base_rows:
            br = [r for r in base_rows if int(r.get("episode", 0)) <= ep]
            bm = m200_stats(br, "ddpg")
            base_cmp[a] = {"stage_episode": ep, "original_m200": bm, "candidate_m200": algos[a]["m200"],
                           "delta_reward": (algos[a]["m200"]["reward_mean"] - bm["reward_mean"]) if (bm and algos[a]["m200"] and bm.get("reward_mean") is not None and algos[a]["m200"].get("reward_mean") is not None) else None,
                           "delta_sr": (algos[a]["m200"]["sr"] - bm["sr"]) if (bm and algos[a]["m200"]) else None}
    # ETA aggregate
    etas = [algos[a]["eta_min"] for a in PRIORITY]
    if all(algos[a]["status"] == "completed" for a in PRIORITY):
        overall_eta = 0.0; eta_note = "all completed"
    elif all(x is not None for x in etas):
        overall_eta = max(etas); eta_note = "max of four current per-run ETAs (assumes all running/resumable)"
    else:
        overall_eta = None; eta_note = "pending/yielded runs waiting for GPU/D-priority safety; re-estimated once launched"
    push = jc.read_json(jc.OPS / "push_status.json", {}) or {}
    push_stages = {k: {"commit": v.get("commit"), "remote_verified": v.get("remote_verified"), "time": v.get("time")} for k, v in (push.get("stages") or {}).items()}
    rec_path = ROOT / "RECOVERY_LOG.md"
    rec_count = 0
    try: rec_count = sum(1 for ln in rec_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith("## "))
    except Exception: pass
    obj = {"time": now(), "time_epoch": now_ts, "running_status": ("training" if not st.get("pipeline_done") else "completed"),
           "pipeline_done": bool(st.get("pipeline_done")), "total_episodes": total_ep, "total_done": total_done,
           "total_pct": 100.0 * total_done / total_ep if total_ep else 0.0, "algos": algos, "gpus": gpus,
           "waiting_jobs": waiting, "d_priority": dstat, "d_progress": {"progress": d_now, "n_running": dprog_rd["n_running"],
           "running": dprog_rd["running"], "pending": dprog_rd["pending"], "rate_tasks_per_min": d_rate, "eta_min": d_eta_min},
           "ddpg_vs_original": base_cmp, "overall_eta_min": overall_eta, "overall_eta_note": eta_note,
           "github_stages": push_stages, "recovery_entries": rec_count, "ops_time": st.get("time"), "ops_pid": st.get("pid")}
    # markdown 20 items
    md = [f"# K12-Joint-E 进度报告 — {obj['time']} (BJT)", "",
          f"- **运行状态**: `{obj['running_status']}` | ops state time `{st.get('time')}` | D priority flag active: `{(jc.OPS / 'E_YIELD_FOR_D').exists()}`",
          f"- **总体进度**: {total_done}/{total_ep} episodes ({obj['total_pct']:.1f}%)", ""]
    md += ["## 20 项汇报", "",
           f"1. **BJT 时间**: {obj['time']}",
           f"2. **总 episode/20000**: {total_done}/{total_ep} = {obj['total_pct']:.2f}%",
           f"3. **各算法进度**: " + "; ".join(f"{LABEL[a]} {algos[a]['episode']}/{algos[a]['target']} ({algos[a]['pct']:.1f}%, {algos[a]['status']})" for a in PRIORITY),
           f"4. **速度**: " + "; ".join(f"{LABEL[a]} " + (f"{algos[a]['speed']['ep_per_min']:.2f} ep/min ({algos[a]['speed']['sec_per_ep']:.2f}s/ep)" if algos[a]['speed'] and algos[a]['speed'].get('ep_per_min') else "N/A") for a in PRIORITY),
           f"5. **M200 reward**: " + "; ".join(f"{LABEL[a]} {fmt(algos[a]['m200']['reward_mean'] if algos[a]['m200'] else None,4)}" for a in PRIORITY),
           f"6. **M200 SR**: " + "; ".join(f"{LABEL[a]} {fmt(algos[a]['m200']['sr']*100 if algos[a]['m200'] else None,2)}%" for a in PRIORITY),
           f"7. **M200 success latency**: " + "; ".join(f"{LABEL[a]} single-step {fmt(algos[a]['m200']['success_avg_single_step_latency_ms'] if algos[a]['m200'] else None,2)} ms / cumulative {fmt(algos[a]['m200']['success_avg_cumulative_latency_ms'] if algos[a]['m200'] else None,1)} ms" for a in PRIORITY),
           f"8. **M200 平均功率/带宽**: " + "; ".join(f"{LABEL[a]} P={fmt(algos[a]['m200']['mean_power_w'] if algos[a]['m200'] else None,4)} W, B={fmt(algos[a]['m200']['mean_bandwidth_hz'] if algos[a]['m200'] else None,2,1e-6)} MHz" for a in PRIORITY),
           f"9. **SAC alpha/clamp**: alpha_mean={fmt(algos['sac_hybrid']['m200']['sac_alpha_mean'] if algos['sac_hybrid']['m200'] else None,6)}, clamp_high_rate={fmt((algos['sac_hybrid']['m200']['sac_alpha_clamp_high_rate']*100) if algos['sac_hybrid']['m200'] and algos['sac_hybrid']['m200'].get('sac_alpha_clamp_high_rate') is not None else None,1)}%, clamp_low_rate={fmt((algos['sac_hybrid']['m200']['sac_alpha_clamp_low_rate']*100) if algos['sac_hybrid']['m200'] and algos['sac_hybrid']['m200'].get('sac_alpha_clamp_low_rate') is not None else None,1)}%, entropy={fmt(algos['sac_hybrid']['m200']['sac_entropy_mean'] if algos['sac_hybrid']['m200'] else None,3)}, gap={fmt(algos['sac_hybrid']['m200']['sac_entropy_gap_mean'] if algos['sac_hybrid']['m200'] else None,3)}",
           f"10. **DDQN-Branch TD/Q**: TD_err={fmt(algos['ddqn_branch']['m200']['ddqn_td_error_mean'] if algos['ddqn_branch']['m200'] else None,4)}, Q range={fmt(algos['ddqn_branch']['m200']['ddqn_q_action_range_mean'] if algos['ddqn_branch']['m200'] else None,4)}, |Q|max={fmt(algos['ddqn_branch']['m200']['ddqn_q_abs_max_mean'] if algos['ddqn_branch']['m200'] else None,4)}, Q_std={fmt(algos['ddqn_branch']['m200']['ddqn_q_std_mean'] if algos['ddqn_branch']['m200'] else None,4)}",
           "11. **DDPG-A/B 对比 original 同阶段**: " + ("; ".join(f"{LABEL[a]} at Ep{base_cmp[a]['stage_episode']}: Δreward={fmt(base_cmp[a]['delta_reward'],4)}, ΔSR={fmt(base_cmp[a]['delta_sr']*100 if base_cmp[a]['delta_sr'] is not None else None,2)}pp" for a in ('ddpg_a','ddpg_b') if a in base_cmp) if base_cmp else "N/A (等待训练 episode)"),
           f"12. **GPU0/1/2 利用率与显存**: " + "; ".join(f"GPU{g['index']}: util {g['utilization_pct']:.0f}%, used {g['memory_used_mib']:.0f}/{g['memory_total_mib']:.0f} MiB (free {g['memory_free_mib']:.0f})" for g in gpus),
           f"13. **等待作业**: {waiting if waiting else '无'}; 当前 E D-priority 状态: `{dstat.get('needs_gpu')}` ({dstat.get('reason','')})",
           f"14. **ETA 各算法**: " + "; ".join(f"{LABEL[a]} " + (f"{algos[a]['eta_min']:.1f} min" if algos[a]['eta_min'] is not None else f"{algos[a]['status']}") for a in PRIORITY) + f" | 总 ETA: " + (f"{overall_eta:.1f} min" if overall_eta is not None else "TBD") + f" ({eta_note})",
           f"15. **异常/恢复**: RECOVERY_LOG 条目 {rec_count}; last_error: " + "; ".join(f"{LABEL[a]}={algos[a]['last_error']}" for a in PRIORITY if algos[a]['last_error']) if any(algos[a]['last_error'] for a in PRIORITY) else f"15. **异常/恢复**: RECOVERY_LOG 条目 {rec_count}; 当前无失败记录",
           f"16. **GitHub stages**: " + (", ".join(f"{k}: {v.get('commit','?')[:10]} verified={v.get('remote_verified')}" for k, v in sorted(push_stages.items())) if push_stages else "尚无推送"),
           f"17. **K12-Joint-D 只读进度**: dev {d_now.get('dev300_completed_jobs', 0)}/18 jobs, dev tasks {d_now.get('dev300_tasks_completed', 0)}/5400, val tasks {d_now.get('val_seen_tasks_completed', 0)}/7494, total {d_now.get('total_tasks_completed', 0)}/{d_now.get('total_tasks', 12894)} ({100.0*float(d_now.get('total_tasks_completed',0))/max(float(d_now.get('total_tasks',12894)),1):.1f}%); running {dprog_rd['n_running']}, pending {dprog_rd['pending']}; rate {fmt(d_rate,1)} tasks/min; D ETA {fmt(d_eta_min,1)} min (E never touches/modifies D)",
           f"18. **E ops 心跳**: ops_pid={st.get('pid')}, ops_time={st.get('time')}, validation_passed={st.get('validation_passed')}",
           f"19. **当前 GPU 作业分配**: " + "; ".join(f"{LABEL[a]}={algos[a]['gpu']}({algos[a]['status']})" for a in PRIORITY),
           f"20. **备注**: 训练阶段仅报告训练记录; Smoothed statistics are raw M200 rolling means (M100/M150/M200 available in per-episode history); 未进行 Dev-300/C1/Val-Seen 新闭环测试。", ""]
    for a in PRIORITY:
        md.append(f"- {LABEL[a]} details: `{json.dumps({k: algos[a][k] for k in ['status','episode','target','speed','eta_min','gpu','attempts','yield_count','resume_count']}, ensure_ascii=False)}`")
    md.append("")
    return obj, "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=float, default=1800.0)
    args = ap.parse_args()
    for d in (jc.REPORTS, jc.DATA, ARCHIVE_DIR, jc.SERVER_LOG, jc.OPS): d.mkdir(parents=True, exist_ok=True)
    jc.write_json_atomic(PID_PATH, {"pid": os.getpid(), "time": now(), "interval": args.interval})
    log(f"REPORTER_START pid={os.getpid()} interval={args.interval}")
    last_report = 0.0
    prev = None
    while True:
        try:
            if time.time() - last_report >= args.interval - 1 or args.once:
                prev = jc.read_json(PROGRESS_JSON, prev)
                obj, md = build_report(prev)
                jc.write_json_atomic(PROGRESS_JSON, obj)
                jc.write_text_atomic(LATEST_MD, md)
                arch = ARCHIVE_DIR / f"progress_{jc.now_bjt_compact()}.md"
                jc.write_text_atomic(arch, md)
                jc.write_json_atomic(ARCHIVE_DIR / f"progress_{jc.now_bjt_compact()}.json", obj)
                jc.write_json_atomic(jc.OPS / "reporter_last.json", {"time": now(), "time_epoch": time.time(), "file": str(LATEST_MD), "report": obj})
                log(f"REPORT_WRITTEN total={obj['total_done']}/{obj['total_episodes']} saved={arch}")
                last_report = time.time()
                if args.once: break
                if obj.get("pipeline_done") and all(obj["algos"][a]["status"] == "completed" for a in PRIORITY):
                    log("REPORTER_PIPELINE_DONE_EXIT")
                    break
            time.sleep(5.0)
        except Exception as e:
            log(f"REPORTER_ERROR {type(e).__name__}: {e}")
            if args.once: raise
            time.sleep(5.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
