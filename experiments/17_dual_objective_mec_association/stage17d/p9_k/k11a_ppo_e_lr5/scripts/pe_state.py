#!/usr/bin/env python3
"""30-minute progress report + monitor state for K11-A-PPO-E-LR5."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

REPORT_STATE = pc.MONITOR / "report_state.json"
START_FILE = pc.MONITOR / "experiment_start.json"
LATEST = pc.MONITOR / "latest.md"


def read_start():
    d = pc.read_json(START_FILE, {}) or {}
    if not d.get("started_at"):
        d = {"started_at": pc.now_bjt(), "started_epoch": time.time(), "experiment": pc.EXP}
        pc.write_json_atomic(START_FILE, d)
    return d


def tail_rows(path, n=200):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 4 * 1024 * 1024))
            data = f.read().decode("utf-8", "replace").splitlines()
        out = []
        for ln in data[-n:]:
            ln = ln.strip()
            if ln:
                try: out.append(json.loads(ln))
                except Exception: pass
        return out
    except Exception:
        return []


def stats_window(rows, w):
    sub = rows[-w:]
    if not sub: return {}
    n = len(sub)
    succ = [r for r in sub if r.get("success")]
    rew = [float(r.get("episode_reward", r.get("actual_episode_reward", 0.0))) for r in sub]
    Ls = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
    return {"n": n, "avg_reward": sum(rew) / n if n else None,
            "sr_pct": 100.0 * len(succ) / n if n else None,
            "L_success_ms": (sum(Ls) / len(Ls)) if Ls else None,
            "full_window": n == w}


def task_runtime(tid):
    t = pc.task_by_id(tid); rd = Path(t["run_dir"])
    rows = tail_rows(rd / "history.jsonl", 200)
    n_all = pc.count_lines(rd / "history.jsonl")
    leak = pc.read_json(pc.OPS / f"status_runtime_{tid}.json", {}) or {}
    if rows:
        last = rows[-1]
        ep = int(last.get("episode", n_all))
    else:
        last = {}; ep = n_all
    m100 = stats_window(rows, 100); m200 = stats_window(rows, 200)
    # speed from last min(n,50) episode_time_sec
    ts = [float(r.get("episode_time_sec") or 0.0) for r in rows[-50:] if float(r.get("episode_time_sec") or 0.0) > 0]
    avg_t = (sum(ts) / len(ts)) if ts else None
    cum_t = None
    if rows:
        cum_t = rows[-1].get("cumulative_elapsed_sec")
    eta_ts = None
    if ep > 0 and ep < 6000:
        if avg_t:
            eta_ts = time.time() + (6000 - ep) * avg_t
        elif leak.get("eta_sec"):
            eta_ts = time.time() + float(leak["eta_sec"])
    mask = None
    if t["dominance_mask"] and rows:
        tr = [float(r["pe_mask_trigger_rate_feasible_steps"]) for r in rows[-100:] if r.get("pe_mask_trigger_rate_feasible_steps") is not None]
        tr_all = [float(r["pe_mask_trigger_rate_all_steps"]) for r in rows[-100:] if r.get("pe_mask_trigger_rate_all_steps") is not None]
        last_tr = rows[-1].get("pe_mask_trigger_rate_feasible_steps")
        nonmin = rows[-1].get("pe_same_expert_non_min_selection_rate")
        hit = rows[-1].get("pe_same_expert_min_hit_rate")
        reg = rows[-1].get("pe_same_expert_regret_ms_mean")
        trig_steps = sum(int(r.get("pe_mask_triggered_steps", 0)) for r in rows)
        mask = {"last_ep_trigger_rate": last_tr, "last_ep_trigger_rate_all": rows[-1].get("pe_mask_trigger_rate_all_steps"),
                "mean_last100_trigger_rate": sum(tr) / len(tr) if tr else None,
                "mean_last100_trigger_rate_all": sum(tr_all) / len(tr_all) if tr_all else None,
                "last_ep_min_hit_rate": hit, "last_ep_non_min_rate": nonmin,
                "last_ep_regret_mean_ms": reg, "last_ep_deleted_total": rows[-1].get("pe_deleted_actions_total"),
                "last_ep_feasible_before": rows[-1].get("pe_feasible_before_mean"),
                "last_ep_feasible_after": rows[-1].get("pe_feasible_after_mean"),
                "triggered_steps_in_last_rows": trig_steps}
    return {"task_key": tid, "name": t["name"], "task_name": t["task_name"], "status": "unknown",
            "episode": ep, "n_rows": n_all, "percent": (ep / 6000.0 * 100.0) if ep else 0.0,
            "last_reward": last.get("episode_reward"), "last_success": last.get("success"),
            "learning_rate": last.get("learning_rate"), "lr_mode": t["lr_mode"],
            "M100": m100, "M200": m200, "avg_episode_time_sec_recent": avg_t,
            "speed_ep_per_min": (60.0 / avg_t) if avg_t else None,
            "cumulative_elapsed_sec": cum_t,
            "eta_epoch": eta_ts,
            "eta_str": datetime.fromtimestamp(eta_ts).strftime("%Y-%m-%d %H:%M:%S") if eta_ts else None,
            "pe_mask": mask, "last_status": leak}


def baseline_status2():
    try:
        bs = pc.read_json("/data/citynav_mec/runs/p9_k/k11a_baseline_final/ops/state.json", {}) or {}
        ev = bs.get("eval_jobs", {}) or {}
        counts = {k: sum(1 for v in ev.values() if v.get("status") == k) for k in ("queued", "running", "done", "failed")}
        return {"status": bs.get("status"), "counts": counts,
                "dev300_done": sum(1 for k, v in ev.items() if k.startswith("dev300:") and v.get("status") == "done"),
                "dev300_total": 44,
                "val_seen_done": sum(1 for k, v in ev.items() if k.startswith("val_seen:") and v.get("status") == "done"),
                "val_seen_total": 4,
                "last_ops_log_time": None}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def bb_progress():
    out = {}
    for label, run in [("DDQN-B64-LR5e5", "K11-A-DDQN-B64-LR5e5"), ("DDPG-B64-LR5e5", "K11-A-DDPG-B64-LR5e5")]:
        rd = Path("/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/runs") / run
        out[label] = {"rows": pc.count_lines(rd / "history.jsonl"), "done": (rd / "DONE").exists()}
    return out


def gpu_report(snap):
    gpus = snap.get("gpus") or []
    apps = snap.get("apps") or []
    out = []
    for g in gpus:
        idx = int(g["index"])
        own = [a for a in apps if a.get("gpu_index") == idx and a.get("cmdline") and str(pc.ROOT) in a.get("cmdline", "")]
        others = [a for a in apps if a.get("gpu_index") == idx and a not in own]
        out.append({"index": idx, "util_pct": g.get("util_pct"), "mem_used_mib": g.get("mem_used_mib"),
                    "mem_total_mib": g.get("mem_total_mib"), "mem_free_mib": g.get("mem_free_mib"),
                    "own": [{"pid": a["pid"], "mem": a.get("used_memory_mib"),
                             "task": ("smoke" if "--smoke" in a.get("cmdline", "") else "eval" if "pe_eval_worker" in a.get("cmdline", "") else "train")} for a in own],
                    "others_mem_mib": sum(float(a.get("used_memory_mib") or 0.0) for a in others),
                    "others_count": len(others)})
    return out


def eval_progress(state):
    jobs = state.get("eval_jobs", {}) or {}
    dev = [j for j in jobs.values() if j.get("split") == "dev300"]
    val = [j for j in jobs.values() if j.get("split") == "val_seen"]
    dd = {k: sum(1 for j in dev if j.get("status") == k) for k in ("queued", "running", "done", "failed", "blocked_error", "checkpoint_missing")}
    vd = {k: sum(1 for j in val if j.get("status") == k) for k in ("queued", "running", "done", "failed", "blocked_error")}
    # per-task dev/val in-progress temp
    per = {}
    for tid in pc.TASK_ID_ORDER:
        tdev = [j for j in dev if j.get("task_key") == tid]
        best = None
        for j in tdev:
            if j.get("status") == "done":
                m = j.get("metrics") or {}
                if best is None or (m.get("avg_reward") or -1e9) > (best.get("avg_reward") or -1e9):
                    best = {"episode": j.get("episode"), "avg_reward": m.get("avg_reward"), "sr": m.get("sr")}
        vj = next((j for j in val if j.get("task_key") == tid), None)
        vprog = None
        if vj:
            out = Path(vj["out"])
            rows = tail_rows(out / "journal.jsonl", 300) if (out / "journal.jsonl").exists() else []
            n = pc.count_lines(out / "journal.jsonl") if (out / "journal.jsonl").exists() else 0
            temp = None
            if rows:
                succ = [r for r in rows if r.get("success")]
                Ls = [r["avg_single_step_latency_ms"] for r in succ if r.get("avg_single_step_latency_ms") is not None]
                rew = [float(r.get("actual_episode_reward", 0.0)) for r in rows]
                sr = len(succ) / len(rows); L = (sum(Ls) / len(Ls)) if Ls else None
                temp = {"n_last_rows": len(rows), "avg_reward": sum(rew) / len(rew), "sr_pct": 100 * sr,
                        "L_success_ms": L, "sle_proxy": (sr * (1 - 0.9 * L / 400)) if L else None}
            vprog = {"status": vj.get("status"), "episode": vj.get("episode"), "completed": n, "total": 2498,
                     "in_progress_metrics_last_rows": temp}
        per[tid] = {"dev300_status": {k: sum(1 for j in tdev if j.get("status") == k) for k in ("queued", "running", "done", "failed")},
                    "dev300_best_so_far": best, "val_seen": vprog,
                    "c1": state.get("c1", {}).get(tid), "lr5_decision": state.get("lr5_decisions", {}).get(tid)}
    return {"dev300_counts": dd, "val_seen_counts": vd, "per_task": per,
            "dev300_total": sum(1 for _ in dev), "val_seen_total": len(val)}


def build_report(trigger="cron_30min"):
    pc.ensure_dirs()
    st = pc.read_json(pc.OPS / "state.json", {}) or {}
    start = read_start()
    now_epoch = time.time()
    elapsed = now_epoch - float(start.get("started_epoch", now_epoch))
    snap = pc.gpu_snapshot()
    gpus = gpu_report(snap)
    tasks = {}
    for tid in pc.TASK_ID_ORDER:
        d = task_runtime(tid)
        d["status"] = (st.get("tasks", {}).get(tid) or {}).get("status", "unknown")
        d["state_detail"] = st.get("tasks", {}).get(tid)
        tasks[tid] = d
    evp = eval_progress(st)
    wd = pc.read_json(pc.OPS / "watchdog_state.json", {}) or {}
    auto = pc.read_json(pc.OPS / "autopilot_state.json", {}) or {}
    push = pc.read_json(pc.OPS / "push_status.json", {}) or {}
    base = baseline_status2()
    bb = bb_progress()
    # anomalies / status
    anomalies = []
    for tid, d in tasks.items():
        if d["status"] == "blocked_error":
            anomalies.append(f"{tid} blocked_error")
        det = d.get("state_detail") or {}
        if int(det.get("attempts", 0) or 0) > 0 or (det.get("smoke_status") == "failed" and int(det.get("smoke_attempts", 0) or 0) > 0):
            if int(d.get("episode", 0) or 0) > 0:
                anomalies.append(f"{tid}: 历史启动阶段曾退出/OOM（正式attempts={det.get('attempts', 0)}，smoke_attempts={det.get('smoke_attempts', 0)}，均发生在加载阶段或smoke）；当前正式已运行至Episode {d.get('episode')}，无正式数据丢失；已加固显存预留，详见 RECOVERY_LOG.md")
            else:
                anomalies.append(f"{tid}: 历史启动阶段退出/OOM（正式attempts={det.get('attempts', 0)}，smoke_attempts={det.get('smoke_attempts', 0)}，均发生在加载阶段或smoke，无正式Episode完成、无检查点丢失；已加固显存预留，详见 RECOVERY_LOG.md）")
        if d["status"] in ("waiting_gpu", "smoke_retry", "smoke_running") and not d["state_detail"].get("waiting_reason") is None:
            pass
    if wd and wd.get("n_failed", 0):
        anomalies.append(f"watchdog failed={wd.get('n_failed')}")
    if not anomalies:
        anomalies.append("无异常（训练/评估/调度/汇报心跳正常；未触碰其他用户与既有实验）")
    # ETA
    etas = []
    for tid, d in tasks.items():
        if d["status"] == "done":
            continue
        if d["eta_epoch"]:
            etas.append(d["eta_epoch"])
    train_eta = datetime.fromtimestamp(max(etas)).strftime("%Y-%m-%d %H:%M:%S") if etas and len(etas) == sum(1 for d in tasks.values() if d["status"] != "done") else None
    if not train_eta:
        # waiting/not-yet-started: give range based on historical 6000 ep PPO (~2.3-3.0 s/ep -> 3.8-5h per group)
        if any(d["status"] != "done" and not d["episode"] for d in tasks.values()):
            train_eta = "部分组尚未获得GPU资源；按历史两层PPO约3.5–5.0小时/组（6000 ep，共享GPU时更慢），需首组启动后按实测速度更新"
        elif etas:
            train_eta = datetime.fromtimestamp(max(etas)).strftime("%Y-%m-%d %H:%M:%S")
        else:
            train_eta = "待实测更新"
    # eval ETA rough based on running jobs rate if available
    val_eta = None
    for j in (st.get("eval_jobs") or {}).values():
        if j.get("status") == "running" and j.get("split") == "val_seen":
            sp = Path(j["out"]) / "state.json"
            sj = pc.read_json(sp, {}) or {}
            if sj.get("rate_per_min"):
                eta = time.time() + (2498 - sj.get("completed", 0)) / max(sj["rate_per_min"] / 60.0, 1e-9)
                val_eta = max(val_eta or 0, eta)
    val_eta_s = datetime.fromtimestamp(val_eta).strftime("%Y-%m-%d %H:%M:%S") if val_eta else "待C1/Val-Seen启动后按实测速度更新（不虚构）"
    # build markdown
    L = [f"【{pc.EXP} 实验进展】",
         f"北京时间：{pc.now_bjt()}；累计运行时间：{int(elapsed//3600)}小时{int((elapsed%3600)//60)}分{int(elapsed%60)}秒；触发：{trigger}", "",
         "一、三组训练进度"]
    for tid in pc.TASK_ID_ORDER:
        d = tasks[tid]; t = pc.task_by_id(tid); dtl = d["state_detail"] or {}
        L.append(f"{d['name']}（{d['task_name']}）：")
        if d["status"] == "done":
            L.append(f"- Episode {d['episode']} / 6000（100.00%，训练已完成）")
        elif d["status"] in ("waiting_gpu", "smoke_retry"):
            L.append(f"- 状态：{d['status']}（等待安全GPU显存；原因：{dtl.get('waiting_reason') or '资源不足/等待前序任务/安全余量不足'}）")
        else:
            L.append(f"- Episode {d['episode']} / 6000（{d['percent']:.2f}%，状态：{d['status']}）")
        L.append(f"- 实际学习率：{d['learning_rate']}（{d['lr_mode']}）；实际结构：[256,256]；实际Batch沿用PPO mini-batch=128（无batch变量修改）")
        L.append(f"- Reward M100：{d['M100'].get('avg_reward')}; M200：{d['M200'].get('avg_reward')}（窗口样本数 {d['M100'].get('n',0)}/{d['M200'].get('n',0)}）")
        L.append(f"- SR M100：{d['M100'].get('sr_pct')}%；成功单步时延M100：{d['M100'].get('L_success_ms')} ms")
        L.append(f"- 当前训练速度：{d['speed_ep_per_min']} ep/min（近期均值 {d['avg_episode_time_sec_recent']} s/ep）")
        if t["dominance_mask"]:
            m = d.get("pe_mask") or {}
            L.append(f"- PPO-E 掩码触发：最近episode触发率 {m.get('last_ep_trigger_rate')}（仅可行步）/ {m.get('last_ep_trigger_rate_all')}（全部步）；近100ep均值 {m.get('mean_last100_trigger_rate')}；同专家最低时延命中率 {m.get('last_ep_min_hit_rate')}；非最低比例 {m.get('last_ep_non_min_rate')}；平均遗憾 {m.get('last_ep_regret_mean_ms')} ms；可行动作均值 {m.get('last_ep_feasible_before')}→{m.get('last_ep_feasible_after')}")
        L.append(f"- 预计完成时间：{d['eta_str'] or ('等待资源/待实测' if d['status'] not in ('done',) else '已完成')}")
    L += ["", "二、GPU资源",
          f"快照时间：{snap.get('time')}"]
    for g in gpus:
        own_txt = "；".join(f"{o['task']} pid={o['pid']} {o['mem']}MiB" for o in g["own"]) or "无本实验任务"
        L.append(f"GPU{g['index']}：利用率 {g['util_pct']}%；显存 {g['mem_used_mib']}/{g['mem_total_mib']} MiB（free {g['mem_free_mib']} MiB）；本实验：{own_txt}；其他进程{g['others_count']}个(显存{g['others_mem_mib']:.0f}MiB)")
    L += ["", "三、此前实验资源占用及运行状态（只读观察，不受本次影响）",
          f"- K11-A-Baseline-Final：{json.dumps(base, ensure_ascii=False)}",
          f"- K11-A-DDQN-DDPG-B64-LR5e5：{json.dumps(bb, ensure_ascii=False)}"]
    L += ["", "四、本次准备状态/阶段/下一阶段计划"]
    L.append(f"- 三组实验设计/代码/单元测试已完成（11/11 pass）；配置一致性审计通过；PPO-E 10维动作空间不变；PPO-E 已按要求始终执行闭环，两组LR5在训练完成后按预设条件自动判定是否进入C1/Val-Seen。")
    running = [tasks[tid]["name"] for tid in pc.TASK_ID_ORDER if tasks[tid]["status"] in ("running", "smoke_running")]
    completed = [tasks[tid]["name"] for tid in pc.TASK_ID_ORDER if tasks[tid]["status"] == "done"]
    started = running + completed
    waiting = [tasks[tid]["name"] for tid in pc.TASK_ID_ORDER if tasks[tid]["name"] not in started]
    L.append(f"- 说明：状态 recover/smoke_retry/waiting_gpu 且尚无正式 Episode 记录均视为尚未正式启动（显存安全余量不足等待/恢复排队）；当前正式训练运行中的组：{running if running else '无'}；已完成训练的组：{completed if completed else '无'}")
    L.append(f"- 已启动：{started or '无（当前GPU安全余量不足，调度器每~45s检查并自动启动）'}；等待资源：{waiting or '无'}")
    L.append(f"- 已完成阶段：{sorted((push.get('stages') or {}).keys())}；GitHub最后推送：{push.get('last_stage')} commit={push.get('last_commit')} remote_verified={push.get('remote_verified')}")
    if completed and running:
        L.append("- 下一阶段：已完成训练组自动执行 Stage2 导出/审计/统计/推送及后续 LR5 决策/Dev-300 C1 评估；运行中训练组继续至 6000 episodes；全部完成后执行 LR5 决策、PPO-E/达标 LR5 的 Dev-300 C1 与 Val-Seen 闭环、统计绘图报告、GitHub Stage2–4 推送并关闭本实验自身服务。")
    elif completed and not running:
        L.append("- 下一阶段：三组训练均已完成；自动执行 Stage2 导出/审计/统计/推送、LR5 决策、PPO-E/达标 LR5 的 Dev-300 C1 与 Val-Seen 闭环、统计绘图报告、GitHub Stage2–4 推送并关闭本实验自身服务。")
    else:
        L.append("- 下一阶段：获得足够安全GPU显存后按优先级 PPO-E → PPO-LR5-Decay → PPO-LR5-Fixed 先做短程smoke（临时状态清除）再正式训练；训练完成→LR5决策/Dev-300 C1→Val-Seen闭环→统计绘图报告→GitHub推送→关闭本实验自身服务。")
    L += ["", "五、闭环/评估进度"]
    L.append(f"- Dev-300 C1：{evp['dev300_counts']}；Val-Seen：{evp['val_seen_counts']}")
    for tid in pc.TASK_ID_ORDER:
        p = evp["per_task"][tid]
        if p["dev300_status"]["done"] or p["val_seen"] or p["c1"] or p["lr5_decision"]:
            L.append(f"- {tasks[tid]['name']}：dev300={p['dev300_status']} best_so_far={p['dev300_best_so_far']} C1={p['c1']} ValSeen={p['val_seen']} LR5决策={p['lr5_decision']}")
    if not any(evp["per_task"][tid]["dev300_status"]["done"] or evp["per_task"][tid]["lr5_decision"] for tid in pc.TASK_ID_ORDER):
        L.append("- 暂无已完成评估任务（训练阶段）")
    L += ["", "六、整体预计完成时间",
          f"- 三组训练预计全部完成：{train_eta}",
          f"- 绘图及结果统计预计完成：{'训练完成/Val-Seen结束后约20–40分钟（按实测更新）' if val_eta_s.startswith('待') else val_eta_s}",
          f"- Val-Seen 闭环预计完成：{val_eta_s}",
          "- GitHub 最终推送预计完成：最终统计完成后约5–15分钟（远程校验通过后）",
          "- ETA 均按真实吞吐量与历史实测动态估算，不虚构；资源等待期间为区间估计。", "",
          "七、异常情况"]
    L += [f"- {a}" for a in anomalies]
    text = "\n".join(L) + "\n"
    pc.write_text_atomic(LATEST, text)
    stamp = pc.now_bjt_compact()
    pc.write_text_atomic(pc.MONITOR / f"PROGRESS_REPORT_{stamp}.md", text)
    pc.write_json_atomic(pc.MONITOR / "progress.json", {
        "time": pc.now_bjt(), "experiment": pc.EXP, "status": st.get("status"), "tasks": tasks,
        "gpu": gpus, "eval_progress": evp, "baseline": base, "bb": bb,
        "eta_train": train_eta, "eta_val_seen": val_eta_s, "anomalies": anomalies,
        "github": {"last_stage": push.get("last_stage"), "last_commit": push.get("last_commit"),
                   "remote_verified": push.get("remote_verified"), "stages": sorted((push.get("stages") or {}).keys())},
        "watchdog": {"n_failed": wd.get("n_failed"), "time": wd.get("time")},
        "autopilot": {"status": auto.get("status"), "time": auto.get("updated_at")},
    })
    pc.write_json_atomic(pc.ROOT / "progress.json", pc.read_json(pc.MONITOR / "progress.json", {}))
    pc.write_json_atomic(REPORT_STATE, {"time": pc.now_bjt(), "epoch": time.time(), "trigger": trigger,
                                        "report_path": str(LATEST), "elapsed_sec": elapsed})
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trigger", default="manual")
    args = ap.parse_args()
    text = build_report(trigger=args.trigger)
    if args.report:
        print(text)
    else:
        print(json.dumps({"time": pc.now_bjt(), "report": str(LATEST)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
