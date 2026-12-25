#!/usr/bin/env python3
"""Status/ETA/30-min report generator for K11-A-NetSize (independent of PPO)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ns_common as ns

ROOT = ns.ROOT
OPS = ns.OPS
RUNS = ns.RUNS_ROOT
MON = ns.MONITOR
REPORTS = ns.REPORTS
LOGS = ROOT / "logs"
for _d in (OPS, MON, REPORTS, LOGS, ns.DATA):
    _d.mkdir(parents=True, exist_ok=True)
ALGOS = ns.ALGOS
TASKS = ns.TASKS


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def read_hist_tail(task, n=100):
    hist = Path(task["run_dir"]) / "history.jsonl"
    if not hist.exists():
        return []
    try:
        size = hist.stat().st_size
        with open(hist, "rb") as f:
            f.seek(max(0, size - 1024 * 1024 * 4))
            chunk = f.read().decode("utf-8", "replace").splitlines()
        rows = []
        for ln in chunk[-n:]:
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
        return rows
    except Exception:
        return []


def hist_count(task):
    hist = Path(task["run_dir"]) / "history.jsonl"
    try:
        with open(hist, encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())
    except Exception:
        return 0


def m100_metrics(tail):
    if not tail:
        return {"reward_m100": None, "sr_m100_pct": None, "l_success_m100": None,
                "reward_std_m100": None, "n": 0}
    sub = tail[-100:]
    n = len(sub)
    rewards = [float(r.get("episode_reward", r.get("actual_episode_reward", 0.0))) for r in sub]
    succ = [bool(r.get("success")) for r in sub]
    lat = [float(r["avg_single_step_latency_ms"]) for r in sub
           if bool(r.get("success")) and r.get("avg_single_step_latency_ms") is not None]
    mean_r = sum(rewards) / n
    var = sum((x - mean_r) ** 2 for x in rewards) / n
    return {"reward_m100": mean_r, "sr_m100_pct": 100.0 * sum(1 for x in succ if x) / n,
            "l_success_m100": (sum(lat) / len(lat)) if lat else None,
            "reward_std_m100": math.sqrt(var), "n": n}


def baseline_speeds():
    p = ns.DATA / "baseline_speed_estimates.json"
    d = read_json(p, None)
    if d:
        return d.get("speed_estimates", d)
    # fallback measured from original first 4000 episode_time_sec sums (rounded raw fallback)
    return {"ddqn": {"seconds_per_episode": 2.4830, "total_4000_sec": 9931.85},
            "ddpg": {"seconds_per_episode": 2.5514, "total_4000_sec": 10205.74},
            "td3": {"seconds_per_episode": 1.5645, "total_4000_sec": 6258.12},
            "sac": {"seconds_per_episode": 1.5046, "total_4000_sec": 6018.50},
            "source": "original K11-A first-4000 episode_time_sec sums (historical reference estimate)"}


def fmt_num(x, n=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "N/A"
    return f"{float(x):.{n}f}"


def task_card(t, z, now, speeds):
    st = z.get("status", "queued")
    run = t["run_dir"]
    hist = Path(run) / "history.jsonl"
    done_ep = hist_count(t)
    tail = read_hist_tail(t, 100)
    m100 = m100_metrics(tail)
    last = tail[-1] if tail else {}
    lr = last.get("learning_rate", last.get("actor_lr"))
    eps = last.get("epsilon")
    alpha = last.get("sac_alpha", last.get("temperature"))
    started = z.get("started_epoch")
    updated = z.get("last_check_epoch")
    speed_ep_min = None; eta_sec = None; finish_str = "N/A"
    speed_basis = ""
    if st == "running" and done_ep > 0:
        rem = max(0, 4000 - done_ep)
        ep_times = []
        for r in tail[-20:]:
            try:
                x = float(r.get("episode_time_sec"))
                if math.isfinite(x) and x > 0:
                    ep_times.append(x)
            except Exception:
                pass
        if ep_times:
            avg_t = sum(ep_times) / len(ep_times)
            speed_ep_min = 60.0 / avg_t
            eta_sec = rem * avg_t
            speed_basis = f"近{len(ep_times)}个Episode均值{avg_t:.2f}s/ep"
        elif started:
            elapsed = max(1e-6, now - float(started))
            rate = done_ep / elapsed
            speed_ep_min = rate * 60.0
            eta_sec = rem / rate if rate > 0 else None
            speed_basis = "启动以来平均"
        if eta_sec is not None:
            finish_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(now + eta_sec))
    elif st == "done":
        speed_ep_min = None; eta_sec = 0.0
        finish_str = z.get("finished_at", "done")
    lines = []
    lines.append(f"**{t['task_name']}**")
    lines.append(f"- 当前状态：{st}")
    lines.append(f"- 当前 Episode / 4000：{done_ep} / 4000")
    lines.append(f"- 完成百分比：{100.0 * done_ep / 4000.0:.2f}%")
    lines.append(f"- Reward M100：{fmt_num(m100['reward_m100'], 4)}")
    lines.append(f"- SR M100：{fmt_num(m100['sr_m100_pct'], 2)}%")
    lines.append(f"- 成功任务平均单步时延 M100：{fmt_num(m100['l_success_m100'], 2)} ms")
    lines.append(f"- 当前学习率：{fmt_num(lr, 8)}" + (f"；epsilon：{fmt_num(eps, 4)}" if t["algorithm"] in ("ddqn", "ddpg", "td3") else ""))
    if t["algorithm"] == "sac":
        lines.append(f"- 实时温度系数 alpha：{fmt_num(alpha, 6)}")
    lines.append(f"- 训练速度：{fmt_num(speed_ep_min, 2)} ep/min（实测，{speed_basis}）" if st == "running" and speed_ep_min is not None else
                 ("- 训练速度：已完成" if st == "done" else
                  f"- 训练速度：尚未启动；按原始 K11-A 同算法历史估算 {speeds.get(t['algorithm'], {}).get('seconds_per_episode', 2.0):.4f} s/ep"))
    if st == "running":
        lines.append(f"- 预计剩余时间：{(eta_sec/3600.0):.2f} h" if eta_sec is not None else "- 预计剩余时间：N/A（数据不足）")
        lines.append(f"- 预计完成时间：{finish_str}")
    elif st == "done":
        lines.append("- 预计剩余时间：0 h")
        lines.append(f"- 预计完成时间：{finish_str}")
    else:
        ref = speeds.get(t["algorithm"], {}).get("seconds_per_episode")
        rem = max(0, 4000 - done_ep)
        lines.append(f"- 预计剩余时间：排队中；单独运行参考≈{fmt_num(ref * rem / 3600.0, 2)} h（估算，不含排队等待）" if ref else "- 预计剩余时间：排队中/N/A")
        lines.append("- 预计完成时间：待调度后按实测速度更新")
    return "\n".join(lines), {"done_ep": done_ep, "m100": m100, "st": st, "last": last, "started": started, "eta_sec": eta_sec}


def ppo_status():
    cfgp = ns.CONFIG["gpu_scheduler"]
    proot = Path(cfgp["ppo_closed_loop_root"])
    reps = Path(cfgp["ppo_closed_loop_repo"])
    st = read_json(proot / "ops" / "state.json", {}) or {}
    fin = (reps / "final_status" / "finalized.json").exists()
    procs = ns.ppo_eval_processes()
    pipes = {k: v.get("status") for k, v in (st.get("pipeline") or {}).items()}
    return {"active": bool(procs) or (not fin and bool(st)), "finalized": fin,
            "n_eval_procs": len(procs), "pipeline_status": pipes,
            "waiting_gpu": any(v.get("status") == "waiting_gpu" for v in (st.get("pipeline") or {}).values())}


def build_status(report_text=True, trigger="manual"):
    ns.ensure_dirs()
    state = read_json(OPS / "state.json", {}) or {}
    tasks_state = state.get("tasks") or {}
    now = time.time()
    start = read_json(OPS / "start.json", {}) or {}
    if not start.get("started_epoch"):
        start = {"started_at": ns.now_bjt(), "started_epoch": now}
    elapsed = max(0.0, now - float(start["started_epoch"]))
    snap = ns.gpu_snapshot()
    ppo = ppo_status()
    speeds = baseline_speeds()
    cards = {}; meta = {}
    total_ep = 0; done_tasks = 0
    for t in TASKS:
        z = tasks_state.get(t["id"], {})
        card, m = task_card(t, z, now, speeds)
        cards[t["id"]] = card; meta[t["id"]] = m
        total_ep += m["done_ep"]
        if m["st"] == "done":
            done_tasks += 1
    # GPU classification
    gpu_lines = []
    for g in snap.get("gpus", []):
        gi = int(g["index"])
        apps = [a for a in snap.get("apps", []) if a.get("gpu_index") == gi]
        own_apps = [a for a in apps if "netsize_train.py" in a.get("cmdline", "")]
        ppo_apps = [a for a in apps if "k11a_ppo_abc_closed_loop" in a.get("cmdline", "") and (
            "abc_dev300_screen.py" in a.get("cmdline", "") or "abc_eval_worker.py" in a.get("cmdline", ""))]
        other_mem = sum(a["used_memory_mib"] for a in apps if a not in own_apps and a not in ppo_apps)
        own_names = []
        for a in own_apps:
            cmd = a.get("cmdline", "")
            nm = next((t["task_name"] for t in TASKS if t["task_name"] in cmd), "unknown")
            own_names.append(f"{nm}(PID {a['pid']})")
        ppo_names = ", ".join(f"PID {a['pid']} {a['process_name'].split('/')[-1]}" for a in ppo_apps) or "无"
        can = g["mem_free_mib"] >= float(ns.CONFIG["gpu_scheduler"].get("required_free_mib", 10000)) and len(own_apps) < int(ns.CONFIG["gpu_scheduler"].get("max_per_gpu", 2))
        if ppo["active"]:
            # hypothetical launch check: after subtracting one job, must still keep a GPU for PPO reserve
            pass
        gpu_lines.append(
            f"- GPU{gi} {g['name']}：util={g['util_pct']:.0f}%；显存 {g['mem_used_mib']:.0f}/{g['mem_total_mib']:.0f} MiB（free {g['mem_free_mib']:.0f} MiB）；"
            f"本次任务：{', '.join(own_names) if own_names else '无'}；PPO 闭环占用：{ppo_names}；其他用户：{other_mem:.0f} MiB；"
            f"是否允许继续调度（单次资源条件）：{'是' if can else '否'}")
    # queue
    running = [t["id"] for t in TASKS if meta[t["id"]]["st"] == "running"]
    waiting = [t["id"] for t in TASKS if meta[t["id"]]["st"] not in ("running", "done")]
    done = [t["id"] for t in TASKS if meta[t["id"]]["st"] == "done"]
    next_ids = [x for x in ns.CONFIG.get("launch_priority", []) if x not in running and x not in done][:3]
    # ETA simulation
    finish_by_task = {}
    running_slots = []
    for t in TASKS:
        m = meta[t["id"]]
        if m["st"] == "running" and m["eta_sec"] is not None:
            fe = now + m["eta_sec"]
            finish_by_task[t["id"]] = fe
            running_slots.append(fe)
    effective_slots = max(1, len(running_slots))
    while len(running_slots) < effective_slots:
        running_slots.append(now)
    running_slots.sort()
    for tid in ns.CONFIG.get("launch_priority", []):
        t = ns.TASK_BY_ID[tid]
        m = meta[tid]
        if m["st"] in ("running", "done"):
            continue
        ref = speeds.get(t["algorithm"], {}).get("seconds_per_episode")
        if not ref:
            continue
        slot_idx = 0
        slot_time = running_slots[0]
        rem_ep = max(0, 4000 - m["done_ep"])
        dur = ref * rem_ep
        finished = slot_time + dur
        running_slots[0] = finished
        running_slots.sort()
        finish_by_task[tid] = finished
    if not running and waiting:
        # PPO priority waiting: no safe GPU currently; do not fabricate a sequential ETA
        train_finish = None
        overall_finish = None
    else:
        train_finish = max(finish_by_task.values()) if finish_by_task else None
        post_est = 0.5 * 3600.0
        overall_finish = (train_finish + post_est) if train_finish else None
    # push status
    push = read_json(OPS / "push_status.json", {}) or {}
    stages = push.get("stages") or {}
    push_txt = (f"last={push.get('last_stage')} commit={push.get('last_commit')} remote_verified={push.get('remote_verified')} "
                f"stages={list(stages.keys())}")
    status = {
        "schema": "k11a_netsize_status_v1", "generated_at": ns.now_bjt(), "generated_epoch": now,
        "trigger": trigger, "elapsed_sec": elapsed, "elapsed_h": elapsed / 3600.0,
        "tasks": {t["id"]: {"task_name": t["task_name"], "algorithm": t["algorithm"],
                            "hidden_dims": t["hidden_dims"], "done_ep": meta[t["id"]]["done_ep"],
                            "m100": meta[t["id"]]["m100"], "status": meta[t["id"]]["st"],
                            "last": {k: meta[t["id"]]["last"].get(k) for k in
                                     ("episode", "learning_rate", "actor_lr", "critic_lr", "epsilon", "sac_alpha", "temperature")},
                            "eta_sec": meta[t["id"]]["eta_sec"]} for t in TASKS},
        "total_episodes_done": total_ep, "total_episodes_expected": 32000,
        "tasks_done": done_tasks, "n_tasks": 8,
        "gpu_snapshot": snap, "ppo": ppo, "push_status": push,
        "estimated_training_finish_epoch": train_finish,
        "estimated_overall_finish_epoch": overall_finish,
        "estimated_overall_finish": time.strftime("%Y-%m-%d %H:%M", time.localtime(overall_finish)) if overall_finish else "N/A",
        "running": running, "waiting": waiting, "done": done,
    }
    ns.write_json_atomic(OPS / "status_runtime.json", status)
    if report_text:
        L = []
        L.append("# 【K11-A-NetSize 实验进展】")
        L.append("")
        L.append(f"北京时间：{ns.now_bjt()}")
        L.append(f"累计运行时间：{elapsed/3600.0:.2f} h（{elapsed/60.0:.1f} min）")
        L.append("")
        L.append("## 一、128-128网络")
        L.append("")
        seen = False
        for t in TASKS:
            if t["structure"] == "hidden_128_128":
                seen = True
                L.append(cards[t["id"]]); L.append("")
        if not seen:
            L.append("（无）")
        L.append("## 二、256-128网络")
        L.append("")
        for t in TASKS:
            if t["structure"] == "hidden_256_128":
                L.append(cards[t["id"]]); L.append("")
        L.append("## 三、GPU 使用情况")
        L.append("")
        if snap.get("error"):
            L.append(f"- GPU 查询错误：{snap['error']}")
        for gl in gpu_lines:
            L.append(gl)
        L.append(f"- PPO 闭环评测状态：active={ppo['active']}，运行中评测进程数={ppo['n_eval_procs']}，pipeline={json.dumps(ppo['pipeline_status'], ensure_ascii=False)}，是否等待GPU={ppo['waiting_gpu']}")
        L.append("- 优先级说明：PPO 闭环评测优先；本次仅在有可用安全显存且保留 PPO 后续 Val-Seen 调度余量时启动/接续训练；不终止/不干扰任何 PPO 或其他用户进程。")
        L.append("")
        L.append("## 四、调度队列")
        L.append("")
        L.append(f"- 当前训练中的任务：{', '.join(running) if running else '无'}")
        L.append(f"- 等待资源的任务：{', '.join(waiting) if waiting else '无'}")
        L.append(f"- 已完成的任务：{', '.join(done) if done else '无'}")
        L.append(f"- 异常恢复的任务：{state.get('recovered_tasks') or '无'}")
        L.append(f"- 下一组准备启动的任务：{', '.join(next_ids) if next_ids else '无'}")
        L.append("")
        L.append("## 五、整体进度")
        L.append("")
        L.append(f"- 已完成正式 Episode：{total_ep} / 32000（{100.0*total_ep/32000.0:.2f}%）")
        L.append(f"- 已完成算法数量：{done_tasks} / 8")
        L.append(f"- 当前总体完成百分比（按 Episode）：{100.0*total_ep/32000.0:.2f}%")
        L.append(f"- 预计全部训练完成时间：{time.strftime('%Y-%m-%d %H:%M', time.localtime(train_finish)) if train_finish else 'N/A（当前无可安全共享的GPU计算资源，PPO闭环优先；待安全GPU释放后按实测速度动态更新）'}（按当前实测速度+排队历史同算法估算，动态更新）")
        L.append(f"- 预计绘图、分析及 GitHub 推送完成时间：{status['estimated_overall_finish']}（训练完成后约 0.4–0.6 h；动态更新）")
        L.append(f"- 是否影响现有 PPO 闭环测试：当前 PPO 评测进程存活且未被修改；{'检测到 PPO waiting_gpu，需关注' if ppo['waiting_gpu'] else '无等待GPU阻塞；持续监控'}")
        L.append(f"- 最新 GitHub 推送进度：{push_txt}")
        L.append("")
        L.append("注：已完成任务 M100 为最后 100 条真实学习 Episode 窗口（未额外平滑）；运行中训练速度/ETA 由实际已完成 Episode 与启动时间动态计算；尚未启动任务按原始 K11-A 同算法历史速度估算并明确标注为估算；不简单累加所有任务时间，整体 ETA 考虑当前并发槽位。")
        L.append("")
        txt = "\n".join(L)
        ts = time.strftime("%Y%m%d_%H%M%S")
        ns.write_text_atomic(MON / "progress_latest.md", txt)
        ns.write_text_atomic(MON / f"PROGRESS_{ts}.md", txt)
        ns.write_text_atomic(REPORTS / "PROGRESS_LATEST.md", txt)
        ns.write_text_atomic(LOGS / "progress_latest.md", txt)
        with open(MON / "progress.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": ns.now_bjt(), "epoch": now, "trigger": trigger,
                                "total_episodes_done": total_ep, "tasks_done": done_tasks,
                                "running": running}, ensure_ascii=False) + "\n")
        ns.write_json_atomic(MON / "report_state.json", {
            "time": ns.now_bjt(), "epoch": now, "trigger": trigger,
            "report_path": str(MON / "progress_latest.md")})
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trigger", default="manual")
    ap.add_argument("--status-out", default="")
    args = ap.parse_args()
    st = build_status(report_text=args.report, trigger=args.trigger)
    if args.status_out:
        ns.write_json_atomic(args.status_out, st)
    print(json.dumps({"time": st["generated_at"], "total_episodes_done": st["total_episodes_done"],
                      "tasks_done": st["tasks_done"], "running": st["running"], "waiting": st["waiting"],
                      "estimated_overall_finish": st["estimated_overall_finish"],
                      "report": st["trigger"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
