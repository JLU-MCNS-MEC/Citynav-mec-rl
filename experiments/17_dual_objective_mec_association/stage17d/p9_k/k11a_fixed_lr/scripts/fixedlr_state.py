#!/usr/bin/env python3
"""Status/ETA/report generation for K11-A-FixedLR (isolated from PPO)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixedlr_common as fc

ROOT = fc.ROOT
OPS = fc.OPS
LOGS = fc.LOGS
REPORTS = fc.REPORTS
MON = ROOT / "monitor"
REPORT_STATE = MON / "report_state.json"
EXPECTED_ACTOR_LR = 1e-4
EXPECTED_CRITIC_LR = 1e-4
EXPECTED_ALPHA_LR = 3e-4
REQUIRED_FREE_MIB = 10000.0  # measured peak ~8180 MiB + safety margin


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def tail_json_lines(path, n=100):
    p = Path(path)
    if not p.exists():
        return []
    try:
        size = p.stat().st_size
        with open(p, "rb") as f:
            f.seek(max(0, size - 1024 * 1024 * 4))
            data = f.read().decode("utf-8", "replace")
        rows = []
        for ln in data.splitlines():
            if ln.strip():
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
        return rows[-n:]
    except Exception:
        return []


def fnum(x, default=None):
    try:
        if x is None or x == "" or str(x).lower() in ("none", "nan"):
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def lr_check_row(r, algo):
    def eq(x, exp):
        return x is not None and abs(float(x) - exp) <= 1e-12
    ok = eq(r.get("actor_lr"), EXPECTED_ACTOR_LR) and eq(r.get("critic_lr"), EXPECTED_CRITIC_LR)
    if algo == "sac":
        ok = ok and eq(r.get("alpha_lr"), EXPECTED_ALPHA_LR)
    if r.get("lr_check_ok") is False:
        ok = False
    return bool(ok)


def algo_status(algo):
    run = fc.RUNS[algo]
    hist = run / "history.jsonl"
    done = (run / "DONE").exists()
    state = read_json(OPS / "state.json", {}) or {}
    ts = (state.get("tasks") or {}).get(algo, {}) or {}
    rows = tail_json_lines(hist, 100)
    latest = rows[-1] if rows else {}
    ep = int(latest.get("episode", 0)) if latest else 0
    rew = [fnum(r.get("episode_reward", r.get("actual_episode_reward")), 0.0) for r in rows]
    succ = [1.0 if r.get("success") else 0.0 for r in rows]
    ls = [fnum(r.get("avg_single_step_latency_ms")) for r in rows if r.get("success") and fnum(r.get("avg_single_step_latency_ms")) is not None]
    m100_rew = (sum(rew) / len(rew)) if rew else None
    m100_sr = (sum(succ) / len(succ)) if succ else None
    m100_l = (sum(ls) / len(ls)) if ls else None
    cum_t = fnum(latest.get("cumulative_training_time_sec")) or 0.0
    rate_ep_min = (ep / cum_t * 60.0) if (ep > 0 and cum_t > 0) else None
    if done:
        status = "done"; eta_sec = 0.0
    elif ts.get("status") == "running":
        status = "running"
        if rate_ep_min and rate_ep_min > 0:
            eta_sec = max(0.0, (5000 - ep) / rate_ep_min * 60.0)
        else:
            eta_sec = None
    elif ts.get("status") in ("waiting_gpu", "queued"):
        status = "waiting_gpu"; eta_sec = None
    elif ts.get("status") in ("error", "code_error", "invalid_failure", "blocked"):
        status = ts.get("status"); eta_sec = None
    elif ep > 0:
        status = "exited_or_waiting"; eta_sec = None
    else:
        status = "queued"; eta_sec = None
    lr_last = {"actor_lr": latest.get("actor_lr"), "critic_lr": latest.get("critic_lr"),
               "alpha_lr": latest.get("alpha_lr")}
    lr_bad = sum(1 for r in rows if not lr_check_row(r, algo)) if rows else 0
    return {
        "algo": algo, "label": fc.LABEL[algo], "status": status, "done": done,
        "episode": ep, "total": 5000, "pct": round(100.0 * ep / 5000.0, 2),
        "m100_reward": m100_rew, "m100_sr": m100_sr, "m100_l_succ_ms": m100_l,
        "m100_window_n": len(rows),
        "actor_lr": lr_last["actor_lr"], "critic_lr": lr_last["critic_lr"],
        "alpha_lr": lr_last["alpha_lr"],
        "lr_window_bad_episodes": lr_bad, "lr_ok": lr_bad == 0 and bool(rows),
        "alpha": latest.get("alpha", latest.get("sac_alpha")),
        "entropy": latest.get("entropy"), "target_entropy": latest.get("target_entropy"),
        "epsilon": latest.get("epsilon"),
        "episodes_per_min": rate_ep_min, "eta_sec": eta_sec,
        "replay_buffer_size": latest.get("replay_buffer_size"),
        "environment_steps": latest.get("environment_steps"),
        "actor_loss": latest.get("actor_loss"), "critic_loss": latest.get("critic_loss"),
        "gradient_norm": latest.get("gradient_norm"),
        "pid": ts.get("pid"), "gpu": ts.get("gpu"), "waiting_free_mib": ts.get("waiting_free_mib"),
        "last_updated": latest.get("timestamp"),
        "history_path": str(hist), "run_dir": str(run),
        "failure_flags": [f for f in ("NUMERIC_FAILURE.json", "LR_FAILURE.json") if (run / f).exists()],
    }


def gpu_report(snap=None):
    snap = snap or fc.gpu_snapshot()
    info = fc.classify_apps(snap)
    out = []
    for gi in sorted(info):
        d = info[gi]; g = d["gpu"]
        free_mib = float(g["mem_free_mib"])
        out.append({
            "index": gi, "name": g["name"], "util_pct": g["util_pct"],
            "mem_used_mib": g["mem_used_mib"], "mem_total_mib": g["mem_total_mib"],
            "mem_free_mib": free_mib, "temp_c": g["temp_c"],
            "fixedlr_mib": d["fixedlr_mib"], "fixedlr_pids": d["fixedlr_pids"],
            "ppo_mib": d["ppo_mib"], "ppo_pids": d["ppo_pids"],
            "other_mib": d["other_mib"], "other_pids": d["other_pids"],
            "can_start_waiting": free_mib >= REQUIRED_FREE_MIB,
        })
    return out


def build_status(report_text=False, trigger="manual"):
    fc.ensure_dirs()
    start = read_json(OPS / "start.json", {}) or {}
    start_epoch = float(start.get("started_epoch", time.time()))
    elapsed = time.time() - start_epoch
    tasks = {a: algo_status(a) for a in fc.ALGOS}
    race = fc.gpu_snapshot()
    gpus = gpu_report(race)
    ops_state = read_json(OPS / "state.json", {}) or {}
    all_done = all(tasks[a]["done"] for a in fc.ALGOS)
    waiting = [a for a in fc.ALGOS if tasks[a]["status"] in ("queued", "waiting_gpu", "waiting")]
    running = [a for a in fc.ALGOS if tasks[a]["status"] == "running"]
    done = [a for a in fc.ALGOS if tasks[a]["done"]]
    errors = [a for a in fc.ALGOS if tasks[a]["status"] in ("error", "code_error", "invalid_failure", "blocked") or tasks[a]["failure_flags"]]
    status = {
        "schema": "k11a_fixed_lr_status_v1", "generated_at": fc.now_bjt(), "generated_epoch": time.time(),
        "trigger": trigger, "elapsed_sec": elapsed, "elapsed_h": elapsed / 3600.0,
        "started_at": start.get("started_at"), "tasks": tasks, "gpus": gpus,
        "running": running, "waiting": waiting, "done": done, "errors": errors,
        "all_done": all_done, "ops_state": ops_state,
        "required_free_mib": REQUIRED_FREE_MIB,
    }
    # ETA logic: use observed rate of any running/done task
    rates = [tasks[a]["episodes_per_min"] for a in fc.ALGOS if tasks[a]["episodes_per_min"]]
    avg_rate = (sum(rates) / len(rates)) if rates else None
    status["avg_rate_ep_min"] = avg_rate
    eta_secs = {}
    for a in fc.ALGOS:
        if tasks[a]["done"]:
            eta_secs[a] = 0.0
        elif tasks[a]["eta_sec"] is not None:
            eta_secs[a] = tasks[a]["eta_sec"]
        else:
            eta_secs[a] = None
    status["eta_secs"] = eta_secs
    fc.write_json_atomic(OPS / "status_runtime.json", status)
    fc.write_json_atomic(ROOT / "progress.json", status)
    lines = _format_report(status)
    text = "\n".join(lines) + "\n"
    if report_text:
        ts = time.strftime("%Y%m%d_%H%M%S")
        fc.write_text_atomic(MON / "progress_latest.md", text)
        fc.write_text_atomic(MON / f"PROGRESS_{ts}.md", text)
        fc.write_text_atomic(REPORTS / "PROGRESS_LATEST.md", text)
        fc.write_text_atomic(LOGS / "progress_latest.md", text)
        fc.write_text_atomic(ROOT / "STATUS.md", text)
        with open(MON / "progress.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": fc.now_bjt(), "epoch": time.time(), "trigger": trigger,
                                "elapsed_h": elapsed / 3600.0, "all_done": all_done,
                                "tasks": {a: {k: tasks[a][k] for k in ("status", "episode", "pct", "m100_reward", "m100_sr", "m100_l_succ_ms", "actor_lr", "critic_lr", "alpha_lr", "episodes_per_min", "eta_sec")} for a in fc.ALGOS}}, ensure_ascii=False) + "\n")
        fc.write_json_atomic(REPORT_STATE, {"time": fc.now_bjt(), "epoch": time.time(), "trigger": trigger})
    return status, text


def _fmt(x, nd=4, default="N/A"):
    v = fnum(x)
    return default if v is None else f"{v:.{nd}f}"


def _pct(x, nd=2, default="N/A"):
    v = fnum(x)
    return default if v is None else f"{v*100:.{nd}f}%"


def _eta_str(s):
    if s is None:
        return "N/A（等待资源/尚无速度）"
    if s <= 0:
        return "已完成"
    h = s / 3600.0
    return f"{h:.2f} h（约 {time.strftime('%H:%M', time.localtime(time.time()+s))}）"


def _format_report(status):
    tasks = status["tasks"]; gpus = status["gpus"]
    L = ["# 【K11-A-FixedLR 实验进展】", "",
         f"北京时间：{fc.now_bjt()}",
         f"累计运行时间：{status['elapsed_h']:.2f} h（{status['elapsed_sec']/60.0:.1f} min）",
         "范围：仅训练与分析；不执行 Dev-300 C1、Val-Seen/Val-Unseen/Test 闭环测试。", ""]
    for a in fc.ALGOS:
        t = tasks[a]
        L += [f"**{fc.LABEL[a]}**",
              f"- 当前状态：{t['status']}（pid={t['pid']}，GPU={t['gpu']}）",
              f"- 当前 Episode：{t['episode']} / 5000（{t['pct']:.2f}%）",
              f"- 当前 Reward M100：{_fmt(t['m100_reward'],5)}；SR M100：{_pct(t['m100_sr'])}；成功任务平均单步时延 M100：{_fmt(t['m100_l_succ_ms'],3)} ms",
              f"- 实际 Actor/Critic 学习率：{t['actor_lr']} / {t['critic_lr']}" +
              (f"；Alpha LR：{t['alpha_lr']}" if a == "sac" else "") + f"（近100条异常Episode数={t['lr_window_bad_episodes']}）"]
        if a == "sac":
            L.append(f"- 当前温度系数 alpha：{_fmt(t['alpha'],6)}；entropy={_fmt(t['entropy'],4)}；target_entropy={_fmt(t['target_entropy'],4)}；target_entropy_coef=0.5")
        if a in ("ddpg", "td3"):
            L.append(f"- epsilon：{_fmt(t['epsilon'],4)}")
        L += [f"- 训练速度：{_fmt(t['episodes_per_min'],2)} Episode/min" if t['episodes_per_min'] else "- 训练速度：N/A（尚未开始/尚未产生日志）",
              f"- 预计剩余时间：{_eta_str(t['eta_sec'])}",
              f"- 预计完成时间：{_eta_str(t['eta_sec']) if t['eta_sec'] is not None else 'N/A（排队等待资源）'}", ""]
    L += ["**GPU 使用情况**"]
    for g in gpus:
        L.append(f"- GPU{g['index']} {g['name']}：util={g['util_pct']:.0f}% mem={g['mem_used_mib']:.0f}/{g['mem_total_mib']:.0f} MiB free={g['mem_free_mib']:.0f} MiB；"
                 f"本次实验={g['fixedlr_mib']:.0f} MiB PID={g['fixedlr_pids']}；已有PPO={g['ppo_mib']:.0f} MiB PID={g['ppo_pids']}；其他用户={g['other_mib']:.0f} MiB；"
                 f"具备启动等待任务资源(>= {status['required_free_mib']:.0f}MiB)={g['can_start_waiting']}")
    L += ["", "**实验调度情况**",
          f"- 正在训练：{status['running'] or '无'}",
          f"- 等待资源：{status['waiting'] or '无'}",
          f"- 已完成：{status['done'] or '无'}",
          f"- 异常：{status['errors'] or '无'}",
          "- 自动恢复：见 ops/watchdog 日志及 RECOVERY_LOG.md；未干预 PPO 或其他用户进程。",
          "", "**预计全部完成时间**",
          "- 已运行任务按实际速度动态估计；尚未启动任务按现有平均速度估算，等待 GPU 释放存在不确定性。"]
    if status["all_done"]:
        L.append("- 三组训练全部完成，进入结果分析/绘图/报告/推送收尾。")
    else:
        rem = []
        for a in fc.ALGOS:
            t = tasks[a]
            if not t["done"]:
                if t["eta_sec"] is not None:
                    rem.append(f"{a}: {_eta_str(t['eta_sec'])}")
                else:
                    rem.append(f"{a}: 待启动/等待资源（尚无可靠ETA）")
        L.append("- 各算法：" + "；".join(rem))
        if status["avg_rate_ep_min"]:
            unstarted = sum(1 for a in fc.ALGOS if tasks[a]["episode"] == 0)
            L.append(f"- 当前观测平均速度 {status['avg_rate_ep_min']:.2f} Episode/min；等待中算法数={unstarted}，若资源释放后将并行推进。")
    L += ["", "注：以上均为真实进程/日志/GPU 扫描值；未启动任务不编造训练速度与 ETA。"]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--trigger", default="manual")
    args = ap.parse_args()
    st, text = build_status(report_text=args.report, trigger=args.trigger)
    if args.report:
        print(text)
    else:
        print(json.dumps({"ok": True, "running": st["running"], "waiting": st["waiting"],
                          "done": st["done"], "all_done": st["all_done"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
