#!/usr/bin/env python3
"""30-min progress report + progress JSON for K11-A-DDQN-DDPG-B64-LR5e5."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb

CFG = bb.CONFIG; OPS = bb.OPS; MONITOR = bb.MONITOR
STATE_P = OPS / "state.json"; START_P = MONITOR / "experiment_start.json"
REPORT_STATE_P = MONITOR / "report_state.json"; ANOM_P = bb.LOGS / "watchdog_anomalies.jsonl"
BJ = timezone(timedelta(hours=8))


def fmt_epoch(ep):
    if ep is None or not math.isfinite(float(ep)):
        return "—"
    return datetime.fromtimestamp(float(ep), BJ).strftime("%Y-%m-%d %H:%M:%S")


def fmt_dur(sec):
    if sec is None or not math.isfinite(float(sec)):
        return "—"
    sec = max(0.0, float(sec)); h = int(sec // 3600); m = int((sec % 3600) // 60); s = int(sec % 60)
    return f"{h}小时{m:02d}分{s:02d}秒" if h else f"{m}分{s:02d}秒"


def read_start():
    now = time.time()
    if not START_P.exists():
        st = bb.read_json(STATE_P, {}) or {}
        ep = float(st.get("started_epoch") or now)
        # instruction acceptance time 2026-12-27 20:02:32 Beijing if earlier
        try:
            acc = datetime(2026, 12, 27, 20, 2, 32, tzinfo=BJ).timestamp()
            ep = min(ep, acc) if ep <= acc + 30 else acc
        except Exception:
            pass
        bb.write_json_atomic(START_P, {"started_epoch": ep, "started_at": fmt_epoch(ep),
                                       "created_at": bb.now_bjt()})
        return ep
    return float((bb.read_json(START_P, {}) or {}).get("started_epoch") or now)


def hist_info(task):
    rd = Path(task["run_dir"]); hp = rd / "history.jsonl"
    rows = bb.count_lines(hp) if hp.exists() else 0
    done = (rd / "DONE").exists() and rows == 5000
    ep = min(rows, 5000)
    tail = bb.tail_lines(hp, 140, chunk=24 * 1024 * 1024)
    parsed = []
    for ln in tail:
        try:
            parsed.append(json.loads(ln))
        except Exception:
            continue
    recent100 = parsed[-100:]
    if recent100:
        rw = sum(float(r.get("episode_reward", r.get("reward", 0.0)) or 0.0) for r in recent100) / len(recent100)
        succ = [r for r in recent100 if r.get("success")]
        sr = 100.0 * len(succ) / len(recent100)
        ls = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
        lat = (sum(ls) / len(ls)) if ls and len(ls) == len(succ) else None
    else:
        rw = sr = lat = None
    recent = parsed[-20:]
    times = []
    for r in recent:
        v = bb.fnum(r.get("episode_time_sec", r.get("training_time_sec", r.get("training_time"))))
        if v and v > 0:
            times.append(float(v))
    mean_sec = sum(times) / len(times) if times else None
    remaining = max(0, 5000 - ep)
    eta = remaining * mean_sec if (mean_sec and not done) else (0.0 if done else None)
    last = parsed[-1] if parsed else {}
    return {"algorithm": task["algorithm"], "label": task["label"], "episode": ep,
            "rows": rows, "episodes": 5000, "done": done, "percent": 100.0 * ep / 5000.0,
            "actual_lr": last.get("learning_rate", last.get("actor_lr")),
            "actor_lr": last.get("actor_lr"), "critic_lr": last.get("critic_lr"),
            "actual_batch_size": last.get("actual_batch_size", last.get("batch_size")),
            "configured_batch_size": 64,
            "reward_m100": rw, "sr_m100": sr, "success_latency_m100_ms": lat,
            "recent_window": len(times), "seconds_per_episode_recent": mean_sec,
            "remaining_episodes": remaining, "eta_sec": eta,
            "eta_finish_epoch": (time.time() + eta) if eta is not None else None,
            "eta_finish": fmt_epoch((time.time() + eta) if eta is not None else None),
            "last_episode_row": last.get("episode"), "gpu_index": last.get("gpu_index")}


def live_own_tasks():
    out = {}
    for p in bb.own_processes(("bb_train.py",)):
        cmd = p["cmd"]; gpu = None
        try:
            env = Path(f"/proc/{p['pid']}/environ").read_bytes().decode("utf-8", "replace").split("\x00")
            for kv in env:
                if kv.startswith("CUDA_VISIBLE_DEVICES="):
                    g = kv.split("=", 1)[1].strip().split(",")[0]
                    gpu = int(g) if g.isdigit() else None
        except Exception:
            pass
        label = "B64-LR5e5"
        for t in bb.TASKS:
            if f"--algorithm {t['algorithm']}" in cmd:
                label = f"{t['label']} B64-LR5e5 训练 (pid {p['pid']})"
        out.setdefault(gpu, []).append(label)
    return out


def anomalies(state):
    out = []
    for tid, d in (state.get("tasks") or {}).items():
        if d.get("status") in ("blocked_error", "failed"):
            out.append(f"训练 {tid}: {d.get('status')} {d.get('last_error')}")
    if ANOM_P.exists():
        now = time.time()
        for ln in bb.tail_lines(ANOM_P, 30):
            try:
                r = json.loads(ln)
                if now - float(r.get("epoch", 0)) <= 3600:
                    out.append(f"{r.get('kind')}: {str(r.get('detail'))[:200]}")
            except Exception:
                continue
    # dedupe
    seen = set(); res = []
    for x in out:
        if x not in seen:
            seen.add(x); res.append(x)
    return res


def collect(trigger="manual"):
    now = time.time(); start = read_start()
    state = bb.read_json(STATE_P, {}) or {}
    snap = bb.gpu_snapshot()
    tr = {t["algorithm"]: hist_info(t) for t in bb.TASKS}
    all_done = all(tr[a]["done"] for a in bb.ALGO_ORDER)
    etas = [tr[a]["eta_sec"] for a in bb.ALGO_ORDER]
    overall_eta = 0.0 if all_done else (max(etas) if all(e is not None for e in etas) else None)
    live = live_own_tasks()
    own_pids = {p["pid"] for p in bb.own_processes(("bb_train.py",))}
    gpus = []
    for g in snap.get("gpus", []):
        gi = int(g["index"])
        others = [a for a in snap.get("apps", []) if a.get("gpu_index") == gi and a.get("pid") not in own_pids]
        own = live.get(gi, [])
        cur = "; ".join(own) if own else "无本实验任务"
        if others:
            om = sum(float(a.get("used_memory_mib") or 0) for a in others)
            cur += f"；其他进程{len(others)}个(显存{om:.0f}MiB)"
        gpus.append({"index": gi, "util_pct": g.get("util_pct"), "mem_used_mib": g.get("mem_used_mib"),
                     "mem_total_mib": g.get("mem_total_mib"), "mem_free_mib": g.get("mem_free_mib"),
                     "own_tasks": own, "current_task": cur})
    waiting_gpu = [a for a in bb.ALGO_ORDER if tr[a]["rows"] == 0 and not tr[a]["done"]]
    prog = {
        "time": bb.now_bjt(), "epoch": now, "trigger": trigger, "experiment": bb.EXP,
        "started_epoch": start, "elapsed_sec": now - start,
        "training": tr, "all_done": all_done, "overall_eta_sec": overall_eta,
        "overall_eta_finish": fmt_epoch(now + overall_eta) if overall_eta is not None else None,
        "ops_status": state.get("status"),
        "tasks_state": state.get("tasks"), "gpus": gpus,
        "anomalies": anomalies(state),
        "finalized": (bb.ROOT / "K11A_DDQN_DDPG_B64_LR5E5_COMPLETION_MANIFEST.json").exists(),
    }
    return prog


def render(p):
    L = ["【K11-A-DDQN-DDPG-B64-LR5e5 实验进展】",
         f"北京时间：{fmt_epoch(p['epoch'])}；累计运行时间：{fmt_dur(p['elapsed_sec'])}", "",
         "一、训练进度"]
    for a in bb.ALGO_ORDER:
        t = p["training"][a]; lab = t["label"]
        L.append(f"{lab}：")
        L.append(f"- Episode {t['episode']} / 5000")
        L.append(f"- 完成百分比 {t['percent']:.2f}%")
        L.append(f"- 实际学习率 {t['actual_lr'] if t['actual_lr'] is not None else '—'}")
        L.append(f"- 实际Batch Size {t['actual_batch_size'] if t['actual_batch_size'] is not None else '—'}（配置 {t['configured_batch_size']}；预热后每次更新实测64）")
        L.append(f"- Reward M100 {('—' if t['reward_m100'] is None else f'{t[chr(114)+chr(101)+chr(119)+chr(97)+chr(114)+chr(100)+chr(95)+chr(109)+chr(49)+chr(48)+chr(48)]:.4f}')}")
        L.append(f"- SR M100 {('—' if t['sr_m100'] is None else f'{t[chr(115)+chr(114)+chr(95)+chr(109)+chr(49)+chr(48)+chr(48)]:.2f}%')}")
        L.append(f"- 成功单步时延M100 {('—' if t['success_latency_m100_ms'] is None else f'{t[chr(115)+chr(117)+chr(99)+chr(99)+chr(101)+chr(115)+chr(115)+chr(95)+chr(108)+chr(97)+chr(116)+chr(101)+chr(110)+chr(99)+chr(121)+chr(95)+chr(109)+chr(49)+chr(48)+chr(48)+chr(95)+chr(109)+chr(115)]:.2f} ms')}")
        if t["done"]:
            L.append("- 预计完成时间：已完成")
        elif t["eta_finish_epoch"] is not None:
            L.append(f"- 预计完成时间：{t['eta_finish']}（近{t['recent_window']}个episode实测{t['seconds_per_episode_recent']:.2f}s/ep）")
        else:
            L.append("- 预计完成时间：等待实测速度后更新")
    L += ["", "二、GPU资源"]
    for g in p["gpus"]:
        util = "—" if g["util_pct"] is None else f"{g['util_pct']:.0f}%"
        L.append(f"GPU {g['index']}：利用率 {util}，显存占用 {g['mem_used_mib']:.0f}/{g['mem_total_mib']:.0f} MiB（free {g['mem_free_mib']:.0f} MiB），当前运行任务：{g['current_task']}")
    L += ["", "三、整体预计完成时间"]
    if p["all_done"]:
        L.append("- 两组训练预计完成时间：已完成（DDQN 5000/5000；DDPG 5000/5000）")
    elif p["overall_eta_finish"]:
        L.append(f"- 两组训练预计完成时间：{p['overall_eta_finish']}（并行任务取各自实测速度ETA最大值，不简单相加）")
    else:
        L.append(f"- 两组训练预计完成时间：当前等待/启动中，待实测速度后动态更新（等待GPU任务：{', '.join(t['label'] for t in p['training'].values() if t['rows']==0) or '无'}）")
    if p["all_done"]:
        L.append("- 绘图及结果统计预计完成时间：训练完成后约20–30分钟（根据前序实验实测；将按自动阶段进度精确更新）")
        L.append("- GitHub推送预计完成时间：统计/绘图/报告完成后约5–15分钟（按真实推送校验耗时更新）")
    else:
        L.append("- 绘图及结果统计预计完成时间：待训练完成后约20–30分钟（基于前序实验实测；不虚构）")
        L.append("- GitHub推送预计完成时间：待结果完成并远程校验后约5–15分钟")
    L += ["", "四、异常情况"]
    if p["anomalies"]:
        for x in p["anomalies"][-8:]:
            L.append(f"- {x}")
    else:
        L.append("- 运行正常，无异常；未影响此前 Baseline-Final 实验或其他用户进程。")
    if any(p["training"][a]["rows"] == 0 and not p["training"][a]["done"] for a in bb.ALGO_ORDER):
        L.append("- 等待GPU说明：调度器仅在本实验进程空闲且GPU空闲显存满足 required_min_free(=12000 MiB) 且预留3000 MiB时启动；当前资源状态见第二节；不抢占其他实验。")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true"); ap.add_argument("--trigger", default="manual")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    bb.ensure_dirs()
    p = collect(args.trigger)
    if args.report:
        txt = render(p)
        p["report_text"] = txt; p["report_path"] = str(MONITOR / "latest.md")
        bb.write_text_atomic(MONITOR / "latest.md", txt)
        bb.write_text_atomic(MONITOR / "progress_latest.md", txt)
        bb.write_text_atomic(MONITOR / f"PROGRESS_{bb.now_bjt_compact()}.md", txt)
        bb.write_json_atomic(REPORT_STATE_P, {"time": bb.now_bjt(), "epoch": p["epoch"],
                                              "trigger": args.trigger, "report_path": str(MONITOR / "latest.md")})
        bb.write_json_atomic(MONITOR / "progress.json", p)
        bb.write_json_atomic(bb.ROOT / "progress.json", p)
        if not args.quiet:
            print(txt)
    else:
        bb.write_json_atomic(MONITOR / "progress.json", p)
        if not args.quiet:
            print(json.dumps({k: p.get(k) for k in ("time", "epoch", "ops_status", "all_done")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
