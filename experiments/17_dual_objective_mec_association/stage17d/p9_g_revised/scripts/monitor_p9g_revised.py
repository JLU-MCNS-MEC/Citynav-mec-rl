#!/usr/bin/env python3
"""P9-G revised monitor: concise 30-min status + 500-episode trend reports.

Reads runs/<group>/<algo>/history.jsonl only; never fabricates metrics.
Throughput/ETA come from the delta between consecutive monitor invocations
(20-40 min apart), so the first invocation after launch reports "throughput
not yet measured" instead of inventing an ETA.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9 = HERE.parent
P9_ROOT = P9 / "runs"
GROUPS = ("G1-A", "G1-B", "G1-C", "G1-E", "G1-F", "G2-500", "G2-250")
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
METRICS = ("reward", "success", "d_sum_ms", "latency_regret_mean", "g_ref")


def load_rows(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def ma(rows, col, win=100):
    vals = [r.get(col) for r in rows[-win:] if r.get(col) is not None]
    return float(np.mean(vals)) if vals else None


def ma_window(rows, col, end, win=100):
    seg = rows[max(0, end - win):end]
    vals = [r.get(col) for r in seg if r.get(col) is not None]
    return float(np.mean(vals)) if vals else None


def fmt(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def pct(v):
    return "n/a" if v is None else f"{100.0 * v:.1f}%"


def trend_label(rows, col, span=200, win=100):
    n = len(rows)
    if n < win + 20:
        return "样本不足"
    cur = ma_window(rows, col, n, win)
    prev = ma_window(rows, col, max(0, n - span), win)
    if cur is None or prev is None:
        return "样本不足"
    d = cur - prev
    scale = abs(prev) + 1e-9
    rel = d / scale
    if rel > 0.05:
        return "明显提升"
    if rel > 0.01:
        return "小幅提升"
    if rel < -0.05:
        return "持续退化"
    if rel < -0.01:
        return "小幅退化"
    return "波动无明显趋势"


def gpu_map():
    """pid -> gpu index, from nvidia-smi compute apps."""
    import subprocess
    out = {}
    try:
        txt = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
             "--format=csv,noheader"], text=True)
        gtxt = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True)
        uuid2idx = {u.strip(): i for i, u in
                    (l.split(",") for l in gtxt.splitlines())}
        for line in txt.splitlines():
            u, pid = [x.strip() for x in line.split(",")]
            out[int(pid)] = uuid2idx.get(u, -1)
    except Exception:
        pass
    return out


def run_proc_pid(out: Path):
    import subprocess
    try:
        txt = subprocess.check_output(["pgrep", "-af", "train_p9g_revised.py"],
                                      text=True)
    except subprocess.CalledProcessError:
        return None
    for line in txt.splitlines():
        if str(out) in line:
            try:
                return int(line.split()[0])
            except ValueError:
                pass
    return None


def status_of(out: Path, target=4000):
    pid = run_proc_pid(out)
    if pid:
        return "训练中"
    done = out / "DONE.json"
    if done.exists():
        try:
            ep = int(json.loads(done.read_text()).get("episode", 0))
        except Exception:
            ep = target
        return "已完成" if ep >= target else "待续训"
    if (out / "FAILED.json").exists():
        return "失败"
    if run_proc_pid(out):
        return "训练中"
    if (out / "smoke").exists():
        return "待启动"
    return "未启动"


def milestone_report(rows, out_dir, state, key):
    """Write a 500-episode trend snapshot when a new multiple is reached."""
    n = len(rows)
    m = (n // 500) * 500
    if m == 0 or m <= state.get("last_milestone", {}).get(key, 0):
        return None
    state.setdefault("last_milestone", {})[key] = m
    # trend over the last 500 episodes
    cur = ma_window(rows, "reward", n, 100)
    r_prev = ma_window(rows, "d_sum_ms", n - 500 + 100, 100) if n >= 600 else None
    s_cur = ma(rows, "success")
    s_prev = ma_window(rows, "success", n - 400, 100) if n >= 500 else None
    d_cur = ma(rows, "d_sum_ms")
    d_prev = ma_window(rows, "d_sum_ms", n - 400, 100) if n >= 500 else None
    rg_cur = ma(rows, "latency_regret_mean")
    rg_prev = ma_window(rows, "latency_regret_mean", n - 400, 100) if n >= 500 else None
    block = (f"### {key} @ {m} episodes\n"
             f"- reward MA100 {fmt(cur)}；SR MA100 {pct(s_cur)}"
             f"（前段 {pct(s_prev)}）；E2E MA100 {fmt(d_cur,1)} ms"
             f"（前段 {fmt(d_prev,1)}）；Regret MA100 {fmt(rg_cur,2)} ms\n")
    p = out_dir / "trend_500ep.md"
    with p.open("a") as f:
        f.write(block)
    return block


def gpu_lines():
    import subprocess
    out = []
    try:
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader"], text=True)
        for line in q.splitlines():
            i, used, free, util = [x.strip() for x in line.split(",")]
            out.append(f"- GPU{i}：已用 {used} / 空闲 {free} / 利用率 {util}")
    except Exception as e:
        out.append(f"- GPU query failed: {e}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(P9_ROOT))
    ap.add_argument("--logs", default="/data/citynav_mec/logs/p9g")
    ap.add_argument("--state", default=str(P9_ROOT / "monitor_state.json"))
    args = ap.parse_args()
    runs = Path(args.runs)
    logs = Path(args.logs); logs.mkdir(parents=True, exist_ok=True)
    state_path = Path(args.state)
    try:
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
    except Exception:
        state = {}
    now = time.time()
    gmap = gpu_map()
    lines = [f"[{time.strftime('%m-%d %H:%M')}] P9-G revised"]
    table = ["| 实验 | GPU | 当前Episode | 最近趋势 | 预计完成 | 状态 |",
             "|---|---|---:|---|---|---|"]
    notes = []
    for g in GROUPS:
        for a in ALGOS:
            key = f"{g}/{a}"
            out = runs / g / a
            rows = load_rows(out / "history.jsonl")
            n = len(rows)
            pid = run_proc_pid(out)
            gpu = gmap.get(pid, "?") if pid else "?"
            target = 6000 if g in ("G1-E", "G1-F", "G2-500", "G2-250") else 4000
            st = status_of(out, target)
            # throughput from previous snapshot
            prev = state.get("snapshot", {}).get(key)
            rate = None
            if prev and now > prev.get("time", now):
                dn = n - int(prev.get("episode", 0))
                dt = (now - float(prev["time"])) / 60.0
                if dn > 0 and dt > 0:
                    rate = dn / dt
            eta = None
            if rate and rate > 0:
                eta = (target - n) / rate
            if n >= target:
                eta = 0.0
            trend = trend_label(rows, "reward", span=200, win=100)
            sr_now = ma(rows, "success")
            d_now = ma(rows, "d_sum_ms")
            rg_now = ma(rows, "latency_regret_mean")
            eta_s = "已完成" if st == "已完成" else (
                "吞吐未稳定" if eta is None else f"{eta/60:.1f} h")
            table.append(f"| {g}-{a.upper()} | {gpu} | {n}/{target} | {trend} | {eta_s} | {st} |")
            if n:
                notes.append(f"- {g}-{a.upper()}：SR(MA100) {pct(sr_now)}，"
                             f"E2E(MA100) {fmt(d_now,1)} ms，Regret(MA100) {fmt(rg_now,2)} ms。")
            block = milestone_report(rows, out, state, key)
            if block:
                lines.append(block)
    state["snapshot"] = {f"{g}/{a}": {"time": now,
                         "episode": len(load_rows(runs / g / a / "history.jsonl"))}
                         for g in GROUPS for a in ALGOS}
    state_path.write_text(json.dumps(state, indent=2))
    text = "\n".join(lines + [""] + table + [""] + notes + [""] + gpu_lines()) + "\n"
    (logs / "latest.md").write_text(text)
    with (logs / "monitor.log").open("a") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
