#!/usr/bin/env python3
"""P9-K5 30-minute monitor: five algorithms, GPU, anomalies, ETA."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

RUNS = Path("/data/citynav_mec/runs/p9_k/k5/k5")
LOGD = Path("/data/citynav_mec/logs/p9_k5")
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
STATE = LOGD / "monitor_state.json"


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=20).stdout
    except Exception:
        return ""


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    now = time.time()
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    ps = sh(["ps", "-eo", "pid,etime,args"])
    rows = []
    for a in ALGOS:
        p = RUNS / a / "history.jsonl"
        hist = ([json.loads(x) for x in p.read_text().splitlines() if x.strip()]
                if p.exists() else [])
        if not hist:
            rows.append((a, 0, None, None, None, 0.0, None, "启动中"))
            continue
        ep = hist[-1]["episode"]
        last = hist[-100:]
        sr = sum(1 for r in last if r.get("success")) / len(last)
        rew = sum(r.get("reward", 0) for r in last) / len(last)
        d = sum(r.get("d_sum_ms", 0) for r in last) / len(last)
        mu = hist[-1].get("mu_sr_end", 0.0)
        rate = None
        prev = st.get(a)
        if prev and ep > prev.get("ep", 0):
            rate = (ep - prev["ep"]) / max(now - prev.get("t", now), 1)
        elif prev is None:
            rate = None
        st[a] = {"ep": ep, "t": now}
        eta = (6000 - ep) / rate / 60 if rate else None
        pid = None
        for line in ps.splitlines():
            if "train_p9k5.py" in line and f"--algorithm {a} " in line:
                pid = int(line.split()[0]); break
        done = (RUNS / a / "DONE").exists()
        stat = "已完成" if done else ("运行" if pid else "中断")
        rows.append((a, ep, sr, rew, d, mu, eta, stat))
    lines = [f"[{time.strftime('%m-%d %H:%M')}] P9-K5", "",
             "| 算法 | Episode/6000 | SR(100) | Reward(100) | d_sum(100) | mu | ETA | 状态 |",
             "|---|---:|---:|---:|---:|---:|---|---|"]
    for a, ep, sr, rew, d, mu, eta, stat in rows:
        f = lambda v, fmt: "-" if v is None else fmt.format(v)  # noqa: E731
        lines.append(f"| {a} | {ep}/6000 | {f(sr, '{:.1%}')} | "
                     f"{f(rew, '{:.4f}')} | {f(d, '{:.0f}')} ms | "
                     f"{f(mu, '{:.3f}')} | "
                     f"{'-' if eta is None else f'{eta:.0f} min'} | {stat} |")
    lines.append("")
    for g in sh(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,"
                 "utilization.gpu", "--format=csv,noheader"]).splitlines():
        lines.append(f"- GPU {g}")
    text = "\n".join(lines) + "\n"
    (LOGD / "latest.md").write_text(text)
    with (LOGD / "monitor.log").open("a") as f:
        f.write(text + "\n")
    STATE.write_text(json.dumps(st))
    print(text)


if __name__ == "__main__":
    main()
