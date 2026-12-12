#!/usr/bin/env python3
"""P9-K 30-minute monitor for K1/K2 training and K3 evaluation."""
from __future__ import annotations

import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = Path("/data/citynav_mec/runs/p9_k")
LOGD = Path("/data/citynav_mec/logs/p9k")
STATE = LOGD / "monitor_state.json"
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
GROUPS = ("k1", "k2")


def load(p):
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def ma(rows, key, n=100):
    v = [r.get(key) for r in rows[-n:] if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def running(out):
    try:
        ps = subprocess.run(["ps", "-eo", "args"], capture_output=True,
                            text=True, timeout=20).stdout
        return any("train_p9k.py" in line and f"--out {out}" in line
                   for line in ps.splitlines())
    except Exception:
        return False


def gpu_lines():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=20).stdout.splitlines()
    except Exception:
        return []


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    now = time.time()
    lines = [f"[{time.strftime('%m-%d %H:%M')}] P9-K", "",
             "| 组/算法 | GPU | Episode | SR MA100 | E2E MA100 | g_base MA100 | mu_sr | 约束 | ETA | 状态 |",
             "|---|---|---:|---:|---:|---:|---:|---|---|---|"]
    any_run = False
    for group in GROUPS:
        for algo in ALGOS:
            out = RUNS / group / algo
            hist = out / "history.jsonl"
            rows = load(hist)
            if not rows and not (out / "DONE").exists():
                lines.append(f"| {group}/{algo} | ? | 0/6000 | - | - | - | - | - | - | 排队 |")
                continue
            ep = rows[-1]["episode"] if rows else 0
            sr = ma(rows, "success")
            e2e = ma(rows, "d_sum_ms")
            gb = ma(rows, "g_base")
            mu = rows[-1].get("mu_sr_end") if rows else None
            ok = "满足" if (sr is not None and sr >= 0.5) else "违反"
            key = f"{group}/{algo}"
            prev = st.get(key)
            rate = None
            if prev and ep > prev.get("ep", 0):
                rate = (ep - prev["ep"]) / max(now - prev.get("t", now), 1)
            st[key] = {"ep": ep, "t": now}
            eta = (6000 - ep) / rate if rate else None
            done = (out / "DONE").exists()
            status = "已完成" if done else ("运行中" if running(out) else "中断/排队")
            any_run |= not done
            gpu = next((l.split("--device cuda:")[1].split()[0] for l in
                        subprocess.run(["ps", "-eo", "args"], capture_output=True,
                                       text=True).stdout.splitlines()
                        if "train_p9k.py" in l and f"--out {out}" in l
                        and "--device cuda:" in l), "?")
            fmt = lambda v, f: "-" if v is None else f.format(v)
            lines.append(
                f"| {key} | GPU{gpu} | {ep}/6000 | {fmt(sr, '{:.1%}')} | "
                f"{fmt(e2e, '{:.0f}ms')} | {fmt(gb, '{:.3f}')} | "
                f"{fmt(mu, '{:.4f}')} | {ok if sr is not None else '-'} | "
                f"{'-' if eta is None else f'{eta/3600:.1f}h'} | {status} |")
    lines.append("")
    for g in gpu_lines():
        lines.append(f"- GPU {g}")
    text = "\n".join(lines) + "\n"
    (LOGD / "latest.md").write_text(text)
    with (LOGD / "monitor.log").open("a") as f:
        f.write(text + "\n")
    STATE.write_text(json.dumps(st))
    print(text)


if __name__ == "__main__":
    main()
