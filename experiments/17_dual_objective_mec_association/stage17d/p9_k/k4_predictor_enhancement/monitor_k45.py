#!/usr/bin/env python3
"""P9-K4/K5 30-minute monitor: GPU usage, K4-A progress, anomalies, ETA."""
from __future__ import annotations

import glob
import json
import subprocess
import time
from pathlib import Path

K4 = Path("/data/citynav_mec/runs/p9_k/k4")
DATAK = K4 / "dataset_k"
DATAR2 = K4 / "dataset_r2"
LOGD = Path("/data/citynav_mec/logs/p9_k4")
ABL = Path(__file__).resolve().parent / "data_ablation"
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
R2_EXPECT = {0: 501, 1: 501, 2: 498}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=20).stdout
    except Exception:
        return ""


def etime_seconds(s):
    try:
        parts = s.strip().split(":")
        parts = [float(p) for p in parts]
    except Exception:
        return 0.0
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def procs():
    out = {}
    ps = sh(["ps", "-eo", "pid,etime,args"])
    for line in ps.splitlines():
        if "collect_k2_states.py" not in line:
            continue
        algo = None
        for a in ALGOS:
            if f"--algorithm {a}" in line:
                algo = a
        if not algo:
            continue
        parts = line.split()
        out[algo] = {"pid": int(parts[0]), "etime": etime_seconds(parts[1])}
    return out


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    now = time.time()
    pr = procs()
    rows = []
    for a in ALGOS:
        d = DATAK / a / "shard0"
        n = len(list(d.glob("task_*.npz"))) if d.exists() else 0
        p = pr.get(a)
        rate = n / max(p["etime"], 1) if p and p["etime"] > 60 else None
        remain = 300 - n
        eta = remain / rate if rate and rate > 0 else None
        rows.append((a, n, rate, eta, "运行" if p else "未运行/已完成"))
    lines = [f"[{time.strftime('%m-%d %H:%M')}] P9-K4/K5", "",
             "| GPU | 显存 用/闲 | 利用率 | 我们的任务 |",
             "|---|---|---|---|"]
    gpu = sh(["nvidia-smi",
              "--query-gpu=index,memory.used,memory.free,utilization.gpu",
              "--format=csv,noheader"]).splitlines()
    apps = sh(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
               "--format=csv,noheader"]).splitlines()
    pid_algo = {v["pid"]: k for k, v in pr.items()}
    gpu_map = {}
    for line in apps:
        try:
            pid = int(line.split(",")[0])
        except Exception:
            continue
        if pid in pid_algo:
            # map pid to gpu via nvidia-smi? use train logs' device instead
            pass
    for a, p in pr.items():
        try:
            cmd = Path(f"/proc/{p['pid']}/cmdline").read_bytes().decode(
                "utf-8", "ignore").replace("\x00", " ")
            dev = cmd.split("--device ")[1].split()[0]
            gpu_map.setdefault(dev, []).append(a.upper())
        except Exception:
            pass
    for line in sh(["ps", "-eo", "pid,etime,args"]).splitlines():
        if "gen_dataset_r2.py" not in line:
            continue
        try:
            dev = line.split("--device ")[1].split()[0]
            shard = line.split("--shard ")[1].split()[0]
            gpu_map.setdefault(dev, []).append(f"R2-S{shard}")
        except Exception:
            pass
    for line in sh(["ps", "-eo", "pid,etime,args"]).splitlines():
        if "train_predictor.py" not in line:
            continue
        try:
            dev = line.split("--device ")[1].split()[0]
            name = line.split("--out-dir ")[1].split()[0].rstrip("/").split(
                "/")[-1]
            gpu_map.setdefault(dev, []).append(name)
        except Exception:
            pass
    for g in gpu:
        parts = [x.strip() for x in g.split(",")]
        idx = parts[0]
        ours = "+".join(gpu_map.get(f"cuda:{idx}", [])) or "—"
        util = parts[3].replace("%", "").strip()
        lines.append(f"| {idx} | {parts[1]} / {parts[2]} | {util}% | {ours} |")
    lines += ["", "| K4-A | 已完成任务 | 速率 | ETA | 状态 |",
              "|---|---:|---:|---|---|"]
    for a, n, rate, eta, st in rows:
        lines.append(f"| {a} | {n}/300 | "
                     f"{'-' if rate is None else f'{rate:.2f}/s'} | "
                     f"{'-' if eta is None else f'{eta/60:.0f} min'} | {st} |")
    r2 = []
    psout = sh(["ps", "-eo", "pid,etime,args"])
    for i in range(3):
        n = len(glob.glob(str(DATAR2 / f"shard{i}" / "*" / "task_*.npz")))
        et = None
        for line in psout.splitlines():
            if "gen_dataset_r2.py" in line and f"--shard {i}" in line:
                et = etime_seconds(line.split()[1])
        rate = n / et if et and et > 60 else None
        eta = (R2_EXPECT[i] - n) / rate if rate and rate > 0 else None
        r2.append((i, n, rate, eta))
    lines += ["", "| K4-B R2 | Episode | 速率 | ETA |",
              "|---|---:|---:|---|"]
    for i, n, rate, eta in r2:
        lines.append(f"| shard{i} | {n}/{R2_EXPECT[i]} | "
                     f"{'-' if rate is None else f'{rate:.2f}/s'} | "
                     f"{'-' if eta is None else f'{eta/60:.0f} min'} |")
    lines += ["", "| K4-B/C 训练 | Epoch | 当前指标 | Best | 状态 |",
              "|---|---:|---:|---:|---|"]
    psargs = sh(["ps", "-eo", "args"])
    for name in ("B0_action_M", "B0_agree_M", "B1_action_M", "B1_agree_M", "M1_action", "M1_agree", "M2_action", "M2_agree"):
        h = ABL / name / "history.jsonl"
        rr = ([json.loads(x) for x in h.read_text().splitlines()]
              if h.exists() else [])
        ep = rr[-1]["epoch"] if rr else 0
        met = rr[-1].get("metric") if rr else None
        best = max((r.get("metric", 0) for r in rr), default=None)
        run = f"--out-dir {ABL / name}" in psargs
        st = "运行" if run else ("完成" if rr else "未启动")
        f2 = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
        lines.append(f"| {name} | {ep}/30 | {f2(met)} | {f2(best)} | {st} |")
    done = sum(1 for r in rows if r[1] >= 300)
    r2done = sum(1 for _, n, _, _ in r2 if n >= 495)
    lines += ["", f"- K4-A 完成 {done}/5；数据目录 `{DATAK}`",
              f"- K4-B R2 分片完成 {r2done}/3；数据目录 `{DATAR2}`",
              f"- 时间 {time.strftime('%H:%M:%S')}"]
    text = "\n".join(lines) + "\n"
    (LOGD / "latest.md").write_text(text)
    with (LOGD / "monitor.log").open("a") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
