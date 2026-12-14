#!/usr/bin/env python3
"""P9-K6 extension 30-minute concise text monitor (no tables)."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

RUNS = Path("/data/citynav_mec/runs/p9_k/k6_ext")
EVAL_ROOT = Path("/data/citynav_mec/runs/p9_k/k6b_eval")
LOGD = Path("/data/citynav_mec/logs/p9_k6ext")
STATE = LOGD / "monitor_state.json"
META = {
    "D_dqn": ("K6-D-DQN", "0.30/0.70", 0),
    "B_td3": ("K6-B-TD3", "0.10/0.90", 0),
    "E_dqn": ("K6-E-DQN", "0.40/0.60", 1),
    "B_ddpg": ("K6-B-DDPG", "0.10/0.90", 1),
    "F_dqn": ("K6-F-DQN", "0.50/0.50", 2),
    "B_ppo": ("K6-B-PPO", "0.10/0.90", 2),
}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=20).stdout
    except Exception:
        return ""


def stats(run):
    p = RUNS / run / "history.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if not rows:
        return None
    last = rows[-100:]
    sr = sum(1 for r in last if r.get("success")) / len(last)
    rew = sum(r.get("reward", 0) for r in last) / len(last)
    d = sum(r.get("d_sum_ms", 0) for r in last) / len(last)
    reg = [r.get("latency_regret_mean") for r in last
           if r.get("latency_regret_mean") is not None]
    return {"ep": rows[-1]["episode"], "sr": sr, "rew": rew, "d": d,
            "reg": sum(reg) / len(reg) if reg else 0.0}


def eval_progress():
    out = []
    if not EVAL_ROOT.exists():
        return "闭环评测：尚未启动。"
    for split in ("dev300", "val_seen"):
        done = 0
        for f in EVAL_ROOT.glob(f"{split}/*/*/*.jsonl"):
            try:
                n = sum(1 for _ in f.open())
                done += n
            except Exception:
                pass
        out.append(f"{split} 已完成任务数 {done}")
    return "闭环评测：" + "，".join(out) + "。"


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    now = time.time()
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    ps = sh(["ps", "-eo", "pid,args"])
    alive = {}
    for line in ps.splitlines():
        if "train_p9k6.py" not in line or "--out " not in line:
            continue
        try:
            od = line.split("--out ")[1].split()[0]
            if "/runs/p9_k/k6_ext/" in od:
                alive[od.rstrip("/").split("/")[-1]] = int(line.split()[0])
        except Exception:
            pass
    gpu_lines = {int(x.split(",")[0]): x for x in sh([
        "nvidia-smi", "--query-gpu=index,memory.used,memory.free,"
        "utilization.gpu", "--format=csv,noheader"]).splitlines()}
    lines = [f"【K6拓展实验进展｜{time.strftime('%m-%d %H:%M')}】"]
    etas = []
    for gpu in (0, 1, 2):
        runs = [r for r, m in META.items() if m[2] == gpu]
        g = gpu_lines.get(gpu)
        if g:
            p = [x.strip() for x in g.split(",")]
            tot = int(p[1].split()[0]) + int(p[2].split()[0])
            lines.append(f"GPU {gpu}：")
            lines.append(f"显存 {p[1]}/{tot} MiB，利用率 {p[3]}。")
        for r in runs:
            lab, w, _ = META[r]
            s = stats(r)
            done = (RUNS / r / "DONE").exists()
            if s is None:
                lines.append(f"{lab}（{w}）：尚未产生 Episode"
                             f"（{'运行' if r in alive else '启动中'}）。")
                continue
            samples = (st.get(r) or {}).get("samples", [])
            if not samples or samples[-1][0] != now:
                samples.append([now, s["ep"]])
            samples = [x for x in samples if now - x[0] <= 6 * 3600]
            delta = None
            rate = None
            for t0, e0 in samples[:-1]:
                if t0 <= now - 1500:
                    delta = s["ep"] - e0
                    if now > t0:
                        rate = delta / (now - t0)
            # fallback average rate since first sample when no 25-min history yet
            if rate is None and len(samples) >= 2 and samples[0][0] < now:
                delta = s["ep"] - samples[0][1]
                rate = delta / max(now - samples[0][0], 1)
            if rate is not None and rate < 0:
                rate = None
            eta = ((5000 - s["ep"]) / rate / 60
                   if rate and rate > 0 and not done else None)
            if eta is not None:
                etas.append(eta)
            st[r] = {"samples": samples}
            dstr = f"，近30分钟新增 {delta}" if delta is not None and delta >= 0 else ""
            state = "已完成" if done else ("运行" if r in alive else "未运行")
            etastr = "已完成" if done else (
                f"ETA {eta:.0f} 分钟" if eta is not None else "ETA 待测")
            lines.append(
                f"{lab}（{w}）：{s['ep']}/5000{dstr}；Reward {s['rew']:.4f}，"
                f"SR {s['sr']*100:.1f}%，E2E {s['d']:.0f} ms，"
                f"Regret {s['reg']:.1f} ms；{etastr}；{state}。")
    lines.append(eval_progress())
    lines.append("运行状态：" + (f"训练进程 {len(alive)} 个。" if alive else "无训练进程。"))
    if etas:
        lines.append(f"全部训练预计完成：约 {max(etas):.0f} 分钟后（按实测速率滚动）。")
    text = "\n".join(lines) + "\n"
    (LOGD / "latest.md").write_text(text)
    with (LOGD / "monitor.log").open("a") as f:
        f.write(text + "\n")
    STATE.write_text(json.dumps(st))
    print(text)


if __name__ == "__main__":
    main()
