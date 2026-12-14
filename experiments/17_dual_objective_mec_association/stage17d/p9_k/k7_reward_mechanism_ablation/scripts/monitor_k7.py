#!/usr/bin/env python3
"""K7 30-minute concise text monitor (no tables)."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

RUNS = Path("/data/citynav_mec/runs/p9_k/k7")
LOGD = Path("/data/citynav_mec/logs/p9_k7")
STATE = LOGD / "monitor_state.json"
RUNS_META = {
    "A_dqn": ("A", 0.01, 0.99, "dqn", 0), "A_sac": ("A", 0.01, 0.99, "sac", 0),
    "B_dqn": ("B", 0.10, 0.90, "dqn", 1), "B_sac": ("B", 0.10, 0.90, "sac", 1),
    "C_dqn": ("C", 0.20, 0.80, "dqn", 2), "C_sac": ("C", 0.20, 0.80, "sac", 2),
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
    reg = sum(r.get("latency_regret_mean", 0) for r in last) / len(last)
    return {"ep": rows[-1]["episode"], "sr": sr, "rew": rew, "d": d,
            "reg": reg, "mu": rows[-1].get("mu_sr_end", 0.0)}


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    now = time.time()
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    ps = sh(["ps", "-eo", "pid,args"])
    alive = {}
    for line in ps.splitlines():
        if "train_p9k7.py" not in line or "--out " not in line:
            continue
        od = line.split("--out ")[1].split()[0]
        alive[od.rstrip("/").split("/")[-1]] = int(line.split()[0])
    lines = [f"【K7 训练进展｜{time.strftime('%m-%d %H:%M')}】"]
    gpu_lines = {int(x.split(",")[0]): x for x in sh([
        "nvidia-smi", "--query-gpu=index,memory.used,memory.free,"
        "utilization.gpu", "--format=csv,noheader"]).splitlines()}
    etas = []
    for gpu in (0, 1, 2):
        runs = [r for r, m in RUNS_META.items() if m[4] == gpu]
        g = gpu_lines.get(gpu)
        if runs and g:
            p = [x.strip() for x in g.split(",")]
            lines.append(f"GPU {gpu} — K7-{RUNS_META[runs[0]][0]}"
                         f"（机制 {RUNS_META[runs[0]][0]}）：")
            lines.append(f"- GPU：显存 {p[1]}/{int(p[1].split()[0])+int(p[2].split()[0])}"
                         f" MiB，利用率 {p[3]}")
        for r in runs:
            s = stats(r)
            meta = RUNS_META[r]
            if s is None:
                lines.append(f"- {meta[3].upper()}：尚未产生 Episode（{'运行' if r in alive else '启动中'})")
                continue
            prev = st.get(r)
            delta = (s["ep"] - prev["ep"]) if prev else None
            rate = None
            if prev and delta is not None:
                rate = delta / max(now - prev.get("t", now), 1)
            eta = (5000 - s["ep"]) / rate / 60 if rate and rate > 0 else None
            if eta:
                etas.append(eta)
            st[r] = {"ep": s["ep"], "t": now}
            dstr = f"，近30min +{delta}" if delta is not None else ""
            lines.append(
                f"- {meta[3].upper()}：episode {s['ep']}/5000{dstr}；"
                f"Reward {s['rew']:.4f}，SR {s['sr']*100:.1f}%，"
                f"E2E {s['d']:.0f} ms，Regret {s['reg']:.1f} ms；"
                f"mu={s['mu']:.1f}；ETA "
                f"{'待测' if eta is None else f'{eta:.0f} 分钟'}")
    diag = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
                "17_dual_objective_mec_association/stage17d/p9_k/"
                "k6_reward_weight_ablation/diagnostics/journal")
    done_ck = 0
    if diag.exists():
        for f in diag.glob("*/ep*.jsonl"):
            try:
                if sum(1 for _ in f.open()) >= 300:
                    done_ck += 1
            except Exception:
                pass
    lines.append(f"K6 补充诊断：已完成 {done_ck}/24 个 checkpoint 的 Dev-300 "
                 f"冻结策略评测。")
    lines.append("")
    lines.append("整体判断：见各组 SR 与 E2E 变化；若 SR 随时间下降而 E2E 同步下降，"
                 "需警惕快速失败。")
    lines.append("运行状态：" + ("正常" if len(alive) >= 1 else "无训练进程"))
    if etas:
        lines.append(f"全部实验预计完成：约 {max(etas):.0f} 分钟后")
    text = "\n".join(lines) + "\n"
    (LOGD / "latest.md").write_text(text)
    with (LOGD / "monitor.log").open("a") as f:
        f.write(text + "\n")
    STATE.write_text(json.dumps(st))
    print(text)


if __name__ == "__main__":
    main()
