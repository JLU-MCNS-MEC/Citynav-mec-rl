#!/usr/bin/env python3
"""P9-I 30-minute progress monitor: Oracle replay/closed shards."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

P9I = Path(__file__).resolve().parents[1]
RUNS = Path("/data/citynav_mec/runs/p9_i")
LOGD = Path("/data/citynav_mec/logs/p9i")
MANIFEST = (P9I.parents[3] / "experiments/06_closed_loop_success_rate"
            "/results/seed42/manifest.json").resolve()
REFS = ("weighted05", "max_quality")
MODES = ("replay", "closed")
NSH = 2
JOB_ORDER = [(r, m) for r in REFS for m in MODES]


def val_tasks():
    m = json.loads(MANIFEST.read_text())
    return [t for t in m["tasks"] if t.get("split") == "val_seen"]


def shard_sizes(tasks):
    return [len(tasks[i::NSH]) for i in range(NSH)]


def read_journal(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def summarize(rows):
    if not rows:
        return None
    ok = [r for r in rows if r.get("success")]
    d = [float(r["d_sum_ms"]) for r in rows if r.get("d_sum_ms") is not None]
    delta = [float(r.get("delta_d_ms", 0.0)) for r in rows]
    sw = [float(r.get("switch_node_rate", 0.0)) for r in rows]
    return {"n": len(rows), "sr": len(ok) / len(rows),
            "d": float(np.mean(d)) if d else None,
            "delta": float(np.mean(delta)),
            "switch": float(np.mean(sw))}


def running_gpus():
    """Map (ref, mode, shard) -> cuda device from live eval_oracle commands."""
    out = {}
    try:
        ps = subprocess.run(["ps", "-eo", "args"], capture_output=True,
                            text=True, timeout=20).stdout
    except Exception:
        return out
    for line in ps.splitlines():
        if "eval_oracle.py" not in line:
            continue
        parts = line.split()
        try:
            dev = parts[parts.index("--device") + 1]
            od = Path(parts[parts.index("--out-dir") + 1])
            ref = od.parent.parent.name
            mode = od.parent.name
            shard = int(od.name.replace("shard", ""))
            out[(ref, mode, shard)] = dev.replace("cuda:", "GPU")
        except Exception:
            continue
    return out


def gpu_status():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=20).stdout.strip().splitlines()
        return out
    except Exception:
        return []


def job_eta(shard_dir, done, expected):
    sp = shard_dir / "summary.json"
    if not sp.exists() or done == 0:
        return None
    try:
        s = json.loads(sp.read_text())
        sec = float(s.get("seconds", 0))
        n = int(s.get("completed_episodes", 0))
    except Exception:
        return None
    if sec <= 0 or n <= 0:
        return None
    rate = n / sec
    return (expected - done) / rate if rate > 0 else None


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    tasks = val_tasks()
    sizes = shard_sizes(tasks)
    lines = [f"[{time.strftime('%m-%d %H:%M')}] P9-I Action-Consistent Oracle",
             "",
             "| 实验 | GPU | 完成任务 | SR | 累积E2E | 时延节约 | 节点替换率 | ETA | 状态 |",
             "|---|---|---:|---:|---:|---:|---:|---|---|"]
    running = running_gpus()
    jobs = []
    for ref in REFS:
        for mode in MODES:
            for shard in range(NSH):
                d = RUNS / ref / mode / f"shard{shard}"
                rows = read_journal(d / "journal.jsonl")
                done = len(rows)
                exp = sizes[shard]
                st = summarize(rows)
                marker = (d / "DONE").exists()
                eta = job_eta(d, done, exp)
                if marker:
                    status = "已完成"
                elif done > 0:
                    status = "运行中"
                else:
                    status = "排队"
                gpu = running.get((ref, mode, shard), "-")
                jobs.append({"ref": ref, "mode": mode, "shard": shard,
                             "done": done, "expected": exp, "status": status,
                             "eta": eta, "summary": st, "gpu": gpu})
                fmt = lambda v, f: "-" if v is None else f.format(v)
                lines.append(
                    f"| {ref}-{mode}-s{shard} | {gpu} | {done}/{exp} | "
                    f"{fmt(st['sr'] if st else None, '{:.1%}')} | "
                    f"{fmt(st['d'] if st else None, '{:.0f}ms')} | "
                    f"{fmt(st['delta'] if st else None, '{:.0f}ms')} | "
                    f"{fmt(st['switch'] if st else None, '{:.1%}')} | "
                    f"{'-' if eta is None else f'{eta/3600:.1f}h'} | {status} |")
    # combined lines per ref/mode
    for ref in REFS:
        for mode in MODES:
            js = [j for j in jobs if j["ref"] == ref and j["mode"] == mode]
            done = sum(j["done"] for j in js)
            exp = sum(j["expected"] for j in js)
            act = [j["summary"] for j in js if j["summary"]]
            n = sum(x["n"] for x in act) if act else 0
            if not n:
                continue
            sr = sum(x["sr"] * x["n"] for x in act) / n
            dl = sum(x["delta"] * x["n"] for x in act) / n
            sw = sum(x["switch"] * x["n"] for x in act) / n
            lines.append(f"| **{ref}-{mode} 合计** | - | {done}/{exp} | "
                         f"{sr:.1%} | - | {dl:.0f}ms | {sw:.1%} | - | - |")
            # 500-episode milestone reports (closed-loop counts)
            try:
                stp = LOGD / "milestones.json"
                ms = json.loads(stp.read_text()) if stp.exists() else {}
                key = f"{ref}|{mode}"
                rec = ms.setdefault(key, [])
                for m in (500, 1000, 1500, 2000, 2498):
                    if done >= m and m not in rec:
                        rec.append(m)
                        block = (f"[{time.strftime('%m-%d %H:%M')}] "
                                 f"{ref}-{mode} {m} episodes: "
                                 f"SR={sr:.1%} delta={dl:.0f}ms "
                                 f"switch={sw:.1%}")
                        with (LOGD / "milestones.log").open("a") as mf:
                            mf.write(block + "\n")
                stp.write_text(json.dumps(ms, indent=1))
            except Exception:
                pass
    lines.append("")
    lines.append("- 当前指标为已完成任务的阶段性结果，未完成任务不计入。")
    for g in gpu_status():
        lines.append(f"- GPU {g}")
    text = "\n".join(lines) + "\n"
    (LOGD / "latest.md").write_text(text)
    with (LOGD / "monitor.log").open("a") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
