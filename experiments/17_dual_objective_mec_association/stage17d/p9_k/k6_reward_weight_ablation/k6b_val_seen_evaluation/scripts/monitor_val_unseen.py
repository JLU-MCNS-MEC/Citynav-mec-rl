#!/usr/bin/env python3
from __future__ import annotations
import json, subprocess, time
from pathlib import Path
LOGD = Path("/data/citynav_mec/logs/p9_k6unseen")
STATE = LOGD / "monitor_state.json"
EVAL = Path("/data/citynav_mec/logs/p9_k6ext/eval_state.json")
JOBLOG = Path("/data/citynav_mec/logs/p9_k6ext/eval_runner.log")
TOTAL = 22608


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return ""


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    now = time.time()
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    lines = [f"【K6-B Val-Unseen 闭环评测进展｜{time.strftime('%m-%d %H:%M')}】"]
    # eval progress
    done_rows = 0; complete = 0; running = []
    if EVAL.exists():
        s = json.loads(EVAL.read_text())
        for k, v in s.items():
            if v["split"] != "val_unseen":
                continue
            done_rows += v["done"]
            complete += 1 if v["complete"] else 0
            if v["running"]:
                running.append((v["method"], v["shard"], v["done"], v["expected"]))
    prev = st.get("prev", {})
    rate = None
    if prev and now > prev.get("t", now) + 60:
        rate = (done_rows - prev.get("rows", 0)) / (now - prev["t"])
    elif prev.get("rate"):
        rate = prev["rate"]
    eta = (TOTAL - done_rows) / rate / 60 if rate and rate > 0 else None
    st["prev"] = {"t": now, "rows": done_rows, "rate": rate}
    STATE.write_text(json.dumps(st))
    lines.append(f"Val-Unseen 总任务 {TOTAL}（8方法×2826）；已完成约 {done_rows}/{TOTAL} "
                 f"（{done_rows/TOTAL*100:.1f}%），完整 shard {complete}/16。")
    if rate:
        lines.append(f"实测吞吐约 {rate*60:.0f} 条/分钟；剩余 ETA "
                     f"{'约 %.0f 分钟' % eta if eta else '待测'}。")
    lines.append("当前运行中的评测：" + (", ".join(
        f"{m} s{s} {d}/{e}" for m, s, d, e in running) or "无"))
    # GPU status
    gpus = sh(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
               "--format=csv,noheader"]).splitlines()
    procs = {}
    ps = sh(["ps", "-eo", "args"])
    for line in ps.splitlines():
        if "k6b_eval.py" not in line or "--split val_unseen" not in line:
            continue
        try:
            gpu = int(line.split("--device cuda:")[1].split()[0])
            method = line.split("--method ")[1].split()[0]
            shard = int(line.split("--shard ")[1].split()[0])
            procs.setdefault(gpu, []).append(f"{method} s{shard}")
        except Exception:
            pass
    for g in gpus:
        p = [x.strip() for x in g.split(",")]
        gi = int(p[0])
        lines.append(f"GPU {gi}：显存 {p[1]}/{int(p[1].split()[0])+int(p[2].split()[0])} MiB，"
                     f"利用率 {p[3]}；评测进程：" + ("、".join(procs.get(gi, [])) or "无"))
    oom = 0
    if JOBLOG.exists():
        oom = sum(1 for ln in JOBLOG.read_text().splitlines()
                  if "OOM_SEEN val_unseen" in ln)
    lines.append(f"异常：val_unseen OOM 记录 {oom}；无其他异常则运行正常。")
    if (Path("/data/citynav_mec/logs/p9_k6ext") / "VAL_UNSEEN_DONE").exists():
        lines.append("状态：全部完成。")
    text = "\n".join(lines) + "\n"
    (LOGD / "latest.md").write_text(text)
    with (LOGD / "monitor.log").open("a") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
