#!/usr/bin/env python3
"""One-shot Stage 14 event/timer monitor.

Exits after writing a report when
  * a new epoch appears in any model's training_history.jsonl,
  * a model finishes training + 2498-task eval,
  * a new incident appears, or
  * 30 minutes have passed since the last report.

Cron runs this every 2 minutes; the report is written to
/data/citynav_mec/logs/monitor/latest.md and reports.jsonl.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/"
            "14_mec_expert_retraining/retrain_2026_12")
PY = "/home/zhangty/envs/citynav-mec/bin/python"
MON = Path("/data/citynav_mec/logs/monitor")
STATE = MON / "state.json"
LATEST = MON / "latest.md"
REPORTS = MON / "reports.jsonl"
PENDING = MON / "pending.json"
LOCK = MON / ".lock"

sys.path.insert(0, str(HERE / "scripts"))
import concise_status as cs  # noqa: E402


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def current_epochs() -> dict[str, list[int]]:
    out = {}
    for key, model in cs.SCHEDULE["models"].items():
        rows = cs.history_rows(model)
        out[key] = sorted({int(r["epoch"]) for r in rows
                           if isinstance(r.get("epoch"), int)})
    return out


def done_keys() -> set[str]:
    return {key for key in cs.SCHEDULE["models"] if cs.is_done(key)}


def load_state() -> dict:
    st = cs.load_json(STATE, None)
    if not isinstance(st, dict):
        st = {
            "created_at": now_iso(),
            "last_report_ts": time.time(),
            "seen_epochs": current_epochs(),
            "done_reported": sorted(done_keys()),
            "active_incidents": [],
        }
    st.setdefault("last_report_ts", time.time())
    st.setdefault("seen_epochs", current_epochs())
    st.setdefault("done_reported", sorted(done_keys()))
    st.setdefault("active_incidents", [])
    return st


def tail(path: Path, lines: int = 80) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except Exception:
        return ""


def incident_scan(st: dict) -> list[tuple[str, str]]:
    incs: list[tuple[str, str]] = []

    for key, sm in cs.scheduler_models().items():
        status = cs.effective_status(key)
        if status in ("failed", "circuit_breaker"):
            err = str(sm.get("error", ""))[:100]
            incs.append((f"failed:{key}:{err}", f"{key} 状态 {status}：{err}"))

    if not cs.READY.exists():
        running = bool(cs.sh(["pgrep", "-u", "zhangty", "-f", "run_data_pipeline[.]sh"]))
        if running:
            st["pipeline_absent_since"] = None
        else:
            since = st.get("pipeline_absent_since") or time.time()
            st["pipeline_absent_since"] = since
            text = tail(cs.LOGS / "data_pipeline.log", 40)
            stopped = ("PIPELINE_STOP" in text or "PIPELINE_EXIT" in text)
            if stopped or time.time() - since >= 180:
                last = next((ln for ln in reversed(text.splitlines()) if ln.strip()), "")
                incs.append(("pipeline-exit", f"数据准备流水线已退出：{last[:160]}"))
    else:
        running = bool(cs.sh(["pgrep", "-u", "zhangty", "-f", "queue_stage14[.]py"]))
        all_done = all(cs.is_done(k) for k in cs.SCHEDULE["models"])
        if running or all_done:
            st["scheduler_absent_since"] = None
        else:
            since = st.get("scheduler_absent_since") or time.time()
            st["scheduler_absent_since"] = since
            try:
                ready_age = time.time() - cs.READY.stat().st_mtime
            except Exception:
                ready_age = 9999
            if ready_age >= 180 and time.time() - since >= 180:
                incs.append(("scheduler-exit", "训练调度器未运行，但仍有模型未完成。"))

    for key in cs.SCHEDULE["models"]:
        if cs.effective_status(key) not in ("training", "evaluating"):
            continue
        for name in cs.HIST_FILES:
            path = cs.LOGS / "stage14" / f"{key}_{name}.log"
            try:
                recent = time.time() - path.stat().st_mtime < 900
            except Exception:
                recent = False
            if recent:
                text = cs.last_launch_segment(path).lower()
                if "out of memory" in text or "cuda error" in text:
                    incs.append((f"oom:{key}:{name}", f"{key} {name} 日志出现显存/CUDA 错误。"))
                    break

    try:
        free_root = cs.shutil.disk_usage("/").free
        free_data = cs.shutil.disk_usage("/data").free
        if free_root < 20 * 1024**3 or free_data < 20 * 1024**3:
            incs.append(("disk-low", f"磁盘空间不足（/ {free_root / 1024**3:.0f}GB，"
                                     f"/data {free_data / 1024**3:.0f}GB）。"))
    except Exception:
        pass
    return incs


def build_report(report_ts: float, kind: str, new: dict[str, list[int]]) -> str:
    argv = [PY, "-I", str(HERE / "scripts/concise_status.py"),
            "--report-ts", str(report_ts), "--kind", kind]
    if new:
        argv += ["--new-epochs", json.dumps(new)]
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=180)
        text = p.stdout.strip()
        if text:
            return text
        err = (p.stderr or "").strip()[-300:]
        return (f"[{datetime.fromtimestamp(report_ts).strftime('%m-%d %H:%M')}] "
                f"Stage 14\n- 状态生成失败：{err or 'empty output'}")
    except Exception as exc:
        return (f"[{datetime.fromtimestamp(report_ts).strftime('%m-%d %H:%M')}] "
                f"Stage 14\n- 状态生成失败：{type(exc).__name__}: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quiet", action="store_true",
                    help="no stdout when there is no report")
    ap.add_argument("--report-interval", type=float, default=1800)
    ap.add_argument("--force-report", action="store_true",
                    help="generate a report now (manual test)")
    args = ap.parse_args()

    MON.mkdir(parents=True, exist_ok=True)
    lock = (MON / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0

    st = load_state()
    cur = current_epochs()
    new = {}
    for key, eps in cur.items():
        old = set(int(x) for x in st.get("seen_epochs", {}).get(key, []))
        diff = sorted(set(eps) - old)
        if diff:
            new[key] = diff
    done = done_keys()
    done_new = sorted(done - set(st.get("done_reported", [])))

    incs = incident_scan(st)
    sigs = [sig for sig, _ in incs]
    new_inc = [item for item in incs
               if item[0] not in set(st.get("active_incidents", []))]
    st["active_incidents"] = sigs

    now_ts = time.time()
    event = None
    if args.force_report:
        event = "manual"
    elif new_inc:
        event = "incident"
    elif new:
        event = "epoch"
    elif done_new:
        event = "done"
    elif now_ts - float(st.get("last_report_ts", 0)) >= args.report_interval:
        event = "timer"

    if event is None:
        st["updated_at"] = now_iso()
        cs.write_json_atomic(STATE, st)
        return 0

    report_ts = now_ts
    report = build_report(report_ts, event, new)
    LATEST.parent.mkdir(parents=True, exist_ok=True)
    LATEST.write_text(report + "\n", encoding="utf-8")
    record = {
        "ts": report_ts,
        "time": datetime.fromtimestamp(report_ts).astimezone().isoformat(timespec="seconds"),
        "kind": event,
        "new_epochs": new,
        "done_new": done_new,
        "incidents": [msg for _, msg in new_inc],
        "active_incidents": sigs,
        "report": report,
    }
    with REPORTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    cs.write_json_atomic(PENDING, record)

    st["seen_epochs"] = cur
    st["done_reported"] = sorted(set(st.get("done_reported", [])) | done)
    st["last_report_ts"] = report_ts
    st["last_kind"] = event
    st["last_report"] = str(LATEST)
    st["updated_at"] = now_iso()
    cs.write_json_atomic(STATE, st)

    if not args.quiet or event != "timer":
        print(report)
    return {"timer": 0, "epoch": 10, "done": 11, "incident": 20,
            "manual": 0}.get(event, 0)


if __name__ == "__main__":
    raise SystemExit(main())
