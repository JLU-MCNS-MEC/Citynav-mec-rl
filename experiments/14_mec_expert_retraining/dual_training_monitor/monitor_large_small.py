#!/usr/bin/env python3
"""Stage 14 dual monitor: Large-R4 + Small-R3 (read-only, independent daemon).

Refreshes the on-disk report every 30 minutes and immediately when either
model completes an epoch.  It never imports torch, never touches CUDA, and
never starts or stops a trainer; it only reads logs/histories and shells out
to nvidia-smi / pgrep / df.

Outputs (this directory):
  PROGRESS_REPORT.md      human-readable report
  progress.json           structured snapshot
  monitor_history.jsonl   one line per 30-min tick and per epoch event
  gpu_utilization.jsonl   one line every poll (30 s)

The server-side report is authoritative only on disk.  This process has no
notification channel and does not claim to have sent anything to the user.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parents[1]

LARGE = EXP / "large_r4_lr_continuation"
LARGE_HIST = LARGE / "runs/large/seed42/training_history.jsonl"
LARGE_PROG = LARGE / "runs/large/seed42/train_progress.json"
LARGE_LOG = LARGE / "train_resume.log"

SMALL = EXP / "small_r3_original_architecture"
SMALL_HIST = SMALL / "results/Small-R3/training_history.jsonl"
SMALL_PROG = SMALL / "results/Small-R3/train_progress.json"
SMALL_STATUS = SMALL / "status.json"
SMALL_LOG = SMALL / "train.log"

BASELINE = HERE / "baseline.json"
REPORT = HERE / "PROGRESS_REPORT.md"
PROGRESS = HERE / "progress.json"
M_HIST = HERE / "monitor_history.jsonl"
GPU_LOG = HERE / "gpu_utilization.jsonl"

OLD_SMALL = (REPO / "experiments/11_teacher_geometry_ablation"
             "/11B_transformer_m_v4/results/runs_small/seed42/history.jsonl")
CMP = {
    "oldLarge": EXP / "stability_revision/runs/large/seed42/training_history.json",
    "TS": EXP / "stability_revision/runs/ts/seed42/training_history.json",
    "newTM": EXP / "tm_r3_lr_continuation/runs/tm/seed42/training_history.jsonl",
    "newLarge": LARGE_HIST,
}

STAGE14_TASKS = 2498
UPDATES_PER_EPOCH = 9804
MAX_EPOCH = 19
POLL_SEC = 30
FULL_EVERY_SEC = 1800
SLOWDOWN_LIMIT_PCT = 5.0      # probe stop threshold (historical)
ESCALATE_SLOWDOWN_PCT = 10.0  # user accepted +5.60%; escalate only above this


# ---------------------------------------------------------------- utilities
def now() -> datetime:
    return datetime.now().astimezone()


def iso() -> str:
    return now().isoformat(timespec="seconds")


def run(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout).stdout
    except Exception:  # noqa: BLE001
        return ""


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def read_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except Exception:  # noqa: BLE001
        pass
    return out


def load_hist(path: Path) -> list[dict]:
    """Read either a JSON array or a JSONL history."""
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        # A one-line JSONL file parses as a dict; treat it as one record.
        return [data] if isinstance(data, dict) else []
    except json.JSONDecodeError:
        return read_jsonl(path)


def f1_of(rec: dict):
    if "dev_macro_f1" in rec:
        return rec["dev_macro_f1"]
    dev = rec.get("dev")
    if isinstance(dev, dict):
        return dev.get("macro_f1")
    return None


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def fmt_hms(minutes: float | None) -> str:
    if minutes is None or minutes != minutes:
        return "—"
    total = int(round(minutes * 60))
    return f"{total // 3600}h {(total % 3600) // 60:02d}m"


def fmt_clock(minutes: float | None) -> str:
    if minutes is None or minutes != minutes:
        return "—"
    return (now() + timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------- processes
def pgrep_lines(pattern: str) -> list[str]:
    return [l for l in run(["pgrep", "-af", pattern]).splitlines() if l.strip()]


def large_trainer_alive() -> bool:
    return bool(pgrep_lines("stability_revision/train_stable.py --model large"))


def small_trainer_alive() -> bool:
    for line in pgrep_lines("train_small_r3.py"):
        if "monitor_large_small" in line:
            continue
        if "--epochs 20" in line or "run_small_r3.sh" in line:
            return True
    return False


def eval_processes() -> list[str]:
    return [l for l in pgrep_lines("eval_val_seen(_norm)?\\.py|eval_small_r3\\.py")
            if "--model" in l]


# ---------------------------------------------------------------- GPU/system
def gpu_snapshot() -> dict:
    raw = run(["nvidia-smi",
               "--query-gpu=utilization.gpu,memory.used,memory.free,"
               "memory.total,temperature.gpu,power.draw",
               "--format=csv,noheader,nounits"]).strip().splitlines()
    out = {"util_pct": None, "mem_used_mib": None, "mem_free_mib": None,
           "mem_total_mib": None, "temp_c": None, "power_w": None,
           "apps": []}
    if raw:
        try:
            u, used, free, total, temp, power = [
                float(x) for x in raw[0].split(",")]
            out.update(util_pct=u, mem_used_mib=used, mem_free_mib=free,
                       mem_total_mib=total, temp_c=temp, power_w=power)
        except ValueError:
            pass
    for line in run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                     "--format=csv,noheader,nounits"]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            out["apps"].append({"pid": int(parts[0]), "mem_mib": float(parts[1])})
    return out


def system_snapshot() -> dict:
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    meminfo = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            meminfo[k] = int(v.strip().split()[0])  # kB
    except Exception:  # noqa: BLE001
        pass
    try:
        disk = shutil.disk_usage(EXP)
    except Exception:  # noqa: BLE001
        disk = None
    return {
        "load1": load,
        "cpu_count": os.cpu_count(),
        "ram_total_gb": meminfo.get("MemTotal", 0) / 1024 / 1024,
        "ram_available_gb": meminfo.get("MemAvailable", 0) / 1024 / 1024,
        "disk_free_gb": (disk.free / 1e9) if disk else None,
    }


# ---------------------------------------------------------------- parsers
UPDATE_RE = re.compile(
    r"epoch (\d+) update (\d+)/(\d+) loss=([\d.]+) acc=([\d.]+) (\d+)s"
    r"(?: lr=([\d.eE+\-]+))?")
DIAG_RE = re.compile(r"diag step (\d+):")


def last_diag_step(path: Path) -> int | None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:  # noqa: BLE001
        return None
    for line in reversed(lines[-400:]):
        m = DIAG_RE.search(line)
        if m:
            return int(m.group(1))
    return None


def parse_log_tail(path: Path, with_lr: bool) -> dict | None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:  # noqa: BLE001
        return None
    recs = []
    for line in lines[-600:]:
        m = UPDATE_RE.search(line)
        if m:
            recs.append({
                "epoch": int(m.group(1)), "update": int(m.group(2)),
                "updates_per_epoch": int(m.group(3)),
                "loss": float(m.group(4)), "acc": float(m.group(5)),
                "elapsed_s": int(m.group(6)),
                "lr": float(m.group(7)) if m.group(7) else None,
            })
    if not recs:
        return None
    last = recs[-1]
    same = [r for r in recs if r["epoch"] == last["epoch"]]
    # Sustained throughput over the most recent <=5 update lines (~1k updates
    # for Large, ~5k for Small), not the whole log window: a long-window
    # average would hide a real slowdown.
    dedup: list[dict] = []
    seen: set[int] = set()
    for r in same:
        if r["update"] not in seen:
            seen.add(r["update"])
            dedup.append(r)
    recent = dedup[-5:] if len(dedup) >= 5 else dedup
    sec_per_update = None
    if len(recent) >= 2 and recent[-1]["update"] > recent[0]["update"]:
        du = recent[-1]["update"] - recent[0]["update"]
        ds = recent[-1]["elapsed_s"] - recent[0]["elapsed_s"]
        if du > 0 and ds > 0:
            sec_per_update = ds / du
    last["sec_per_update"] = sec_per_update
    return last


# ---------------------------------------------------------------- model state
def large_state() -> dict:
    hist = load_hist(LARGE_HIST)
    log = parse_log_tail(LARGE_LOG, with_lr=True)
    prog = read_json(LARGE_PROG) or {}
    best_rec = max(hist, key=lambda r: f1_of(r) or -1) if hist else None
    best = f1_of(best_rec) if best_rec else None
    best_epoch = int(best_rec["epoch"]) if best_rec else None
    latest = hist[-1] if hist else None
    durs = [float(r.get("seconds", 0)) / 60 for r in hist[-3:]
            if r.get("seconds")]
    hist_epoch_min = (sum(durs) / len(durs)) if durs else None

    if large_trainer_alive():
        status = "RUNNING"
    elif eval_processes_step14_large():
        status = "EVAL"
    elif prog.get("done") or (hist and int(hist[-1]["epoch"]) >= MAX_EPOCH):
        status = "FINISHED"
    elif hist:
        status = "STOPPED"
    else:
        status = "QUEUED"

    epoch = log["epoch"] if log else (int(latest["epoch"]) if latest else None)
    update = log["update"] if log else None
    sec_per_update = log["sec_per_update"] if log else None
    # After an epoch completes, the trainer has already started the next epoch
    # before its first update line is flushed.  The `diag step` global step
    # exposes that, so the report does not sit on the previous epoch's tail.
    diag = last_diag_step(LARGE_LOG)
    if (diag is not None and latest and latest.get("global_step") is not None
            and int(latest["epoch"]) < MAX_EPOCH
            and diag > int(latest["global_step"])):
        next_epoch = int(latest["epoch"]) + 1
        if epoch is None or epoch < next_epoch:
            epoch = next_epoch
            update = int(diag) - int(latest["global_step"])
    epoch_min = (sec_per_update * UPDATES_PER_EPOCH / 60
                 if sec_per_update else hist_epoch_min)
    remaining_min = None
    if status == "RUNNING" and epoch is not None and epoch_min:
        left_current = (UPDATES_PER_EPOCH - update) if update is not None else 0
        remaining_min = (left_current * sec_per_update / 60
                         if sec_per_update else epoch_min)
        remaining_min += max(0, MAX_EPOCH - epoch) * epoch_min
    return {
        "status": status, "epoch": epoch, "max_epoch": MAX_EPOCH,
        "update": update, "updates_per_epoch": UPDATES_PER_EPOCH,
        "latest_dev_f1": f1_of(latest) if latest else None,
        "best_dev_f1": best, "best_epoch": best_epoch,
        "lr": (log["lr"] if log and log.get("lr") is not None
               else (latest.get("lr") if latest else None)),
        "sec_per_update": sec_per_update,
        "steps_per_s": (1.0 / sec_per_update) if sec_per_update else None,
        "epoch_min": epoch_min, "history_epoch_min": hist_epoch_min,
        "remaining_min": remaining_min,
        "peak_mem_gb": (latest.get("peak_mem_gb") if latest else None),
        "epochs_done": len(hist),
    }


def small_state() -> dict:
    hist = load_hist(SMALL_HIST)
    log = parse_log_tail(SMALL_LOG, with_lr=False)
    prog = read_json(SMALL_PROG) or {}
    status_rec = read_json(SMALL_STATUS) or {}
    best_rec = max(hist, key=lambda r: f1_of(r) or -1) if hist else None
    best = f1_of(best_rec) if best_rec else None
    best_epoch = int(best_rec["epoch"]) if best_rec else None
    latest = hist[-1] if hist else None
    durs = [float(r.get("seconds", 0)) / 60 for r in hist[-3:]
            if r.get("seconds")]
    epoch_min = (sum(durs) / len(durs)) if durs else None

    if status_rec.get("stage") == "train_done":
        status = "FINISHED"
    elif small_trainer_alive():
        status = "RUNNING"
    elif hist:
        status = "STOPPED"
    else:
        status = "QUEUED"

    epoch = log["epoch"] if log else (int(latest["epoch"]) if latest else None)
    update = log["update"] if log else None
    sec_per_update = log["sec_per_update"] if log else None
    # History is written at the epoch end; if the trainer is alive and the
    # log tail is at that epoch's end, it has already started the next one.
    if (status == "RUNNING" and latest and epoch is not None
            and int(latest["epoch"]) == epoch and update is not None
            and update >= UPDATES_PER_EPOCH - 100
            and int(latest["epoch"]) < MAX_EPOCH):
        epoch += 1
        update = 0
    remaining_min = None
    if status == "RUNNING" and epoch is not None and epoch_min:
        left_current = (UPDATES_PER_EPOCH - update) if update is not None else 0
        remaining_min = (left_current * (sec_per_update or epoch_min * 60 /
                                         UPDATES_PER_EPOCH) / 60)
        remaining_min += max(0, MAX_EPOCH - epoch) * epoch_min
    return {
        "status": status, "epoch": epoch, "max_epoch": MAX_EPOCH,
        "update": update, "updates_per_epoch": UPDATES_PER_EPOCH,
        "latest_train_loss": (latest.get("train_loss") if latest else None),
        "latest_train_acc": (latest.get("train_acc") if latest else None),
        "latest_dev_f1": f1_of(latest) if latest else None,
        "best_dev_f1": best, "best_epoch": best_epoch,
        "lr": (latest.get("lr") if latest else None),
        "sec_per_update": sec_per_update,
        "steps_per_s": (1.0 / sec_per_update) if sec_per_update else None,
        "epoch_min": epoch_min, "remaining_min": remaining_min,
        "peak_mem_gb": (latest.get("peak_mem_gb") if latest else None),
        "epochs_done": len(hist),
        "patience_left": prog.get("patience_left"),
    }


# ---------------------------------------------------------------- eval state
def eval_processes_step14_large() -> list[str]:
    return [l for l in pgrep_lines("eval_val_seen(_norm)?\\.py")
            if "--model large" in l]


def eval_state() -> dict | None:
    large_procs = eval_processes_step14_large()
    small_procs = [l for l in pgrep_lines(
        "eval_small_r3\\.py|eval_val_seen(_norm)?\\.py")
        if "--model small_r3" in l or "eval_small_r3.py" in l]
    procs = large_procs + small_procs
    if procs:
        shards = []
        done = 0
        for cmd in procs:
            m = re.search(r"--out-dir\s+(\S+)", cmd)
            out = Path(m.group(1)).resolve() if m else None
            d = (len(list(out.glob("episodes/*.json")))
                 if out and out.is_dir() else 0)
            shards.append({"out_dir": str(out) if out else None, "done": d})
            done += d
        # Completed shards whose process already exited still count.
        for d in sorted(EXP.glob("large_r4_lr_continuation/evaluation_shard_*")):
            if d.is_dir() and not any(
                    s["out_dir"] and Path(s["out_dir"]).resolve() == d.resolve()
                    for s in shards):
                dd = len(list((d / "episodes").glob("*.json")))
                shards.append({"out_dir": str(d), "done": dd,
                               "finished": (d / "val_seen_summary.json").exists()})
                done += dd
        who = "Large-R4" if large_procs else "Small-R3"
        return {"model": who, "status": "RUNNING", "done": done,
                "total": STAGE14_TASKS, "shards": shards,
                "out_dir": "; ".join(s["out_dir"] or "?" for s in shards)}
    # fallback: prefer the merged summary; otherwise an interim shard summary
    final = EXP / "large_r4_lr_continuation/evaluation/val_seen_summary.json"
    if final.exists():
        return {"model": "Large-R4", "status": "FINISHED",
                "done": STAGE14_TASKS, "total": STAGE14_TASKS,
                "out_dir": str(final.parent), "summary": read_json(final)}
    for p in sorted(EXP.glob(
            "large_r4_lr_continuation/evaluation_shard_*/val_seen_summary.json")):
        return {"model": "Large-R4", "status": "FINISHED",
                "done": STAGE14_TASKS, "total": STAGE14_TASKS,
                "out_dir": str(p.parent), "summary": read_json(p),
                "pending_merge": True}
    for p in sorted(EXP.glob(
            "small_r3_original_architecture/**/val_seen_summary.json")):
        return {"model": "Small-R3", "status": "FINISHED",
                "done": STAGE14_TASKS, "total": STAGE14_TASKS,
                "out_dir": str(p.parent), "summary": read_json(p)}
    return None


# ---------------------------------------------------------------- comparisons
def _table_large_r4() -> list[str]:
    series = {k: {int(r.get("epoch", -1)): f1_of(r)
                  for r in load_hist(p)} for k, p in CMP.items()}
    lines = ["| Ep | 旧 Large | TS | 新 TM | **新 Large** |",
             "|---:|---:|---:|---:|---:|"]
    fm = lambda v: "—" if v is None else f"{v:.4f}"  # noqa: E731
    for e in range(20):
        lines.append(f"| {e} | {fm(series['oldLarge'].get(e))} | "
                     f"{fm(series['TS'].get(e))} | {fm(series['newTM'].get(e))} | "
                     f"{fm(series['newLarge'].get(e))} |")
    return lines


def _table_small_old_new() -> list[str]:
    old = {int(r.get("epoch", -1)): r for r in load_hist(OLD_SMALL)}
    new = {int(r.get("epoch", -1)): r for r in load_hist(SMALL_HIST)}
    lines = ["| Ep | 旧 Small Loss | 旧 Small Acc | 新 Small Loss | "
             "新 Small Acc | 新 Small Dev F1 |",
             "|---:|---:|---:|---:|---:|---:|"]
    for e in range(20):
        o, n = old.get(e), new.get(e)
        fm = lambda v: "—" if v is None else f"{v:.4f}"  # noqa: E731
        lines.append(
            f"| {e} | {fm(o.get('train_loss') if o else None)} | "
            f"{fm(o.get('train_acc') if o else None)} | "
            f"{fm(n.get('train_loss') if n else None)} | "
            f"{fm(n.get('train_acc') if n else None)} | "
            f"{fm(f1_of(n) if n else None)} |")
    return lines


# ---------------------------------------------------------------- report
def decide(lg: dict, sm: dict, ev: dict | None, slowdown: float | None) -> str:
    if ev and ev["status"] == "RUNNING":
        if sm["status"] == "RUNNING":
            return ("Continue Parallel — Small training + Large evaluation "
                    "(user authorized)")
        return "Wait for evaluation"
    if sm["status"] == "QUEUED":
        return "Wait for Large — Small queued, no parallel run"
    if sm["status"] == "RUNNING":
        if ev and ev.get("status") == "FINISHED":
            return "Small training running alone — Large eval finished"
        if slowdown is not None and slowdown > ESCALATE_SLOWDOWN_PCT:
            return (f"Escalate — Large slowdown {slowdown:.1f}% > "
                    f"{ESCALATE_SLOWDOWN_PCT:.1f}%; consider stopping Small")
        msg = "Continue Parallel — user accepted the 5.60% probe slowdown"
        if slowdown is not None:
            msg += f" (now {slowdown:.1f}%)"
        return msg
    if lg["status"] == "FINISHED":
        return "Large finished — Small may use the GPU"
    return "Hold"


def build_markdown(lg: dict, sm: dict, gpu: dict, sysd: dict,
                   ev: dict | None, slowdown: float | None,
                   large_mem: float | None, small_mem: float | None) -> str:
    fm = lambda v, p=4: "—" if v is None else f"{v:.{p}f}"  # noqa: E731
    fs = lambda v: "—" if v is None else f"{v:.3e}"  # noqa: E731
    lines = [
        "Stage 14 · Large-R4 / Small-R3", "",
        f"Timestamp: {iso()}", "",
        "[Large-R4]",
        f"Status: {lg['status']}",
        f"Current Epoch: {lg['epoch']} / {lg['max_epoch']}" if lg["epoch"] is not None
        else "Current Epoch: — / 19",
        f"Current Step: {lg['update']} / {lg['updates_per_epoch']}"
        if lg["update"] is not None else "Current Step: —",
        f"Latest Dev Macro-F1: {fm(lg['latest_dev_f1'])}",
        f"Best Dev Macro-F1: {fm(lg['best_dev_f1'])}",
        f"Best Epoch: {lg['best_epoch'] if lg['best_epoch'] is not None else '—'}",
        f"Current LR: {fs(lg['lr'])}",
        f"Optimizer Steps/s: {fm(lg['steps_per_s'], 3)}",
        f"Estimated Epoch Duration: {fmt_hms(lg['epoch_min'])}",
        f"Estimated Remaining Time: {fmt_hms(lg['remaining_min'])}",
        f"Estimated Completion Time: {fmt_clock(lg['remaining_min'])}", "",
        "[Small-R3]",
        f"Status: {sm['status']}",
        f"Current Epoch: {sm['epoch']} / {sm['max_epoch']}" if sm["epoch"] is not None
        else "Current Epoch: — / 19",
        f"Current Step: {sm['update']} / {sm['updates_per_epoch']}"
        if sm["update"] is not None else "Current Step: —",
        f"Latest Train Loss: {fm(sm['latest_train_loss'])}",
        f"Latest Dev Macro-F1: {fm(sm['latest_dev_f1'])}",
        f"Best Dev Macro-F1: {fm(sm['best_dev_f1'])}",
        f"Best Epoch: {sm['best_epoch'] if sm['best_epoch'] is not None else '—'}",
        f"Current LR: {fs(sm['lr'])}",
        f"Optimizer Steps/s: {fm(sm['steps_per_s'], 3)}",
        f"Estimated Remaining Time: {fmt_hms(sm['remaining_min'])}",
        f"Estimated Completion Time: {fmt_clock(sm['remaining_min'])}", "",
        "[GPU]",
        f"GPU Memory: {fm(gpu['mem_used_mib'], 0)} / "
        f"{fm(gpu['mem_total_mib'], 0)} MiB used, "
        f"{fm(gpu['mem_free_mib'], 0)} MiB free "
        f"(Large {fm(large_mem, 0)} / Small {fm(small_mem, 0)} / other "
        f"{fm((gpu['mem_used_mib'] or 0) - (large_mem or 0) - (small_mem or 0), 0)})",
        f"GPU Utilization: {fm(gpu['util_pct'], 0)}% · {fm(gpu['temp_c'], 0)}°C · "
        f"{fm(gpu['power_w'], 0)} W",
        f"CPU RAM: {fm(sysd['ram_available_gb'], 1)} GB available / "
        f"{fm(sysd['ram_total_gb'], 1)} GB · load1 {fm(sysd['load1'], 2)} "
        f"({sysd['cpu_count']} cores) · disk free {fm(sysd['disk_free_gb'], 0)} GB",
        ("Large Slowdown: — (Large training stopped)"
         if lg["status"] != "RUNNING"
         else f"Large Slowdown: {fm(slowdown, 1)} %"),
        f"Parallel Training: {'YES' if sm['status'] == 'RUNNING' and lg['status'] == 'RUNNING' else 'NO'}",
        "", "[Decision]", decide(lg, sm, ev, slowdown), "",
    ]
    if ev:
        lines += ["[Evaluation]", f"{ev['model']}: {ev['status']} "
                  f"{ev.get('done', 0)} / {ev.get('total', STAGE14_TASKS)} tasks"]
        for s in ev.get("shards", []) or []:
            lines.append(f"  shard {s.get('out_dir')}: {s.get('done')} tasks")
        lines += [f"out: {ev.get('out_dir')}", ""]
    if sm["status"] == "QUEUED":
        lines += ["Note: Small-R3 is QUEUED; it has not started training. "
                  "No Small step/epoch values are invented.", ""]
    elif sm["status"] == "RUNNING":
        lines += ["Note: parallel authorized by user (probe slowdown +5.60% "
                  "accepted); escalate if Large slowdown > 10% or OOM/CUDA "
                  "error appears.", ""]
    lines += ["## Large-R4 four-model table", ""] + _table_large_r4() + [""]
    lines += ["## Small: old Small vs Small-R3", "",
              "> Old Small `val_seen` F1 is not comparable to Small-R3's "
              "internal Dev F1 (different splits).", ""] \
        + _table_small_old_new() + [""]
    return "\n".join(lines)


def build_small_markdown(sm: dict, lg: dict, gpu: dict,
                         sysd: dict) -> str:
    fm = lambda v, p=4: "—" if v is None else f"{v:.{p}f}"  # noqa: E731
    fs = lambda v: "—" if v is None else f"{v:.3e}"  # noqa: E731
    lines = [
        "# Stage 14 · Small-R3 progress", "",
        f"Timestamp: {iso()}", "",
        f"- Status: **{sm['status']}**",
        f"- Current epoch: {sm['epoch']} / {sm['max_epoch']}"
        if sm["epoch"] is not None else "- Current epoch: — / 19",
        f"- Current step: {sm['update']} / {sm['updates_per_epoch']}"
        if sm["update"] is not None else "- Current step: —",
        f"- Latest train loss: {fm(sm['latest_train_loss'])}",
        f"- Latest Dev Macro-F1: {fm(sm['latest_dev_f1'])}",
        f"- Best Dev Macro-F1: {fm(sm['best_dev_f1'])} "
        f"(epoch {sm['best_epoch'] if sm['best_epoch'] is not None else '—'})",
        f"- Current LR: {fs(sm['lr'])}",
        f"- Optimizer steps/s: {fm(sm['steps_per_s'], 3)}",
        f"- Epoch duration (recent): {fmt_hms(sm['epoch_min'])}",
        f"- Estimated remaining: {fmt_hms(sm['remaining_min'])}",
        f"- Estimated completion: {fmt_clock(sm['remaining_min'])}",
        f"- Peak memory (last epoch): {fm(sm['peak_mem_gb'], 2)} GB", "",
        f"Large-R4 status: **{lg['status']}**, epoch {lg['epoch']}/19, "
        f"best {fm(lg['best_dev_f1'])}", "",
        f"GPU: {fm(gpu['mem_used_mib'], 0)}/{fm(gpu['mem_total_mib'], 0)} MiB, "
        f"{fm(gpu['util_pct'], 0)}%, {fm(gpu['temp_c'], 0)}°C · "
        f"RAM available {fm(sysd['ram_available_gb'], 1)} GB", "",
    ]
    if sm["status"] == "QUEUED":
        lines += ["Small-R3 has not started; no progress is reported.", ""]
    lines += ["## Old Small vs Small-R3", "",
              "> Old Small `val_seen` F1 is not comparable to Small-R3's "
              "internal Dev F1 (different splits).", ""] \
        + _table_small_old_new() + [""]
    return "\n".join(lines)


def main(once: bool = False) -> int:
    baseline = read_json(BASELINE) or {}
    base_spu = baseline.get("sec_per_update")
    last_full = 0.0
    last_epochs = {"large": None, "small": None}
    while True:
        try:
            gpu = gpu_snapshot()
            sysd = system_snapshot()
            lg = large_state()
            sm = small_state()
            ev = eval_state()
            apps = {a["pid"]: a["mem_mib"] for a in gpu["apps"]}
            large_pids = {int(l.split()[0]) for l in
                          pgrep_lines("stability_revision/train_stable.py --model large")}
            small_pids = {int(l.split()[0]) for l in
                          pgrep_lines("train_small_r3.py")}
            large_mem = sum(v for k, v in apps.items() if k in large_pids) or None
            small_mem = sum(v for k, v in apps.items() if k in small_pids) or None
            slowdown = None
            if base_spu and lg["sec_per_update"]:
                slowdown = (lg["sec_per_update"] / base_spu - 1.0) * 100.0

            append_jsonl(GPU_LOG, {
                "ts": iso(), "gpu_util": gpu["util_pct"],
                "mem_used_mib": gpu["mem_used_mib"],
                "mem_free_mib": gpu["mem_free_mib"],
                "temp_c": gpu["temp_c"], "power_w": gpu["power_w"],
                "large_mem_mib": large_mem, "small_mem_mib": small_mem,
                "large_sec_per_update": lg["sec_per_update"],
                "large_slowdown_pct": slowdown,
                "load1": sysd["load1"],
                "ram_available_gb": sysd["ram_available_gb"],
                "disk_free_gb": sysd["disk_free_gb"],
            })

            new_epoch = (lg["epoch"] != last_epochs["large"]
                         or sm["epoch"] != last_epochs["small"])
            due = (time.time() - last_full) >= FULL_EVERY_SEC
            if due or new_epoch:
                write_atomic(REPORT, build_markdown(
                    lg, sm, gpu, sysd, ev, slowdown, large_mem, small_mem))
                try:
                    write_atomic(SMALL / "PROGRESS_REPORT.md",
                                 build_small_markdown(sm, lg, gpu, sysd))
                except Exception:  # noqa: BLE001
                    pass
                write_atomic(PROGRESS, json.dumps({
                    "ts": iso(), "large": lg, "small": sm, "gpu": gpu,
                    "system": sysd, "evaluation": ev,
                    "large_slowdown_pct": slowdown,
                    "parallel": sm["status"] == "RUNNING" and lg["status"] == "RUNNING",
                    "decision": decide(lg, sm, ev, slowdown),
                }, ensure_ascii=False, indent=2) + "\n")
                append_jsonl(M_HIST, {
                    "ts": iso(), "event": "epoch" if new_epoch else "30min",
                    "large": lg, "small": sm, "gpu": gpu,
                    "evaluation": ev, "large_slowdown_pct": slowdown,
                })
                last_full = time.time()
                last_epochs = {"large": lg["epoch"], "small": sm["epoch"]}
        except Exception as exc:  # noqa: BLE001
            try:
                append_jsonl(HERE / "monitor_errors.jsonl",
                             {"ts": iso(), "error": repr(exc)})
            except Exception:  # noqa: BLE001
                pass
        if once:
            return 0
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    raise SystemExit(main(once="--once" in sys.argv[1:]))
