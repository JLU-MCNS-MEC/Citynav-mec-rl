#!/usr/bin/env python3
"""Stage 17-P4 orchestration monitor (read-only daemon).

Writes, every 30 s (full report every 30 min or on a state change):
  PROGRESS_REPORT.md
  progress.json
  monitor_history.jsonl

It never trains, never loads a model, never touches CUDA.  It reports
WAIT_SMALL_R3 while Stage 14 Small-R3 is still training, and the five DRL
algorithms as QUEUED until the P4 orchestrator creates their run dirs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

P4 = Path(__file__).resolve().parent
STAGE17D = P4.parent
EXP17 = STAGE17D.parent
REPO = EXP17.parents[1]
EXP14 = REPO / "experiments/14_mec_expert_retraining"

SMALL = EXP14 / "small_r3_original_architecture"
SMALL_HIST = SMALL / "results/Small-R3/training_history.jsonl"
SMALL_LOG = SMALL / "train.log"
SMALL_PROG = SMALL / "results/Small-R3/train_progress.json"
SMALL_BEST = SMALL / "checkpoints/Small-R3/best.pt"

STATE = P4 / "state.json"
REPORT = P4 / "PROGRESS_REPORT.md"
PROGRESS = P4 / "progress.json"
M_HIST = P4 / "monitor_history.jsonl"

ALGOS = ["dqn", "ddpg", "td3", "sac", "ppo"]
POLL_SEC = 30
FULL_EVERY_SEC = 1800
UPDATES_PER_EPOCH = 9804


def now():
    return datetime.now().astimezone()


def iso():
    return now().isoformat(timespec="seconds")


def run(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout).stdout
    except Exception:  # noqa: BLE001
        return ""


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def read_jsonl(p: Path):
    out = []
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except Exception:  # noqa: BLE001
        pass
    return out


def sha256(p: Path):
    try:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    except Exception:  # noqa: BLE001
        return None


def gpu():
    raw = run(["nvidia-smi",
               "--query-gpu=utilization.gpu,memory.used,memory.free,"
               "memory.total,temperature.gpu,power.draw",
               "--format=csv,noheader,nounits"]).strip().splitlines()
    d = {"util": None, "used": None, "free": None, "total": None,
         "temp": None, "power": None, "apps": []}
    if raw:
        try:
            u, used, free, total, temp, power = [float(x) for x in
                                                 raw[0].split(",")]
            d.update(util=u, used=used, free=free, total=total, temp=temp,
                     power=power)
        except ValueError:
            pass
    for line in run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                     "--format=csv,noheader,nounits"]).splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            d["apps"].append({"pid": int(parts[0]), "mem": float(parts[1])})
    return d


def system():
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            mem[k] = int(v.strip().split()[0])
    except Exception:  # noqa: BLE001
        pass
    try:
        disk = shutil.disk_usage(P4)
    except Exception:  # noqa: BLE001
        disk = None
    return {"load1": load, "cpu": os.cpu_count(),
            "ram_avail_gb": mem.get("MemAvailable", 0) / 1024 / 1024,
            "ram_total_gb": mem.get("MemTotal", 0) / 1024 / 1024,
            "disk_free_gb": (disk.free / 1e9) if disk else None}


def pids(pattern):
    return [int(x) for x in run(["pgrep", "-f", pattern]).split() if x.isdigit()]


def parse_small_log():
    try:
        lines = SMALL_LOG.read_text(encoding="utf-8",
                                    errors="replace").splitlines()[-400:]
    except Exception:  # noqa: BLE001
        return None
    recs = []
    for line in lines:
        m = re.search(r"epoch (\d+) update (\d+)/(\d+) loss=([\d.]+) "
                      r"acc=([\d.]+) (\d+)s", line)
        if m:
            recs.append({"epoch": int(m.group(1)), "update": int(m.group(2)),
                         "updates_per_epoch": int(m.group(3)),
                         "loss": float(m.group(4)), "acc": float(m.group(5)),
                         "elapsed": int(m.group(6))})
    if not recs:
        return None
    last = recs[-1]
    same = [r for r in recs if r["epoch"] == last["epoch"]]
    spu = None
    if len(same) >= 2 and same[-1]["update"] > same[0]["update"]:
        du = same[-1]["update"] - same[0]["update"]
        ds = same[-1]["elapsed"] - same[0]["elapsed"]
        if du > 0 and ds > 0:
            spu = ds / du
    last["sec_per_update"] = spu
    return last


def small_state():
    hist = read_jsonl(SMALL_HIST)
    prog = read_json(SMALL_PROG) or {}
    log = parse_small_log()
    best_rec = max(hist, key=lambda r: r["dev"]["macro_f1"]) if hist else None
    best = best_rec["dev"]["macro_f1"] if best_rec else None
    best_ep = best_rec["epoch"] if best_rec else None
    alive = bool(pids("train_small_r3.py --epochs 20"))
    if prog.get("done") or (hist and int(hist[-1]["epoch"]) >= 19):
        status = "FINISHED"
    elif alive:
        status = "RUNNING"
    elif hist:
        status = "STOPPED"
    else:
        status = "QUEUED"
    epoch = log["epoch"] if log else (int(hist[-1]["epoch"]) if hist else None)
    update = log["update"] if log else None
    spu = log["sec_per_update"] if log else None
    epoch_min = (spu * UPDATES_PER_EPOCH / 60) if spu else (
        sum(float(r["seconds"]) / 60 for r in hist[-3:]) / 3 if hist else None)
    remaining_min = None
    if status == "RUNNING" and epoch is not None and epoch_min:
        left = (UPDATES_PER_EPOCH - update) if update is not None else 0
        remaining_min = (left * spu / 60 if spu else epoch_min)
        remaining_min += max(0, 19 - epoch) * epoch_min
    return {"status": status, "epochs_done": len(hist),
            "last_epoch": int(hist[-1]["epoch"]) if hist else None,
            "epoch": epoch, "update": update, "best": best, "best_epoch": best_ep,
            "sec_per_update": spu, "epoch_min": epoch_min,
            "remaining_min": remaining_min,
            "best_path": str(SMALL_BEST),
            "best_sha": (sha256(SMALL_BEST) if SMALL_BEST.exists() else None)}


def small_eval_state():
    final = SMALL / "evaluation/val_seen_summary.json"
    if final.exists():
        return {"status": "FINISHED", "summary": read_json(final)}
    shards = []
    for n in ("a", "b"):
        d = SMALL / f"evaluation_shard_{n}"
        if d.is_dir():
            shards.append({"name": f"shard_{n}",
                           "episodes": len(list((d / "episodes").glob("*.json")))})
    if shards:
        return {"status": "RUNNING", "shards": shards}
    return None


def algo_state(name):
    d = P4 / name
    hist = read_jsonl(d / "history.jsonl")
    prog = read_json(d / "progress.json") or {}
    alive = bool(pids(f"train17.*{name}")) or bool(pids(f"{name}.*train17"))
    # Never mark FINISHED merely because the episode counter hit 4000 while the
    # process is still saving; require the completion marker or (process gone
    # AND episode>=4000 AND best.pt exists).
    finished = ((d / "TRAINING_FINISHED").exists()
                or (not alive and prog.get("episode", 0) >= 4000
                    and (d / "best.pt").exists()))
    if finished:
        status = "FINISHED"
    elif alive:
        status = "RUNNING"
    elif hist:
        status = "STOPPED"
    else:
        status = "QUEUED"
    ep = prog.get("episode")
    if ep is None and hist:
        ep = hist[-1].get("episode")
    evaldir = P4 / "evaluation" / name
    evalsumm = read_json(evaldir / "summary.json")
    return {"status": status, "episode": ep,
            "train_sr_ma100": prog.get("train_sr_ma100"),
            "reward_ma100": prog.get("reward_ma100"),
            "dev_sr": prog.get("dev_sr"),
            "best_dev_score": prog.get("best_dev_score"),
            "best_episode": prog.get("best_episode"),
            "eta_min": prog.get("eta_min"),
            "ep_s": prog.get("ep_s"),
            "eval_status": ("FINISHED" if evalsumm else
                            ("RUNNING" if pids(f"evaluate.*{name}") else "QUEUED")),
            "eval_summary": evalsumm}


def build_report(state, sm, algos, gpu_d, sysd):
    fm = lambda v, p=4: "—" if v is None else f"{v:.{p}f}"  # noqa: E731
    epoch_min_s = ("—" if sm["epoch_min"] is None
                   else f"{sm['epoch_min']:.1f} min")
    remaining_s = ("—" if sm["remaining_min"] is None
                   else f"{sm['remaining_min']:.0f} min")
    lines = [
        "# Stage 17-P4 · Updated Heterogeneous MEC Expert Pool", "",
        f"Timestamp: {iso()}",
        f"Phase: **{state.get('phase', '?')}**", "",
        "## Stage 14 Small-R3 (waiting / prerequisite)", "",
        f"- Status: **{sm['status']}**",
        f"- Epochs done: {sm['epochs_done']} · current epoch: "
        f"{sm['epoch']} · update: {sm['update']}/{UPDATES_PER_EPOCH}"
        if sm["epoch"] is not None else "- Epochs done: —",
        f"- Best: {fm(sm['best'])} @ epoch {sm['best_epoch']}",
        f"- Epoch duration (recent): {epoch_min_s}",
        f"- Training ETA: {remaining_s}",
        f"- Best checkpoint: `{sm['best_path']}`",
        f"- Best SHA256: `{sm['best_sha']}`", "",
    ]
    se = small_eval_state()
    if se:
        lines.append(f"- Small-R3 Val-Seen eval: **{se['status']}** "
                     f"(two shards 1,249 + 1,249, then merge)")
        for s in se.get("shards", []):
            lines.append(f"  - {s['name']}: {s['episodes']} / 1,249")
        summ = se.get("summary")
        if summ:
            lines.append(
                f"  - merged SR {fm(summ.get('sr'))} · OSR {fm(summ.get('osr'))} · "
                f"SPL {fm(summ.get('spl'))} · NE {fm(summ.get('ne_m'), 2)} m")
    lines += [
        "", "## P4 expert pool", "",
        f"- Frozen: **{'YES' if state.get('p4_pool', {}).get('frozen') else 'NO'}**",
        f"- Manifest: {state.get('p4_pool', {}).get('manifest', '—')}", "",
        "## DRL algorithms", "",
        "| Algorithm | Status | Episode | Train SR MA100 | Reward MA100 | Dev SR | Best Dev Score | Eval | ETA (min) |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for name in ALGOS:
        a = algos[name]
        lines.append(
            f"| {name.upper()} | {a['status']} | {a['episode'] if a['episode'] is not None else '—'} | "
            f"{fm(a['train_sr_ma100'])} | {fm(a['reward_ma100'])} | "
            f"{fm(a['dev_sr'])} | {fm(a['best_dev_score'])} | {a['eval_status']} | "
            f"{a.get('eta_min', '—')} |")
    bl = []
    for n in ("random", "min_latency", "max_quality"):
        s = read_json(P4 / "baselines" / n / "summary.json")
        if s:
            bl.append((n, s))
    if bl:
        lines += ["", "## P4 baselines", "",
                  "| Method | SR | OSR | SPL | NE (m) | CCSL (ms) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for n, s in bl:
            lines.append(f"| {n} | {fm(s.get('sr'))} | {fm(s.get('osr'))} | "
                         f"{fm(s.get('spl'))} | {fm(s.get('ne_m'))} | "
                         f"{fm(s.get('d_sum_ms'), 1)} |")
    lines += [
        "", "## GPU / system", "",
        f"- GPU: {fm(gpu_d['used'], 0)} / {fm(gpu_d['total'], 0)} MiB used, "
        f"{fm(gpu_d['free'], 0)} free · {fm(gpu_d['util'], 0)}% · "
        f"{fm(gpu_d['temp'], 0)}°C · {fm(gpu_d['power'], 0)} W",
        f"- CPU: load1 {fm(sysd['load1'], 2)} ({sysd['cpu']} cores) · "
        f"RAM avail {fm(sysd['ram_avail_gb'], 1)} GB · "
        f"disk free {fm(sysd['disk_free_gb'], 0)} GB",
        f"- Active DRL training processes: "
        f"{sum(1 for a in algos.values() if a['status'] == 'RUNNING')}",
        "", "## Notes", "",
        "- Server-side report only; no push channel is configured. "
        "Status is derived from real processes, histories and checkpoints "
        "(never from tmux or GPU idleness).",
        "- QUEUED means not started; FINISHED requires an explicit completion "
        "marker/checkpoint, not merely a missing process.", "",
    ]
    return "\n".join(lines)


def main(once=False):
    state = read_json(STATE) or {"phase": "WAIT_SMALL_R3"}
    last_full = 0.0
    last_sig = None
    while True:
        try:
            sm = small_state()
            algos = {n: algo_state(n) for n in ALGOS}
            gpu_d = gpu()
            sysd = system()
            state = read_json(STATE) or state
            se = small_eval_state()
            sig = (state.get("phase"), sm["status"], sm["best_epoch"],
                   se and se["status"],
                   tuple((s["name"], s["episodes"])
                         for s in (se or {}).get("shards", [])),
                   tuple((n, algos[n]["status"], algos[n]["episode"])
                         for n in ALGOS))
            due = (time.time() - last_full) >= FULL_EVERY_SEC
            if due or sig != last_sig:
                write_atomic = REPORT.with_name(REPORT.name + ".tmp")
                write_atomic.write_text(
                    build_report(state, sm, algos, gpu_d, sysd), encoding="utf-8")
                os.replace(write_atomic, REPORT)
                snapshot = {"ts": iso(), "phase": state.get("phase"),
                            "small_r3": sm, "p4_pool": state.get("p4_pool"),
                            "algorithms": algos, "gpu": gpu_d, "system": sysd}
                p = PROGRESS.with_name(PROGRESS.name + ".tmp")
                p.write_text(json.dumps(snapshot, ensure_ascii=False,
                                        indent=2) + "\n", encoding="utf-8")
                os.replace(p, PROGRESS)
                with M_HIST.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"ts": iso(), "event": "state_change"
                                         if sig != last_sig else "30min",
                                         "phase": state.get("phase"),
                                         "small_status": sm["status"],
                                         "algos": {n: algos[n]["status"]
                                                   for n in ALGOS}},
                                        ensure_ascii=False) + "\n")
                last_full = time.time()
                last_sig = sig
        except Exception as exc:  # noqa: BLE001
            try:
                (P4 / "monitor_errors.jsonl").open("a").write(
                    json.dumps({"ts": iso(), "error": repr(exc)}) + "\n")
            except Exception:  # noqa: BLE001
                pass
        if once:
            return 0
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    raise SystemExit(main(once="--once" in __import__("sys").argv[1:]))
