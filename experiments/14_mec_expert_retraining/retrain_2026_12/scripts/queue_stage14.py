#!/usr/bin/env python3
"""Two-GPU Stage 14 retraining scheduler.

Default queues (from configs/schedule.json):
  GPU 0: Small-R3 -> Transformer-S -> Large-R4
  GPU 2: Medium    -> Transformer-M-R3

Each model is trained, its best.pt is verified, then the full 2,498-task
Val-Seen closed loop is run on the same GPU before the next model starts.
The scheduler never auto-restarts a failed stage: on OOM/error it stops that
GPU queue and writes a diagnostic, preserving the work already on disk.

This script only runs when invoked explicitly.  It is not wired to cron or
boot recovery.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
HERE = REPO / "experiments/14_mec_expert_retraining/retrain_2026_12"
sys.path.insert(0, str(HERE / "scripts"))
import epoch_report as er  # noqa: E402
STATE = Path("/data/citynav_mec/runs/stage14/scheduler_state.json")
LOG_DIR = Path("/data/citynav_mec/logs/stage14")
EVAL_ROOT = Path("/data/citynav_mec/evaluations/stage14")
LOCK = threading.Lock()


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def log(msg: str) -> None:
    line = f"[{now()}] {msg}"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "scheduler.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def gpu_free_mib(gpu: int) -> int | None:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        for line in r.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and int(parts[0]) == gpu:
                return int(float(parts[1]))
    except Exception:
        pass
    return None


def history(model: dict) -> list[dict]:
    path = Path(model["run_dir"]) / "training_history.jsonl"
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def last_meta(model: dict) -> dict:
    path = Path(model["ckpt_dir"]) / "last_meta.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def last_epoch(model: dict) -> int:
    rows = history(model)
    return max((int(r.get("epoch", -1)) for r in rows), default=-1)


def eval_summary_path(spec: dict) -> Path:
    return EVAL_ROOT / spec["_key"] / "val_seen_summary.json"


def eval_complete(spec: dict) -> bool:
    d = load_json(eval_summary_path(spec), {})
    return bool(d.get("complete")) and int(d.get("completed_episodes", 0)) == 2498


def read_history_rows(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


def early_stop_monitor(model: dict, history_path: Path, proc,
                       stop_marker: Path, log_file: Path) -> None:
    """Stop at the historical-best epoch only when the run matches history.

    The trainer's LR schedule was built for the full epoch budget, so we do NOT
    shorten --epochs; we terminate at an epoch boundary after the completed
    epoch's checkpoints are durable.  If the run deviates from history beyond
    the tolerances, training continues to the configured maximum.
    """
    es = model.get("early_stop") or {}
    if not es.get("enabled"):
        return
    hist = er.historical_rows(model)
    min_epoch = int(es.get("min_epoch", model["historical"]["best_epoch"]))
    hist_best = float(model["historical"]["best_dev_f1"])
    window = int(es.get("consistency_window", 3))
    epoch_tol = float(es.get("epoch_tol_pp", 0.5)) / 100.0
    best_tol = float(es.get("best_tol_pp", 0.5)) / 100.0
    grace = float(es.get("checkpoint_grace_s", 180))
    last_logged = -1
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def mlog(msg: str) -> None:
        with log_file.open("a", encoding="utf-8") as f:
            f.write(f"[{now()}] {msg}\n")

    while proc.poll() is None:
        rows = read_history_rows(history_path)
        by = {}
        for r in rows:
            try:
                by[int(r["epoch"])] = r.get("dev", {}).get("macro_f1")
            except Exception:
                pass
        if not by:
            time.sleep(10)
            continue
        last_epoch = max(by)
        cur_best = max((v for v in by.values() if isinstance(v, (int, float))),
                       default=-1.0)
        if last_epoch != last_logged:
            mlog(f"epoch={last_epoch} best={cur_best:.4f} "
                 f"hist_best={hist_best:.4f} min_epoch={min_epoch}")
            last_logged = last_epoch
        if last_epoch >= min_epoch and abs(cur_best - hist_best) <= best_tol:
            comparable, ok = 0, True
            for ep in range(last_epoch - window + 1, last_epoch + 1):
                c = by.get(ep)
                h = hist.get(ep, {}).get("dev_f1")
                if not isinstance(c, (int, float)) or not isinstance(h, (int, float)):
                    continue
                comparable += 1
                if abs(c - h) > epoch_tol:
                    ok = False
                    break
            if ok and comparable >= 2:
                # Wait until the completed epoch's last.pt is durable.
                hstat = history_path.stat()
                deadline = time.time() + grace
                last_ckpt = Path(model["last_ckpt"])
                while time.time() < deadline:
                    if last_ckpt.exists() and last_ckpt.stat().st_mtime >= hstat.st_mtime - 2:
                        break
                    time.sleep(2)
                stop_marker.write_text(json.dumps({
                    "time": now(), "epoch": last_epoch, "best": cur_best,
                    "historical_best": hist_best,
                    "reason": "historical-consistent best checkpoint reached",
                    "window": window, "epoch_tol_pp": epoch_tol * 100,
                }, indent=2) + "\n", encoding="utf-8")
                mlog(f"EARLY_STOP epoch={last_epoch} best={cur_best:.4f} "
                     f"hist_best={hist_best:.4f}; terminating at epoch boundary")
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                return
        time.sleep(10)


def run(argv: list[str], env: dict, log_path: Path, cwd: Path,
        monitor_model: dict | None = None,
        stop_marker: Path | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n===== launch {now()} =====\n")
        fh.write(" ".join(argv) + "\n")
        fh.flush()
        p = subprocess.Popen(argv, cwd=cwd, env=env, stdout=fh,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        monitor = None
        if monitor_model is not None and stop_marker is not None:
            hist_path = Path(monitor_model["run_dir"]) / "training_history.jsonl"
            monitor = threading.Thread(
                target=early_stop_monitor,
                args=(monitor_model, hist_path, p, stop_marker,
                      LOG_DIR / f"{monitor_model['_key']}_early_stop.log"),
                daemon=True)
            monitor.start()
        rc = p.wait()
        if monitor is not None:
            monitor.join(timeout=5)
        return rc


def subst(value: str, mapping: dict) -> str:
    for k, v in mapping.items():
        value = value.replace("{" + k + "}", str(v))
    return value


def base_env(schedule: dict, model: dict, stage: dict) -> dict:
    env = dict(os.environ)
    env["CITYNAV_DATA"] = schedule["citynav_data"]
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("OMP_NUM_THREADS", "8")
    for k, v in (model.get("env") or {}).items():
        env[k] = subst(v, {"run_root": model["run_root"]})
    for k, v in (stage.get("env") or {}).items():
        env[k] = subst(v, {"run_root": model["run_root"]})
    return env


MID_EPOCH_EVERY = 0


def stage_argv(schedule: dict, model: dict, stage: dict, mapping: dict,
               gpu: int | None = None) -> list[str]:
    script = REPO / stage["script"]
    args = [subst(a, mapping) for a in stage.get("args", [])]
    argv = [schedule["python"], "-I", str(script), *args]
    if (MID_EPOCH_EVERY and "--mid-epoch-every" not in args
            and ("train_stable.py" in str(script)
                 or "train_expert.py" in str(script))):
        argv += ["--mid-epoch-every", str(MID_EPOCH_EVERY)]
    # Pin training to the GPU the scheduler reserved.  Without this the
    # trainer defaults to cuda:0 even when the queue selected another card.
    if gpu is not None and "--device" not in args:
        argv += ["--device", f"cuda:{gpu}"]
    return argv


def require_gpu(gpu: int, model: dict, wait_s: int = 0) -> int:
    need = int(model["peak_mem_gb"] * 953.674) + 2048
    deadline = time.time() + max(0, wait_s)
    while True:
        free = gpu_free_mib(gpu)
        if free is not None and free >= need:
            return need
        msg = (f"GPU {gpu} free={free} MiB < required {need} MiB for "
               f"{model['display']} (peak {model['peak_mem_gb']} GB + 2 GB margin)")
        if time.time() >= deadline:
            raise RuntimeError(msg + "; pause and wait for free GPU instead of risking OOM")
        log(msg + f"; waiting up to {int(deadline - time.time())}s")
        time.sleep(min(60, max(5, deadline - time.time())))


def copy_stability(model: dict) -> None:
    ckpt_dir = Path(model["ckpt_dir"])
    backup = ckpt_dir.parent / "checkpoints_stability_2ep"
    backup.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "last.pt"):
        src = ckpt_dir / name
        dst = backup / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


def continuation_resume(model: dict) -> tuple[str, int]:
    """Return (checkpoint, cosine offset updates) for a continuation stage."""
    ckpt_dir = Path(model["ckpt_dir"])
    last = ckpt_dir / "last.pt"
    meta = last_meta(model)
    if (meta and not bool(meta.get("epoch_done", True))
            and int(meta.get("micro", 0)) > 0 and last.exists()):
        return str(last), int(meta.get("sched_offset", 0))
    rows = history(model)
    partial = [r for r in rows if int(r.get("epoch", -1)) >= 2]
    if partial and last.exists():
        if model["_key"] == "ts":
            raise RuntimeError(
                "TS continuation was interrupted. train_stable.py does not "
                "restore the OneCycle scheduler state, so a partial TS run "
                "cannot be resumed without changing the LR schedule. Restart "
                "the TS continuation from checkpoints_stability_2ep/last.pt "
                "into a fresh run directory (manual decision required).")
        offset = sum(int(r.get("optimizer_steps", 0)) for r in partial)
        return str(last), offset
    stab = Path(model["stability_ckpt"])
    if not stab.exists():
        raise RuntimeError(f"stability checkpoint missing: {stab}")
    return str(stab), 0


def verify(model: dict, kind: str, ckpt: Path) -> dict:
    out = Path(model["run_root"]) / f"verify_{kind}.json"
    argv = [SCHEDULE["python"], "-I", str(HERE / "scripts/verify_checkpoint.py"),
            "--ckpt", str(ckpt),
            "--model", model.get("train_key", model["_key"]),
            "--kind", kind, "--expected-params", str(model["params"]),
            "--out", str(out)]
    rc = run(argv, dict(os.environ), Path(model["run_root"]) / f"verify_{kind}.log",
             REPO)
    if rc != 0:
        raise RuntimeError(f"checkpoint verification failed for {ckpt} (rc={rc})")
    return load_json(out, {})


def run_eval(schedule: dict, model: dict, gpu: int, env: dict) -> dict:
    if eval_complete(model):
        return load_json(eval_summary_path(model), {})
    out = EVAL_ROOT / model["_key"]
    out.mkdir(parents=True, exist_ok=True)
    best = Path(model["best_ckpt"])
    if not best.exists():
        raise RuntimeError(f"best checkpoint missing: {best}")
    ev = model["eval"]
    argv = [schedule["python"], "-I", str(REPO / ev["script"]),
            "--ckpt", str(best),
            "--manifest", schedule["manifest"],
            "--task-file", schedule["val_seen_ids"],
            "--out-dir", str(out),
            "--step-cap", "200",
            "--device", f"cuda:{gpu}"]
    if ev["model"] != "small_r3":
        argv += ["--model", ev["model"]]
    if ev.get("norm"):
        argv += ["--norm-file", schedule.get("norm_file_retrain") or schedule["norm_file"]]
    rc = run(argv, env, LOG_DIR / f"{model['_key']}_eval.log", REPO)
    if rc != 0:
        raise RuntimeError(f"Val-Seen evaluation failed (rc={rc})")
    summary = load_json(out / "val_seen_summary.json", {})
    if not summary.get("complete") or int(summary.get("completed_episodes", 0)) != 2498:
        raise RuntimeError(f"Val-Seen evaluation incomplete: {summary}")
    return summary


def run_model(schedule: dict, model: dict, gpu: int, skip_eval: bool,
              dry: bool, state: dict, state_lock: threading.Lock,
              wait_gpu: int = 0) -> None:
    key = model["_key"]
    log(f"{key}: queue start on GPU {gpu}")

    if eval_complete(model):
        log(f"{key}: already complete (2498-task eval present); skip")
        with state_lock:
            state["models"][key]["status"] = "done"
            state["models"][key]["gpu"] = gpu
            atomic_json(STATE, state)
        return

    if not dry and model.get("normalized"):
        norm = schedule.get("norm_file_retrain") or schedule["norm_file"]
        if not Path(norm).exists():
            raise RuntimeError(
                f"normalization statistics missing: {norm}; run "
                f"scripts/recompute_normalizer.sh after materialising the memmap")
    if not dry:
        need = require_gpu(gpu, model, wait_gpu)
        log(f"{key}: GPU {gpu} free memory OK (need {need} MiB)")

    with state_lock:
        state["models"][key].update({"status": "training", "gpu": gpu,
                                     "started_at": now()})
        atomic_json(STATE, state)

    # ---- training stages -------------------------------------------------
    train_done = Path(model["run_root"]) / ".stage14_training_DONE"
    if train_done.exists():
        log(f"{key}: training already marked done; skip to verification")
    else:
        for stage in model["stages"]:
            name = stage["name"]
            marker = Path(model["run_root"]) / f".stage14_{name}_DONE"
            if marker.exists():
                log(f"{key}: stage {name} already done; skip")
                continue
            mapping = {
                "run_root": model["run_root"],
                "norm": schedule.get("norm_file_retrain") or schedule["norm_file"],
                "stability_ckpt": model.get("stability_ckpt", ""),
                "resume_ckpt": "",
                "offset": 0,
            }
            if name == "stability":
                if model.get("stability_ckpt") and Path(model["stability_ckpt"]).exists():
                    log(f"{key}: stability checkpoint already exists; skip stage")
                    copy_stability(model)
                    marker.write_text(now() + "\n")
                    continue
            if name == "continuation":
                try:
                    ckpt, offset = continuation_resume(model)
                except Exception:
                    if not dry:
                        raise
                    ckpt, offset = "{stability_ckpt}", 0
                mapping["resume_ckpt"] = ckpt
                mapping["offset"] = offset
                stage = dict(stage)
                args = list(stage["args"])
                if "--sched-offset-steps" in args:
                    args[args.index("--sched-offset-steps") + 1] = str(offset)
                if "--resume" in args:
                    args[args.index("--resume") + 1] = ckpt
                stage["args"] = args
                log(f"{key}: continuation resume={ckpt} cosine_offset={offset}")
            elif name == "train":
                # train_expert --resume is a flag; enable it if a last.pt exists.
                last = Path(model["last_ckpt"])
                if last.exists() and (Path(model["run_dir"]) / "training_history.jsonl").exists():
                    stage = dict(stage)
                    stage["args"] = list(stage["args"])
                    if "--resume" not in stage["args"]:
                        stage["args"].append("--resume")
                    log(f"{key}: resuming from {last}")

            argv = stage_argv(schedule, model, stage, mapping, gpu)
            log(f"{key}: stage {name} command: {' '.join(argv)}")
            if dry:
                continue
            stop_marker = Path(model["run_root"]) / f".stage14_{name}_EARLY_STOP.json"
            monitor_model = model if name in ("train", "continuation") else None
            rc = run(argv, base_env(schedule, model, stage),
                     LOG_DIR / f"{key}_{name}.log", REPO,
                     monitor_model=monitor_model,
                     stop_marker=stop_marker if monitor_model else None)
            if rc != 0 and stop_marker.exists():
                log(f"{key}: early-stopped at epoch boundary; treating as success")
                rc = 0
            if rc != 0:
                raise RuntimeError(f"{key}: stage {name} exited rc={rc}; "
                                   f"queue stopped (no blind retry)")
            marker.write_text(now() + "\n")
            if name == "stability":
                copy_stability(model)
                if not Path(model["stability_ckpt"]).exists():
                    raise RuntimeError(
                        f"{key}: stability stage exited 0 but {model['stability_ckpt']} "
                        f"is missing; refusing to start the continuation")
        if not dry:
            train_done.write_text(now() + "\n")

    # ---- verify best.pt --------------------------------------------------
    if not dry:
        verify(model, "best", Path(model["best_ckpt"]))
        log(f"{key}: best.pt verified")

    # ---- Val-Seen evaluation --------------------------------------------
    if skip_eval:
        log(f"{key}: --skip-eval, training stage finished")
    else:
        with state_lock:
            state["models"][key]["status"] = "evaluating"
            atomic_json(STATE, state)
        if dry:
            log(f"{key}: [dry-run] would run Val-Seen eval on GPU {gpu}")
        else:
            summary = run_eval(schedule, model, gpu,
                               base_env(schedule, model, {"args": [], "env": {}}))
            with state_lock:
                state["models"][key]["eval"] = {
                    "sr": summary.get("sr"), "osr": summary.get("osr"),
                    "spl": summary.get("spl"), "ne_m": summary.get("ne_m"),
                    "ndtw": summary.get("ndtw"),
                    "mean_steps": summary.get("mean_steps"),
                    "stop_rate": summary.get("stop_rate"),
                    "stop_precision": summary.get("stop_precision"),
                    "completed_episodes": summary.get("completed_episodes"),
                    "ckpt_sha": summary.get("ckpt_sha"),
                }
                atomic_json(STATE, state)
            log(f"{key}: eval complete SR={summary.get('sr'):.4f}")

    with state_lock:
        state["models"][key].update({"status": "done", "finished_at": now(),
                                     "gpu": gpu})
        atomic_json(STATE, state)
    log(f"{key}: DONE on GPU {gpu}")


def queue_worker(schedule: dict, gpu: int, keys: list[str], args,
                 state: dict, state_lock: threading.Lock) -> None:
    for key in keys:
        model = dict(schedule["models"][key])
        model["_key"] = key
        try:
            run_model(schedule, model, gpu, args.skip_eval, args.dry_run,
                      state, state_lock, args.wait_gpu)
        except Exception as exc:  # noqa: BLE001
            msg = f"{key}: FAILED on GPU {gpu}: {exc}"
            log(msg)
            diag = LOG_DIR / f"{key}_FAILED.md"
            diag.write_text(f"# {msg}\n\n- time: {now()}\n"
                            f"- see {LOG_DIR / (key + '_' + 'train.log')}\n",
                            encoding="utf-8")
            with state_lock:
                state["models"][key].update({"status": "failed",
                                             "error": str(exc),
                                             "failed_at": now()})
                atomic_json(STATE, state)
            return  # stop this GPU queue; the other GPU keeps running


def main() -> int:
    global SCHEDULE, STATE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--schedule", default=str(HERE / "configs/schedule.json"))
    ap.add_argument("--state", default=str(STATE),
                    help="scheduler state path (use a separate file for an auxiliary queue)")
    ap.add_argument("--gpu", type=int, choices=[0, 1, 2], default=None)
    ap.add_argument("--model", default="")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wait-gpu", type=int, default=0,
                    help="seconds to wait for enough free GPU memory (0=fail fast)")
    ap.add_argument("--mid-epoch-every", type=int, default=0,
                    help="pass --mid-epoch-every N to training stages "
                         "(0 = epoch-end checkpoints only)")
    args = ap.parse_args()
    global MID_EPOCH_EVERY
    MID_EPOCH_EVERY = int(args.mid_epoch_every)

    SCHEDULE = json.loads(Path(args.schedule).read_text(encoding="utf-8"))
    STATE = Path(args.state)
    if args.dry_run:
        STATE = Path("/data/citynav_mec/runs/stage14/scheduler_state.dryrun.json")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    state = load_json(STATE, {"models": {}})
    for key in SCHEDULE["models"]:
        state["models"].setdefault(key, {"status": "pending"})
    state["updated_at"] = now()

    queues = {}
    if args.model:
        matches = [g for g, keys in SCHEDULE["queues"].items() if args.model in keys]
        if not matches:
            raise SystemExit(f"model {args.model!r} is not in any queue")
        queues[matches[0]] = [args.model]
    else:
        queues = {str(g): list(keys) for g, keys in SCHEDULE["queues"].items()}
    if args.gpu is not None:
        queues = {str(args.gpu): queues[str(args.gpu)]}

    log(f"scheduler start queues={queues} dry_run={args.dry_run}")
    state_lock = threading.Lock()
    threads = []
    for g, keys in queues.items():
        t = threading.Thread(target=queue_worker,
                             args=(SCHEDULE, int(g), keys, args, state, state_lock),
                             daemon=False)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    state["updated_at"] = now()
    atomic_json(STATE, state)
    log("scheduler finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
