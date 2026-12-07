#!/usr/bin/env python3
"""Concise Stage 14 status: one sentence per line, no wide tables.

Used by event_monitor.py for reports on a new epoch, a completed model, an
incident, or the 30-minute timer.  Read-only with respect to run directories.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
HERE = REPO / "experiments/14_mec_expert_retraining/retrain_2026_12"
SCHEDULE = json.loads((HERE / "configs/schedule.json").read_text(encoding="utf-8"))
RUNTIME_SCHEDULE = Path("/data/citynav_mec/runs/stage14/schedule_runtime.json")
if RUNTIME_SCHEDULE.exists():
    try:
        _runtime = json.loads(RUNTIME_SCHEDULE.read_text(encoding="utf-8"))
        if _runtime.get("queues") and _runtime.get("models"):
            SCHEDULE = _runtime
    except Exception:
        pass
STATE = Path("/data/citynav_mec/runs/stage14/scheduler_state.json")
MON = Path("/data/citynav_mec/logs/monitor/state.json")
LOGS = Path("/data/citynav_mec/logs")
FEAT_LOGS = LOGS / "features"
SPLITS = Path("/data/citynav_mec/datasets/citynav_data/sbfnav-data/original_citynav")
CANDS = REPO / "experiments/04_visual_goal_global_map_pipeline/cache_v2/candidates24"
B11 = REPO / "experiments/11_teacher_geometry_ablation/11B_transformer_m_v4"
CACHE = B11 / "results/cache/train_seen"
MEM = B11 / "results/data/train_seen_memmap"
NORM = Path("/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")
READY = Path("/data/citynav_mec/datasets/.data_ready")
EXTRA = Path("/data/citynav_mec/datasets/.sensaturban_extra_ready")
EVAL_ROOT = Path("/data/citynav_mec/evaluations/stage14")
TOTAL_EPISODES = 18521
EVAL_SECONDS = 150 * 60
HIST_FILES = ("train", "stability", "continuation")

sys.path.insert(0, str(HERE / "scripts"))
import epoch_report as er  # noqa: E402


def sh(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout).stdout.strip()
    except Exception:
        return ""


def load_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def tail(path: Path, lines: int = 120) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except Exception:
        return ""


def history_rows(model: dict) -> list[dict]:
    path = Path(model["run_dir"]) / "training_history.jsonl"
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def hm(dt: datetime) -> str:
    return dt.strftime("%H:%M")


def fmt_dt(dt: datetime, now: datetime) -> str:
    if dt.date() == now.date():
        return hm(dt)
    return dt.strftime("%m-%d %H:%M")


def next_report_ts(report_ts: float) -> float:
    return report_ts + 1800


def gpu_line() -> str:
    out = sh(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
              "--format=csv,noheader,nounits"])
    parts = []
    for line in out.splitlines():
        try:
            i, free, util = [x.strip() for x in line.split(",")]
            parts.append(f"GPU{i} {float(free) / 1024:.0f}GB/{int(float(util))}%")
        except Exception:
            pass
    return "GPU 空闲/利用率：" + "，".join(parts) + "。" if parts else "GPU 状态未知。"


def required_maps() -> set[str]:
    try:
        rows = json.loads((SPLITS / "citynav_train_seen.json").read_text(encoding="utf-8"))
        return {f"{r['area']}_block_{r['block']}" for r in rows}
    except Exception:
        return set()


REQ_MAPS = required_maps()


def candidate_progress() -> tuple[int, int, int]:
    """Return (log_i, log_n, train_map_libs_present)."""
    i = n = 0
    for m in re.finditer(r"\[(\d+)/(\d+)\]", tail(FEAT_LOGS / "build_candidates24.log", 400)):
        i, n = int(m.group(1)), int(m.group(2))
    have = sum(1 for m in REQ_MAPS if (CANDS / f"{m}.npz").exists())
    return i, n, have


def feature_progress() -> tuple[int, float | None]:
    """Return (episodes in journal, aggregate seconds per episode if known)."""
    done = 0
    for p in CACHE.glob("journal.part*.jsonl"):
        try:
            done += sum(1 for _ in p.open(encoding="utf-8", errors="replace"))
        except Exception:
            pass
    rates = []
    for p in sorted(FEAT_LOGS.glob("build_features_11b.worker*.log")):
        matches = re.findall(r"worker \d+: (\d+) eps in ([\d.]+)s",
                             tail(p, 300))
        if matches:
            n, s = int(matches[-1][0]), float(matches[-1][1])
            if n > 0 and s > 0:
                rates.append(n / s)
    if not rates:
        matches = re.findall(r"worker \d+: (\d+) eps in ([\d.]+)s",
                             tail(FEAT_LOGS / "build_features_11b.log", 400))
        if matches:
            n, s = int(matches[-1][0]), float(matches[-1][1])
            if n > 0 and s > 0:
                rates.append(n / s)
    rate = 1.0 / sum(rates) if rates else None
    if rate is None and done > 0:
        pids = sh(["pgrep", "-u", "zhangty", "-f", "build_features_11b[.]py"]).splitlines()
        if len(pids) == 1:
            et = sh(["ps", "-o", "etimes=", "-p", pids[0]])
            try:
                rate = float(et) / done
            except Exception:
                pass
    return done, rate


def data_prep_line(now: datetime) -> tuple[str, datetime | None]:
    """Return (one-line status, estimated data-ready time if known)."""
    if READY.exists():
        return "数据准备完成，训练队列已启动。", now
    if not EXTRA.exists():
        return "数据准备：等待 SensatUrban c6/7/9 校验与 RGBD 重建。", None

    i, n, have = candidate_progress()
    if n == 0 or i < n:
        eta = None
        if i > 0:
            pid = sh(["pgrep", "-u", "zhangty", "-f", "build_candidates24[.]py"])
            if pid:
                et = sh(["ps", "-o", "etimes=", "-p", pid.split()[0]])
                try:
                    eta = now + timedelta(seconds=max(0, n - i) * float(et) / i)
                except Exception:
                    pass
        s = f"数据准备：candidates24 进度 {i}/{n}，训练图候选库 {have}/{len(REQ_MAPS)}"
        if eta:
            s += f"，预计 {fmt_dt(eta, now)} 完成"
        return s + "。", eta
    if not CACHE.exists() or not any(CACHE.glob("journal.part*.jsonl")):
        return "数据准备：候选库已完成，正在启动 11B 特征构建。", None

    done, rate = feature_progress()
    master = tail(FEAT_LOGS / "build_features_11b.log", 30)
    feat_done = "build_features_11b done" in master
    if not feat_done:
        if "assemble" in master:
            return "数据准备：特征已收齐，正在组装 states.csv。", None
        eta = None
        if rate and done > 0:
            eta = now + timedelta(seconds=(TOTAL_EPISODES - done) * rate + 2700)
        s = f"数据准备：11B 特征 {done}/{TOTAL_EPISODES} eps"
        if eta:
            s += f"，特征预计 {fmt_dt(eta, now)} 完成（含 memmap/归一化）"
        elif done == 0:
            s += "，等待首批 episode"
        return s + "。", eta
    if not MEM.exists():
        return "数据准备：特征已组装，正在物化 memmap（约 20–30 分钟）。", None
    if not NORM.exists():
        return "数据准备：memmap 已完成，正在计算 Train-only 归一化。", None
    return "数据准备：缓存与归一化已完成，正在做完整池校验。", None


def scheduler_models() -> dict:
    return (load_json(STATE, {}) or {}).get("models", {})


def model_status(key: str) -> str:
    return str(scheduler_models().get(key, {}).get("status", "pending"))


def effective_status(key: str) -> str:
    """Ignore a failed flag left over from a previous scheduler invocation.

    A failure is stale when the scheduler was restarted after it (updated_at
    is later than failed_at) and the scheduler is currently running; the
    model is then queued for a retry, not failed in this run.
    """
    status = model_status(key)
    if status not in ("failed", "circuit_breaker"):
        return status
    state = load_json(STATE, {}) or {}
    failed = state.get("models", {}).get(key, {}).get("failed_at")
    updated = state.get("updated_at")
    try:
        failed_dt = datetime.fromisoformat(str(failed))
        updated_dt = datetime.fromisoformat(str(updated))
    except Exception:
        return status
    if updated_dt > failed_dt and sh(["pgrep", "-u", "zhangty",
                                      "-f", "queue_stage14[.]py"]):
        return "pending"
    return status


def eval_summary(key: str) -> dict:
    return load_json(EVAL_ROOT / key / "val_seen_summary.json", {}) or {}


def is_done(key: str) -> bool:
    return model_status(key) == "done" or (
        bool(eval_summary(key).get("complete"))
        and int(eval_summary(key).get("completed_episodes", 0)) == 2498)


def model_best(rows: list[dict]) -> tuple[float | None, int | None]:
    vals = [(int(r["epoch"]), float(r["dev"]["macro_f1"]))
            for r in rows
            if isinstance(r.get("dev"), dict)
            and isinstance(r["dev"].get("macro_f1"), (int, float))
            and isinstance(r.get("epoch"), int)]
    if not vals:
        return None, None
    ep, f1 = max(vals, key=lambda x: x[1])
    return f1, ep


def training_line() -> str:
    parts = []
    for key, model in SCHEDULE["models"].items():
        st = effective_status(key)
        rows = history_rows(model)
        max_ep = max((int(r["epoch"]) for r in rows if isinstance(r.get("epoch"), int)),
                     default=-1)
        best_f1, best_ep = model_best(rows)
        if st == "done" or is_done(key):
            summ = eval_summary(key)
            sr = summ.get("sr")
            if isinstance(sr, (int, float)):
                parts.append(f"{model['display']} 已完成（SR {sr * 100:.1f}%）")
            else:
                parts.append(f"{model['display']} 已完成")
        elif st in ("failed", "circuit_breaker"):
            parts.append(f"{model['display']} 失败")
        elif st == "evaluating":
            parts.append(f"{model['display']} 训练完成、评测中")
        elif st == "training":
            s = f"{model['display']} ep{max_ep + 1}/{model['max_epochs']}"
            if best_f1 is not None:
                s += f"（best {best_f1:.3f}@{best_ep}）"
            parts.append(s)
        else:
            parts.append(f"{model['display']} 排队")
    return "训练进展：" + "；".join(parts) + "。"


def epoch_lines(new_epochs: dict[str, list[int]]) -> list[str]:
    lines = []
    for key, eps in new_epochs.items():
        model = SCHEDULE["models"].get(key)
        if not model:
            continue
        rows = {int(r["epoch"]): r for r in history_rows(model)
                if isinstance(r.get("epoch"), int)}
        hist = er.historical_rows(model)
        best_f1, best_ep = model_best(list(rows.values()))
        for ep in sorted(set(int(x) for x in eps))[-3:]:
            row = rows.get(ep)
            if not row:
                continue
            dev = row.get("dev") or {}
            f1 = dev.get("macro_f1")
            if not isinstance(f1, (int, float)):
                continue
            hist_f1 = (hist.get(ep) or {}).get("dev_f1")
            s = f"{model['display']} ep{ep}: dev F1 {f1:.4f}"
            if isinstance(hist_f1, (int, float)):
                delta = (f1 - hist_f1) * 100.0
                verdict = "与历史一致" if abs(delta) <= 0.5 else "偏离历史"
                s += f"（历史 {hist_f1:.4f}，{delta:+.1f}pp，{verdict}）"
            sec = row.get("seconds")
            if isinstance(sec, (int, float)) and sec > 0:
                s += f"，用时 {sec / 60:.1f} 分钟"
            if best_f1 is not None:
                s += f"，当前 best {best_f1:.4f}@{best_ep}"
            lines.append(s + "。")
    if len(lines) > 5:
        return lines[:4] + [f"另有 {len(lines) - 4} 个新 epoch 已写入历史记录。"]
    return lines


def mean_epoch_s(model: dict, rows: list[dict]) -> float:
    secs = [float(r["seconds"]) for r in rows
            if isinstance(r.get("seconds"), (int, float)) and r["seconds"] > 0]
    if secs:
        return sum(secs[-3:]) / len(secs[-3:])
    return float(model["historical"]["mean_epoch_s"])


def eta_lines(now: datetime, prep_eta: datetime | None) -> list[str]:
    ready = READY.exists()
    base = now if ready else (prep_eta or now)
    lines = []
    for gpu, keys in SCHEDULE["queues"].items():
        cursor = base
        parts = []
        for key in keys:
            model = SCHEDULE["models"][key]
            st = effective_status(key)
            if st == "done" or is_done(key):
                parts.append(f"{model['display']} 已完成")
                continue
            if st in ("failed", "circuit_breaker"):
                parts.append(f"{model['display']} 已失败")
                continue
            rows = history_rows(model)
            max_ep = max((int(r["epoch"]) for r in rows if isinstance(r.get("epoch"), int)),
                         default=-1)
            done_ep = max_ep + 1
            if st == "evaluating":
                train_done = now
                eval_done = now + timedelta(seconds=EVAL_SECONDS)
            else:
                start = now if st == "training" else cursor
                mean_s = mean_epoch_s(model, rows)
                remaining = max(0, int(model["max_epochs"]) - done_ep)
                train_done = start + timedelta(seconds=remaining * mean_s)
                eval_done = train_done + timedelta(seconds=EVAL_SECONDS)
            parts.append(f"{model['display']} 训练 {fmt_dt(train_done, now)}、"
                         f"评测 {fmt_dt(eval_done, now)}")
            cursor = eval_done
        prefix = "数据就绪后 " if not ready else ""
        lines.append(f"{prefix}GPU{gpu}：" + "；".join(parts) + "。")
    lines.append("以上为训练上限；若逐 epoch 与历史一致，会在历史最佳 epoch 后提前停止。")
    return lines


def incident_lines() -> list[str]:
    lines = []
    models = scheduler_models()
    for key, st in models.items():
        status = effective_status(key)
        if status in ("failed", "circuit_breaker"):
            err = str(st.get("error", ""))[:100]
            lines.append(f"异常：{key} {status}，{err}。")
    if not READY.exists():
        if not sh(["pgrep", "-u", "zhangty", "-f", "run_data_pipeline[.]sh"]):
            text = tail(LOGS / "data_pipeline.log", 40)
            if "PIPELINE_STOP" in text or "PIPELINE_EXIT" in text:
                lines.append("异常：数据准备流水线已退出，未生成 .data_ready，请检查 data_pipeline.log。")
    else:
        if not sh(["pgrep", "-u", "zhangty", "-f", "queue_stage14[.]py"]):
            done = all(is_done(k) for k in SCHEDULE["models"])
            try:
                ready_age = time.time() - READY.stat().st_mtime
            except Exception:
                ready_age = 9999
            if not done and ready_age > 180:
                lines.append("异常：训练调度器未运行，但仍有模型未完成。")
    for key in SCHEDULE["models"]:
        if effective_status(key) not in ("training", "evaluating"):
            continue
        for name in HIST_FILES:
            path = LOGS / "stage14" / f"{key}_{name}.log"
            try:
                recent = time.time() - path.stat().st_mtime < 900
            except Exception:
                recent = False
            if recent:
                text = tail(path, 80)
                if "out of memory" in text.lower() or "CUDA error" in text:
                    lines.append(f"异常：{key} {name} 日志出现显存/CUDA 错误。")
                    break
    try:
        free_root = shutil.disk_usage("/").free
        free_data = shutil.disk_usage("/data").free
        if free_root < 20 * 1024**3 or free_data < 20 * 1024**3:
            lines.append(f"异常：磁盘空间不足（/ {free_root / 1024**3:.0f}GB，"
                         f"/data {free_data / 1024**3:.0f}GB）。")
    except Exception:
        pass
    return lines[:3]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new-epochs", default="{}",
                    help="JSON mapping model key -> list of new epoch numbers")
    ap.add_argument("--report-ts", type=float, default=time.time())
    ap.add_argument("--kind", default="timer")
    args = ap.parse_args()
    now_dt = datetime.fromtimestamp(args.report_ts)
    try:
        new_epochs = json.loads(args.new_epochs)
    except Exception:
        new_epochs = {}

    prep, prep_eta = data_prep_line(now_dt)
    out = [f"[{now_dt.strftime('%m-%d %H:%M')}] Stage 14", "- " + prep]
    if READY.exists():
        out.append("- " + training_line())
    else:
        out.append("- 训练未开始（等待数据准备完成）。")
    out.extend("- " + s for s in epoch_lines(new_epochs))
    out.append("- " + gpu_line())
    out.extend("- " + s for s in eta_lines(now_dt, prep_eta))
    out.extend("- " + s for s in incident_lines())
    nxt = datetime.fromtimestamp(next_report_ts(args.report_ts))
    out.append(f"- 下次定时汇报 {hm(nxt)}；出现新 epoch 或异常时立即汇报。")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
