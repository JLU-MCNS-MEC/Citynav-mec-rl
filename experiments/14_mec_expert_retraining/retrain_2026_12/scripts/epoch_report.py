#!/usr/bin/env python3
"""Per-epoch historical comparison + five-model table + ETA.

Run periodically (cron every 5 minutes).  It is read-only with respect to the
run directories: all generated reports live under
/data/citynav_mec/logs/stage14/.

Outputs per model:
  progress_latest.md, progress_history.jsonl, epoch_comparison.csv/md,
  gpu_util.jsonl, best_epoch.json, training_history.jsonl (symlink)
Global:
  FIVE_MODEL_EPOCH_COMPARISON.csv/md, FIVE_MODEL_HISTORICAL_EPOCH_COMPARISON.md,
  ETA.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
HERE = REPO / "experiments/14_mec_expert_retraining/retrain_2026_12"
SCHEDULE = json.loads((HERE / "configs/schedule.json").read_text(encoding="utf-8"))
OUT_ROOT = Path("/data/citynav_mec/logs/stage14")
CLASSES = ("Stop", "Forward", "TurnLeft", "TurnRight")
EVAL_SECONDS = 150 * 60  # conservative single-process 2498-task estimate


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def load_jsonl(path: Path, epochs=None) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        ep = r.get("epoch")
        if not isinstance(ep, int):
            continue
        if epochs and not (epochs[0] <= ep <= epochs[1]):
            continue
        rows.append(r)
    return rows


def parse_progress_markdown(path: Path, epochs) -> list[dict]:
    """Parse the Large-R4 PROGRESS_REPORT table into history-like rows."""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 8:
            continue
        try:
            ep = int(cols[0])
        except ValueError:
            continue
        if epochs and not (epochs[0] <= ep <= epochs[1]):
            continue
        def num(s):
            try:
                return float(s)
            except ValueError:
                return None
        f1 = num(cols[4])          # Ep | 原Large | TS | TM-R3 | Large-R4 | ...
        if f1 is None:
            continue
        sec = None
        if cols[7].endswith("min"):
            v = num(cols[7].split()[0])
            sec = v * 60 if v is not None else None
        rows.append({"epoch": ep, "train_loss": num(cols[5]),
                     "dev": {"macro_f1": f1}, "lr": num(cols[6]),
                     "seconds": sec, "_source": "PROGRESS_REPORT.md"})
    return rows


def historical_rows(model: dict) -> dict[int, dict]:
    hist = {}
    for spec in model.get("historical", {}).get("history_files", []):
        path = (REPO / spec["path"]) if not Path(spec["path"]).is_absolute() \
            else Path(spec["path"])
        epochs = spec.get("epochs")
        if spec.get("kind") == "progress_markdown":
            rows = parse_progress_markdown(path, epochs)
        else:
            rows = load_jsonl(path, epochs)
        for r in rows:
            ep = int(r["epoch"])
            hist[ep] = normalize(r)
    for ep, f1 in model.get("historical", {}).get("special_f1", {}).items():
        hist.setdefault(int(ep), {})["dev_f1"] = f1
    return hist


def normalize(r: dict) -> dict:
    dev = r.get("dev") or {}
    gpu = r.get("gpu") or {}
    per = dev.get("per_class") or {}
    out = {
        "train_loss": r.get("train_loss"),
        "train_acc": r.get("train_acc"),
        "dev_loss": dev.get("loss"),
        "dev_acc": dev.get("accuracy"),
        "dev_f1": dev.get("macro_f1"),
        "lr": r.get("lr"),
        "seconds": r.get("seconds"),
        "grad_norm": r.get("grad_norm"),
        "nan_updates": r.get("nan_updates", r.get("nan_losses")),
        "skipped_updates": r.get("skipped_updates"),
        "peak_mem_gb": r.get("peak_mem_gb"),
        "gpu_util_pct": gpu.get("gpu_util_pct"),
        "gpu_mem_mib": gpu.get("mem_mib"),
    }
    for c in CLASSES:
        p = per.get(c) or {}
        out[f"pc_{c}_precision"] = p.get("precision")
        out[f"pc_{c}_recall"] = p.get("recall")
        out[f"pc_{c}_f1"] = p.get("f1")
    return out


def current_rows(model: dict) -> list[dict]:
    path = Path(model["run_dir"]) / "training_history.jsonl"
    return [normalize(r) | {"epoch": int(r["epoch"])} for r in load_jsonl(path)]


def fmt(v, digits=4, suffix=""):
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{digits}f}{suffix}"
    return f"{v}{suffix}"


def pct_delta(cur, hist):
    if cur is None or hist is None:
        return None
    return (cur - hist) * 100.0



def grad_norm_stats(run_dir: Path, out_dir: Path) -> dict:
    """Per-epoch mean/max pre-clip gradient norm from grad_trace.jsonl."""
    trace = Path(run_dir) / "grad_trace.jsonl"
    if not trace.exists():
        return {}
    st = trace.stat()
    cache_path = out_dir / ".grad_norm_cache.json"
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        cache = {}
    if cache.get("mtime") == st.st_mtime and cache.get("size") == st.st_size:
        return cache.get("epochs", {})
    sums, counts, maxs = {}, {}, {}
    with trace.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            ep, v = r.get("epoch"), r.get("grad_norm_preclip")
            if isinstance(ep, int) and isinstance(v, (int, float)):
                sums[ep] = sums.get(ep, 0.0) + float(v)
                counts[ep] = counts.get(ep, 0) + 1
                maxs[ep] = max(maxs.get(ep, 0.0), float(v))
    epochs = {str(ep): {"mean": sums[ep] / counts[ep], "max": maxs[ep],
                        "n": counts[ep]} for ep in sums}
    try:
        cache_path.write_text(json.dumps({"mtime": st.st_mtime, "size": st.st_size,
                                          "epochs": epochs}, indent=1),
                              encoding="utf-8")
    except Exception:
        pass
    return epochs


def write_per_model(key: str, model: dict, hist: dict, cur: list[dict]) -> dict:
    out = OUT_ROOT / key
    out.mkdir(parents=True, exist_ok=True)
    gn = grad_norm_stats(Path(model["run_dir"]), out)
    for r in cur:
        if r.get("grad_norm") is None and str(r["epoch"]) in gn:
            r["grad_norm"] = gn[str(r["epoch"])]["mean"]
            r["grad_norm_max"] = gn[str(r["epoch"])]["max"]
    by_ep = {int(r["epoch"]): r for r in cur}
    max_ep = max(by_ep, default=-1)
    hist_best = model["historical"].get("best_dev_f1")
    hist_best_ep = model["historical"].get("best_epoch")

    # training_history symlink + gpu_util
    src_hist = Path(model["run_dir"]) / "training_history.jsonl"
    link = out / "training_history.jsonl"
    try:
        if link.is_symlink() or link.exists():
            link.unlink()
        if src_hist.exists():
            link.symlink_to(src_hist)
    except Exception:
        pass
    with (out / "gpu_util.jsonl").open("w", encoding="utf-8") as f:
        for r in cur:
            f.write(json.dumps({"epoch": r["epoch"],
                                "gpu_util_pct": r.get("gpu_util_pct"),
                                "gpu_mem_mib": r.get("gpu_mem_mib"),
                                "peak_mem_gb": r.get("peak_mem_gb"),
                                "seconds": r.get("seconds")}) + "\n")

    # epoch comparison
    csv_fields = ["epoch", "current_train_loss", "historical_train_loss",
                  "current_train_acc", "historical_train_acc",
                  "current_dev_loss", "historical_dev_loss",
                  "current_dev_acc", "historical_dev_acc",
                  "current_dev_f1", "historical_dev_f1", "f1_delta_pp",
                  "current_lr", "historical_lr", "seconds",
                  "gpu_util_pct", "peak_mem_gb", "grad_norm", "grad_norm_max",
                  "nan_updates", "skipped_updates",
                  "current_best_f1", "current_best_epoch",
                  "historical_best_f1", "delta_to_historical_best_pp",
                  "refreshed_best"]
    for c in CLASSES:
        for m in ("precision", "recall", "f1"):
            csv_fields.append(f"current_pc_{c}_{m}")
        for m in ("precision", "recall", "f1"):
            csv_fields.append(f"historical_pc_{c}_{m}")
    rows_csv = []
    best_so_far, best_ep = -1.0, -1
    for ep in range(0, max(20, max_ep + 1)):
        c = by_ep.get(ep)
        h = hist.get(ep, {})
        if c:
            if c["dev_f1"] is not None and c["dev_f1"] > best_so_far:
                best_so_far, best_ep = c["dev_f1"], ep
        row = {
            "epoch": ep,
            "current_train_loss": c.get("train_loss") if c else None,
            "historical_train_loss": h.get("train_loss"),
            "current_train_acc": c.get("train_acc") if c else None,
            "historical_train_acc": h.get("train_acc"),
            "current_dev_loss": c.get("dev_loss") if c else None,
            "historical_dev_loss": h.get("dev_loss"),
            "current_dev_acc": c.get("dev_acc") if c else None,
            "historical_dev_acc": h.get("dev_acc"),
            "current_dev_f1": c.get("dev_f1") if c else None,
            "historical_dev_f1": h.get("dev_f1"),
            "f1_delta_pp": pct_delta(c.get("dev_f1") if c else None, h.get("dev_f1")),
            "current_lr": c.get("lr") if c else None,
            "historical_lr": h.get("lr"),
            "seconds": c.get("seconds") if c else None,
            "gpu_util_pct": c.get("gpu_util_pct") if c else None,
            "peak_mem_gb": c.get("peak_mem_gb") if c else None,
            "grad_norm": c.get("grad_norm") if c else None,
            "grad_norm_max": c.get("grad_norm_max") if c else None,
            "nan_updates": c.get("nan_updates") if c else None,
            "skipped_updates": c.get("skipped_updates") if c else None,
            "current_best_f1": best_so_far if best_so_far >= 0 else None,
            "current_best_epoch": best_ep if best_ep >= 0 else None,
            "historical_best_f1": hist_best,
            "delta_to_historical_best_pp": pct_delta(
                best_so_far if best_so_far >= 0 else None, hist_best),
            "refreshed_best": (best_so_far > hist_best) if best_so_far >= 0 else None,
        }
        if c:
            for cls in CLASSES:
                for m in ("precision", "recall", "f1"):
                    row[f"current_pc_{cls}_{m}"] = c.get(f"pc_{cls}_{m}")
        if h:
            for cls in CLASSES:
                for m in ("precision", "recall", "f1"):
                    row[f"historical_pc_{cls}_{m}"] = h.get(f"pc_{cls}_{m}")
        rows_csv.append(row)

    with (out / "epoch_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(rows_csv)

    md = [f"# {model['display']} — 逐 Epoch 历史对比", "",
          f"- updated: {now()}",
          f"- run dir: `{model['run_dir']}`",
          f"- current best Dev F1: {fmt(best_so_far)} @ epoch {best_ep if best_ep >= 0 else 'N/A'}",
          f"- historical best Dev F1: {fmt(hist_best)} @ epoch {hist_best_ep}",
          f"- delta to historical best: {fmt(pct_delta(best_so_far if best_so_far >= 0 else None, hist_best), 2, ' pp')}",
          f"- refreshed best: {('YES' if best_so_far > hist_best else 'NO') if best_so_far >= 0 else 'N/A'}",
          "",
          "| Epoch | 当前 Train Loss | 历史 Train Loss | 当前 Dev F1 | 历史 Dev F1 | F1变化(pp) | 当前 LR | Epoch耗时 | 当前 Dev Acc | 历史 Dev Acc | 当前 Best F1 | 与历史最佳差(pp) | 刷新Best | Grad Norm(mean/max) | GPU Util | Peak GB | NaN | Skips |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in rows_csv:
        md.append(
            f"| {r['epoch']} | {fmt(r['current_train_loss'])} | {fmt(r['historical_train_loss'])} | "
            f"{fmt(r['current_dev_f1'])} | {fmt(r['historical_dev_f1'])} | "
            f"{fmt(r['f1_delta_pp'], 2)} | {fmt(r['current_lr'], 8)} | "
            f"{fmt(r['seconds'], 1, 's')} | {fmt(r['current_dev_acc'])} | "
            f"{fmt(r['historical_dev_acc'])} | {fmt(r['current_best_f1'])} | "
            f"{fmt(r['delta_to_historical_best_pp'], 2)} | "
            f"{'YES' if r['refreshed_best'] else ('NO' if r['refreshed_best'] is not None else 'N/A')} | "
            f"{(fmt(r['grad_norm']) + '/' + fmt(r['grad_norm_max'], 2)) if r['grad_norm'] is not None else 'N/A'} | {fmt(r['gpu_util_pct'], 0, '%')} | "
            f"{fmt(r['peak_mem_gb'], 2)} | {fmt(r['nan_updates'])} | {fmt(r['skipped_updates'])} |")
    md += ["", "## 各类别（当前 Epoch 最新一行）", ""]
    latest = by_ep.get(max_ep, {})
    md.append("| Class | Precision | Recall | F1 |")
    md.append("|---|---:|---:|---:|")
    for cls in CLASSES:
        md.append(f"| {cls} | {fmt(latest.get(f'pc_{cls}_precision'))} | "
                  f"{fmt(latest.get(f'pc_{cls}_recall'))} | {fmt(latest.get(f'pc_{cls}_f1'))} |")
    (out / "epoch_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # progress history, append only new epochs
    ph = out / "progress_history.jsonl"
    seen = set()
    if ph.exists():
        for line in ph.read_text(encoding="utf-8").splitlines():
            try:
                seen.add(int(json.loads(line)["epoch"]))
            except Exception:
                pass
    with ph.open("a", encoding="utf-8") as f:
        for ep in sorted(by_ep):
            if ep in seen:
                continue
            r = by_ep[ep]
            f.write(json.dumps({
                "ts": now(), "model": key, "epoch": ep,
                "train_loss": r.get("train_loss"), "train_acc": r.get("train_acc"),
                "dev_loss": r.get("dev_loss"), "dev_acc": r.get("dev_acc"),
                "dev_f1": r.get("dev_f1"), "lr": r.get("lr"),
                "seconds": r.get("seconds"), "gpu_util_pct": r.get("gpu_util_pct"),
                "peak_mem_gb": r.get("peak_mem_gb"),
                "hist_dev_f1": hist.get(ep, {}).get("dev_f1"),
                "f1_delta_pp": pct_delta(r.get("dev_f1"), hist.get(ep, {}).get("dev_f1")),
                "best_so_far": None, "best_epoch": None,
            }) + "\n")

    # latest summary
    eta = model_eta(key, model, cur)
    latest_md = [
        f"# {model['display']} — latest progress", "",
        f"- updated: {now()}",
        f"- status: {'running/reporting' if cur else 'not started'}",
        f"- epochs completed: {len(cur)} (last epoch {max_ep if max_ep >= 0 else 'N/A'})",
        f"- current best Dev F1: {fmt(best_so_far)} @ epoch {best_ep if best_ep >= 0 else 'N/A'}",
        f"- historical best Dev F1: {fmt(hist_best)} @ epoch {hist_best_ep}",
        f"- delta: {fmt(pct_delta(best_so_far if best_so_far >= 0 else None, hist_best), 2, ' pp')}",
        f"- mean epoch time (current): {fmt(eta['current_mean_s'], 1, 's')}",
        f"- estimated remaining training: {eta['remaining_h']:.2f} h",
        f"- estimated eval: {eta['eval_h']:.2f} h",
        f"- estimated model finish: {eta['finish_iso']}",
        "",
    ]
    (out / "progress_latest.md").write_text("\n".join(latest_md) + "\n", encoding="utf-8")
    best_rec = {
        "model": key, "best_dev_macro_f1": best_so_far if best_so_far >= 0 else None,
        "best_epoch": best_ep if best_ep >= 0 else None,
        "historical_best_dev_macro_f1": hist_best,
        "historical_best_epoch": hist_best_ep,
        "refreshed_best": (best_so_far > hist_best) if best_so_far >= 0 else None,
        "updated": now(),
    }
    (out / "best_epoch.json").write_text(json.dumps(best_rec, indent=2) + "\n",
                                         encoding="utf-8")
    return {"model": key, "display": model["display"], "cur": cur, "hist": hist,
            "best": best_so_far, "best_ep": best_ep, "eta": eta}


def model_eta(key: str, model: dict, cur: list[dict]) -> dict:
    hist_mean = float(model["historical"].get("mean_epoch_s") or 0.0)
    secs = [r["seconds"] for r in cur if r.get("seconds")]
    cur_mean = statistics.mean(secs) if len(secs) >= 2 else None
    est = cur_mean or hist_mean
    last = max((int(r["epoch"]) for r in cur), default=-1)
    completed = last + 1
    hist_run = int(model["historical"].get("epochs_run", 20))
    rem_hist = max(0, hist_run - completed)
    max_epochs = int(model.get("max_epochs", 20))
    rem_full = max(0, max_epochs - completed)
    now_ts = time.time()
    eval_done = False
    try:
        s = json.loads((Path("/data/citynav_mec/evaluations/stage14") / key /
                        "val_seen_summary.json").read_text())
        eval_done = bool(s.get("complete"))
    except Exception:
        pass
    eval_s = 0 if eval_done else EVAL_SECONDS
    return {
        "current_mean_s": cur_mean, "historical_mean_s": hist_mean,
        "remaining_h": rem_hist * est / 3600.0,
        "remaining_full_h": rem_full * est / 3600.0,
        "eval_h": eval_s / 3600.0,
        "finish_iso": (datetime.now().astimezone()
                       + timedelta(seconds=rem_hist * est + eval_s)).isoformat(timespec="seconds"),
        "finish_full_iso": (datetime.now().astimezone()
                            + timedelta(seconds=rem_full * est + eval_s)).isoformat(timespec="seconds"),
    }


def write_five_model(summaries: dict) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    order = ["small_r3", "medium", "ts", "tm_r3", "large_r4"]
    # current F1 table
    with (OUT_ROOT / "FIVE_MODEL_EPOCH_COMPARISON.csv").open("w", newline="",
                                                               encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + [SCHEDULE["models"][k]["display"] for k in order])
        for ep in range(20):
            row = [ep]
            for k in order:
                by = {int(r["epoch"]): r for r in summaries[k]["cur"]}
                r = by.get(ep)
                row.append(r.get("dev_f1") if r else "")
            w.writerow(row)
    md = ["# 五模型逐 Epoch Dev Macro-F1（当前重训）", "",
          "| Epoch | " + " | ".join(SCHEDULE["models"][k]["display"] for k in order) + " |",
          "|---:|" + "---:|" * len(order)]
    for ep in range(20):
        vals = []
        for k in order:
            by = {int(r["epoch"]): r for r in summaries[k]["cur"]}
            r = by.get(ep)
            vals.append(fmt(r.get("dev_f1")) if r else "Pending")
        md.append(f"| {ep} | " + " | ".join(vals) + " |")
    (OUT_ROOT / "FIVE_MODEL_EPOCH_COMPARISON.md").write_text("\n".join(md) + "\n",
                                                              encoding="utf-8")

    md = ["# 五模型逐 Epoch Dev Macro-F1（历史记录）", "",
          "| Epoch | " + " | ".join(SCHEDULE["models"][k]["display"] for k in order) + " |",
          "|---:|" + "---:|" * len(order)]
    for ep in range(20):
        vals = []
        for k in order:
            h = summaries[k]["hist"].get(ep, {})
            vals.append(fmt(h.get("dev_f1")))
        md.append(f"| {ep} | " + " | ".join(vals) + " |")
    (OUT_ROOT / "FIVE_MODEL_HISTORICAL_EPOCH_COMPARISON.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    # ETA
    def eta_seconds(k):
        e = summaries[k]["eta"]
        return e["remaining_h"] * 3600 + e["eval_h"] * 3600

    lines = ["# Stage 14 retraining ETA", "", f"- generated: {now()}", "",
             "| Model | epochs done | mean epoch (s) | remaining (h) | eval (h) | finish (historical span) | finish (full 20) |",
             "|---|---:|---:|---:|---:|---|---|"]
    for k in order:
        s = summaries[k]
        e = s["eta"]
        lines.append(f"| {s['display']} | {len(s['cur'])} | {fmt(e['current_mean_s'] or e['historical_mean_s'], 1)} | "
                     f"{e['remaining_h']:.2f} | {e['eval_h']:.2f} | {e['finish_iso']} | {e['finish_full_iso']} |")
    lines.append("")
    for gpu, keys in SCHEDULE["queues"].items():
        total = sum(eta_seconds(k) for k in keys if not eval_done(k))
        lines.append(f"- GPU {gpu} queue ({' -> '.join(SCHEDULE['models'][k]['display'] for k in keys)}): "
                     f"remaining ≈ {total / 3600:.2f} h")
    overall = max(sum(eta_seconds(k) for k in keys if not eval_done(k))
                  for keys in SCHEDULE["queues"].values())
    def full_seconds(k):
        e = summaries[k]["eta"]
        return e["remaining_full_h"] * 3600 + e["eval_h"] * 3600
    overall_full = max(sum(full_seconds(k) for k in keys if not eval_done(k))
                       for keys in SCHEDULE["queues"].values())
    lines.append(f"- **overall wall-clock, historical span (both queues in parallel): ≈ {overall / 3600:.2f} h**")
    lines.append(f"- estimated completion (historical span): {(datetime.now().astimezone() + timedelta(seconds=overall)).isoformat(timespec='seconds')}")
    lines.append(f"- overall wall-clock, configured max epochs: ≈ {overall_full / 3600:.2f} h")
    lines.append(f"- estimated completion (configured max): {(datetime.now().astimezone() + timedelta(seconds=overall_full)).isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("Data preparation (rgbd/labels == done; candidates/features/memmap) is **not** included.")
    (OUT_ROOT / "ETA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def eval_done(key: str) -> bool:
    try:
        s = json.loads((Path("/data/citynav_mec/evaluations/stage14") / key /
                        "val_seen_summary.json").read_text())
        return bool(s.get("complete"))
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for key, model in SCHEDULE["models"].items():
        cur = current_rows(model)
        hist = historical_rows(model)
        summaries[key] = write_per_model(key, model, hist, cur)
    write_five_model(summaries)
    if not args.quiet:
        print(f"[{now()}] epoch report updated for "
              f"{', '.join(k for k in summaries)}")
        for k, s in summaries.items():
            print(f"  {s['display']}: epochs={len(s['cur'])} "
                  f"best={fmt(s['best'])} "
                  f"historical_best={fmt(SCHEDULE['models'][k]['historical']['best_dev_f1'])} "
                  f"eta={s['eta']['remaining_h']:.2f}h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
