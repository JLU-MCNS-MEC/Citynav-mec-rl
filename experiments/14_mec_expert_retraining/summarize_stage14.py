#!/usr/bin/env python3
"""Stage 14: aggregate training + closed-loop results into the comparison table.

Reads (never writes outside experiments/14_mec_expert_retraining/results/):
  runs/<key>/seed42/history.jsonl
  results/closed_loop/val_seen_2498/<key>/journal.jsonl
Writes:
  results/SUMMARY.md, results/summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ["small", "medium", "ts", "tm", "large"]
NAMES = {"small": "Small", "medium": "Medium", "ts": "Transformer-S",
         "tm": "Transformer-M", "large": "Large"}
TARGETS = {"small": 5, "medium": 15, "ts": 40, "tm": 100, "large": 200}
N_VAL_SEEN = 2498


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def train_info(key: str) -> dict:
    hist = read_jsonl(HERE / "runs" / key / "seed42/history.jsonl")
    info = {"epochs": len(hist), "best_epoch": None, "best_dev_f1": None,
            "last_dev_f1": None, "train_seconds": None, "peak_mem_gb": None}
    if not hist:
        return info
    f1s = [float(h["dev"]["macro_f1"]) for h in hist]
    i = max(range(len(f1s)), key=f1s.__getitem__)
    info.update({"best_epoch": int(hist[i]["epoch"]),
                 "best_dev_f1": f1s[i], "last_dev_f1": f1s[-1],
                 "train_seconds": sum(float(h.get("seconds", 0)) for h in hist),
                 "peak_mem_gb": max(float(h.get("peak_mem_gb", 0)) for h in hist)})
    return info


def eval_info(key: str) -> dict:
    journal = HERE / "results/closed_loop/val_seen_2498" / key / "journal.jsonl"
    recs = read_jsonl(journal)
    info = {"n": len(recs), "sr": None, "osr": None, "spl": None, "ne": None,
            "collision": None, "exception": None}
    if not recs:
        return info
    n = len(recs)
    info["sr"] = sum(bool(r["success"]) for r in recs) / n
    info["osr"] = sum(bool(r["osr"]) for r in recs) / n
    info["spl"] = sum(float(r.get("spl") or 0.0) for r in recs) / n
    nes = [float(r["ne_m"]) for r in recs if r.get("ne_m") is not None]
    info["ne"] = sum(nes) / len(nes) if nes else None
    info["collision"] = sum(bool(r.get("collision")) for r in recs) / n
    info["exception"] = sum(r.get("execution_status") == "exception"
                            for r in recs) / n
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in KEYS:
        t, e = train_info(key), eval_info(key)
        rows.append({"key": key, "model": NAMES[key], "target_gflops": TARGETS[key],
                     **t, **e})
    fields = ["key", "model", "target_gflops", "epochs", "best_epoch",
              "best_dev_f1", "last_dev_f1", "train_seconds", "peak_mem_gb",
              "n", "sr", "osr", "spl", "ne", "collision", "exception"]
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else
                            (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]))
                        for k in fields})
    lines = ["# Stage 14 五模型训练与 Val-Seen 闭环结果", "",
             "Dev = 训练池 2% episode 独立留出（与 Val-Seen 2498 任务无重叠）；",
             "闭环协议：STOP 半径 20 m，最大 200 步，2498 条 Val-Seen 任务。", "",
             "| 模型 | 目标 FLOPs | Epochs | Best Epoch | Dev Macro-F1 | "
             "SR | OSR | SPL | NE (m) | 闭环任务数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda v, p=4: "—" if v is None else f"{v:.{p}f}"
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['target_gflops']}G | {r['epochs']} | "
            f"{'—' if r['best_epoch'] is None else r['best_epoch']} | "
            f"{fmt(r['best_dev_f1'])} | {fmt(r['sr'])} | {fmt(r['osr'])} | "
            f"{fmt(r['spl'])} | {fmt(r['ne'], 2)} | {r['n']}/{N_VAL_SEEN} |")
    lines += ["", "注：SR/OSR/SPL/NE 仅在该模型闭环 journal 完整时（2498 条）"
                  "才是最终值；训练中的模型显示上一阶段结果或空。", ""]
    (out / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out/'SUMMARY.md'} and {out/'summary.csv'}")
    for r in rows:
        print(f"{r['model']:14s} epochs={r['epochs']:2d} "
              f"devF1={fmt(r['best_dev_f1'])} SR={fmt(r['sr'])} "
              f"OSR={fmt(r['osr'])} SPL={fmt(r['spl'])} NE={fmt(r['ne'], 2)} "
              f"n={r['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
