#!/usr/bin/env python3
"""Per-epoch reporter: append one comparison block per completed epoch.

Runs forever (meant for a tmux window). Detects new records in
training_history.jsonl, writes a timestamped block to epoch_reports.log, and
refreshes PROGRESS_REPORT.md via monitor_large_r4.py at the same moment.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HIST = HERE / "runs/large/seed42/training_history.jsonl"
STATE = HERE / "epoch_reports.state.json"
LOG = HERE / "epoch_reports.log"
PY = "/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python"
BASELINES = {"Large(orig)": 0.6105, "TS": 0.6500, "TM-R3": 0.6407}


def load_hist() -> list[dict]:
    out = []
    if HIST.exists():
        for line in HIST.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def build_block(rec: dict, hist: list[dict]) -> str:
    best = max(hist, key=lambda r: r["dev"]["macro_f1"])
    f1 = rec["dev"]["macro_f1"]
    loss = rec["train_loss"]
    lr = rec["lr"]
    sec = rec.get("seconds", 0)
    durs = [float(r.get("seconds", 0)) for r in hist[-3:]]
    remaining = 19 - int(rec["epoch"])
    eta = sum(durs) / len(durs) / 60 * remaining if durs else 0
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    gpu = rec.get("gpu", {})
    return (
        f"\n===== {ts} · Epoch {rec['epoch']} 完成 =====\n"
        f"Large-R4 Dev Macro-F1 = {f1:.4f} | Train Loss = {loss:.4f} | "
        f"LR = {lr:.4e} | 耗时 {sec/60:.1f} min\n"
        f"当前最佳 = {best['dev']['macro_f1']:.4f} (Epoch {best['epoch']}) | "
        f"历史基准 原Large {BASELINES['Large(orig)']:.4f} / "
        f"TS {BASELINES['TS']:.4f} / TM-R3 {BASELINES['TM-R3']:.4f}\n"
        f"剩余 {remaining} epoch，动态 ETA ≈ {eta:.0f} min | "
        f"GPU {gpu.get('mem_mib', '?')} MiB {gpu.get('gpu_util_pct', '?')}% "
        f"{gpu.get('temp_c', '?')}C\n"
    )


def main() -> None:
    last = 11
    if STATE.exists():
        try:
            last = int(json.loads(STATE.read_text())["last_epoch"])
        except Exception:  # noqa: BLE001
            pass
    while True:
        try:
            hist = load_hist()
            new = [r for r in hist if int(r["epoch"]) > last]
            for rec in new:
                block = build_block(rec, hist)
                with LOG.open("a", encoding="utf-8") as fh:
                    fh.write(block)
                print(block.strip(), flush=True)
                last = int(rec["epoch"])
                STATE.write_text(json.dumps(
                    {"last_epoch": last,
                     "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                    indent=2) + "\n")
            subprocess.run([PY, "-I", str(HERE / "monitor_large_r4.py")],
                           capture_output=True, timeout=120)
        except Exception as e:  # noqa: BLE001
            with LOG.open("a", encoding="utf-8") as fh:
                fh.write(f"[watcher error {time.strftime('%H:%M:%S')}] {e}\n")
        time.sleep(60)


if __name__ == "__main__":
    main()
