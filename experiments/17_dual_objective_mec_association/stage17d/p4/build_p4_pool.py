#!/usr/bin/env python3
"""Freeze the Stage 17-P4 expert pool from the Stage-14 Train-Dev bests.

Refuses to write the manifest until:
  * Stage 14 Small-R3 training has genuinely finished, and
  * its merged 2,498-task Val-Seen evaluation is complete.
The five experts keep the Stage-17 deployment keys small/medium/ts/tm/large.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # stage17d/p4
ROOT17 = HERE.parents[1]                        # experiments/17_dual_objective_mec_association
REPO = ROOT17.parents[1]
EXP14 = REPO / "experiments/14_mec_expert_retraining"
OUT = ROOT17 / "configs/expert_pool_p4.json"
AUDIT = HERE / "EXPERT_POOL_AUDIT.md"

EXPERTS = {
    "small": {
        "loader": "stage11_small_mec4",
        "kwargs": {"d_model": 256, "dropout": 0.1},
        "checkpoint": EXP14 / "small_r3_original_architecture"
                      "/checkpoints/Small-R3/best.pt",
        "history": EXP14 / "small_r3_original_architecture"
                   "/results/Small-R3/training_history.jsonl",
        "gflops": 0.004473344,
        "provenance": "Stage-14 Small-R3 (SmallMEC4, Train-Dev best)",
    },
    "medium": {
        "loader": "stage14_preset",
        "checkpoint": EXP14 / "checkpoints/Medium/best.pt",
        "history": EXP14 / "results/Medium/training_history.jsonl",
        "gflops": 14.978528,
        "provenance": "Stage-14 Medium (unchanged)",
    },
    "ts": {
        "loader": "stage14_preset",
        "checkpoint": EXP14 / "stability_revision/runs/ts/seed42"
                      "/checkpoints/best.pt",
        "history": EXP14 / "stability_revision/runs/ts/seed42"
                   "/training_history.json",
        "gflops": 39.671126,
        "provenance": "Stage-14 TS (unchanged)",
    },
    "tm": {
        "loader": "stage14_preset",
        "checkpoint": EXP14 / "tm_r3_lr_continuation/runs/tm/seed42"
                      "/checkpoints/best.pt",
        "history": EXP14 / "tm_r3_lr_continuation/runs/tm/seed42"
                   "/training_history.jsonl",
        "gflops": 100.025418,
        "provenance": "Stage-14 TM-R3 (unchanged)",
    },
    "large": {
        "loader": "stage14_preset",
        "checkpoint": EXP14 / "large_r4_lr_continuation/runs/large/seed42"
                      "/checkpoints/best.pt",
        "history": EXP14 / "large_r4_lr_continuation/runs/large/seed42"
                   "/training_history.jsonl",
        "gflops": 199.723981,
        "provenance": "Stage-14 Large-R4 (Train-Dev best)",
    },
}
SMALL_EVAL = (EXP14 / "small_r3_original_architecture"
              "/evaluation/val_seen_summary.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_hist(path: Path):
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        return [data] if isinstance(data, dict) else []
    except json.JSONDecodeError:
        return [json.loads(l) for l in raw.splitlines() if l.strip()]


def f1(rec):
    if "dev_macro_f1" in rec:
        return float(rec["dev_macro_f1"])
    return float(rec.get("dev", {}).get("macro_f1", float("nan")))


def small_training_finished() -> tuple[bool, str]:
    alive = subprocess.run(
        ["pgrep", "-f", "train_small_r3.py --epochs 20"],
        capture_output=True, text=True).stdout.strip()
    hist = load_hist(EXPERTS["small"]["history"])
    if not hist:
        return False, "Small-R3 history missing"
    last_ep = int(hist[-1]["epoch"])
    prog = {}
    try:
        prog = json.loads((EXP14 / "small_r3_original_architecture"
                           "/results/Small-R3/train_progress.json").read_text())
    except Exception:  # noqa: BLE001
        pass
    done = bool(prog.get("done")) or last_ep >= 19
    if alive:
        return False, f"Small-R3 process alive (last epoch {last_ep})"
    if not done:
        return False, f"Small-R3 stopped before completion (last epoch {last_ep})"
    return True, f"Small-R3 finished at epoch {last_ep}"


def main() -> int:
    ok, why = small_training_finished()
    if not ok:
        print(f"[build_p4_pool] BLOCKED: {why}")
        return 3
    ev = {}
    try:
        ev = json.loads(SMALL_EVAL.read_text())
    except Exception:  # noqa: BLE001
        pass
    if not ev or not ev.get("complete") or int(ev.get("completed_episodes", 0)) != 2498:
        print("[build_p4_pool] BLOCKED: Small-R3 Val-Seen eval incomplete")
        return 3

    experts = {}
    audit_rows = []
    for key, e in EXPERTS.items():
        ck = e["checkpoint"]
        if not ck.exists():
            print(f"[build_p4_pool] BLOCKED: missing {ck}")
            return 3
        hist = load_hist(e["history"])
        if not hist:
            print(f"[build_p4_pool] BLOCKED: missing history {e['history']}")
            return 3
        best = max(hist, key=f1)
        dev_f1 = f1(best)
        epoch = int(best["epoch"])
        sha = sha256(ck)
        experts[key] = {
            "loader": e["loader"],
            "checkpoint": str(ck.relative_to(REPO)),
            "sha256": sha,
            "gflops": e["gflops"],
            "dev_macro_f1": dev_f1,
            "ckpt_epoch": epoch,
            "provenance": e["provenance"],
        }
        if key == "small":
            experts[key]["kwargs"] = e["kwargs"]
            experts[key]["val_seen_sr"] = ev.get("sr")
        audit_rows.append((key, epoch, dev_f1, sha))

    cfg = {
        "version": "p4",
        "created": __import__("time").strftime("%Y-%m-%d"),
        "frozen": True,
        "note": "Stage 17-P4: Small-R3 and Large-R4 replace the corresponding "
                "frozen experts; Medium/TS/TM-R3 unchanged. Only the expert "
                "weights and their Train-Dev quality priors change.",
        "experts": experts,
        "deployment": {"nodes": 10, "per_model": 2, "mec_tflops": 10.0,
                       "coverage_m": 500.0},
        "unchanged": {"d_max_ms": 400.0, "battery_j": 360000.0,
                      "reward": "lambda_Q=1.0, lambda_D=0.5, gamma=1.0"},
    }
    OUT.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    lines = ["# Stage 17-P4 Expert Pool Audit", "",
             "Frozen from Stage-14 Train-Dev best checkpoints.", "",
             "| Expert | Epoch | Dev Macro-F1 | GFLOPs | SHA256 |",
             "|---|---:|---:|---:|---|"]
    for key, epoch, dev, sha in audit_rows:
        lines.append(f"| {key} | {epoch} | {dev:.4f} | "
                     f"{EXPERTS[key]['gflops']} | `{sha}` |")
    lines += ["", f"Small-R3 Val-Seen: complete={ev.get('complete')}, "
                  f"n={ev.get('completed_episodes')}, SR={ev.get('sr')}, "
                  f"OSR={ev.get('osr')}, SPL={ev.get('spl')}, "
                  f"NE={ev.get('ne_m')}", ""]
    AUDIT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"written": str(OUT), "audit": str(AUDIT),
                      "experts": {k: {"epoch": v["ckpt_epoch"],
                                      "dev_macro_f1": v["dev_macro_f1"],
                                      "sha256": v["sha256"]}
                                  for k, v in experts.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
