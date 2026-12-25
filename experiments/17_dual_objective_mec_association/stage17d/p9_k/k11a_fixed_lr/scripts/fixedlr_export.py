#!/usr/bin/env python3
"""Export FixedLR algorithm snapshots to repo (lightweight) and backfill legacy log aliases."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixedlr_common as fc

ROOT = fc.ROOT


def backfill_history(algo):
    """Add required alias fields for runs started before the field patch (DDPG formal).

    Derives values strictly from already-logged fields:
      valid_service_steps <- valid_mec_service_count / valid_service_count / T_i
      cumulative_latency_ms <- cumulative_e2e_ms / D_i_ms
      training_time <- training_time_sec / elapsed_time
      gradient_norm <- sqrt(grad_q^2 + grad_pi^2) when available (else None)
    """
    hp = fc.RUNS[algo] / "history.jsonl"
    if not hp.exists():
        return {"algo": algo, "exists": False}
    rows = []
    for ln in hp.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    changed = 0; backup = None
    for r in rows:
        touched = False
        if r.get("valid_service_steps") is None:
            r["valid_service_steps"] = int(r.get("valid_mec_service_count", r.get("valid_service_count", r.get("T_i", 0))) or 0)
            touched = True
        if r.get("cumulative_latency_ms") is None:
            v = r.get("cumulative_e2e_ms", r.get("D_i_ms"))
            if v is not None:
                r["cumulative_latency_ms"] = float(v); touched = True
        if r.get("training_time") is None:
            v = r.get("training_time_sec", r.get("elapsed_time"))
            if v is not None:
                r["training_time"] = float(v); touched = True
        if "gradient_norm" not in r or r.get("gradient_norm") is None:
            try:
                gq = r.get("grad_q"); gp = r.get("grad_pi")
                if gq is not None or gp is not None:
                    r["gradient_norm"] = math.sqrt(float(gq or 0.0) ** 2 + float(gp or 0.0) ** 2)
                elif "gradient_norm" not in r:
                    r["gradient_norm"] = None
                touched = True
            except Exception:
                pass
        changed += int(touched)
    if changed:
        backup = hp.with_name(hp.name + f".pre_backfill_bak_{time.strftime('%Y%m%d_%H%M%S')}")
        shutil.copy2(hp, backup)
        tmp = hp.with_name(hp.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        tmp.replace(hp)
    return {"algo": algo, "rows": len(rows), "rows_updated": changed,
            "backup": str(backup) if backup else None}


def export_algo(algo):
    run = fc.RUNS[algo]
    out = ROOT / algo
    out.mkdir(parents=True, exist_ok=True)
    bf = backfill_history(algo)
    files = []
    hp = run / "history.jsonl"
    if hp.exists():
        gz = out / "history.jsonl.gz"
        with open(hp, "rb") as fi, gzip.open(gz, "wb") as fo:
            fo.write(fi.read())
        files.append(str(gz))
        # copy plain history? Keep compressed only to avoid large repo files.
    for name in ("effective_config.json", "training_summary.json", "training_state.json",
                 "final_buffer_audit.json", "final_residual_update.json"):
        p = run / name
        if p.exists():
            shutil.copy2(p, out / name); files.append(str(out / name))
    # stage stats
    for p in sorted(run.glob("stage_stats_ep*.json")):
        shutil.copy2(p, out / p.name); files.append(str(out / p.name))
    # checkpoint manifest with paths and SHA256
    ckrows = []
    for p in sorted(run.glob("stage_*.pt")):
        ckrows.append({"algo": algo, "checkpoint": p.name, "path": str(p),
                       "bytes": p.stat().st_size, "sha256": fc.sha256_file(p)})
    for p in sorted((run / "checkpoints").glob("milestone_*.pt")):
        ckrows.append({"algo": algo, "checkpoint": "checkpoints/" + p.name, "path": str(p),
                       "bytes": p.stat().st_size, "sha256": fc.sha256_file(p)})
    lp = run / "last.pt"
    if lp.exists():
        ckrows.append({"algo": algo, "checkpoint": "last.pt", "path": str(lp),
                       "bytes": lp.stat().st_size, "sha256": fc.sha256_file(lp)})
    if ckrows:
        with open(out / "checkpoints_manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ckrows[0].keys())); w.writeheader(); w.writerows(ckrows)
        files.append(str(out / "checkpoints_manifest.csv"))
    # copy effective config to configs? keep in algo dir
    meta = {"algo": algo, "label": fc.LABEL[algo], "exported_at": fc.now_bjt(),
            "backfill": bf, "files": files,
            "n_history_rows": fc.count_lines(hp) if hp.exists() else 0,
            "done": (run / "DONE").exists()}
    fc.write_json_atomic(out / "export_meta.json", meta)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=fc.ALGOS + ["all"], default="all")
    args = ap.parse_args()
    algos = fc.ALGOS if args.algo == "all" else [args.algo]
    res = [export_algo(a) for a in algos]
    print(json.dumps({"ok": True, "exports": res}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
