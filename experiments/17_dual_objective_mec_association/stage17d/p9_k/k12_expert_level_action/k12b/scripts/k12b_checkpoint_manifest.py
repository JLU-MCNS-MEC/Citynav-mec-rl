#!/usr/bin/env python3
"""Checkpoint + large log manifest with server paths and SHA256 for K12-B."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import k12b_common as kb
ROOT=kb.K12B_ROOT; MAN=ROOT/"manifests"; MAN.mkdir(exist_ok=True)

def one(algo, include_hist=True):
    out = kb.SERVER_RUN_ROOT / f"D_{algo}"
    ck = []
    for ep in kb.EPS:
        p = kb.checkpoint_path(algo, ep)
        if p.exists():
            ck.append({"episode": ep, "path": str(p), "size_bytes": p.stat().st_size, "sha256": kb.sha256_file(p)})
    row = {"variant": "K12-B", "algorithm": algo, "checkpoints": ck,
           "n_checkpoints_present": len(ck)}
    for extra in ("last.pt", "stage_500.pt"):
        p = out / extra
        if p.exists():
            row[extra.replace(".", "_")] = {"path": str(p), "size_bytes": p.stat().st_size, "sha256": kb.sha256_file(p)}
    if include_hist:
        p = out / "history.jsonl"
        if p.exists():
            row["history_jsonl"] = {"path": str(p), "size_bytes": p.stat().st_size, "sha256": kb.sha256_file(p)}
        for f in ("training_summary.json", "effective_config.json", "final_buffer_audit.json", "final_residual_update.json"):
            p = out / f
            if p.exists():
                row[f] = {"path": str(p), "size_bytes": p.stat().st_size, "sha256": kb.sha256_file(p)}
    logp = kb.SERVER_LOG_DIR / "logs" / f"K12B_train_{algo}.log"
    if logp.exists():
        row["train_log"] = {"path": str(logp), "size_bytes": logp.stat().st_size, "sha256": kb.sha256_file(logp)}
    return row

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--algorithm", choices=kb.ALGOS+["all"], default="all")
    args=ap.parse_args()
    if args.algorithm=="all":
        res={a: one(a) for a in kb.ALGOS}
        kb.atomic_json(MAN/"K12B_CHECKPOINT_MANIFEST.json", {"variant":"K12-B","note":"Large checkpoints/logs remain on server; paths+SHA recorded.","algorithms":res})
        print("all", {a: res[a]["n_checkpoints_present"] for a in kb.ALGOS})
    else:
        a=args.algorithm; res=one(a)
        kb.atomic_json(MAN/f"K12B_{a.upper()}_TRAINING_MANIFEST.json", {"variant":"K12-B","algorithm":a,"note":"Large checkpoints/logs remain on server; paths+SHA recorded.",**res})
        print(a, res["n_checkpoints_present"])
    return 0
if __name__=="__main__": raise SystemExit(main())
