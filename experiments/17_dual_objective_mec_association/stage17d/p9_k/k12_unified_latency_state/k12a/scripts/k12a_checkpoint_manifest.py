#!/usr/bin/env python3
"""Scan K12-A server checkpoints: paths, sizes, SHA256, episodes (no checkpoint in Git)."""
from __future__ import annotations
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12a_common as k12
ROOT = k12.K12A_ROOT
rows = []
for a in k12.ALGOS:
    d = k12.SERVER_RUN_ROOT / f"D_{a}"
    for ep in [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]:
        for nm in [f"stage_{ep}.pt", "last.pt"]:
            if nm == "last.pt" and ep != 500: continue
            p = d / nm
            if not p.exists(): continue
            st = p.stat()
            rows.append({"algorithm": a, "filename": nm, "episode": ep if nm != "last.pt" else None,
                         "server_path": str(p), "bytes": st.st_size, "mtime_epoch": st.st_mtime,
                         "sha256": k12.sha256_file(p), "committed_to_git": False,
                         "candidate_checkpoint": bool(nm == f"stage_{ep}.pt" and ep in k12.EPS)})
for a in k12.ALGOS:
    for nm in ["DONE", "training_state.json", "training_summary.json"]:
        p = k12.SERVER_RUN_ROOT / f"D_{a}" / nm
        if p.exists():
            rows.append({"algorithm": a, "filename": nm, "episode": None, "server_path": str(p),
                         "bytes": p.stat().st_size, "mtime_epoch": p.stat().st_mtime,
                         "sha256": k12.sha256_file(p), "committed_to_git": False, "candidate_checkpoint": False})
out = {"generated_at": k12.now_bjt(), "server_run_root": str(k12.SERVER_RUN_ROOT), "n_files": len(rows), "files": rows}
k12.atomic_json(ROOT / "manifests" / "K12A_CHECKPOINT_MANIFEST.json", out)
print(json.dumps({"generated_at": out["generated_at"], "n_files": len(rows),
                  "candidates": sum(1 for r in rows if r["candidate_checkpoint"])}))
