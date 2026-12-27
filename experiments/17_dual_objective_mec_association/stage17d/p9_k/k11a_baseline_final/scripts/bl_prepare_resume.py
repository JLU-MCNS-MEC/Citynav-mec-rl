#!/usr/bin/env python3
"""Prepare independent new run dirs for strict resume from Episode 5000.

Copies only history.jsonl (episodes 1..5000 byte-identical) into the new
server run dir; the historical last.pt is used read-only as --resume source.
Never writes into historical dirs. Idempotent after training has started.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl

HIST = bl.CONFIG["historical"]


def copy_atomic(src, dst):
    dst = Path(dst); tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def main():
    bl.ensure_dirs()
    audit_p = bl.AUDIT / "checkpoint_resume_audit.json"
    if not audit_p.exists():
        raise SystemExit("run bl_checkpoint_audit.py first")
    audit = json.loads(audit_p.read_text())
    if not audit.get("all_strict_resume_ready"):
        raise SystemExit("checkpoint resume audit not ready")
    src_conf_dir = bl.AUDIT / "source_confirmations"
    src_conf_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"time": bl.now_bjt(), "experiment": bl.EXP,
                "policy": "strict resume from exact historical Episode-5000 last.pt; new episodes 5001..6000; no fresh Ep0",
                "tasks": {}}
    for t in bl.TASKS:
        algo = t["algorithm"]; lab = t["label"]
        hrun = Path(t["historical_run_dir"]); nrun = Path(t["run_dir"])
        nrun.mkdir(parents=True, exist_ok=True)
        hhist = hrun / "history.jsonl"
        hlast = hrun / "last.pt"
        hstage5 = hrun / "stage_5000.pt"
        if not hhist.exists() or not hlast.exists():
            raise SystemExit(f"missing historical source for {algo}: {hhst if False else hhist} / {hlast}")
        h_sha = bl.sha256_file(hhist)
        hlast_sha = bl.sha256_file(hlast)
        nhist = nrun / "history.jsonl"
        status = "prepared"
        if nhist.exists():
            n_sha = bl.sha256_file(nhist)
            nrows = bl.count_lines(nhist)
            if nrows >= 5000:
                # Training may already be running: ensure prefix 1..5000 identical to source.
                rows = bl.read_history(nhist, limit=5000)
                src_rows = bl.read_history(hhist)
                if rows != src_rows:
                    raise SystemExit(f"{algo}: existing new history prefix differs from historical source")
                status = "existing_prefix_matches" if nrows == 5000 else f"training_already_advanced_rows={nrows}"
            else:
                raise SystemExit(f"{algo}: existing new history has only {nrows} rows (<5000); refusing overwrite")
        else:
            copy_atomic(hhist, nhist)
            if bl.sha256_file(nhist) != h_sha:
                raise SystemExit(f"{algo}: copied history sha mismatch")
            status = "copied_historical_history_1_5000"
        # preserve source metadata read-only copies in repo audit
        cdir = src_conf_dir / algo
        cdir.mkdir(parents=True, exist_ok=True)
        copied_meta = []
        for fn in ("effective_config.json", "run_meta.json", "training_summary.json", "training_state.json", "DONE"):
            sp = hrun / fn
            if sp.exists():
                copy_atomic(sp, cdir / fn)
                copied_meta.append(fn)
        for ep_cand in bl.CANDIDATE_EPISODES:
            if ep_cand <= 5000:
                p = hrun / f"stage_{ep_cand}.pt"
                if p.exists():
                    copy_atomic(p, cdir / f"stage_{ep_cand}.path.json") if False else None
        manifest["tasks"][algo] = {
            "task_name": t["task_name"], "label": lab,
            "historical_run_dir": str(hrun), "new_run_dir": str(nrun),
            "historical_history_path": str(hhist), "historical_history_sha256": h_sha,
            "historical_history_rows": bl.count_lines(hhist),
            "historical_last_pt": str(hlast), "historical_last_pt_sha256": hlast_sha,
            "historical_stage5000_pt": str(hstage5),
            "historical_stage5000_pt_sha256": bl.sha256_file(hstage5) if hstage5.exists() else None,
            "historical_last_stage5000_equal": bool(hstage5.exists() and bl.sha256_file(hstage5) == hlast_sha),
            "new_history_path": str(nhist), "new_history_sha256": bl.sha256_file(nhist),
            "new_history_rows": bl.count_lines(nhist), "status": status,
            "historical_meta_copied": copied_meta,
            "resume_command_hint": f"--resume {hlast} --episodes 6000 --out {nrun} --schedule 4000 --save-every 100",
            "strict_resume": True, "warm_start": False,
        }
    bl.write_json_atomic(bl.TRAINING / "resume_source_manifest.json", manifest)
    bl.write_json_atomic(bl.ROOT / "checkpoint_selection_manifest.json" if False else bl.TRAINING / "resume_source_manifest.json", manifest)
    print(json.dumps({a: {"status": v["status"], "hist_sha": v["historical_history_sha256"][:16],
                          "new_hist_rows": v["new_history_rows"], "last_sha": v["historical_last_pt_sha256"][:16]}
                      for a, v in manifest["tasks"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
