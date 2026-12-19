#!/usr/bin/env python3
"""Collect K11 training logs/state/effective configs and build checkpoint
path+episode+SHA256 manifests into the repo K11 directories after training."""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11_common as kc

ROOT = kc.K11_ROOT
K11_RUN = kc.SERVER_RUN_ROOT
LOG_DIR = Path("/data/citynav_mec/logs/p9_k11/logs")
VROOT = {"K11-A": "k11a_sr_replace", "K11-B": "k11b_sr_append"}
ALGOS = ["dqn", "ddpg", "ppo"]
EPS = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    manifest = {"generated_at": kc.now_bjt(), "runs": {}}
    for variant in ["K11-A", "K11-B"]:
        for algo in ALGOS:
            src = K11_RUN / variant / f"D_{algo}"
            dst = ROOT / VROOT[variant] / "training" / algo
            dst.mkdir(parents=True, exist_ok=True)
            hist = src / "history.jsonl"
            if not hist.exists():
                raise SystemExit(f"missing training history {hist}")
            # full raw history stays on server; commit compact lossless gzip copy
            with open(hist, "rb") as fi, gzip.open(dst / "history.jsonl.gz", "wb", compresslevel=6) as fo:
                shutil.copyfileobj(fi, fo)
            for fn in ["effective_config.json", "training_state.json", "training_summary.json",
                       "final_buffer_audit.json", "DONE"]:
                p = src / fn
                if p.exists():
                    shutil.copy2(p, dst / fn)
            for fn in [f"{'K11A' if variant=='K11-A' else 'K11B'}_{algo}.log"]:
                p = LOG_DIR / fn
                if p.exists():
                    shutil.copy2(p, dst / "train_stdout.log")
            ck_list = []
            ck_files = []
            for ep in EPS:
                p = src / f"stage_{ep}.pt"
                if p.exists():
                    ck_files.append(p)
            for ep in [1000, 2000, 3000, 4000, 5000]:
                p = src / "checkpoints" / f"milestone_{ep}.pt"
                if p.exists():
                    ck_files.append(p)
            for p in ck_files:
                try:
                    st = p.stat()
                except Exception:
                    continue
                rec = {"path": str(p), "filename": p.name, "bytes": st.st_size,
                       "sha256": sha256(p), "mtime": st.st_mtime}
                if p.name.startswith("stage_"):
                    rec["episode"] = int(p.stem.split("_")[1])
                elif p.name.startswith("milestone_"):
                    rec["episode"] = int(p.stem.split("_")[1])
                ck_list.append(rec)
            # also last.pt metadata (sha + path)
            lp = src / "last.pt"
            if lp.exists():
                st = lp.stat()
                ck_list.append({"path": str(lp), "filename": "last.pt", "bytes": st.st_size,
                                "sha256": sha256(lp), "mtime": st.st_mtime, "episode": 5000})
            ck_man = {"variant": variant, "algorithm": algo, "server_dir": str(src),
                      "training_completed": (src / "DONE").exists(),
                      "candidate_episodes": [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000],
                      "checkpoints": ck_list,
                      "note": "large checkpoints/replay remain on server; only paths/SHA256/sizes recorded in Git"}
            (dst / "checkpoint_manifest.json").write_text(json.dumps(ck_man, indent=2) + "\n")
            hist_lines = sum(1 for _ in open(hist))
            manifest["runs"][f"{variant}:{algo}"] = {
                "variant": variant, "algorithm": algo, "server_dir": str(src),
                "repo_training_dir": str(dst), "history_rows": hist_lines,
                "history_sha256": sha256(hist), "history_gz_sha256": sha256(dst / "history.jsonl.gz"),
                "n_checkpoints_manifested": len(ck_list),
                "checkpoint_manifest": str(dst / "checkpoint_manifest.json")}
            print(f"collected {variant} {algo}: history rows={hist_lines}, ckpts={len(ck_list)}")
    (ROOT / "manifests").mkdir(exist_ok=True)
    (ROOT / "manifests" / "K11_TRAINING_ARTIFACT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (ROOT / "data" / "k11_training_artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
