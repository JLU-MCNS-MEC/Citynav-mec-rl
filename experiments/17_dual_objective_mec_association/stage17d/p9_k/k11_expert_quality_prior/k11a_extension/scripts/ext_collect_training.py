#!/usr/bin/env python3
"""Collect SAC/TD3 training artifacts (gz history, configs, checkpoint path/SHA metadata)."""
from __future__ import annotations
import gzip, json, shutil, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_common as ec

EXT = ec.EXT_ROOT
LOGD = ec.SERVER_LOG_DIR


def sha256_file(p):
    return ec.sha256_file(p)


def main():
    manifest = {"generated_at": ec.now_bjt(), "runs": {}}
    for algo in ["sac", "td3"]:
        src = ec.SERVER_RUN_ROOT / "K11-A" / f"D_{algo}"
        dst = EXT / algo / "training"; dst.mkdir(parents=True, exist_ok=True)
        # gzip history deterministically compressed
        rows = 0
        hp = src / "history.jsonl"
        if hp.exists():
            with open(hp, "rb") as fi, gzip.open(dst / "history.jsonl.gz", "wb", compresslevel=6) as fo:
                while True:
                    b = fi.read(1 << 20)
                    if not b: break
                    fo.write(b)
            with gzip.open(dst / "history.jsonl.gz", "rt") as f:
                for ln in f:
                    if ln.strip(): rows += 1
        for fn in ["effective_config.json", "training_state.json", "training_summary.json", "final_buffer_audit.json", "DONE"]:
            if (src / fn).exists(): shutil.copy2(src / fn, dst / fn)
        for fn, dstn in [(f"K11A_{algo}.log", f"train_{algo}.log")]:
            lp = LOGD / "logs" / fn
            if lp.exists(): shutil.copy2(lp, dst / dstn)
        ckpts = []
        for ep in [5000] + ec.EPS + [500]:
            p = src / f"stage_{ep}.pt"
            if p.exists():
                ckpts.append({"episode": ep, "path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p),
                              "selected_C1_candidate": ep in ec.EPS})
        for nm in ["last.pt", "prev.pt"]:
            p = src / nm
            if p.exists():
                ckpts.append({"episode": None, "name": nm, "path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
        cm = {"algorithm": algo, "variant": "K11-A", "run_dir": str(src), "history_rows": rows,
              "history_raw_server_path": str(hp), "history_gz_repo_path": str((dst / "history.jsonl.gz").relative_to(EXT)),
              "checkpoints": ckpts, "checkpoint_files_not_committed_to_git": True}
        (dst / "checkpoint_manifest.json").write_text(json.dumps(cm, indent=2) + "\n")
        (EXT / "manifests").mkdir(exist_ok=True)
        (EXT / "manifests" / f"K11A_EXT_{algo.upper()}_CHECKPOINT_MANIFEST.json").write_text(json.dumps(cm, indent=2) + "\n")
        manifest["runs"][algo] = {"rows": rows, "run_dir": str(src), "checkpoint_manifest": str((dst / "checkpoint_manifest.json").relative_to(EXT)),
                                  "selected_c1_episode": json.loads((EXT / "data" / f"selection_{algo}.json").read_text())["selected_episode"],
                                  "checkpoint_sha256": json.loads((EXT / "data" / f"selection_{algo}.json").read_text())["selected_checkpoint_sha256"]}
        print("collected", algo, "rows", rows, "ckpts", len(ckpts))
    (EXT / "manifests" / "K11A_EXTENSION_TRAINING_ARTIFACT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (EXT / "data" / "k11a_extension_training_artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
