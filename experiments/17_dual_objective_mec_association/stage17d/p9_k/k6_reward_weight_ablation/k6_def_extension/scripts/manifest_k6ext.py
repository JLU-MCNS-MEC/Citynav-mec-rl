#!/usr/bin/env python3
"""SHA256 manifest for K6 extension checkpoints (six new runs)."""
import hashlib
import json
from pathlib import Path

EXT = Path("/data/citynav_mec/runs/p9_k/k6_ext")
P9K = Path(__file__).resolve().parents[3]
OUT = P9K / "k6_reward_weight_ablation/k6_def_extension/reports/K6_EXTENDED_CHECKPOINT_MANIFEST.json"
RUNS = ["D_dqn", "E_dqn", "F_dqn", "B_td3", "B_ddpg", "B_ppo"]


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    man = {"runs": {}}
    for run in RUNS:
        d = EXT / run
        files = {}
        for name in ["last.pt", "prev.pt", "history.jsonl"] + \
                [f"stage_{e}.pt" for e in range(500, 5001, 500)]:
            p = d / name
            if p.exists():
                files[name] = {"sha256": sha(p), "bytes": p.stat().st_size}
        man["runs"][run] = files
    k6man = P9K / "k6_reward_weight_ablation/reports/K6_CHECKPOINT_MANIFEST.json"
    if k6man.exists():
        man["existing_k6_manifest"] = {
            "path": str(k6man), "sha256": sha(k6man),
            "covers": "K6-A/B/C DQN/SAC"}
    sel = Path("/data/citynav_mec/logs/p9_k6ext/selected_checkpoints.json")
    if sel.exists():
        man["dev300_selected_checkpoints"] = json.loads(sel.read_text())
    OUT.write_text(json.dumps(man, indent=1) + "\n")
    print("wrote", OUT, "files", sum(len(v) for v in man["runs"].values()))


if __name__ == "__main__":
    main()
