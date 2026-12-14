#!/usr/bin/env python3
"""Write SHA256 manifest for K7 checkpoints and histories."""
import hashlib
import json
from pathlib import Path

RUNS = Path("/data/citynav_mec/runs/p9_k/k7")
OUT = Path(__file__).resolve().parents[1] / "reports/K7_CHECKPOINT_MANIFEST.json"
RUN_NAMES = ["A_dqn", "A_sac", "B_dqn", "B_sac", "C_dqn", "C_sac"]


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    man = {"runs": {}}
    for run in RUN_NAMES:
        d = RUNS / run
        files = {}
        for name in ["last.pt", "prev.pt", "history.jsonl"] + \
                [f"stage_{e}.pt" for e in range(500, 5001, 500)]:
            p = d / name
            if p.exists():
                files[name] = {"sha256": sha(p), "bytes": p.stat().st_size}
        man["runs"][run] = files
    OUT.write_text(json.dumps(man, indent=1) + "\n")
    print("wrote", OUT, "files",
          sum(len(v) for v in man["runs"].values()))


if __name__ == "__main__":
    main()
