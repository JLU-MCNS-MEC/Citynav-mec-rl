#!/usr/bin/env python3
"""Structural + SHA audit of K6 stage checkpoints used by the diagnostics."""
import hashlib
import json
from pathlib import Path

import torch

RUNS = Path("/data/citynav_mec/runs/p9_k/k6")
MAN = json.loads((Path(__file__).resolve().parents[2] /
                  "reports/K6_CHECKPOINT_MANIFEST.json").read_text())
RUN_NAMES = ["A_dqn", "A_sac", "B_dqn", "B_sac"]
EPS = [1000, 2000, 3000, 4000, 4500, 5000]


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    out = []
    for run in RUN_NAMES:
        for ep in EPS:
            p = RUNS / run / f"stage_{ep}.pt"
            rec = {"run": run, "episode": ep, "path": str(p),
                   "exists": p.exists()}
            if not p.exists():
                out.append(rec); continue
            ck = torch.load(p, map_location="cpu", weights_only=False)
            rec.update({
                "sha256": sha(p),
                "manifest_sha256": MAN["runs"].get(run, {}).get(
                    f"stage_{ep}.pt", {}).get("sha256"),
                "algorithm": ck.get("algorithm"),
                "episode_in_ckpt": ck.get("episode"),
                "state_mode": ck.get("state_mode"),
                "state_dim": ck.get("state_dim"),
                "has_policy": "policy" in ck,
                "has_optimizers": "optimizers" in ck,
                "has_replay": "replay" in ck,
                "has_rng": "rng" in ck and "state" in ck,
                "predictor_sha": ck.get("predictor_sha"),
                "p9k_reward": ck.get("config", {}).get("p9k", {}).get(
                    "base_reward"),
            })
            rec["sha_ok"] = rec["sha256"] == rec["manifest_sha256"]
            rec["episode_ok"] = rec["episode_in_ckpt"] == ep
            out.append(rec)
            print(run, ep, "ok", rec["sha_ok"], rec["episode_ok"],
                  rec["state_dim"], rec["algorithm"], flush=True)
    p = Path(__file__).resolve().parents[1] / "reports/K6_CHECKPOINT_AUDIT.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
