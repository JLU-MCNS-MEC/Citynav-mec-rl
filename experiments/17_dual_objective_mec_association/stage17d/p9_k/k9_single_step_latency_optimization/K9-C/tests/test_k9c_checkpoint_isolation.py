#!/usr/bin/env python3
"""K9-C checkpoint isolation tests: smoke checkpoints validate as K9-C; K9-A/K9-B or wrong
algo checkpoints are rejected; resume produces continuous unique episodes; Replay audit."""
from __future__ import annotations
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; K9C = HERE.parent; REPO = K9C.parents[5]
for p in [K9C / "scripts", REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import torch
from k9c_common import K9CReplay, D_REF_MS
from train_p9k9c import load_ckpt  # noqa: E402

def main():
    smoke = json.loads((K9C / "data/k9c_smoke_summary.json").read_text())
    if not smoke.get("all_pass"): raise SystemExit("smoke summary not all_pass")
    for r in smoke["results"]:
        out = Path(r["out"]); algo = r["algorithm"]
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        assert ck.get("k9") is True and ck.get("k9c") is True, (algo, "flags")
        assert ck.get("k9_config") == "K9-C" and ck.get("config_name") == "K9-C"
        assert ck.get("algorithm") == algo
        assert abs(float(ck.get("d_ref_ms")) - D_REF_MS) < 1e-12
        assert abs(float(ck.get("beta")) - 1.0) < 1e-12
        assert ck.get("episode") == 105 and ck.get("state_dim") == 159
        assert ck.get("state_mode") == "pred"
        rp = ck["replay"]; cap = max(int(ck["config"].get("replay_cap", 50000)), int(rp["size"]) + 1)
        rr = K9CReplay(159, 10, cap, 0, d_ref=D_REF_MS, beta=1.0)
        rr.load_state_dict(rp); aud = rr.audit()
        assert aud["pass"], (algo, aud)
        ec = json.loads((out / "effective_config.json").read_text())
        assert ec["config_name"] == "K9-C" and ec["beta"] == 1.0 and ec["d_ref_ms"] == 400.0
        print(f"PASS isolation K9-C {algo} ep={ck['episode']} bufsize={rp['size']} audit_pass={aud['pass']}", flush=True)
        # wrong algorithm must be rejected before loading weights
        try:
            other = "ddpg" if algo != "ddpg" else "dqn"
            load_ckpt(out / "last.pt", other, {})
            raise AssertionError(f"wrong algo accepted for {algo}")
        except SystemExit as e:
            assert "algorithm mismatch" in str(e), str(e)
    # historical K9-A/K9-B checkpoints must be rejected
    for hist in [Path("/data/citynav_mec/runs/p9_k/k9/K9-A/D_dqn/last.pt"),
                 Path("/data/citynav_mec/runs/p9_k/k9/K9-B/D_dqn/last.pt")]:
        if hist.exists():
            try:
                load_ckpt(hist, "dqn", {})
                raise AssertionError(f"historical accepted: {hist}")
            except SystemExit as e:
                assert "requires a K9-C checkpoint" in str(e), str(e)
            print(f"PASS reject historical {hist}", flush=True)
    # resume continuity test using a copy of K9-C smoke DQN output to episode 106
    src = Path(smoke["results"][0]["out"])
    tmp_root = Path("/data/citynav_mec/runs/p9_k/k9c_smoke_resume_test")
    if tmp_root.exists():
        print("resume test dir already exists; skip fresh resume run", flush=True)
    else:
        shutil.copytree(src, tmp_root)
        for fn in ("DONE", "training_summary.json", "final_buffer_audit.json"):
            p = tmp_root / fn
            if p.exists(): p.unlink()
        # remove rows > checkpoint episode (checkpoint ep=105 already final smoke; extend to 106)
        cmd = ["/home/zhangty/envs/citynav-mec/bin/python", "-I", str(K9C / "scripts/train_p9k9c.py"),
               "--algorithm", "dqn", "--config-name", "K9-C", "--episodes", "106", "--seed", "42",
               "--device", "cuda:1", "--out", str(tmp_root), "--save-every", "100", "--resume", str(tmp_root / "last.pt")]
        import os
        env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "2"
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(K9C), timeout=600)
        if p.returncode != 0:
            print("RESUME_STDERR", p.stderr[-1000:], flush=True); raise SystemExit(f"resume test failed rc={p.returncode}")
        rows = [json.loads(l) for l in (tmp_root / "history.jsonl").read_text().splitlines() if l.strip()]
        eps = [int(r["episode"]) for r in rows]
        assert eps == list(range(1, 107)), (len(eps), eps[:3], eps[-3:])
        assert len(set(eps)) == len(eps)
        assert abs(float(rows[-1]["reward_identity_abs_err"])) < 1e-5 and bool(rows[-1]["buffer_reward_matches_log"])
        print(f"PASS resume own K9-C checkpoint: episodes {len(eps)} contiguous 1..106, no duplicates, identity ok", flush=True)
    print("ALL_K9C_CHECKPOINT_ISOLATION_TESTS_PASSED", flush=True)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
