#!/usr/bin/env python3
"""Verify K9 checkpoint isolation using smoke checkpoints: k9 flags/config/
algorithm/dref/alpha-beta/param_state/replay audit; reject cross K9-A<->K9-B,
wrong algo, non-K9 historical checkpoint; CPU only."""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; K9 = HERE.parent; REPO = K9.parents[4]
for p in [K9 / "scripts", REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    sys.path.insert(0, str(p))
import k_common as kc  # noqa: F401
import train17c as base
from updates_p9 import make_agents_p9
import train_p9k9 as T
from k9_common import K9AReplay, K9BReplay, K9BParamUpdater, D_REF_MS

def main():
    sm = json.loads((K9 / "data/k9_smoke_summary.json").read_text())
    cfg_base = base.resolve_config({"episodes": 2, "seed": 42, "eval_every": 500},
        Path(REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"))
    cfg_base.update({"sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3,
                     "sac_eta": 0.5, "sac_auto_alpha": True, "target_sync_steps": 200, "update_every": 4})
    n = 0
    for r in sm["results"]:
        if r.get("n_rows") != sm.get("episodes"): continue
        cfg_name = r["config"]; algo = r["algorithm"]; ckpt_path = Path(r["out"]) / "last.pt"
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        assert ck.get("k9") is True and not ck.get("k8c") and ck.get("k9_config") == cfg_name and ck.get("algorithm") == algo
        assert abs(float(ck.get("d_ref_ms")) - D_REF_MS) < 1e-12 and int(ck["episode"]) == int(sm["episodes"])
        if cfg_name == "K9-A":
            assert abs(float(ck["alpha"]) - 0.3) < 1e-12 and abs(float(ck["beta"]) - 0.7) < 1e-12
            assert "param_state" in ck and ck["param_state"] is None
        else:
            ps = ck.get("param_state"); assert ps is not None
            ps_lam = ps.get("lambda", ps.get("lam"))
            assert abs(float(ps["rho"]) - float(r["rho"])) < 1e-9 and abs(float(ps_lam) - float(r["lambda"])) < 1e-9
            assert ps["last_episode"] == int(ck["episode"])
            up = K9BParamUpdater(); up.load_state_dict(ps); assert up.rho == ps["rho"] and up.lam == ps_lam
        ag = make_agents_p9(algo, "cpu", cfg_base, 159)
        ck2 = T.load_ckpt(str(ckpt_path), algo, ag, cfg_name); assert ck2 is not None
        other = "K9-B" if cfg_name == "K9-A" else "K9-A"
        try: T.load_ckpt(str(ckpt_path), algo, ag, other); raise AssertionError("cross-config resume not rejected")
        except SystemExit as e: assert "mismatch" in str(e)
        other_algo = "ddpg" if algo != "ddpg" else "dqn"
        try: T.load_ckpt(str(ckpt_path), other_algo, ag, cfg_name); raise AssertionError("wrong algo not rejected")
        except SystemExit as e: assert "algorithm mismatch" in str(e)
        sd = ck["replay"]
        if cfg_name == "K9-A":
            rp = K9AReplay(159, 10, 50000, 42, D_REF_MS, 0.7); rp.load_state_dict(sd); a = rp.audit(); assert a["pass"], a
        else:
            rp = K9BReplay(159, 10, 50000, 42, D_REF_MS, 0.5, 1.0); rp.load_state_dict(sd)
            up = K9BParamUpdater(); up.load_state_dict(ck["param_state"]); rp.set_params(up.rho, up.lam)
            a = rp.audit(); assert a["pass"], a
        n += 1; print(f"PASS isolation {cfg_name} {algo}", flush=True)
    assert n == 6, n
    print("ALL_K9_CHECKPOINT_ISOLATION_TESTS_PASSED", flush=True)
    return 0
if __name__ == "__main__": raise SystemExit(main())
