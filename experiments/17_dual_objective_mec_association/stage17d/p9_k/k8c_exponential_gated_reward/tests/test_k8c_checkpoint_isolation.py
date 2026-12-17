#!/usr/bin/env python3
"""Verify K8-C resume/checkpoint isolation on all 10 real-env smoke runs:
checks k8c marker, config_name/alpha/beta/d_ref, policy/optimizer/RNG/hist_sr/
episode, Replay/PPO buffer state and reward weight consistency; rejects
cross-config (K8-C1<->K8-C2) and non-K8-C resumes; runs on CPU only."""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
REPO = K8C.parents[4]
for p in [K8C / "scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17c"]:
    sys.path.insert(0, str(p))
import k_common as kc  # noqa: F401
import train17c as base
from updates_p9 import make_agents_p9
import train_p9k8c as T
from k8c_common import K8CReplay, K8CPpoBuffer, WEIGHTS, D_REF_MS

def main():
    sm = json.loads((K8C / "data/k8c_smoke_summary.json").read_text())
    cfg_base = base.resolve_config({"episodes": 3, "seed": 42, "eval_every": 500},
        Path(REPO / "experiments/17_dual_objective_mec_association/stage17c/train_config.json"))
    cfg_base.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02,
                     "ppo_gae_lambda": 0.99, "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5,
                     "sac_alpha_max": 1e-3, "sac_eta": 0.5, "sac_auto_alpha": True,
                     "target_sync_steps": 200, "update_every": 4})
    n = 0
    for r in sm["results"]:
        cfg_name = r["config"]; algo = r["algorithm"]
        a, b = WEIGHTS[cfg_name]
        other = "K8-C2" if cfg_name == "K8-C1" else "K8-C1"
        ckpt_path = Path(r["out"]) / "last.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck.get("k8c") is True and ck.get("k8b") is False and ck.get("k8a") is False
        assert ck["config_name"] == cfg_name and ck["algorithm"] == algo
        assert abs(ck["alpha"] - a) < 1e-12 and abs(ck["beta"] - b) < 1e-12
        assert abs(ck["d_ref_ms"] - D_REF_MS) < 1e-12
        assert int(ck["episode"]) == 3 and int(ck["global_step"]) > 0 and int(ck["updates"]) >= 1
        assert all(k in ck["rng"] for k in ("torch", "cuda", "numpy", "python"))
        assert all(k in ck["state"] for k in ("perm", "ptr", "np_rng", "perm_rng"))
        assert len(ck["hist_sr"]) == 3 and all(int(x) in (0, 1) for x in ck["hist_sr"])
        assert ck["config"]["seed"] == 42
        ag = make_agents_p9(algo, "cpu", cfg_base, 159)
        # same config loads policy/optimizers
        ck2 = T.load_ckpt(str(ckpt_path), algo, ag, cfg_name, a, b, D_REF_MS)
        assert ck2 is not None and ag["critic_updates"] == int(ck["critic_updates"])
        # wrong config name rejected (cross C1/C2)
        try:
            T.load_ckpt(str(ckpt_path), algo, ag, other, a, b, D_REF_MS)
            raise AssertionError("cross-config resume was not rejected")
        except SystemExit as e:
            assert "config_name mismatch" in str(e)
        # wrong weights rejected within same config
        try:
            T.load_ckpt(str(ckpt_path), algo, ag, cfg_name, a + 0.1, b - 0.1, D_REF_MS)
            raise AssertionError("wrong alpha/beta resume was not rejected")
        except SystemExit as e:
            assert "mismatch" in str(e)
        # wrong dref rejected
        try:
            T.load_ckpt(str(ckpt_path), algo, ag, cfg_name, a, b, 8000.0)
            raise AssertionError("wrong d_ref resume was not rejected")
        except SystemExit as e:
            assert "mismatch" in str(e)
        # wrong algo rejected
        other_algo = "sac" if algo != "sac" else "dqn"
        try:
            T.load_ckpt(str(ckpt_path), other_algo, ag, cfg_name, a, b, D_REF_MS)
            raise AssertionError("wrong algo resume was not rejected")
        except SystemExit as e:
            assert "algorithm mismatch" in str(e)
        if algo == "ppo":
            sd = ck["ppo_buf"]
            assert abs(sd["alpha"] - a) < 1e-12 and abs(sd["beta"] - b) < 1e-12
            pb_wrong = K8CPpoBuffer(a + 0.1, b - 0.1, D_REF_MS)
            try:
                pb_wrong.load_state_dict(sd); raise AssertionError("PPO buffer weight mismatch not rejected")
            except ValueError:
                pass
            pb = K8CPpoBuffer(a, b, D_REF_MS); pb.load_state_dict(sd)
            assert pb.audit()["pass"]
        else:
            sd = ck["replay"]
            assert abs(sd["alpha"] - a) < 1e-12 and abs(sd["beta"] - b) < 1e-12
            rp_wrong = K8CReplay(159, base.N_ACT, 50000, 42, a + 0.1, b - 0.1, D_REF_MS)
            try:
                rp_wrong.load_state_dict(sd); raise AssertionError("Replay weight mismatch not rejected")
            except ValueError:
                pass
            rp = K8CReplay(159, base.N_ACT, 50000, 42, a, b, D_REF_MS)
            rp.load_state_dict(sd)
            assert rp.size == int(sd["size"]) and rp.size > 0
            audit = rp.audit(); assert audit["pass"], audit
        n += 1
        print(f"PASS resume-isolation {cfg_name} {algo} ep={ck['episode']} updates={ck['updates']}", flush=True)
    assert n == 10
    print("ALL_K8C_CHECKPOINT_ISOLATION_TESTS_PASSED", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
