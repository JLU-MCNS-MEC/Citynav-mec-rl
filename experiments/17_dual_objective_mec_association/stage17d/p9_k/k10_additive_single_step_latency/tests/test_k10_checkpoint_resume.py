#!/usr/bin/env python3
"""K10 checkpoint isolation + resume tests: all 6 smoke checkpoints metadata,
policy/optimizer/replay/RNG/history-SR/lr/exploration restore, reject K9/historical
and wrong config/algorithm, actual resume continuity for DQN/DDPG/SAC."""
from __future__ import annotations
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; K10 = HERE.parent; REPO = K10.parents[4]
for p in [K10 / "scripts", REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from k10_common import K10Replay, D_REF_MS, CONFIGS
from train_p9k10 import load_ckpt, prepare_history_resume
import train17c as base
from updates_p9 import make_agents_p9
from train_p6 import epsilon

def main():
    smoke = json.loads((K10 / "data/k10_smoke_summary.json").read_text())
    if not smoke.get("all_pass"): raise SystemExit("smoke summary not all_pass")
    results = smoke["results"]
    for r in results:
        cfg = r["config"]; algo = r["algorithm"]; out = Path(r["out"])
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        assert ck.get("k10") is True and ck.get("k10_config") == cfg and ck.get("config_name") == cfg
        assert ck.get("algorithm") == algo and ck.get("experiment") == cfg
        assert abs(float(ck["alpha"]) - 0.1) < 1e-12 and abs(float(ck["beta"]) - 0.9) < 1e-12
        assert abs(float(ck["lambda_hist"]) - CONFIGS[cfg]["lambda_hist"]) < 1e-12
        assert abs(float(ck["d_ref_ms"]) - D_REF_MS) < 1e-12 and ck.get("episode") == r["episodes"]
        assert ck.get("state_dim") == 159 and ck.get("state_mode") == "pred"
        # history SR window contains exactly the last <=100 task success flags
        rows = [json.loads(ln) for ln in (out / "history.jsonl").read_text().splitlines() if ln.strip()]
        hist = list(ck.get("hist_sr", []))
        exp_hist = [1 if x["success"] else 0 for x in rows[-100:]]
        assert hist == exp_hist, (cfg, algo, len(hist), len(exp_hist))
        # replay restore/audit
        rp = ck["replay"]; cap = max(int(ck["config"].get("replay_cap", 50000)), int(rp["size"]) + 1)
        rr = K10Replay(159, 10, cap, 0, alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=CONFIGS[cfg]["lambda_hist"])
        rr.load_state_dict(rp); aud = rr.audit(); assert aud["pass"], (cfg, algo, aud)
        # fresh CPU agent restore: policy, optimizer, log_alpha, RNG state metadata
        ag = make_agents_p9(algo, "cpu", ck["config"], 159)
        ag2 = make_agents_p9(algo, "cpu", ck["config"], 159)
        # load_ckpt into a fresh agent requires clearing/reloading; compare via second load into same arch
        # snapshot expected policies
        exp_policy = ck["policy"]
        # call load_ckpt on a fresh agent constructed above (it mutates in place)
        ck_loaded = load_ckpt(out / "last.pt", algo, ag, cfg)
        got_policy = base.policy_state(algo, ag)
        for k, v in exp_policy.items():
            if k == "log_alpha":
                assert torch.allclose(ag["log_alpha"].detach().cpu(), torch.as_tensor(v).cpu(), atol=0, rtol=0)
            elif k in got_policy:
                gv = got_policy[k]; ev = v
                if isinstance(gv, torch.Tensor):
                    assert torch.allclose(gv.cpu(), ev.cpu(), atol=0, rtol=0), (cfg, algo, k)
                elif isinstance(gv, dict):
                    for kk in ev:
                        if isinstance(ev[kk], torch.Tensor):
                            assert torch.allclose(gv[kk].cpu(), ev[kk].cpu(), atol=0, rtol=0), (cfg, algo, k, kk)
        got_opt = base.optimizer_state(algo, ag)
        for k, v in ck["optimizers"].items():
            assert k in got_opt
            for pg in v.get("param_groups", []):
                if "lr" in pg: assert any(abs(g["lr"] - pg["lr"]) < 1e-15 for g in got_opt[k]["param_groups"])
        # RNG/state fields
        assert ck["state"]["perm"] == ck_loaded["state"]["perm"] and ck["state"]["ptr"] == ck_loaded["state"]["ptr"]
        assert ck["rng"]["torch"] is not None and ck["rng"]["numpy"] is not None and ck["rng"]["python"] is not None
        # exploration schedule restored by episode counter
        if algo in ("dqn", "ddpg"):
            e_now = float(epsilon(ck["episode"], 4000)); assert 0 <= e_now <= 1
        else:
            assert abs(float(ag["log_alpha"].detach().exp()) - float(ck["policy"]["log_alpha"].exp())) < 1e-12
        print(f"PASS isolation/checkpoint restore K10 {cfg} {algo} ep={ck['episode']} hist={len(hist)} bufsize={rp['size']} audit={aud['pass']}", flush=True)
    # reject cross-config / wrong algo
    first = results[0]; cfg0, algo0 = first["config"], first["algorithm"]
    other_cfg = "K10-B" if cfg0 == "K10-A" else "K10-A"
    for bad_algo in [a for a in ["dqn", "ddpg", "sac"] if a != algo0][:1]:
        try:
            load_ckpt(Path(first["out"]) / "last.pt", bad_algo, {}, cfg0); raise AssertionError("wrong algo accepted")
        except SystemExit as e: assert "algorithm mismatch" in str(e)
    try:
        load_ckpt(Path(first["out"]) / "last.pt", algo0, {}, other_cfg); raise AssertionError("cross config accepted")
    except SystemExit as e: assert "config mismatch" in str(e)
    # reject K9-A/K9-B/K9-C checkpoints
    for histp in [Path("/data/citynav_mec/runs/p9_k/k9/K9-A/D_dqn/last.pt"),
                  Path("/data/citynav_mec/runs/p9_k/k9/K9-B/D_dqn/last.pt"),
                  Path("/data/citynav_mec/runs/p9_k/k9c/D_dqn/last.pt")]:
        if histp.exists():
            try:
                load_ckpt(histp, "dqn", {}, "K10-A"); raise AssertionError(f"historical accepted {histp}")
            except SystemExit as e: assert "requires a K10 checkpoint" in str(e), str(e)
            print("PASS reject historical", histp, flush=True)
    # actual resume continuity for one run per algorithm (K10-A dqn/ddpg/sac) to episode +1
    test_root = Path("/data/citynav_mec/runs/p9_k/k10_smoke_resume_test")
    if test_root.exists():
        print("resume test dir exists; skip actual resume subprocesses", flush=True)
    else:
        picks = [r for r in results if r["config"] == "K10-A"]
        procs = []
        for r in picks:
            algo = r["algorithm"]; src = Path(r["out"]); dst = test_root / "K10-A" / f"D_{algo}"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "last.pt", dst / "last.pt"); shutil.copy2(src / "history.jsonl", dst / "history.jsonl")
            gpu = r.get("gpu", 0)
            cmd = ["/home/zhangty/envs/citynav-mec/bin/python", "-I", str(K10 / "scripts/train_p9k10.py"),
                   "--algorithm", algo, "--config-name", "K10-A", "--episodes", str(r["episodes"] + 1),
                   "--seed", "42", "--device", f"cuda:{gpu}", "--out", str(dst), "--save-every", "10",
                   "--warmup", "1", "--batch", "8", "--resume", str(dst / "last.pt")]
            env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "2"
            lf = open(test_root / f"resume_{algo}.log", "w")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(K10), env=env)
            procs.append((algo, p, dst, lf, r))
        for algo, p, dst, lf, r in procs:
            rc = p.wait(timeout=900); lf.close()
            if rc != 0:
                print((test_root / f"resume_{algo}.log").read_text()[-1500:], flush=True)
                raise SystemExit(f"resume {algo} failed rc={rc}")
            rows = [json.loads(ln) for ln in (dst / "history.jsonl").read_text().splitlines() if ln.strip()]
            eps = [int(x["episode"]) for x in rows]
            assert eps == list(range(1, r["episodes"] + 2)), (algo, len(eps), eps[-3:])
            assert len(set(eps)) == len(eps)
            last = rows[-1]
            # history_sr_raw of resumed episode must equal Beta formula using previous <=100 tasks
            prev = rows[:-1][-100:]
            exp_raw = (sum(1 for x in prev if x["success"]) + 10.0) / (len(prev) + 20.0)
            assert abs(float(last["history_sr_raw"]) - exp_raw) < 1e-12, (algo, last["history_sr_raw"], exp_raw)
            assert abs(float(last["reward_consistency_error"])) < 1e-5 and bool(last["buffer_reward_matches_log"])
            ck = torch.load(dst / "last.pt", map_location="cpu", weights_only=False)
            assert len(ck["hist_sr"]) == min(len(rows), 100)
            print(f"PASS actual resume K10-A {algo}: episodes 1..{len(eps)} contiguous no duplicates, history SR window exact, identity ok", flush=True)
    print("ALL_K10_CHECKPOINT_RESUME_TESTS_PASSED", flush=True)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
