#!/usr/bin/env python3
"""Smoke tests for K11-A-NetDepth-FixedLR (unit + short actual-environment runs).

Unit tests cover all 15 required items without touching formal run dirs.
Actual-environment 1-episode smoke runs use temporary dirs under server smoke/
and are never used for formal training.
"""
from __future__ import annotations

import argparse, json, math, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

os.environ.setdefault("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")
os.environ.setdefault("MEC_POSITIONS_FILE", "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import torch
import torch.nn as nn
import nd_common as nd
import nd_nets as nets


def check(name, cond, detail=""):
    return {"name": name, "pass": bool(cond), "detail": str(detail)[:800]}


def unit_tests():
    out = []
    # 1/2/3 network structure
    for algo in ("ddqn", "ddpg", "td3", "sac"):
        cfg = {"lr_actor": 1e-4, "lr_critic": 1e-4, "lr_dqn": 1e-4, "lr_alpha": 1e-4,
               "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3,
               "sac_eta": 0.5, "sac_auto_alpha": True, "batch": 128, "tau": 0.005,
               "policy_delay": 2, "target_sync_steps": 200, "grad_clip": 1.0,
               "sac_critic_clip": 1.0}
        ag = nets.make_agents_netdepth(algo, "cpu", cfg, 159, [256, 256, 256])
        mods = [v for v in ag.values() if isinstance(v, nn.Module)]
        lin_counts = []
        relu_counts = []
        ok_dims = True
        forbidden = False
        for m in mods:
            if hasattr(m, "hidden_dims"):
                ok_dims = ok_dims and (list(m.hidden_dims) == [256, 256, 256])
            lins = [x for x in m.modules() if isinstance(x, nn.Linear)]
            relus = [x for x in m.modules() if isinstance(x, nn.ReLU)]
            lin_counts.append(len(lins)); relu_counts.append(len(relus))
            lin_ok = (len(lins) == 4) if isinstance(m, nets.QNetNetDepth) else (len(lins) == 5)
            relu_ok = (len(relus) == 3)
            ok_dims = ok_dims and lin_ok and relu_ok
            for x in m.modules():
                if isinstance(x, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.Dropout, nn.MultiheadAttention)):
                    forbidden = True
        out.append(check(f"{algo}_three_hidden_256", ok_dims, f"lin_counts={lin_counts} relu_counts={relu_counts} dims={ok_dims}"))
        out.append(check(f"{algo}_relu_only", (not forbidden) and all(rc == 3 for rc in relu_counts),
                         f"relu_counts={relu_counts} forbidden={forbidden}"))
        # input/output dims
        x = torch.randn(4, 159)
        if algo == "ddqn":
            y = ag["q"](x); out_dim = y.shape[-1]
        elif algo == "ddpg":
            y, _ = ag["pi"](x); out_dim = y.shape[-1]
        elif algo == "td3":
            y, _ = ag["pi"](x); out_dim = y.shape[-1]
        else:
            y, _ = ag["ac"](x); out_dim = y.shape[-1]
        out.append(check(f"{algo}_io_dims", tuple(y.shape) == (4, 10), f"shape={tuple(y.shape)}"))
        # target match
        if algo == "ddqn":
            same = all(torch.equal(ag["q"].state_dict()[k], ag["qt"].state_dict()[k]) for k in ag["q"].state_dict())
        elif algo in ("ddpg", "td3", "sac"):
            same = True
            for p, t in (("pi", "pit"),) if algo == "ddpg" else ():
                same = same and all(torch.equal(ag[p].state_dict()[k], ag[t].state_dict()[k]) for k in ag[p].state_dict())
            if algo in ("td3", "sac"):
                same = same and all(torch.equal(ag["q1"].state_dict()[k], ag["q1t"].state_dict()[k]) for k in ag["q1"].state_dict())
                same = same and all(torch.equal(ag["q2"].state_dict()[k], ag["q2t"].state_dict()[k]) for k in ag["q2"].state_dict())
        else:
            same = True
        out.append(check(f"{algo}_target_match", same, "target state_dict equals online"))
        # optimizer LR initial 1e-4
        opts = {k: v for k, v in ag.items() if k.startswith("opt")}
        lrs = {k: [float(g["lr"]) for g in v.param_groups] for k, v in opts.items()}
        ok_lr = all(all(abs(x - 1e-4) < 1e-12 for x in v) for v in lrs.values())
        out.append(check(f"{algo}_init_lr_1e-4", ok_lr and len(lrs) > 0, str(lrs)))
        out.append(check(f"{algo}_adam_no_scheduler",
                         all(isinstance(v, torch.optim.Adam) for v in opts.values()) and
                         not any("scheduler" in k.lower() for k in ag), str(list(opts.keys()))))
        # simulate episodes 1,1000,2000,3000,4000: all LRs remain 1e-4
        import nd_train as tr
        sim_ok = True
        sim_detail = {}
        for ep in (1, 1000, 2000, 3000, 4000):
            tr.apply_lr_schedule(ag, algo, ep, 4000)
            rep = tr.lr_report(ag, algo, ep, 4000)
            sim_ok = sim_ok and rep["ok"] and abs(rep["actor_lr"] - 1e-4) < 1e-12 and abs(rep["critic_lr"] - 1e-4) < 1e-12
            if algo == "sac":
                sim_ok = sim_ok and abs(rep["alpha_lr"] - 1e-4) < 1e-12
            sim_detail[ep] = (rep["actor_lr"], rep["critic_lr"], rep["alpha_lr"])
        out.append(check(f"{algo}_simulated_lr_constant_1e-4", sim_ok, str(sim_detail)))
        # param counts
        pc = {k: nets.count_params(v) for k, v in ag.items() if isinstance(v, nn.Module)}
        if algo in ("ddqn",):
            out.append(check(f"{algo}_qnet_params_175114", pc["q"] == 175114, str(pc)))
        if algo in ("ddpg", "td3", "sac"):
            ac_key = "pi" if algo in ("ddpg", "td3") else "ac"
            out.append(check(f"{algo}_actor_params_175371", pc[ac_key] == 175371, str(pc)))
    # 4/5 DDQN target update & hard update
    cfg = {"lr_actor": 1e-4, "lr_critic": 1e-4, "lr_dqn": 1e-4, "lr_alpha": 1e-4,
           "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": 1e-3,
           "sac_eta": 0.5, "sac_auto_alpha": True, "batch": 8, "tau": 0.005,
           "policy_delay": 2, "target_sync_steps": 200, "grad_clip": 1.0,
           "sac_critic_clip": 1.0, "gamma": 1.0}
    ag = nets.make_agents_netdepth("ddqn", "cpu", cfg, 159, [256, 256, 256])
    bs, bm, ba, br, bs2, bm2, bd = synthetic_batch(8)
    from updates_p9 import dqn_update_p9, dqn_target, sac_update_p9
    import train17c as base
    with torch.no_grad():
        a_online = ag["q"](bs2).masked_fill(bm2 < 0.5, -1e18).argmax(1)
        tgt_expected = dqn_target(ag, bs2, bm2, br, bd, 1.0)
        tgt_manual = br + torch.where((bd < 0.5) & (bm2.sum(1) > 0.5), ag["qt"](bs2).gather(1, a_online[:, None]).squeeze(1), torch.zeros(8))
    out.append(check("ddqn_double_target_formula", torch.allclose(tgt_expected, tgt_manual, atol=1e-6),
                     f"online_argmax={a_online.tolist()}"))
    class RB:
        def __init__(self, batch): self.batch = batch
        def sample(self, n, device): return tuple(x.to(device) if torch.is_tensor(x) else x for x in self.batch)
    rb = RB((bs, bm, ba, br, bs2, bm2, bd))
    q_before = {k: v.clone() for k, v in ag["q"].state_dict().items()}
    qt_before = {k: v.clone() for k, v in ag["qt"].state_dict().items()}
    res = dqn_update_p9(ag, rb, "cpu", 1.0, cfg)
    changed = any(not torch.equal(q_before[k], ag["q"].state_dict()[k]) for k in q_before)
    qt_same = all(torch.equal(qt_before[k], ag["qt"].state_dict()[k]) for k in qt_before)
    out.append(check("ddqn_hard_update_before_200", changed and qt_same and res["critic_updates"] == 1, str(res)))
    ag["critic_updates"] = 199
    dqn_update_p9(ag, rb, "cpu", 1.0, cfg)
    hard_ok = all(torch.equal(ag["q"].state_dict()[k], ag["qt"].state_dict()[k]) for k in ag["q"].state_dict())
    out.append(check("ddqn_hard_update_at_200", hard_ok and ag["critic_updates"] == 200, f"cu={ag['critic_updates']}"))

    # DDPG update
    ag_d = nets.make_agents_netdepth("ddpg", "cpu", cfg, 159, [256, 256, 256])
    pb = {k: v.clone() for k, v in ag_d["pi"].state_dict().items()}
    res_d = base.update_offpolicy("ddpg", ag_d, rb, "cpu", 1.0, 4, cfg)
    pchg = any(not torch.equal(pb[k], ag_d["pi"].state_dict()[k]) for k in pb)
    out.append(check("ddpg_update_and_actor_change", pchg and res_d.get("loss_pi") is not None, str({k: res_d[k] for k in ("loss_q", "loss_pi", "grad_q", "grad_pi")})))

    # TD3 update: two critic updates, policy_delay=2
    ag_t = nets.make_agents_netdepth("td3", "cpu", cfg, 159, [256, 256, 256])
    r1 = base.update_offpolicy("td3", ag_t, rb, "cpu", 1.0, 4, cfg)
    r2 = base.update_offpolicy("td3", ag_t, rb, "cpu", 1.0, 8, cfg)
    out.append(check("td3_policy_delay_2", r1.get("actor_updates", 0) == 0 and r1.get("critic_updates") == 1 and r2.get("actor_updates") == 1 and r2.get("critic_updates") == 2 and r2.get("target_updates") == 1, f"r1={r1} r2={r2}"))

    # SAC update + auto alpha
    ag_s = nets.make_agents_netdepth("sac", "cpu", cfg, 159, [256, 256, 256])
    alpha0 = float(ag_s["log_alpha"].detach().exp())
    res_s = sac_update_p9(ag_s, rb, "cpu", 1.0, cfg)
    alpha1 = float(ag_s["log_alpha"].detach().exp())
    al_ok = abs(alpha0 - 3e-4) < 1e-8 and 1e-5 - 1e-7 <= alpha1 <= 1e-3 + 1e-7 and math.isfinite(alpha1)
    sac_lrs = [float(g["lr"]) for g in ag_s["opt_alpha"].param_groups]
    out.append(check("sac_auto_alpha_update_lr_1e-4", al_ok and all(abs(x - 1e-4) < 1e-12 for x in sac_lrs),
                     f"alpha0={alpha0} alpha1={alpha1} alpha_lr={sac_lrs} entropy={res_s.get('entropy')} target={res_s.get('sac_target_entropy')}"))

    # epsilon schedule unchanged
    from train_p6 import epsilon
    eps_vals = {ep: float(epsilon(ep, 4000)) for ep in (1, 1000, 2000, 3000, 4000, 5000)}
    eps_ok = abs(eps_vals[1] - 1.0) < 1e-12 and abs(eps_vals[4000] - 0.05) < 1e-12 and all(
        eps_vals[a] >= eps_vals[b] for a, b in ((1, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000)))
    out.append(check("epsilon_schedule_unchanged", eps_ok, str(eps_vals)))

    # checkpoint save/load
    import nd_train as tr
    tmp = Path(tempfile.mkdtemp(prefix="nd_ckpt_smoke_"))
    try:
        ck_p = tmp / "last.pt"
        tr.save_ckpt(ck_p, "sac", "K11-A", ag_s, cfg, 1, 10, 1, torch.zeros(10, dtype=torch.int64), 0,
                     __import__("numpy").random.default_rng(42), __import__("numpy").random.default_rng(42),
                     None, None, [0.5], "pred", 159, {"x": "y"}, {"order": []},
                     hidden_dims=[256, 256, 256], task_name="smoke")
        ag_load = nets.make_agents_netdepth("sac", "cpu", cfg, 159, [256, 256, 256])
        ck = tr.load_ckpt(ck_p, "sac", "K11-A", ag_load, 159, [256, 256, 256], "smoke")
        same = all(torch.equal(ag_s["ac"].state_dict()[k], ag_load["ac"].state_dict()[k]) for k in ag_s["ac"].state_dict())
        same = same and torch.equal(ag_s["log_alpha"].detach(), ag_load["log_alpha"].detach())
        bad_rejected = False
        try:
            ag_bad = nets.make_agents_netdepth("sac", "cpu", cfg, 159, [256, 256, 256])
            tr.load_ckpt(ck_p, "sac", "K11-A", ag_bad, 159, [128, 128, 128], "smoke")
        except SystemExit:
            bad_rejected = True
        out.append(check("checkpoint_save_load_and_mismatch_reject", same and bad_rejected,
                         f"same={same} bad_rejected={bad_rejected}"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def synthetic_batch(b=128):
    torch.manual_seed(0)
    s = torch.randn(b, 159)
    m = torch.ones(b, 10)
    a = torch.randint(0, 10, (b,))
    r = torch.randn(b) * 0.1
    s2 = torch.randn(b, 159)
    m2 = torch.ones(b, 10)
    d = torch.zeros(b)
    d[::17] = 1.0
    return s, m, a, r, s2, m2, d


def actual_smoke(algos, timeout=600):
    results = []
    smoke_root = nd.SMOKE_ROOT / f"netdepth_smoke_{time.strftime('%Y%m%d_%H%M%S')}"
    smoke_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": "", "S17C_THREADS": "4", "OMP_NUM_THREADS": "4",
                "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1",
                "CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data",
                "MEC_POSITIONS_FILE": "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json"})
    for algo in algos:
        outdir = smoke_root / algo
        cmd = [nd.PY, "-I", str(HERE / "nd_train.py"), "--variant", "K11-A", "--algorithm", algo,
               "--hidden-dims", "256,256,256", "--task-name", f"K11-A-NetDepth-FixedLR-smoke-{algo}",
               "--episodes", "1", "--seed", "42", "--device", "cpu", "--out", str(outdir),
               "--save-every", "1", "--schedule", "4000", "--warmup", "8", "--batch", "8"]
        t0 = time.time()
        try:
            r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout)
            rc = r.returncode
            tail = ((r.stdout or "") + "\n" + (r.stderr or ""))[-1200:]
        except Exception as e:
            rc = -1; tail = f"{type(e).__name__}: {e}"
        ok = False; detail = tail
        try:
            hp = outdir / "history.jsonl"
            if rc == 0 and hp.exists() and (outdir / "DONE").exists():
                rows = [json.loads(ln) for ln in hp.read_text().splitlines() if ln.strip()]
                row = rows[0]
                lr_ok = abs(float(row.get("actor_lr", 0)) - 1e-4) < 1e-12 and abs(float(row.get("critic_lr", 0)) - 1e-4) < 1e-12
                if algo == "sac":
                    lr_ok = lr_ok and abs(float(row.get("alpha_lr", 0)) - 1e-4) < 1e-12
                ok = (len(rows) == 1 and row.get("hidden_dims") == [256, 256, 256] and
                      row.get("algorithm") == algo and lr_ok and row.get("lr_check_ok") is True and
                      row.get("state_dim") == 159)
                detail = json.dumps({"rc": rc, "n_rows": len(rows), "episode": row.get("episode"),
                                     "hidden_dims": row.get("hidden_dims"), "lr": row.get("actor_lr"),
                                     "critic_lr": row.get("critic_lr"), "alpha_lr": row.get("alpha_lr"),
                                     "lr_check_ok": row.get("lr_check_ok"), "epsilon": row.get("epsilon"),
                                     "sac_alpha": row.get("sac_alpha"), "reward": row.get("episode_reward"),
                                     "success": row.get("success"), "rew_id_err": row.get("reward_identity_abs_err")},
                                    ensure_ascii=False)
        except Exception as e:
            detail = f"validation error {type(e).__name__}: {e}; tail={tail}"
        results.append({"name": f"actual_smoke_{algo}", "pass": bool(ok), "detail": detail,
                        "elapsed_sec": time.time() - t0, "outdir": str(outdir)})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-actual", action="store_true")
    args = ap.parse_args()
    nd.ensure_dirs()
    t0 = time.time()
    res = unit_tests()
    if not args.skip_actual:
        res += actual_smoke(["ddqn", "ddpg", "td3", "sac"])
    summary = {"time": nd.now_bjt(), "elapsed_sec": time.time() - t0,
               "n_tests": len(res), "n_passed": sum(1 for r in res if r["pass"]),
               "all_passed": all(r["pass"] for r in res), "tests": res}
    for p in (nd.TESTS / "smoke_test_results.json", nd.REPORTS / "SMOKE_TEST_REPORT.json",
              nd.AUDIT / "smoke_test_results.json"):
        nd.write_json_atomic(p, summary)
    lines = ["# K11-A-NetDepth-FixedLR Smoke Test Report", "", f"- Time: {nd.now_bjt()}",
             f"- Tests: {summary['n_passed']}/{summary['n_tests']} passed; all_passed={summary['all_passed']}",
             f"- Elapsed: {summary['elapsed_sec']:.1f}s", "",
             "| Test | Pass | Detail |", "|---|---|---|"]
    for r in res:
        det = str(r['detail']).replace('|', '/')[:240]
        lines.append(f"| {r['name']} | {r['pass']} | {det} |")
    report = "\n".join(lines) + "\n"
    nd.write_text_atomic(nd.REPORTS / "SMOKE_TEST_REPORT.md", report)
    nd.write_text_atomic(nd.AUDIT / "SMOKE_TEST_REPORT.md", report)
    print(json.dumps({"all_passed": summary["all_passed"], "n_passed": summary["n_passed"],
                      "n_tests": summary["n_tests"], "report": str(nd.REPORTS / "SMOKE_TEST_REPORT.md")}, ensure_ascii=False))
    if not summary["all_passed"]:
        for r in res:
            if not r["pass"]:
                print("FAIL", r["name"], r["detail"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
