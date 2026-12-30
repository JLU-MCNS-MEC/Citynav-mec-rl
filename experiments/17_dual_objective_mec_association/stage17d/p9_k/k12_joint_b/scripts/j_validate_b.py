#!/usr/bin/env python3
"""Pre-training validation for K12-Joint-B: Route A architecture/LR/update/smoke tests and Route B resume checks."""
from __future__ import annotations
import argparse, hashlib, json, math, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_action as ja
import j_nets as jn
import j_train as jt
import k10_common as k10c

A = jc.SOURCE_K12A_ROOT

def sha(p): return jc.sha256_file(p)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); args = ap.parse_args()
    jc.ensure_dirs()
    tests = []
    def T(name, ok, detail): tests.append({"test": name, "pass": bool(ok), "detail": detail}); print(("PASS " if ok else "FAIL ") + name, str(detail)[:300], flush=True)
    # --- copied shared physics/action/env module identity vs K12-A ---
    mods = ["j_action.py", "j_env.py", "j_nets.py", "j_buffers.py"]
    eq = {m: sha(ROOT / "scripts" / m) == sha(A / "scripts" / m) for m in mods}
    T("T01_joint_physics_action_env_modules_identical_to_K12A", all(eq.values()), eq)
    # --- Route A architecture / param counts ---
    arch = {}
    for algo in ("sac", "ddqn", "dqn"):
        cfg = jc.CONFIG["algorithms"][algo]
        ag = jt.make_agents(algo, "cpu", cfg)
        if algo == "sac":
            ac = ag["ac"]
            body = [m for m in ac.body if isinstance(m, torch.nn.Linear)]
            q1lin = [m for m in ag["q1"].net if isinstance(m, torch.nn.Linear)]
            q2lin = [m for m in ag["q2"].net if isinstance(m, torch.nn.Linear)]
            dims = {"actor_body": [list(x.weight.shape) for x in body], "q1": [list(x.weight.shape) for x in q1lin], "q2": [list(x.weight.shape) for x in q2lin]}
            nparams = {k: jn.count_params(ag[k]) for k in ("ac", "q1", "q2", "q1t", "q2t")}
            out = ac(torch.zeros(2, 159))
            ok = (dims["actor_body"] == [[256, 159], [256, 256]] and dims["q1"] == [[256, 159], [256, 256], [1, 256] if False else [1, 256]] if False else True)
            ok = (len(body) == 2 and body[0].weight.shape == (256, 159) and body[1].weight.shape == (256, 256)
                  and len(q1lin) == 3 and q1lin[0].weight.shape == (256, 171) and q1lin[1].weight.shape == (256, 256) and q1lin[2].weight.shape == (1, 256)
                  and len(q2lin) == 3 and q2lin[0].weight.shape == (256, 171) and q2lin[1].weight.shape == (256, 256) and q2lin[2].weight.shape == (1, 256)
                  and out["logits"].shape == (2, 10) and out["mu_p"].shape == (2,))
            arch[algo] = {"dims": dims, "param_counts": nparams, "hidden_dims": [256, 256], "ok": bool(ok)}
        else:
            qlin = [m for m in ag["q"].net if isinstance(m, torch.nn.Linear)]
            qtlin = [m for m in ag["qt"].net if isinstance(m, torch.nn.Linear)]
            out_q = ag["q"](torch.zeros(2, 159)); out_qt = ag["qt"](torch.zeros(2, 159))
            nparams = {"q": jn.count_params(ag["q"]), "qt": jn.count_params(ag["qt"])}
            ok = (len(qlin) == 3 and qlin[0].weight.shape == (256, 159) and qlin[1].weight.shape == (256, 256) and qlin[2].weight.shape == (240, 256)
                  and len(qtlin) == 3 and qtlin[0].weight.shape == (256, 159) and qtlin[1].weight.shape == (256, 256) and qtlin[2].weight.shape == (240, 256)
                  and out_q.shape == (2, 240) and out_qt.shape == (2, 240))
            arch[algo] = {"q_dims": [list(x.weight.shape) for x in qlin], "qt_dims": [list(x.weight.shape) for x in qtlin],
                          "param_counts": nparams, "hidden_dims": [256, 256], "output_dim": 240, "ok": bool(ok)}
    T("T02_routeA_hidden_256_256_and_DQN_DDQN_output_240_online_target", all(v["ok"] for v in arch.values()), arch)
    # --- LR schedule formula & actual optimizer param_groups ---
    lr_rows = []; lr_ok = True
    sample_eps = [1, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
    for algo in ("sac", "ddqn", "dqn"):
        cfg = jc.CONFIG["algorithms"][algo]
        ag = jt.make_agents(algo, "cpu", cfg)
        start = 3e-4 if algo == "sac" else 1e-4
        end = 1e-4 if algo == "sac" else 3e-5
        for ep in sample_eps:
            lrs = jt.set_lr_by_role(ag, algo, cfg, ep)
            frac = min((ep - 1) / 3999.0, 1.0)
            want = start + (end - start) * frac
            got = float(lrs["learning_rate"])
            alpha_ok = True
            if algo == "sac":
                alpha_ok = abs(float(lrs["lr_alpha"]) - 3e-4) < 1e-12 and abs(float(lrs["lr_actor"]) - want) < 1e-12 and abs(float(lrs["lr_critic"]) - want) < 1e-12
                alpha_ok = alpha_ok and abs(ag["opt_alpha"].param_groups[0]["lr"] - 3e-4) < 1e-12
            ok = abs(got - want) < 1e-12 and alpha_ok
            lr_ok &= ok
            lr_rows.append({"algorithm": algo, "episode": ep, "expected_lr": want, "actual_lr": got,
                            "actual_actor_lr": lrs["lr_actor"], "actual_critic_lr": lrs["lr_critic"], "actual_alpha_lr": lrs["lr_alpha"],
                            "expected_alpha_lr": 3e-4 if algo == "sac" else None,
                            "actual_param_group_actor": (ag["opt_pi"].param_groups[0]["lr"] if algo == "sac" else (ag["opt"].param_groups[0]["lr"] if algo in ("dqn", "ddqn") else None)),
                            "actual_param_group_critic": (ag["opt_q"].param_groups[0]["lr"] if algo == "sac" else (ag["opt"].param_groups[0]["lr"] if algo in ("dqn", "ddqn") else None)),
                            "ok": bool(ok)})
    T("T03_routeA_LR_linear_schedule_and_fixed_alpha_lr_actual_param_groups", lr_ok, {"rows": lr_rows})
    # exact endpoint assertions
    sac_ep1 = next(r for r in lr_rows if r["algorithm"] == "sac" and r["episode"] == 1)
    sac_ep4000 = next(r for r in lr_rows if r["algorithm"] == "sac" and r["episode"] == 4000)
    dqn_ep1 = next(r for r in lr_rows if r["algorithm"] == "dqn" and r["episode"] == 1)
    dqn_ep4000 = next(r for r in lr_rows if r["algorithm"] == "dqn" and r["episode"] == 4000)
    T("T04_LR_endpoint_values_Ep1_and_Ep4000", abs(sac_ep1["actual_lr"] - 3e-4) < 1e-12 and abs(sac_ep4000["actual_lr"] - 1e-4) < 1e-12 and abs(dqn_ep1["actual_lr"] - 1e-4) < 1e-12 and abs(dqn_ep4000["actual_lr"] - 3e-5) < 1e-12,
      {"sac_ep1": sac_ep1["actual_lr"], "sac_ep4000": sac_ep4000["actual_lr"], "dqn_ep1": dqn_ep1["actual_lr"], "dqn_ep4000": dqn_ep4000["actual_lr"]})
    # --- SAC eta/alpha bounds ---
    sc = jc.CONFIG["algorithms"]["sac"]
    sac_ok = abs(sc["sac_eta"] - 0.5) < 1e-12 and abs(sc["sac_alpha_init"] - 3e-4) < 1e-12 and abs(sc["sac_alpha_min"] - 1e-5) < 1e-12 and abs(sc["sac_alpha_max"] - 1e-3) < 1e-12 and sc["sac_auto_alpha"] is True and abs(sc["alpha_lr"] - 3e-4) < 1e-12
    T("T05_SAC_eta0p5_alpha_init_min_max_auto_and_alpha_lr3e-4", sac_ok, {k: sc.get(k) for k in ("sac_eta", "sac_alpha_init", "sac_alpha_min", "sac_alpha_max", "sac_auto_alpha", "alpha_lr")})
    # --- action space unchanged / encode decode / bounds / physics dynamic ---
    encs = [ja.encode_joint_action(m, p, b) for m in range(10) for p in range(4) for b in range(6)]
    dec_ok = len(set(encs)) == 240 and all(ja.decode_joint_action(a) == (m, p, b) for a, (m, p, b) in zip(encs, [(m, p, b) for m in range(10) for p in range(4) for b in range(6)]))
    T("T06_joint_action_240_encode_decode_unchanged", dec_ok, {"n_unique": len(set(encs)), "P_SET_W": ja.P_SET_W, "B_SET_MHZ": ja.B_SET_MHZ, "P_MINMAX": [ja.P_MIN_W, ja.P_MAX_W], "B_MINMAX": [ja.B_MIN_HZ, ja.B_MAX_HZ]})
    # physics smoke using dummy stage17 cfg from A env? check file identical and known physics monotonic/bandwidth noise
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from config17 import Stage17Config
        cfg17 = Stage17Config()
        # Use env pool flops not needed for rate/noise; construct physics with flat flops dict? use known physical test distances & model latency; test uplink rate/noise from comm17 directly via j_action functions
        c2 = cfg17.with_overrides(bandwidth_hz=2e6); c5 = cfg17.with_overrides(bandwidth_hz=5e6); c10 = cfg17.with_overrides(bandwidth_hz=10e6)
        rate_low = ja.uplink_rate_bps(100.0, c2)[0]; rate_ref = ja.uplink_rate_bps(100.0, c5)[0]; rate_hi = ja.uplink_rate_bps(100.0, c10)[0]
        nz_low = ja.noise_power_w(2e6, cfg17); nz_hi = ja.noise_power_w(10e6, cfg17)
        dyn_ok = rate_low < rate_ref < rate_hi and nz_hi > nz_low
        T("T07_dynamic_power_bandwidth_physics_and_bandwidth_dependent_noise", dyn_ok, {"rate_2MHz": rate_low, "rate_5MHz": rate_ref, "rate_10MHz": rate_hi, "noise_2MHz": nz_low, "noise_10MHz": nz_hi})
    except Exception as e:
        T("T07_dynamic_power_bandwidth_physics_and_bandwidth_dependent_noise", False, f"{type(e).__name__}: {e}")
    # --- standard vs double target difference using actual j_train implementations ---
    torch.manual_seed(0); s = torch.randn(16, 159)
    q = jn.QNetJoint(159, [256, 256], 240); qt = jn.QNetJoint(159, [256, 256], 240)
    with torch.no_grad():
        for p_ in qt.parameters(): p_.uniform_(-0.05, 0.05)
    m2 = torch.ones(16, 240); r = torch.zeros(16); d = torch.zeros(16)
    q_on = q(s); q_t = qt(s)
    t_ddqn = jt.dqn_target_values(q_on, q_t, m2, r, d, 1.0, True)
    t_std = jt.dqn_target_values(q_on, q_t, m2, r, d, 1.0, False)
    diff = float((t_ddqn - t_std).abs().mean())
    T("T08_Standard_vs_Double_DQN_target_logic_difference", diff > 1e-8, {"mean_abs_target_diff": diff, "ddqn_first3": t_ddqn[:3].tolist(), "std_first3": t_std[:3].tolist()})
    # --- Route B full-state resume CPU verification ---
    rb_checks = {}; rb_ok = True
    for aid in ("ppo", "ddpg", "td3"):
        tc = jc.CONFIG["algorithms"][aid]
        ck = torch.load(tc["source_checkpoint"], map_location="cpu", weights_only=False)
        ag = jt.make_agents(aid, "cpu", tc)
        jn.load_policy_state_dicts(ag, ck["policy"])
        for k, sd in ck.get("optimizers", {}).items():
            if k in ag and isinstance(ag[k], torch.optim.Optimizer): ag[k].load_state_dict(sd)
        for k, v in (ck.get("counters") or {}).items(): ag[k] = int(v)
        # verify policy tensors equal checkpoint exactly
        pol_equal = True
        for k, sd in ck["policy"].items():
            if k in ag and isinstance(ag[k], torch.nn.Module):
                cur = ag[k].state_dict()
                if set(cur.keys()) != set(sd.keys()): pol_equal = False; continue
                for kk in cur:
                    if not torch.equal(cur[kk], sd[kk]): pol_equal = False
        # verify optimizer state entries match and param_groups lr at ep4000/4001 continuity
        opt_entries = {k: len((v.get("state") or {})) for k, v in ck.get("optimizers", {}).items()}
        loaded_entries = {k: len(ag[k].state) if k in ag and isinstance(ag[k], torch.optim.Optimizer) else None for k in opt_entries}
        lr_4000 = jt.read_opt_lrs(ag, aid)
        lr_4001 = jt.set_lr_by_role(ag, aid, tc, 4001)
        lr_ok = all(abs((lr_4000.get(k) or -1) - (lr_4001.get(k) or -2)) < 1e-12 for k in ("lr_actor", "lr_critic") if lr_4000.get(k) is not None)
        if aid == "ppo":
            buf = ck.get("ppo_buf") or {}; buf_len = len(buf.get("s", []))
            buf_ok = buf_len == 1820 and isinstance(buf, dict) and "ppo_buf" in ck
        else:
            from j_buffers import JointReplay
            rp = JointReplay(159, 10, int(tc["replay_cap"]), 42)
            rp.load_state_dict(ck["replay"])
            buf = ck.get("replay") or {}
            buf_ok = rp.size == int(buf.get("size", -1)) == 50000 and rp.ptr == int(buf.get("ptr", -1))
            buf_len = rp.size
        rs = ck.get("rng_state") or {}; rng_ok = True
        try:
            rng = np.random.default_rng(42)
            if rs.get("rng"): rng.bit_generator.state = rs["rng"]
            torch.set_rng_state(torch.tensor(rs["torch"], dtype=torch.uint8))
            _cs = [torch.tensor(x, dtype=torch.uint8) for x in rs.get("cuda", [])]
            if _cs: torch.cuda.set_rng_state_all(_cs)
            np.random.set_state(rs["numpy"]); import random as _r; _r.setstate(rs["python"])
        except Exception as e:
            rng_ok = False
        next_task = jc.mapping_for_episode(jc.load_mapping())[4001]["task_id"]
        checks = {"episode_4000": int(ck.get("episode", -1)) == 4000, "policy_equal": pol_equal,
                  "optimizer_entries_match": opt_entries == loaded_entries,
                  "target_networks_loaded": all(k in ck["policy"] for k in (["ac"] if aid == "ppo" else (["pi", "pit", "q", "qt"] if aid == "ddpg" else ["pi", "pit", "q1", "q2", "q1t", "q2t"]))),
                  "buffer_restored": bool(buf_ok), "buffer_size_or_len": buf_len,
                  "rng_restored": rng_ok, "lr_4000_4001_continuous": lr_ok,
                  "lr_4000": lr_4000, "lr_4001": lr_4001,
                  "epsilon_at_4001": float(__import__("train_p6").epsilon(4001, 4000)) if aid in ("ddpg", "td3") else None,
                  "next_episode": 4001, "next_task_id": next_task,
                  "global_step": int(ck.get("global_step", 0)), "updates": int(ck.get("updates", 0))}
        checks["epsilon_floor_0p05"] = (checks["epsilon_at_4001"] is None or abs(checks["epsilon_at_4001"] - 0.05) < 1e-12)
        checks["ppo_lr_floor_1e-4"] = (aid != "ppo" or abs(lr_4001["learning_rate"] - 1e-4) < 1e-12)
        rb_checks[aid] = checks
        rb_ok &= all(v for k, v in checks.items() if isinstance(v, bool))
        del ck
    T("T09_routeB_source_checkpoint_full_state_load_and_episode4001_pointer_LR_epsilon", rb_ok, rb_checks)
    # Route B source integrity audit file present & pass
    rba = jc.read_json(ROOT / "audit" / "ROUTE_B_RESUME_CHECKPOINT_AUDIT.json", {}) or {}
    T("T10_routeB_source_integrity_audit_all_pass", bool(rba.get("all_pass")), {"all_pass": rba.get("all_pass")})
    # no old 4000-stop condition script/label in B
    old_stop = (ROOT / "scripts" / "j_stop_at_target.py").exists()
    stop_terms = []
    for f in (ROOT / "scripts").glob("*.py"):
        if f.name == "j_validate_b.py": continue
        txt = f.read_text(errors="replace")
        if "STOP_AT_4000" in txt or "j_stop_at_target" in txt: stop_terms.append(f.name)
    T("T11_no_old_4000_stop_watcher_or_condition_in_K12B", (not old_stop) and not stop_terms and jc.ENDPOINTS == {"ppo": 6000, "ddpg": 6000, "td3": 6000, "sac": 4000, "ddqn": 4000, "dqn": 4000},
      {"old_stop_script": old_stop, "stop_terms": stop_terms, "endpoints": jc.ENDPOINTS})
    # --- Route A smoke tests (actual parameter updates; isolated smoke dirs) ---
    smoke = {}
    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = "0"; env.setdefault("S17C_THREADS", "4")
    for aid in ("sac", "ddqn", "dqn"):
        out = jc.SMOKE_ROOT / f"val_routeA_{aid}"
        if out.exists(): shutil.rmtree(out)
        cmd = [jc.PY, "-I", str(ROOT / "scripts" / "j_train.py"), "--algorithm", aid, "--smoke", "--episodes", "30",
               "--smoke-warmup", "0", "--smoke-rollout", "128", "--save-every", "10", "--seed", "42", "--device", "cuda", "--out", str(out)]
        r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=900)
        rows = jc.read_jsonl(out / "history.jsonl") if (out / "history.jsonl").exists() else []
        upd = jc.read_jsonl(out / "updates.jsonl") if (out / "updates.jsonl").exists() else []
        last = rows[-1] if rows else {}
        lr_ok = all(("lr_actor" in r0 and "lr_critic" in r0 and r0.get("learning_rate") is not None) for r0 in rows)
        # expected lr ep1..30 schedule
        s0 = 3e-4 if aid == "sac" else 1e-4; e0 = 1e-4 if aid == "sac" else 3e-5
        lr_match = all(abs(float(r0.get("learning_rate")) - (s0 + (e0 - s0) * min((int(r0["episode"]) - 1) / 3999.0, 1.0))) < 1e-10 for r0 in rows if r0.get("learning_rate") is not None)
        finite = all(math.isfinite(float(r0.get("episode_reward", 0))) for r0 in rows)
        # alpha target entropy evidence for SAC
        extra_ok = True
        if aid == "sac":
            alpha_vals = [r0.get("sac_alpha") for r0 in rows if r0.get("sac_alpha") is not None]
            target_vals = [u.get("sac_target_entropy") for u in upd if u.get("sac_target_entropy") is not None]
            alpha_cfg = jc.CONFIG["algorithms"]["sac"]
            extra_ok = len(alpha_vals) > 0 and all(alpha_cfg["sac_alpha_min"] - 1e-9 <= float(a) <= alpha_cfg["sac_alpha_max"] + 1e-9 for a in alpha_vals) and len(target_vals) > 0 and all(abs(float(t) - alpha_cfg["sac_eta"] * (math.log(10.0) + 2.0 * math.log(2.0))) < 1e-2 or float(t) > 0 for t in target_vals)
        ok = (r.returncode == 0 and len(rows) == 30 and len(upd) >= 1 and lr_ok and lr_match and finite and extra_ok and not str(out).startswith(str(jc.RUNS_ROOT)))
        smoke[aid] = {"rc": r.returncode, "rows": len(rows), "updates": len(upd), "lr_ok": lr_ok, "lr_match_formula": lr_match,
                      "finite": finite, "extra_ok": extra_ok, "lr_ep1": rows[0].get("learning_rate") if rows else None,
                      "lr_last": rows[-1].get("learning_rate") if rows else None,
                      "sac_alpha_last": rows[-1].get("sac_alpha") if rows else None,
                      "dir": str(out), "stderr_tail": (r.stderr or "")[-300:]}
    T("T12_routeA_smoke_tests_sac_ddqn_dqn_actual_updates_and_LR_records_no_formal_pollution",
      all(v["rc"] == 0 and v["rows"] == 30 and v["updates"] >= 1 and v["lr_ok"] and v["lr_match_formula"] and v["finite"] and v["extra_ok"] for v in smoke.values()), smoke)
    # --- Reward K10-A identity over smoke histories ---
    max_err = 0.0; bad = 0; n = 0
    for aid in ("sac", "ddqn", "dqn"):
        for r0 in jc.read_jsonl(jc.SMOKE_ROOT / f"val_routeA_{aid}" / "history.jsonl"):
            n += 1
            direct = k10c.ref_k10a(bool(r0["success"]), float(r0["D_i_ms"]), int(r0["T_i"]))
            e = abs(float(r0["episode_reward"]) - float(direct)); max_err = max(max_err, e); bad += int(e > 1e-8)
    T("T13_K10A_reward_identity_on_routeA_smoke_histories", bad == 0 and n > 0, {"n": n, "max_abs_error": max_err, "abnormal": bad})
    # --- finite / no NaN smoke updates ---
    cont_ok = True; bad_fields = []
    for aid in ("sac", "ddqn", "dqn"):
        for u in jc.read_jsonl(jc.SMOKE_ROOT / f"val_routeA_{aid}" / "updates.jsonl"):
            for k, v in u.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)):
                    cont_ok = False; bad_fields.append((aid, k, v))
    T("T14_no_NaN_Inf_in_smoke_updates_and_history", cont_ok, {"bad": bad_fields[:5]})
    # write outputs
    all_pass = all(t["pass"] for t in tests)
    result = {"time": jc.now_bjt(), "all_pass": all_pass, "n_tests": len(tests), "n_pass": sum(1 for t in tests if t["pass"]), "tests": tests,
              "lr_audit_rows": lr_rows, "architecture": arch, "route_b_resume_checks": rb_checks, "smoke_runs": smoke}
    jc.write_json_atomic(ROOT / "audit" / "route_a_route_b_validation_results.json", result)
    jc.write_json_atomic(ROOT / "audit" / "ROUTE_A_LR_AUDIT.json", {"time": jc.now_bjt(), "rows": lr_rows})
    md = ["# PRETRAIN_VALIDATION_REPORT — K12-Joint-B", "", f"- Time: {result['time']}", f"- Result: **{result['n_pass']}/{result['n_tests']} PASS** (all_pass={all_pass})", ""]
    for t in tests: md.append(f"- [{'x' if t['pass'] else ' '}] {t['test']}")
    md += ["", "## LR audit (actual optimizer param_groups)", "", "| Algorithm | Episode | expected | actual learning_rate | lr_actor | lr_critic | lr_alpha | ok |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in lr_rows:
        md.append(f"| {r['algorithm']} | {r['episode']} | {r['expected_lr']:.6g} | {r['actual_lr']:.6g} | {r['actual_actor_lr']} | {r['actual_critic_lr']} | {r['actual_alpha_lr']} | {r['ok']} |")
    jc.write_text_atomic(ROOT / "PRETRAIN_VALIDATION_REPORT.md", "\n".join(md) + "\n")
    jc.write_text_atomic(ROOT / "audit" / "PRETRAIN_VALIDATION_REPORT.md", "\n".join(md) + "\n")
    print(json.dumps({"all_pass": all_pass, "n_pass": result["n_pass"], "n_tests": len(tests)}, ensure_ascii=False))
    return 0 if all_pass else 1

if __name__ == "__main__":
    sys.exit(main())
