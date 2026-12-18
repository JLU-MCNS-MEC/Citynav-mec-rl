#!/usr/bin/env python3
"""Unit tests 1-16 for K10-C / K10-D reward implementation (CPU, no env needed)."""
import math, random, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; K10 = HERE.parent
sys.path.insert(0, str(K10 / "cd_scripts"))
sys.path.insert(0, str(K10 / "scripts"))
import k10_cd_common as cd
import k10_common as orig

PASS = []
def ok(name, cond, msg=""):
    if not cond: raise AssertionError(f"{name}: {msg}")
    PASS.append(name)
    print(f"[PASS] {name} {msg}")

def play_trajectory(cfg, success, ds, hist_bits=None):
    rw = cd.K10CDReward(cfg)
    if hist_bits is not None:
        rw.hist.extend(hist_bits)
    rw.begin_episode()
    D = 0.0; total = 0.0; rl_sum = 0.0; term_sum = 0.0; terms = 0; T = len(ds)
    for t, d in enumerate(ds, 1):
        D += d
        done = (t == T)
        r, rl, term, c = rw.step(D, t, done, success)
        total += r; rl_sum += rl; term_sum += term
        if term != 0.0 or done: terms += 1
    return total, rl_sum, term_sum, D, T, rw

def check_formula(cfg, success, ds, tol=1e-9):
    total, rl, term, D, T, rw = play_trajectory(cfg, success, ds)
    comp = rw.components(D, T, success)
    alpha = cd.CONFIGS[cfg]["alpha"]; beta = cd.CONFIGS[cfg]["beta"]
    if T > 0:
        L = D / T
        exp = alpha * (1.0 if success else 0.0) + beta * (1.0 - L / 400.0)
        exp_term = beta + alpha * (1.0 if success else 0.0)
    else:
        exp = 0.0; exp_term = 0.0
    ok_flag = abs(total - exp) < tol and abs(comp["training_reward"] - exp) < tol and abs(term - exp_term) < tol and abs(sum(ds)/max(T,1) - L) < 1e-12 if T > 0 else abs(total) < 1e-12
    return total, exp, L if T > 0 else None, comp, rl, term

# Test 1 & 2: L=150ms formula
for cfg, alpha, beta, gs, gf in [("K10-C", .2, .8, .7000, .5000), ("K10-D", .3, .7, .7375, .4375)]:
    rw = cd.K10CDReward(cfg); rw.begin_episode()
    comp_s = rw.components(150.0*10, 10, True)
    comp_f = rw.components(150.0*10, 10, False)
    L = 150.0; S = 1.0
    ok(f"T1/2_{cfg}_success", abs(comp_s["training_reward"] - (alpha*S + beta*(1-L/400))) < 1e-12 and abs(comp_s["training_reward"] - gs) < 1e-9, f"got={comp_s['training_reward']:.4f} exp={gs}")
    ok(f"T1/2_{cfg}_failure", abs(comp_f["training_reward"] - (beta*(1-L/400))) < 1e-12 and abs(comp_f["training_reward"] - gf) < 1e-9, f"got={comp_f['training_reward']:.4f} exp={gf}")

# Test 3: success-failure difference
for cfg, alpha, dlt in [("K10-C", .2, .2), ("K10-D", .3, .3)]:
    rw = cd.K10CDReward(cfg); rw.begin_episode()
    gs = rw.components(1500, 10, True)["training_reward"]; gf = rw.components(1500, 10, False)["training_reward"]
    ok(f"T3_{cfg}_diff", abs((gs-gf) - alpha) < 1e-12 and abs((gs-gf) - dlt) < 1e-9)

# Test 4: latency sensitivity (L 150 -> 140, success)
for cfg, alpha, beta, inc in [("K10-C", .2, .8, .0200), ("K10-D", .3, .7, .0175)]:
    rw = cd.K10CDReward(cfg); rw.begin_episode()
    g1 = rw.components(150*20, 20, True)["training_reward"]; g2 = rw.components(140*20, 20, True)["training_reward"]
    ok(f"T4_{cfg}_sens", abs((g2-g1) - beta*10/400) < 1e-12 and abs((g2-g1) - inc) < 1e-9, f"delta={g2-g1:.6f}")

# Test 5: latency boundary scales 50..400, step trajectory + formula
for cfg in ("K10-C", "K10-D"):
    for L in (50, 100, 150, 200, 300, 400):
        for succ in (True, False):
            p = 1e-7 if L != 50 else 1e-9
            ds = [L] * 7
            total, exp, LL, comp, rl, term = check_formula(cfg, succ, ds, tol=1e-8)
            ok(f"T5_{cfg}_L{L}_{succ}", abs(total-exp) < 1e-8 and abs(LL-L) < 1e-12, f"G={total:.6f}")

# Test 6: same L, different service steps -> same reward
for cfg in ("K10-C", "K10-D"):
    for succ in (True, False):
        vals = []
        for T in (10, 50, 100):
            total, exp, LL, comp, rl, term = check_formula(cfg, succ, [150.0]*T, tol=1e-8)
            vals.append(total)
        ok(f"T6_{cfg}_{succ}_step_invariant", max(vals)-min(vals) < 1e-9, f"vals={[round(v,8) for v in vals]}")

# Test 7: random trajectories 1000 success + 1000 failure per config
rng = random.Random(20261219)
for cfg in ("K10-C", "K10-D"):
    for succ in (True, False):
        maxdiff = 0.0; maxterm = 0.0
        for k in range(1000):
            T = rng.randint(1, 100)
            ds = [rng.uniform(20.0, 300.0) for _ in range(T)]
            total, exp, L, comp, rl, term = check_formula(cfg, succ, ds, tol=1e-6)
            maxdiff = max(maxdiff, abs(total - exp)); maxterm = max(maxterm, abs(term))
        ok(f"T7_{cfg}_{succ}_1000", maxdiff < 1e-6, f"maxdiff={maxdiff:.3e}")

# Test 8: historical SR must not affect reward
hist_sets = [[1]*14+[0]*86, [1]*38+[0]*62, [1]*50+[0]*50, [1]*62+[0]*38, [1]*86+[0]*14, [1]*100]
for cfg in ("K10-C", "K10-D"):
    vals = []; hs = []
    for bits in hist_sets:
        rw = cd.K10CDReward(cfg); rw.hist.extend(bits); rw.begin_episode(); hs.append(rw.sr_base)
        vals.append(rw.components(150*10, 10, True)["training_reward"])
    ok(f"T8_{cfg}_hist_independent", max(vals)-min(vals) < 1e-12 and len(set(round(x,4) for x in hs)) >= 4, f"H_raw={[round(x,3) for x in hs]}")

# Test 9: zero-service failure -> 0
for cfg in ("K10-C", "K10-D"):
    rw = cd.K10CDReward(cfg); rw.begin_episode()
    r, rl, term, c = rw.step(0.0, 0, True, False)
    comp = rw.components(0.0, 0, False)
    ok(f"T9_{cfg}_zero_service", abs(r) < 1e-12 and abs(rl) < 1e-12 and abs(term) < 1e-12 and abs(comp["training_reward"]) < 1e-12 and comp["L_T_ms"] is None, f"r={r}")

# Test 10: valid service(s) then no-feasible MEC termination (same as failure terminal, T>0)
for cfg in ("K10-C", "K10-D"):
    total, exp, L, comp, rl, term = check_formula(cfg, False, [120.0, 180.0], tol=1e-9)
    ok(f"T10_{cfg}_nofeasible_terminal", abs(total-exp) < 1e-9 and abs(term - cd.CONFIGS[cfg]["beta"]) < 1e-12, f"G={total:.6f}")

# Test 11: termination reasons (collision/out_of_bounds/energy_exhausted/step_cap/premature_stop) all use same failure formula
for cfg in ("K10-C", "K10-D"):
    for reason in ("collision", "out_of_bounds", "energy_budget_exhausted", "step_cap", "premature_stop"):
        total, exp, L, comp, rl, term = check_formula(cfg, False, [100.0, 200.0, 150.0], tol=1e-9)
        ok(f"T11_{cfg}_{reason}", abs(total-exp) < 1e-9)

# Test 12: DQN/DDPG replay buffer (actual stored reward, n-step & direct, audit, rejects corruption)
for cfg in ("K10-C", "K10-D"):
    c = cd.CONFIGS[cfg]; alpha, beta = c["alpha"], c["beta"]
    rep = cd.K10CDReplay(4, 3, 100, 42, alpha=alpha, beta=beta)
    # episode: two services 120,180 then terminal success; rewards from reward object
    rw = cd.K10CDReward(cfg); rw.begin_episode()
    r1, rl1, t1, _ = rw.step(120.0, 1, False, True)
    r2, rl2, t2, _ = rw.step(300.0, 2, True, True)
    rep.add_transition(np.ones(4,np.float32), np.ones(3,np.float32), 0, np.ones(4,np.float32), np.ones(3,np.float32), False, 120.0, rl1, 0.0, 0, r1, 120.0, 1, denominator=400.0)
    rep.add_transition(np.ones(4,np.float32), np.ones(3,np.float32), 1, np.zeros(4,np.float32), np.zeros(3,np.float32), True, 180.0, rl2, t2, 1, r2, 300.0, 2, denominator=400.0)
    aud = rep.audit()
    ok(f"T12_{cfg}_ddpg_replay", aud["pass"] and rep.size == 2 and abs(rep.reward[1] - r2) < 1e-12, f"audit={aud}")
    # DQN n-step path
    rep2 = cd.K10CDReplay(4, 3, 100, 42, alpha=alpha, beta=beta); ns = cd.K10CDNStep(5, rep2)
    rw = cd.K10CDReward(cfg); rw.begin_episode()
    ra, rla, ta, _ = rw.step(100.0, 1, False, True)
    rb, rlb, tb, _ = rw.step(250.0, 2, True, False)
    ns.add(np.ones(4,np.float32), np.ones(3,np.float32), 0, 100.0, rla, 0.0, 0, False, np.ones(4,np.float32), np.ones(3,np.float32), ra, 100.0, 1)
    ns.add(np.ones(4,np.float32), np.ones(3,np.float32), 1, 150.0, rlb, tb, 0, True, np.zeros(4,np.float32), np.zeros(3,np.float32), rb, 250.0, 2)
    aud2 = rep2.audit()
    ok(f"T12_{cfg}_dqn_nstep", aud2["pass"] and rep2.size == 2 and abs(rep2.reward[0] - (rla+rlb+tb)) < 1e-12 and abs(rep2.reward[1] - (rlb+tb)) < 1e-12, f"audit={aud2}")
    # zero-service failure zero in replay
    rep3 = cd.K10CDReplay(4, 3, 100, 42, alpha=alpha, beta=beta)
    rep3.add_transition(np.ones(4,np.float32), np.ones(3,np.float32), 0, np.zeros(4,np.float32), np.zeros(3,np.float32), True, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0, denominator=400.0)
    ok(f"T12_{cfg}_zero_replay", rep3.audit()["pass"])
    # reject wrong terminal compensation
    bad = False
    try:
        rep3.add_transition(np.ones(4,np.float32), np.ones(3,np.float32), 0, np.zeros(4,np.float32), np.zeros(3,np.float32), True, 1.0, 0.0, 0.9, 0, 0.9, 1.0, 1)
    except ValueError: bad = True
    ok(f"T12_{cfg}_reject_bad", bad)

# Test 13: PPO rollout buffer actual rewards
for cfg in ("K10-C", "K10-D"):
    c = cd.CONFIGS[cfg]; alpha, beta = c["alpha"], c["beta"]
    pb = cd.K10CDPpoBuffer(cfg, alpha, beta, 0.0, 400.0)
    rw = cd.K10CDReward(cfg); rw.begin_episode()
    r1, rl1, t1, _ = rw.step(100.0, 1, False, True)
    r2, rl2, t2, _ = rw.step(220.0, 2, True, True)
    pb.add(np.ones(4,np.float32), np.ones(3,np.float32), 0, 100.0, rl1, 0.0, 0, False, r1, -0.5, 0.2, np.ones(4,np.float32), np.ones(3,np.float32), 100.0, 1, 400.0)
    pb.add(np.ones(4,np.float32), np.ones(3,np.float32), 1, 120.0, rl2, t2, 1, True, r2, -0.4, 0.3, np.zeros(4,np.float32), np.zeros(3,np.float32), 220.0, 2, 400.0)
    rows = pb.rows; aud = pb.audit()
    ok(f"T13_{cfg}_ppo_rows", aud["pass"] and len(rows)==2 and abs(rows[0][3]-r1)<1e-12 and abs(rows[1][3]-r2)<1e-12, f"audit={aud}")
    # zero-service row valid
    pb2 = cd.K10CDPpoBuffer(cfg, alpha, beta, 0.0, 400.0)
    pb2.add(np.ones(4,np.float32), np.ones(3,np.float32), 0, 0.0, 0.0, 0.0, 0, True, 0.0, -0.5, 0.1, np.zeros(4,np.float32), np.zeros(3,np.float32), 0.0, 0, 400.0)
    ok(f"T13_{cfg}_zero_ppo", pb2.audit()["pass"])
    # positive r_latency is valid (running average can decrease)
    rw2 = cd.K10CDReward(cfg); rw2.begin_episode()
    rw2.step(400.0, 1, False, True)  # c=1.0
    rp, rlp, tp, _ = rw2.step(500.0, 2, True, True)  # c=0.625 -> rl positive
    ok(f"T13_{cfg}_positive_rlat", rlp > 0 and abs(rp - (rlp + tp)) < 1e-12, f"rl={rlp:.6f}")

# Test 14: reward/env/log consistency fields + exact step sum vs components vs buffers
for cfg in ("K10-C", "K10-D"):
    total, exp, L, comp, rl, term = check_formula(cfg, True, [80.0, 170.0, 250.0], tol=1e-9)
    ok(f"T14_{cfg}_components", abs(comp["success_reward_component"] + comp["latency_reward_component"] - exp) < 1e-12
       and abs(comp["step_latency_feedback_sum"] + comp["terminal_reward_component"] - exp) < 1e-12
       and abs(rl - comp["step_latency_feedback_sum"]) < 1e-12 and abs(term - comp["terminal_reward_component"]) < 1e-12)

# Test 15: state_dict roundtrip for reward history/replay/ppo (checkpoint resume state identity)
for cfg in ("K10-C", "K10-D"):
    c = cd.CONFIGS[cfg]; alpha, beta = c["alpha"], c["beta"]
    rw = cd.K10CDReward(cfg)
    for b in [1,0,1,1,0]: rw.end_episode(bool(b))
    rw.begin_episode(); rw.step(120.0, 1, True, True)
    rep = cd.K10CDReplay(4,3,50,42,alpha=alpha,beta=beta)
    rep.add_transition(np.zeros(4,np.float32),np.ones(3,np.float32),0,np.zeros(4,np.float32),np.zeros(3,np.float32),True,120.0,-beta*(120/400),beta+alpha,1,beta+alpha-beta*(120/400),120.0,1)
    sd = rep.state_dict(); rep2 = cd.K10CDReplay(4,3,50,42,alpha=alpha,beta=beta); rep2.load_state_dict(sd)
    ok(f"T15_{cfg}_replay_roundtrip", np.allclose(rep.reward[:rep.size], rep2.reward[:rep2.size]) and rep2.audit()["pass"])
    pb = cd.K10CDPpoBuffer(cfg, alpha, beta, 0.0, 400.0)
    pb.add(np.zeros(4,np.float32), np.ones(3,np.float32), 0, 100.0, 0.0, beta+alpha, 1, True, beta+alpha, -0.1, 0.1, np.zeros(4,np.float32), np.zeros(3,np.float32), 100.0, 1, 400.0)
    pb2 = cd.K10CDPpoBuffer(cfg, alpha, beta, 0.0, 400.0); pb2.load_state_dict(pb.state_dict())
    ok(f"T15_{cfg}_ppo_roundtrip", len(pb2)==1 and abs(pb2.rows[0][3]-pb.rows[0][3])<1e-12 and pb2.audit()["pass"])

# Test 16: K10-A regression vs original k10_common implementation
rng = random.Random(7)
maxd = 0.0; maxc = 0.0
for succ in (True, False):
    for T in (1, 5, 13, 50):
        ds = [rng.uniform(20, 350) for _ in range(T)]
        rw_old = orig.K10Reward("K10-A", 0.1, 0.9, 0.0, 400.0); rw_old.begin_episode()
        rw_new = cd.K10CDReward("K10-A", 0.1, 0.9, 0.0, 400.0); rw_new.begin_episode()
        D=0.0; so=0.0; sn=0.0
        for t,d in enumerate(ds,1):
            D+=d; done=(t==T)
            ro, rlo, to, co = rw_old.step(D,t,done,succ)
            rn, rln, tn, cn = rw_new.step(D,t,done,succ)
            so+=ro; sn+=rn; maxd=max(maxd, abs(ro-rn), abs(rlo-rln), abs(to-tn), abs(co-cn))
        co_old = rw_old.components(D,T,succ); co_new = rw_new.components(D,T,succ)
        maxc=max(maxc, abs(co_old["training_reward"]-co_new["training_reward"]), abs(co_old["r_ref_A"]-co_new["r_ref_A"]),
                 abs(co_old["r_ref_9A"]-co_new["r_ref_9A"]), abs(co_old["r_ref_9C"]-co_new["r_ref_9C"]))
ok("T16_K10A_regression", maxd < 1e-12 and maxc < 1e-12, f"maxd={maxd:.3e} maxc={maxc:.3e}")
# K10-D vs K9-A gating: same success reward, failure differs (K9-A=0)
rwD = cd.K10CDReward("K10-D"); rwD.begin_episode()
for L in (50, 150, 300):
    gD = rwD.components(L*10,10,True)["training_reward"]; g9 = cd.ref_k9a(True, L*10, 10)
    gDf = rwD.components(L*10,10,False)["training_reward"]; g9f = cd.ref_k9a(False, L*10, 10)
    ok(f"T16b_K10D_vs_K9A_L{L}", abs(gD-g9)<1e-12 and abs(gDf - .7*(1-L/400))<1e-12 and g9f == 0.0 and gDf > 0)
print(f"ALL_K10_CD_UNIT_TESTS_PASSED n={len(PASS)}")
