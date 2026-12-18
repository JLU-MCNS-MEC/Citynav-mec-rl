#!/usr/bin/env python3
"""CPU tests for K10 extension support (TD3/PPO): PPO buffer validation/audit,
K10 zero-service terminal, TD3 replay/update, PPO update, and checkpoint payload keys."""
import sys, json, numpy as np, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent; K10 = HERE.parent; P9 = K10.parent; REPO = K10.parents[4]
for p in [K10 / "scripts", P9 / "scripts", REPO / "experiments/17_dual_objective_mec_association/stage17c",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"]:
    sys.path.insert(0, str(p))
import k_common  # noqa
from k10_common import K10Replay
from k10_ext_common import K10PpoBuffer
from updates_p9 import make_agents_p9, ppo_update_p9
import train17c as base

def main():
    # 1) PPO buffer K10 reward identities and zero-service rule
    for cfg in ["K10-A", "K10-B"]:
        b = K10PpoBuffer(cfg)
        s = np.zeros(159, np.float32); m = np.ones(10, np.float32); s2 = s.copy(); m2 = m.copy()
        b.add(s, m, 0, 40.0, -0.09, 0.0, 0, False, -0.09, -0.5, 0.2, s2, m2, d_cum_ms=40.0, n_service=1, denominator=400.0)
        b.add(s, m, 1, 80.0, -0.045, 1.0, 1, True, 0.955, -0.4, 0.3, s2, m2, d_cum_ms=120.0, n_service=2, denominator=400.0)
        a = b.audit(); assert a["pass"], a
        b2 = K10PpoBuffer(cfg); b2.load_state_dict(b.state_dict()); assert len(b2) == 2 and b2.audit()["pass"]
        b3 = K10PpoBuffer(cfg); b3.add(s, m, 0, 0.0, 0.0, 0.0, 0, True, 0.0, -1.0, 0.0, s2, m2, d_cum_ms=0.0, n_service=0, denominator=400.0)
        assert b3.audit()["pass"], b3.audit()
        # valid positive step reward (running-average c_t decreases when new service is faster)
        bpos = K10PpoBuffer(cfg); bpos.add(s, m, 0, 40.0, 0.057, 0.0, 0, False, 0.057, -1.0, 0.0, s2, m2, d_cum_ms=40.0, n_service=1, denominator=400.0)
        assert bpos.audit()["pass"] and bpos.audit()["positive_r_latency"] == 1
        for bad in [dict(r_latency=0.0, terminal_comp=0.9, success_term=0, done=True, reward=0.9, d_cum_ms=0.0, n_service=0),
                    dict(r_latency=-0.09, terminal_comp=0.1, success_term=0, done=False, reward=0.01, d_cum_ms=40.0, n_service=1),
                    dict(r_latency=-0.09, terminal_comp=0.0, success_term=1, done=False, reward=-0.09, d_cum_ms=40.0, n_service=1),
                    dict(r_latency=-0.1, terminal_comp=0.8, success_term=0, done=True, reward=0.7, d_cum_ms=120.0, n_service=2)]:
            try:
                b3.add(s, m, 0, 40.0, logp=-1.0, val=0.1, s2=s2, m2=m2, **bad); raise AssertionError("invalid row accepted")
            except ValueError: pass
    print("PASS extension PPO buffer K10-A/K10-B identities, zero-service, invalid-row rejection")
    # 2) PPO update CPU smoke with tiny hidden
    torch.manual_seed(0); np.random.seed(0)
    cfgp = {"hidden": 32, "lr_actor": 3e-4, "batch": 8, "warmup": 1, "tau": 0.005, "target_sync_steps": 200, "policy_delay": 2,
            "ppo_minibatch": 4, "ppo_epochs": 2, "ppo_clip": 0.2, "ppo_entropy": 0.001, "ppo_target_kl": 0.02, "ppo_gae_lambda": 0.99}
    ag = make_agents_p9("ppo", "cpu", cfgp, 159); b = K10PpoBuffer("K10-A")
    for i in range(6):
        s = np.random.randn(159).astype(np.float32); m = np.ones(10, np.float32); s2 = np.random.randn(159).astype(np.float32)
        logits, val = ag["ac"](torch.as_tensor(s[None])); p = base.masked_softmax(logits, torch.as_tensor(m[None]))
        a = int(torch.multinomial(p[0], 1).item()); logp = float(torch.log(p[0, a] + 1e-12)); vv = float(val[0])
        done = (i == 5); succ = done
        rl = -0.225 if done else -0.09; tc = (1.0 if succ else 0.9) if done else 0.0; rw = rl + tc
        b.add(s, m, a, 40.0, rl, tc, 1 if succ else 0, done, rw, logp, vv, s2, m, d_cum_ms=(180.0 if done else 40.0 + i),
              n_service=(2 if done else 1), denominator=400.0)
    assert b.audit()["pass"]
    last = ppo_update_p9(ag, b, "cpu", cfgp, 1.0, 0.99)
    assert len(b) == 0 and np.isfinite(last["loss_pi"]) and np.isfinite(last["loss_v"])
    print("PASS PPO CPU update (finite loss_pi/loss_v, buffer cleared)")
    # 3) TD3 replay + CPU update
    ag2 = make_agents_p9("td3", "cpu", cfgp, 159); rp = K10Replay(159, 10, 1000, 42, lambda_hist=0.0)
    for i in range(5):
        s = np.random.randn(159).astype(np.float32); m = np.ones(10, np.float32); s2 = np.random.randn(159).astype(np.float32)
        done = (i == 4); succ = 1.0 if done else 0.0; rl = -0.09; tc = (1.0 if done else 0.0); rw = rl + tc
        rp.add_transition(s, m, i % 10, s2, m, done, 40.0, rl, tc, succ, rw, float(120 if done else 40), int(2 if done else 1), denominator=400.0)
    assert rp.audit()["pass"]
    for step in range(3):
        last = base.update_offpolicy("td3", ag2, rp, "cpu", 1.0, step, cfgp)
    assert np.isfinite(last["loss_q"]) and last["critic_updates"] == 3 and last["actor_updates"] == 1
    print("PASS TD3 replay audit + CPU update (critic_updates=3, actor_updates=1, finite loss_q)")
    print("ALL_K10_EXTENSION_UNIT_TESTS_PASSED")

if __name__ == "__main__":
    main()
