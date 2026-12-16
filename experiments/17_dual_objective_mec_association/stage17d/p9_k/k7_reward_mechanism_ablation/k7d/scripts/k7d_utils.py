#!/usr/bin/env python3
"""K7-D reward and transition/buffer handling (with no-feasible-MEC fix)."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K7ROOT = HERE.parents[1]
K7SCRIPTS = K7ROOT / "scripts"
if str(K7SCRIPTS) not in sys.path:
    sys.path.insert(0, str(K7SCRIPTS))
from rewards_k7 import FixedScaleReward  # noqa: E402


class K7DReward(FixedScaleReward):
    """K7-D: G = 0.3*S + 0.7*(1 - D/80000); fixed denominator (no SR)."""
    name = "K7-D"

    def components(self, d_total, success):
        d = float(d_total)
        s = 1.0 if success else 0.0
        delay_sub = self.b * (1.0 - d / self.d_upper)
        actual = self.a * s + delay_sub
        return {
            "actual_reward": float(actual),
            "success_sub_reward": float(self.a * s),
            "delay_sub_reward": float(delay_sub),
            "delay_budget_reward": float(delay_sub),  # K7-D has no SR denominator
            "terminal_reward_expected": float(self.b + self.a * s),
            "reference_reward": float(actual),
            "reward_reference": float(actual),
            "episode_return": float(actual),
        }


def next_state_has_feasible(meta) -> bool:
    return bool(np.any(np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5))


def buffer_add_transition(algo, s, mask, a, r, done, s2, m2, success,
                          logp, val, mu_val, nstep=None, replay=None,
                          ppo_buf=None):
    """Add one real transition to the algorithm's learning buffer."""
    if algo == "dqn":
        nstep.add(s, mask, a, r, bool(done), s2, m2, bool(success))
    elif algo == "ppo":
        succ = 1.0 if success else 0.0
        r_buf = r + (mu_val * (succ - 0.5) if done else 0.0)
        ppo_buf.add(s, mask, a, r_buf, bool(done), False, logp, val, s2, m2)
    elif algo in ("sac", "td3", "ddpg"):
        replay.add_k(s, mask, a, r, s2, m2,
                     1.0 if done else 0.0, 1.0 if success else 0.0)
    else:
        raise ValueError(f"unknown algorithm {algo}")


def run_episode(env, reward, algo, s, meta, percept, agent_fn,
                next_state_fn, on_transition=None, nstep=None, replay=None,
                ppo_buf=None, mu_val=0.0):
    """Execute one episode with correct terminal reward/buffer accounting.

    Fix: if a valid MEC action is executed and the resulting next state has no
    feasible MEC, terminate the task immediately, merge the terminal reward
    into that last real valid transition (single done=True row), and flush
    n-step/PPO boundaries correctly.  If the initial state has no feasible MEC,
    record the termination and full reward without fabricating any action.
    """
    ep_r = r_lat_sum = r_sr_sum = terminal_sum = 0.0
    regret, mins, feas_counts, cov_counts = [], [], [], []
    buf_reward_sum = 0.0
    n_transitions = 0
    n_buffer_terminal = 0
    no_feasible_initial = False
    no_feasible_after_action = False
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        feas_counts.append(int(fm.sum()))
        cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        a, logp, val = agent_fn(s, meta)
        if a is None:
            # No feasible MEC at the current decision state.
            env.step(None)
            r, rl, rs, term = reward.step(
                env.cumulative_coll_latency_ms, True, env.success)
            ep_r += r; r_lat_sum += rl; r_sr_sum += rs; terminal_sum += term
            if n_transitions == 0:
                no_feasible_initial = True
            else:
                no_feasible_after_action = True
            break
        lat = np.asarray(meta["candidate_service_latency_ms"], np.float64)
        mask = np.asarray(meta["feasible_mec_mask"]) > 0.5
        if mask.any():
            mn = float(lat[mask].min())
            mins.append(mn)
            regret.append(float(lat[a] - mn))
        env.prepare(percept)
        _, done_env, info = env.step(a)
        r, rl, rs, term = reward.step(
            env.cumulative_coll_latency_ms, done_env, env.success)
        ep_r += r; r_lat_sum += rl; r_sr_sum += rs; terminal_sum += term
        if done_env:
            s2 = np.zeros_like(s)
            m2 = np.zeros(10, np.float32)
            success = bool(env.success)
            buffer_add_transition(algo, s, meta["feasible_mec_mask"], a, r,
                                  True, s2, m2, success, logp, val, mu_val,
                                  nstep=nstep, replay=replay, ppo_buf=ppo_buf)
            buf_reward_sum += r; n_transitions += 1; n_buffer_terminal += 1
            if on_transition is not None:
                on_transition()
            break
        # Not terminated yet: build next state and check feasibility there.
        env.clear_cache()
        percept2 = env.perceive()
        s2, meta2 = next_state_fn(env, percept2)
        if not next_state_has_feasible(meta2):
            # Valid action led to a state with no feasible MEC. Terminate now
            # and merge the terminal reward into this last real transition.
            env.step(None)
            r2, rl2, rs2, term2 = reward.step(
                env.cumulative_coll_latency_ms, True, env.success)
            ep_r += r2; r_lat_sum += rl2; r_sr_sum += rs2; terminal_sum += term2
            r_trans = r + r2
            s2_t = np.zeros_like(s)
            m2_t = np.zeros(10, np.float32)
            buffer_add_transition(algo, s, meta["feasible_mec_mask"], a,
                                  r_trans, True, s2_t, m2_t, False, logp, val,
                                  mu_val, nstep=nstep, replay=replay,
                                  ppo_buf=ppo_buf)
            buf_reward_sum += r_trans; n_transitions += 1
            n_buffer_terminal += 1
            no_feasible_after_action = True
            if on_transition is not None:
                on_transition()
            break
        # Normal nonterminal transition.
        buffer_add_transition(algo, s, meta["feasible_mec_mask"], a, r,
                              False, s2, meta2["feasible_mec_mask"], False,
                              logp, val, mu_val, nstep=nstep, replay=replay,
                              ppo_buf=ppo_buf)
        buf_reward_sum += r; n_transitions += 1
        if on_transition is not None:
            on_transition()
        s, meta, percept = s2, meta2, percept2
    return {
        "ep_r": float(ep_r), "r_lat_sum": float(r_lat_sum),
        "r_sr_sum": float(r_sr_sum), "terminal_sum": float(terminal_sum),
        "regret": regret, "mins": mins,
        "feas_counts": feas_counts, "cov_counts": cov_counts,
        "buffered_reward_sum": float(buf_reward_sum),
        "n_transitions": int(n_transitions),
        "n_buffer_terminal": int(n_buffer_terminal),
        "no_feasible_initial": bool(no_feasible_initial),
        "no_feasible_after_action": bool(no_feasible_after_action),
    }
