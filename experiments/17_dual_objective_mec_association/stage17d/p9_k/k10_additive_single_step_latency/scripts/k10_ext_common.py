#!/usr/bin/env python3
"""K10 extension DRL support (TD3 / PPO) with identical K10 reward/history rules.
K10PpoBuffer stores actual K10 training rows for on-policy PPO; K10Replay is reused
for TD3. Rewards are never modified or recomputed in the buffer."""
from __future__ import annotations
import math
import numpy as np
from k10_common import D_REF_MS, K10_ALPHA, K10_BETA, K10Replay, CONFIGS, next_state_has_feasible

def _expected_terminal_comp(config_name, beta, success):
    # K10 terminal compensation applies only when T>0; T==0 is checked separately as 0.
    return float(beta + K10_ALPHA * (1.0 if success else 0.0))

class K10PpoBuffer:
    """On-policy rollout buffer for PPO with K10 actual step rewards (gamma=1)."""
    def __init__(self, config_name="K10-A", alpha=K10_ALPHA, beta=K10_BETA, lambda_hist=None, d_ref=D_REF_MS):
        if config_name not in CONFIGS: raise ValueError(f"unknown K10 config {config_name}")
        c = CONFIGS[config_name]
        if lambda_hist is None: lambda_hist = c["lambda_hist"]
        if abs(float(alpha) - c["alpha"]) > 1e-12 or abs(float(beta) - c["beta"]) > 1e-12:
            raise ValueError(f"{config_name} requires alpha=0.1 beta=0.9")
        if abs(float(lambda_hist) - c["lambda_hist"]) > 1e-12:
            raise ValueError(f"{config_name} requires lambda_hist={c['lambda_hist']}")
        if abs(float(d_ref) - D_REF_MS) > 1e-12: raise ValueError("K10 requires d_ref=400 ms")
        self.config_name = config_name; self.alpha = float(alpha); self.beta = float(beta)
        self.lambda_hist = float(lambda_hist); self.d_ref = float(d_ref)
        self.rows_raw = []

    def __len__(self): return len(self.rows_raw)
    def clear(self): self.rows_raw = []

    def add(self, s, m, a, delay_ms, r_latency, terminal_comp, success_term, done,
            reward, logp, val, s2, m2, d_cum_ms=0.0, n_service=0, denominator=None):
        dm = float(delay_ms); rl = float(r_latency); tc = float(terminal_comp); rw = float(reward)
        done_b = bool(done); succ = bool(success_term); T = int(n_service)
        den = float(denominator) if denominator is not None else float(self.d_ref)
        if not all(math.isfinite(x) for x in (dm, rl, tc, rw, float(d_cum_ms), float(logp), float(val), den)):
            raise ValueError("non-finite K10 PPO row")
        if dm < 0: raise ValueError("negative delay_ms")
        if abs(rw - (rl + tc)) > 1e-8: raise ValueError(f"K10 PPO row reward != r_lat+comp: {rw} vs {rl+tc}")
        # K10 r_latency = -0.9*(c_t-c_{t-1}) where c_t=C_t/(N_t*B_i) is a running
        # average of per-service latency: it can DECREASE when a new service is faster
        # than the previous average, so positive step rewards are valid and telescope
        # exactly to -0.9*c_T. Do not reject positive r_latency here.
        if not done_b:
            if tc != 0.0 or succ: raise ValueError("K10 PPO nonterminal row has terminal fields")
        else:
            if succ and T <= 0: raise ValueError("K10 PPO success terminal with T=0")
            exp_tc = _expected_terminal_comp(self.config_name, self.beta, succ) if T > 0 else 0.0
            if abs(tc - exp_tc) > 1e-7:
                raise ValueError(f"K10 PPO terminal comp {tc} != expected {exp_tc} (T={T}, succ={succ})")
            if T <= 0 and (abs(rw) > 1e-12 or abs(tc) > 1e-12 or succ):
                raise ValueError("K10 PPO zero-service terminal must have reward=0, comp=0, success=False")
        self.rows_raw.append({
            "s": np.asarray(s, np.float32).copy(), "m": np.asarray(m, np.float32).copy(),
            "a": int(a), "reward": rw, "terminal": done_b, "success": bool(done_b and succ),
            "r_latency": rl, "terminal_comp": tc, "delay_ms": dm, "d_cum_ms": float(d_cum_ms),
            "n_service": T, "denominator": den,
            "logp": float(logp), "val": float(val),
            "s2": np.asarray(s2, np.float32).copy(), "m2": np.asarray(m2, np.float32).copy()})

    @property
    def rows(self):
        return [(d["s"], d["m"], d["a"], float(d["reward"]), bool(d["terminal"]), False,
                 float(d["logp"]), float(d["val"]), d["s2"], d["m2"]) for d in self.rows_raw]

    def state_dict(self):
        return {"config_name": self.config_name, "alpha": self.alpha, "beta": self.beta,
                "lambda_hist": self.lambda_hist, "d_ref": self.d_ref,
                "rows_raw": [{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
                             for d in self.rows_raw]}

    def load_state_dict(self, sd):
        if sd.get("config_name", self.config_name) != self.config_name:
            raise ValueError("K10 PPO buffer config_name mismatch")
        if abs(float(sd.get("alpha", self.alpha)) - self.alpha) > 1e-12 or abs(float(sd.get("beta", self.beta)) - self.beta) > 1e-12:
            raise ValueError("K10 PPO buffer alpha/beta mismatch")
        if abs(float(sd.get("lambda_hist", self.lambda_hist)) - self.lambda_hist) > 1e-12:
            raise ValueError("K10 PPO buffer lambda_hist mismatch")
        if abs(float(sd.get("d_ref", self.d_ref)) - self.d_ref) > 1e-12:
            raise ValueError("K10 PPO buffer d_ref mismatch")
        self.rows_raw = []
        for d in sd.get("rows_raw", []):
            q = {k: (np.asarray(v, np.float32).copy() if k in ("s", "m", "s2", "m2") else v) for k, v in d.items()}
            self.rows_raw.append(q)

    def audit(self):
        n = len(self.rows_raw)
        if n == 0:
            return {"n": 0, "size": 0, "max_abs_reward_identity_diff": 0.0, "nonterminal_comp_nonzero": 0,
                    "bad_terminal_comp": 0, "bad_zero_service_rows": 0, "positive_r_latency": 0,
                    "finite": True, "pass": True}
        rw = np.asarray([d["reward"] for d in self.rows_raw], float)
        rl = np.asarray([d["r_latency"] for d in self.rows_raw], float)
        tc = np.asarray([d["terminal_comp"] for d in self.rows_raw], float)
        done = np.asarray([1.0 if d["terminal"] else 0.0 for d in self.rows_raw], float)
        succ = np.asarray([1.0 if d["success"] else 0.0 for d in self.rows_raw], float)
        T = np.asarray([int(d["n_service"]) for d in self.rows_raw], np.int64)
        max_id = float(np.max(np.abs(rw - (rl + tc))))
        nonterm_tc = int(np.sum((done < 0.5) & ((tc != 0) | (succ > 0.5))))
        exp_tc = np.zeros(n, float)
        exp_tc[done > 0.5] = self.beta
        exp_tc[(done > 0.5) & (succ > 0.5)] = self.beta + self.alpha
        exp_tc[(done > 0.5) & (T <= 0)] = 0.0
        bad_tc = int(np.sum(np.abs(tc[done > 0.5] - exp_tc[done > 0.5]) > 1e-7)) if np.any(done > 0.5) else 0
        bad_zero = int(np.sum((T <= 0) & ((succ > 0.5) | (np.abs(rw) > 1e-9) | (np.abs(tc) > 1e-9))))
        pos = int(np.sum(rl > 1e-9))
        fin = bool(np.all(np.isfinite(rw)) and np.all(np.isfinite(rl)) and np.all(np.isfinite(tc)))
        ok = bool(max_id <= 1e-6 and nonterm_tc == 0 and bad_tc == 0 and bad_zero == 0 and fin)
        return {"n": n, "size": n, "max_abs_reward_identity_diff": max_id,
                "nonterminal_comp_nonzero": nonterm_tc, "bad_terminal_comp": bad_tc,
                "bad_zero_service_rows": bad_zero, "positive_r_latency": pos,
                "finite": fin, "pass": ok}

def buffer_add_transition_k10_ext(algo, s, m, a, delay_ms, r_latency, terminal_comp, success_term,
                                  terminal, s2, m2, reward, d_cum_ms, n_service, denominator,
                                  replay=None, ppo_buf=None, logp=None, val=None):
    if algo == "td3":
        if replay is None: raise ValueError("TD3 requires replay")
        replay.add_transition(s, m, a, s2, m2, terminal, delay_ms, r_latency, terminal_comp,
                              success_term, reward, d_cum_ms, n_service, denominator=denominator)
    elif algo == "ppo":
        if ppo_buf is None: raise ValueError("PPO requires ppo_buf")
        if logp is None or val is None: raise ValueError("PPO requires action logp and value")
        ppo_buf.add(s, m, a, delay_ms, r_latency, terminal_comp, success_term, terminal,
                    reward, logp, val, s2, m2, d_cum_ms=d_cum_ms, n_service=n_service,
                    denominator=denominator)
    else:
        raise ValueError(f"K10 extension supports only td3/ppo, got {algo}")

def run_episode_k10_ext(env, reward, algo, s, meta, percept, agent_fn, next_state_fn,
                        on_transition=None, replay=None, ppo_buf=None):
    """Same K10 episode loop as base trainer, extended to TD3 replay / PPO buffer."""
    ep_r = 0.0; r_lat_sum = 0.0; term_sum = 0.0; terminal_events = 0; term_nonzero_events = 0
    regret = []; mins = []; feas_counts = []; cov_counts = []
    buf_reward_sum = 0.0; n_transitions = 0; n_buffer_terminal = 0
    no_feasible_initial = False; no_feasible_after_action = False; no_feasible_events = 0
    per_step_latency_sum = 0.0; n_service_events = 0
    denom = float(reward.latency_denominator_ms)
    while True:
        fm = np.asarray(meta["feasible_mec_mask"]) > 0.5
        feas_counts.append(int(fm.sum())); cov_counts.append(int(np.asarray(meta["coverage_valid_mask"]).sum()))
        a, logp, val = agent_fn(s, meta)
        if a is None:
            t_before = int(env.completed_inference_count); d_before = float(env.cumulative_coll_latency_ms)
            env.step(None)
            new_d = float(env.cumulative_coll_latency_ms); n_svc = int(env.completed_inference_count)
            if n_svc != t_before: raise RuntimeError("env completed_inference_count changed on None step")
            r, rl, term, c_new = reward.step(new_d, n_svc, True, bool(env.success))
            ep_r += r; r_lat_sum += rl; term_sum += term; terminal_events += 1
            if term > 0: term_nonzero_events += 1
            d_step = max(new_d - d_before, 0.0); per_step_latency_sum += d_step
            if n_transitions == 0: no_feasible_initial = True
            else: no_feasible_after_action = True
            no_feasible_events += 1
            break
        lat = np.asarray(meta["candidate_service_latency_ms"], np.float64)
        if fm.any():
            mn = float(lat[fm].min()); mins.append(mn); regret.append(float(lat[a] - mn))
        env.prepare(percept)
        prev_d = float(env.cumulative_coll_latency_ms); prev_t = int(env.completed_inference_count)
        _, done_env, _ = env.step(a)
        new_d = float(env.cumulative_coll_latency_ms); new_t = int(env.completed_inference_count)
        if new_t != prev_t + 1:
            raise RuntimeError(f"valid MEC action did not increment completed_inference_count by 1: {prev_t}->{new_t}")
        d_step = max(new_d - prev_d, 0.0); per_step_latency_sum += d_step; n_service_events += 1
        r, rl, term, c_new = reward.step(new_d, new_t, bool(done_env), bool(env.success))
        ep_r += r; r_lat_sum += rl; term_sum += term
        if done_env:
            terminal_events += 1
            if term > 0: term_nonzero_events += 1
            success = bool(env.success); succ_term = 1 if success else 0
            s2 = np.zeros_like(s); m2 = np.zeros(10, np.float32)
            buffer_add_transition_k10_ext(algo, s, meta["feasible_mec_mask"], a, d_step, rl, term,
                                           succ_term, True, s2, m2, r, new_d, new_t, denom,
                                           replay=replay, ppo_buf=ppo_buf, logp=logp, val=val)
            buf_reward_sum += r; n_transitions += 1; n_buffer_terminal += 1
            if on_transition is not None: on_transition()
            break
        env.clear_cache(); percept2 = env.perceive(); s2, meta2 = next_state_fn(env, percept2)
        if not next_state_has_feasible(meta2):
            prev_d2 = float(env.cumulative_coll_latency_ms); prev_t2 = int(env.completed_inference_count)
            env.step(None)
            new_d2 = float(env.cumulative_coll_latency_ms); n2 = int(env.completed_inference_count)
            if n2 != prev_t2: raise RuntimeError("env completed_inference_count changed on no-feasible None step")
            r2, rl2, term2, c2 = reward.step(new_d2, n2, True, bool(env.success))
            ep_r += r2; r_lat_sum += rl2; term_sum += term2; terminal_events += 1
            if term2 > 0: term_nonzero_events += 1
            d_step2 = max(new_d2 - prev_d2, 0.0); per_step_latency_sum += d_step2
            success = bool(env.success); succ_term = 1 if success else 0
            r_trans = r + r2; rl_trans = rl + rl2; term_trans = term + term2
            s2_t = np.zeros_like(s); m2_t = np.zeros(10, np.float32)
            buffer_add_transition_k10_ext(algo, s, meta["feasible_mec_mask"], a, d_step + d_step2,
                                           rl_trans, term_trans, succ_term, True, s2_t, m2_t,
                                           r_trans, new_d2, n2, denom, replay=replay, ppo_buf=ppo_buf,
                                           logp=logp, val=val)
            buf_reward_sum += r_trans; n_transitions += 1; n_buffer_terminal += 1
            no_feasible_after_action = True; no_feasible_events += 1
            if on_transition is not None: on_transition()
            break
        buffer_add_transition_k10_ext(algo, s, meta["feasible_mec_mask"], a, d_step, rl, 0.0, 0,
                                       False, s2, meta2["feasible_mec_mask"], r, new_d, new_t, denom,
                                       replay=replay, ppo_buf=ppo_buf, logp=logp, val=val)
        buf_reward_sum += r; n_transitions += 1
        if on_transition is not None: on_transition()
        s, meta, percept = s2, meta2, percept2
    return {"ep_r": float(ep_r), "r_lat_sum": float(r_lat_sum), "terminal_reward_sum": float(term_sum),
            "terminal_events": int(terminal_events), "terminal_nonzero_events": int(term_nonzero_events),
            "per_step_latency_sum": float(per_step_latency_sum), "n_service_events": int(n_service_events),
            "regret": regret, "mins": mins, "feas_counts": feas_counts, "cov_counts": cov_counts,
            "buffered_reward_sum": float(buf_reward_sum), "n_transitions": int(n_transitions),
            "n_buffer_terminal": int(n_buffer_terminal), "no_feasible_initial": bool(no_feasible_initial),
            "no_feasible_after_action": bool(no_feasible_after_action),
            "no_feasible_events": int(no_feasible_events)}
