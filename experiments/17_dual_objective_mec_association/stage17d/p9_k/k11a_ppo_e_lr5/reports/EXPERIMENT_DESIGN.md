# K11-A-PPO-E-LR5 — Experiment Design & Pre-Launch Mechanism Audit

## 1. Background and motivation

Historical Original K11-A PPO Val-Seen: AvgReward 0.6891, SR 54.24%, L_success 116.76 ms, C_success 5883.61 ms, SLE 0.3999. PPO-A/B/C improved latency/reward partly but did not simultaneously improve SR and SLE; PPO-D1/D3, 3-layer, fixed-LR variants also did not clearly beat Original PPO (read-only historical reports verified).

Historical PPO Diagnostic verified same-expert problems at ep6000 deterministic Dev-300:
- decision steps with >=2 feasible same-expert nodes: **19631**
- lowest-latency same-expert node hit rate: **86.99%**; non-lowest ratio: **13.01%**
- same-expert latency regret mean **5.533 ms**, P50 0, P90 12.044 ms, P95 **50.654 ms**.
- PPO-SEML Dev-300 paired recheck from `k11a_ppo_diagnostic/data/seml_analysis_summary.json`:
  - baseline SR 55.333%, AvgReward 0.690669, L_success 114.507 ms, SLE 0.410772
  - PPO-SEML SR 55.333%, AvgReward 0.704632, L_success 109.660 ms, SLE 0.416807
  - delta AvgReward **+0.013963**, L_success **-4.847 ms**, SLE **+0.006035** (SR unchanged).
This motivates PPO-E: integrate physical dominance between same-expert nodes into the training action mask rather than post-hoc correction, and two 5e-4 LR controls to test optimization speed/convergence.

## 2. Three groups (fresh Ep0 seed42 -> 6000 ep each)

| Group | Task name | Network | LR | Mask mechanism |
|---|---|---|---|---|
| PPO-E | `K11-A-PPO-E` | ActorCritic17 [256,256] | 3e-4 -> 1e-4 linear over 4000, then 1e-4 | Physical dominance mask |
| PPO-LR5-Decay | `K11-A-PPO-LR5-Decay` | ActorCritic17 [256,256] | 5e-4 -> 1e-4 linear over 4000, then 1e-4 | none (original PPO) |
| PPO-LR5-Fixed | `K11-A-PPO-LR5-Fixed` | ActorCritic17 [256,256] | fixed 5e-4 all 6000 | none (original PPO) |

LR update timing matches original PPO exactly: for episode ep, `frac=min((ep-1)/(4000-1),1.0)`, decay `lr = lo + (hi-lo)*frac`; fixed sets every param_group=5e-4 every episode. Optimizer initialization LR = lo config value; verified each episode in training logs; no scheduler/decay/warmup implicit.

Shared invariant: state 159 K11-A; action 10 discrete MEC nodes; original K10-A reward `G_i=0.1*S_i+0.9*(1-L_i/400)` called via original `k11_common.make_k11_reward()`; original env K2Env/task order/task sampling/RNG; frozen pool stage14r 5 experts + frozen predictors; PPO rollout 2048, minibatch128, epochs4, clip0.2, entropy0.001, value loss0.5, target_kl0.02/early-stop1.5x, GAE0.99, gamma1.0, grad clip1.0, Adam, hidden [256,256] ReLU shared trunk; `A7C17` param count 109,579.

## 3. PPO-E mathematical definition (decision-time legal information)

At decision step t, original feasible action set `F_t = {i: coverage_valid_i & deadline_valid_i & energy_valid_i}` from original env feasibility (includes K2Env extra_uav_ms / extra_energy_j). Each node has actual expert model type `m_i` (same type uses identical `env.models[m_i]` module and weights) and decision-time candidate service latency `L_i = candidate_service_latency_ms[i]` (`d_coll_ms`, matches actual env.step latency) and candidate energy `E_i = candidate_energy_cost_j[i]` (matches actual service energy).

Node j is dominated iff there exists i such that:
1. i, j ∈ F_t;
2. m_i == m_j (same actual expert model);
3. L_i < L_j - tol_L (tol_L=1e-12 ms strict conservative);
4. E_i <= E_j + tol_E (tol_E=1e-12 J);
5. Code audit shows no other node-identity-dependent transition difference (see §4).

`D_t = {j ∈ F_t : ∃ i satisfying above}`; `mask_final = F_t \ D_t` (as 10-d bool mask). Rules:
- Different expert types never compare/delete.
- Latency-energy tradeoff (lower L but higher E) keeps both.
- Equal latency keeps original feasibility (no arbitrary bias).
- At least one feasible node always remains when F_t nonempty (a minimum-latency feasible node cannot have a strictly lower-latency dominator; fallback conservatively keeps F_t if numerical anomaly).
- F_t empty -> original K11-A no-feasible handling unchanged (env.step(None) reward/termination identical).
- 10-d action space/action-index mapping remains unchanged; no extra network/prior/auxiliary loss; no forced global Min-Latency/expert choice.

### Rollout/update consistency
- Sampling: `act_p9("ppo", ag, s, mask_final, ...)` returns action in mask_final and `old_log_prob = log softmax_mask_final(logits)[a]`.
- Rollout buffer stores `m = mask_final` for state s (and next-state mask_final for s2 provenance; terminal m2=0).
- PPO update computes `new_log_prob` with `masked_softmax(logits, M[idx])` where `M` is the buffered mask_final; same mask for ratio, clip, entropy, value loss.
- Deterministic evaluation uses exact same `compute_dominance_mask` + `masked_softmax` + argmax; never silently replace sampled/selected action while keeping original logp; test checks sampled action ∈ mask_final and old/new logp mask consistency.
- Environment executes the exact sampled/selected node index; reward/latency from actual env step; per-episode reward identity checks enforced in trainer and worker.

## 4. Physical dominance conditions code audit (actual env/reward code)

Audited read-only `src/env17.py`, `src/state17.py`, `src/latency17.py`, `src/energy17.py`, `scripts/k_common.py`, `scripts/k11_expert_quality_prior/scripts/k11_common.py`, `stage17c/train17c.py`, `stage17c/nets17.py`, `stage17d/p9/scripts/updates_p9.py`, `k10_additive_single_step_latency/scripts/k10_ext_common.py`:

1. **Same expert model/weights**: `EpisodeEnv17.decide(node)` chooses `mtype = self.metrics()[node].node["model_type"]`, then runs `self.models[mtype](batch)`. Nodes sharing model_type share the same model object/weights (`kc.K2Env` builds `pool.models` keyed by expert type; pool SHA verified against frozen quality tables). No per-node model copies or per-node weights.
2. **Equivalent navigation action distribution/input**: `decide()` input batch uses percept (belief/match/pose/vis/act_h/cur), goal desc, current state, landmarks — none depends on node identity except model_type. Same navigation state + same expert type -> identical batch -> identical logits -> identical deterministic argmax nav_action.
3. **Node selection effects on subsequent env state**: `step(node)` uses candidate table row for latency/energy; increments `model_selection[node]`, cumulative latency/energy, updates battery; no node-specific channel/resource/queue/switching state exists in env17/env16 (only distance/model_type channel & FLOPs). Navigation transition `transition(action)` uses nav_action only; history stores nav actions not node IDs; belief update depends on perception/action, not node. Thus for same mtype, choosing i vs j yields identical navigation trajectory/success and identical next geometric/visual state; only cumulative latency/energy (and non-state model_selection counters) differ.
4. **Latency/energy monotonicity**: service latency `d_coll = D_UAV + D_up(distance) + D_inf(model_type)` (+ K2Env extra_uav_ms constant all nodes); energy `e_coll = P_hover*d_coll + P_enc*d_uav + P_tx*d_up (+ extra_energy_j constant)`; if L_i<L_j and E_i<=E_j, immediate and cumulative latency/energy through i are strictly/weakly lower; energy feasibility of i is no worse than j. Energy remaining after i >= after j, so future feasibility set is no smaller; navigation action identical each step.
5. **Decision-time legality**: `L_i,E_i` are computed pre-decision from current position/UAV state via same `candidate_table`/`masks` used by env.step; no future channel/navigation/success/Val-Seen/Dev-300 labels; no reward reshaping.
6. **Conservative limit**: This establishes immediate cost dominance and identical successor navigation state under the same expert action, but the policy still chooses different future actions; therefore we do NOT claim global MDP optimality guarantee. The report states this limitation explicitly. Any latency/energy tradeoff, equal latency, different expert, energy/other uncertainty retains original actions.
7. **Overhead**: mask computation uses tiny 10-element vectors per decision; per-episode PPO-E diagnostics aggregate counts/sums/quantiles only; no heavy extra logging; unit tests show no model/state/action changes.

## 5. Pre-registered LR5 closed-loop trigger rules (vs Original PPO same windows)

For each LR5 group, evaluate last500 (5501–6000) and last1000 (5001–6000); any condition A–E satisfied in either window, or F mid-learning:
- A reward improvement: ΔAvgReward ≥ +0.005; ΔSR ≥ -2.0 pp; ΔL_success ≤ +3.0 ms.
- B SR improvement: ΔSR ≥ +2.0 pp; ΔAvgReward ≥ -0.010; ΔL_success ≤ +5.0 ms.
- C latency improvement: ΔL_success ≤ -5.0 ms; ΔSR ≥ -1.0 pp; ΔAvgReward ≥ -0.005.
- D joint SLE_train improvement: ΔSLE_train ≥ +0.005; ΔAvgReward ≥ -0.010; ΔSR ≥ -2.0 pp, where SLE_train = SR*(1-0.9*L_success/400) (auxiliary training metric only, not closed-loop result).
- E both-objective synchronous improvement: SR > orig AND L_success < orig AND AvgReward ≥ orig.
- F mid-learning potential: among non-overlapping 500-episode windows in Episodes 1001–6000 (1001–1500, …, 5501–6000), at least two adjacent windows each satisfy any of A–E vs Original PPO same window; allows C1 even if final 6000 declines (single peak not enough).
- Stability checks: NaN/Inf, data/reward identity, invalid actions, persistent degradation, severe concentration with performance decline, reward up with severe SR drop; high max-node share alone only a warning.
- Failing LR5 retains full training logs/results/analysis and no C1/Val-Seen, documented in `LR5_DECAY_EVALUATION_DECISION.md` / `LR5_FIXED_EVALUATION_DECISION.md`.

## 6. Closed-loop protocol

- Candidates 1000..6000 step500 (11) matched original protocol; each full Dev-300 300 tasks continuous; C1 only using `J_C1=(1/300)ΣG_i` original K10-A reward full precision; tie: higher SR → lower L_success → lower episode → fixed order E, LR5-Decay, LR5-Fixed; SLE/SR-only/Val-Seen/aux loss never used; PPO-E mask active in C1 and Val-Seen.
- Val-Seen 2498 continuous tasks in manifest order, same seed/env/reward/experts; no sharding; selected C1 checkpoint; no extra ep6000 Val-Seen; metrics: AvgReward ΣG_i/2498, SR=N_success/2498, L_success success task-equal mean, C_success successful cumulative mean, SLE=SR*(1-0.9L/400) and per-task mean S_i*(1-0.9L_i/400) must match; auxiliary distributions/failure stats/concentration; PPO-E extra same-expert stats/mask rates/regret mean,P50,P90,P95, common-success latency deltas vs Original PPO, new success/failure flips; paired map-cluster bootstrap vs Original PPO and RAGA-SR (reuse historical task rows/verified results; no re-training historical).
- Comparisons: Original PPO, PPO-A, PPO-B, PPO-C, PPO-E, qualifying LR5 groups, Min-Latency, Max-Quality-SR, RAGA-SR; optional verified four DRL baselines if completed independently.

## 7. GPU scheduling & protection

Independent tmux/ops/watchdog; scheduler checks nvidia-smi every ~45s, estimates 8.5 GiB/task +3 GiB reserve, reserves potential launches of existing Baseline/BB schedulers; launches only when safe; priority PPO-E → LR5-Decay → LR5-Fixed; smoke (5 episodes, rollout128, temp cleaned) before formal; never touch other users/experiments; never modify Baseline/BB scripts/states; own cron/watchdog only.
