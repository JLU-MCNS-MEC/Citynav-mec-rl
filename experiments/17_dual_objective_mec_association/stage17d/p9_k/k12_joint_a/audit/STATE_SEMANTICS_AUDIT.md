# STATE_SEMANTICS_AUDIT — K12-Joint-A (159-d K11-A state retained)

## Summary
- State dimension remains exactly **159**; no new state features/dimensions and no predictor changes.
- Layout is identical to K11-A:
  - `[0:74]` Stage-16 base 74-d state (UAV pose/yaw, recent e2e history, 10 MEC relative geometry/comm/inf/e2e/available). The base `comm_ms/e2e` descriptors are historical reference-resource descriptors; unchanged for dimensional/feature compatibility.
  - `[74:77]` normalized remaining energy, normalized consumed energy, scaled remaining energy.
  - `[77:87]` candidate service latency (10): computed with **uniform reference resources P_REF=0.1 W, B_REF=5 MHz** (plus historical K2 extra UAV latency 0.00365ms) for cross-node comparability. Same normalization `/400 ms`.
  - `[87:97]` candidate service energy (10): computed at reference resources (historical K2 extra energy 5.475e-5 J), `/360000 J`.
  - `[97:107]` deadline_valid_mask (10): **reference-resource** deadline validity at P_REF/B_REF; retained as reference diagnostic.
  - `[107:117]` coverage_valid_mask (10): distance ≤ 500 m (resource-independent).
  - `[117:127]` feasible_mec_mask (10): **intentionally changed** to *joint-feasible node mask*: node covered AND exists at least one (P ∈ [0.05,0.2] W, B ∈ [2,10] MHz) satisfying dynamic 400ms service deadline and remaining-energy service constraint. Because P/B maxima minimize both latency and service energy (monotonicity verified on dense grid and in unit tests), existence is equivalent to feasibility at (P_MAX,B_MAX).
  - `[127]` cumulative service latency /10000; `[128]` history task SR feature `reward.sr_base` (unchanged).
  - `[129:149]` frozen predictor action probabilities 5×4; `[149:153]` agreement 4; `[153]` disagreement 1.
  - `[154:159]` frozen expert closed-loop SR prior Q_SR (K11-A unchanged order small,medium,ts,tm,large).
- **Actual execution physics** uses the agent-selected real `(P_t,B_t)` to recompute uplink rate, noise power `N0*F*B`, uplink latency, MEC inference latency, total service latency, transmission energy, hovering energy, total service energy, and remaining energy. No fixed-resource substitution occurs in environment transition or reward.
- **No future information leak**: state candidate features/masks are pre-decision and use either fixed reference resources or existence over allowed resources; they never use the future sampled/executed action or future expert navigation action.
- Feasibility masks passed to learners are: continuous algorithms — joint-feasible 10-node MEC mask plus per-node conditional feasible P/B bounds (computed from current state/remaining energy only); DQN/DDQN — 240-dim joint feasibility mask evaluated per (m,P,B) with dynamic physics.
- Normalization: documented denominators unchanged (`/400ms`, `/360000J`, `/10000`, `/1e5`); no new out-of-range continuous feature added; 159-d vector finite check enforced.
- Reference-resource regression (`P=0.1W,B=5MHz`) is required to match historical K11-A environment physics/reward/energy/state except the intentionally extended joint feasibility mask semantics (reported separately in validation).

## Feasibility semantics: continuous conditional rectangle vs DQN/DDQN 240-action exact mask (2026-12-30 audit note)
- Continuous algorithms (PPO/SAC/DDPG/TD3) map normalized bounded actions into a per-node conditional feasible rectangle `[P_lo,Pmax]×[B_lo,Bmax]` computed from current state and remaining energy; executed actions are logged with these bounds and projection/constraint flags. Step-feasibility audit requires executed P/B inside that rectangle and physical deadline/energy/domain validity.
- DQN/DDQN enumerate all 240 discrete `(m,P,B)` combinations and mask **each action** by exact dynamic physics (coverage, 400ms deadline, remaining energy) — not a node-level shortcut. The node conditional rectangle is still logged for diagnostics/saturation provenance, but a discrete feasible action may lie outside that conservative rectangle (e.g., higher power with lower bandwidth still meeting the 400ms deadline and energy limit). Such steps are recorded in `step_feasibility_audit.json` as `conditional_rectangle_outside_action_steps` (diagnostic count), while violations remain strictly zero for global domain/discrete-set membership/deadline/energy.
- Actual execution physics for all six algorithms uses the real selected `(P_t,B_t)` to recompute uplink rate/noise/latency/energies; no fixed-resource substitution.
