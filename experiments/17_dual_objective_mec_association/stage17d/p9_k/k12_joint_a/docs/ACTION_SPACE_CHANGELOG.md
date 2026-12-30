# ACTION_SPACE_CHANGELOG — K12-Joint-A

## Original K11-A formal action space
- Discrete MEC association only: m_t ∈ {0..9} (10 candidate MEC nodes / 5 expert types ×2 replicas).
- Fixed communication resources inside Stage17 physical model: P=0.1 W, B=5 MHz.
- DQN/DDQN: 10 Q outputs; PPO/SAC: masked Categorical over 10 MEC nodes; DDPG/TD3: masked Softmax Categorical expectation over 10 MEC nodes (no continuous resource output).

## New K12-Joint-A action space
`a_t = (m_t, P_t, B_t)`; m_t ∈ {0..9}; P_t ∈ [0.05, 0.20] W; B_t ∈ [2, 10] MHz.

### Continuous mapping (PPO/SAC/DDPG/TD3)
1. Actor shared trunk keeps historical widths/activation (PPO 256-256; SAC/DDPG/TD3 256-256-256) and outputs a single 12-d head: 10 MEC logits + u_P_raw + u_B_raw plus distribution/value heads where applicable.
2. Normalized bounded resource action u_P,u_B ∈ [-1,1] via Tanh.
3. State/node-dependent conditional feasible mapping: for each MEC node, `[P_lo(m), P_MAX]` and `[B_lo(m), B_MAX]` are computed with the true Stage17 physical model (coverage, 400ms deadline, remaining-energy service constraint) and verified monotone on P/B. Executed resources are `P = P_lo + (u_P+1)/2*(P_MAX-P_lo)`, `B = B_lo + (u_B+1)/2*(B_MAX-B_lo)`. The conditional bounds depend on state and chosen MEC but not on the sampled action; log-probability includes the exact affine scale Jacobians.
4. Intended global mapping `P_int=0.125+0.075*u_P`, `B_int=6e6+4e6*u_B` is recorded separately from executed physical action; `projection_flag/reason` distinguishes passive feasibility-bound compression from active high-resource choice.
5. PPO: Categorical MEC × Gaussian+Tanh continuous heads; exact joint logπ = logπ_m + logπ_P(z;bounds)+logπ_B(z;bounds); tanh Jacobian correction included; PPO ratio reuses stored actual sampled actions and stored bounds; no re-sampling. Entropy reported as discrete categorical entropy + pre-squash Gaussian entropies.
6. SAC: Hybrid SAC — Categorical MEC + reparameterized Gaussian+Tanh continuous resources; twin Q critics take (state, one-hot MEC, normalized physical power/bandwidth) so they distinguish both MEC and resources; actor objective uses explicit expectation over the feasible MEC categorical (gradient-preserving), differentiable continuous reparameterization, discrete+continuous entropy terms and alpha auto-tuning. Target entropy adapted to normalized bounded action space: `H_target = eta*(log(K_feasible) + 2*log 2)` (two uniform [-1,1] resource dimensions; eta=0.3 and alpha_max=0.003 unchanged); alpha lower/upper clamp unchanged; alphainit=3e-4. Logged separately: MEC entropy, power entropy, bandwidth entropy, total entropy, alpha, alpha*entropy.
7. DDPG/TD3: shared Actor outputs 10 MEC preference logits + 2 raw continuous action heads. MEC mapping retains historical differentiable masked-softmax expectation over feasible nodes; execution is a single discrete MEC (no weighted ensemble inference). Resources use Tanh deterministic actor output; exploration uses historical epsilon schedule (uniform feasible MEC + uniform normalized resources when exploring), TD3 target smoothing uses Gaussian noise std=0.2 clip=0.5 in normalized action space (new continuous adaptation, recorded in config); TD3 twin critics + policy_delay=2 + soft target updates retained; DDPG single critic + soft target updates retained.
8. DQN/DDQN: Cartesian 240 discrete actions; encoding `id=m*24+p*6+b`; Q network output 10→240; feasibility mask computed for all 240 combinations at every decision state with dynamic P/B physics; Standard DQN uses max target Q over feasible next actions; Double DQN online selects argmax over feasible next actions and target evaluates; epsilon schedule, n-step=5, warmup=2000, update_every=4, target_sync=200, batch=128, LR=1e-3 unchanged.

## Unchanged items
No average power/bandwidth constraints, no resource penalty/cost, no Lagrangian, no artificial cap, no heuristic/expert prior, no reward modification, no hyperparameter search; DDPG remains Batch64; all other historical hyperparameters unchanged except necessary joint action I/O, feasibility bounds, probability/Jacobian calculation, and hybrid critic input.
