# K11-A-PPO-Gradient-Diagnostic — Diagnostic Design & Mathematical Definitions

- Date: 2026-12-26
- Scope: training-only diagnostic of Original K11-A PPO. No improved algorithm training, no closed-loop evaluation (no Dev-300/C1/Val-Seen/Val-Unseen/Test).
- Historical data decision: see `HISTORICAL_DATA_AVAILABILITY_AUDIT.md` / `historical_reuse_decision.json`. Historical data is Level C for exact full-update gradient reconstruction → one fresh reproduction (initial design 4000 episodes; **Episode Extension 5000**: per user instruction 2026-12-26 10:04 BJT, formal training extended to **5000 episodes**, all other settings and the 4000-episode LR decay schedule unchanged; see `EPISODE_EXTENSION_5000.md`), seed 42, unchanged Original K11-A PPO, with synchronous read-only diagnostics.

## 1. Unchanged original PPO facts verified from source

- State 159, action 10, `ActorCritic17(state_dim=159, hidden=256, n_act=10)`: `body` = Linear(159,256)+ReLU+Linear(256,256)+ReLU; `pi` = Linear(256,10); `v` = Linear(256,1). Shared body; no LayerNorm/Dropout.
- Adam over `ac.parameters()`; per episode lr linear 3e-4 → 1e-4 over schedule 4000.
- Rollout buffer 2048; update triggered inside transition callback when buffer length ≥2048; 4 PPO epochs; minibatch 128 with per-epoch `torch.randperm(n)`; GAE λ=0.99, γ=1; target KL=0.02 with early stop if epoch mean approx_kl > 1.5×0.02=0.03.
- Advantage: original joint raw advantage normalized by `(adv−mean)/(std(unbiased=False)+1e-8)`, then clamped to [−10,10].
- Policy surrogate: `J_pol = mean(min(ratio*A_total, clip(ratio,1−0.2,1+0.2)*A_total))`; policy loss = `−J_pol − 0.001*entropy`; value loss = `MSE(V, A_raw+V)`; total loss = `policy loss + 0.5*value loss`; gradient norm checked; non-finite skipped; `clip_grad_norm_(1.0)`; Adam step.
- Reward K10-A: `G_i = 0.1*S_i + 0.9*(1−L_i/400)`, `L_i=D_i/T_i`, `T_i>0`; `T_i=0` failure G=0. Step: `r_lat,t = −0.9*(c_t−c_{t−1})`; nonterminal `r_t=r_lat,t`; terminal T>0 `r_t = r_lat,t + 0.9 + 0.1*S_i`; terminal T=0 `r_t=0`; γ=1.

## 2. Exact dual-objective reward decomposition

For each transition t, define unscaled streams:
- `r_S,t = 1` if terminal success (S=1, T>0), else 0 (unit success terminal reward only).
- `r_L,t = (r_total,t − 0.1*r_S,t) / 0.9`.
Then by construction `r_total,t = 0.1*r_S,t + 0.9*r_L,t` exactly for all branches (success, failure, normal service, terminal, zero-service failure, no-feasible initial/after-action combined transition). Episode sum gives `G_i = 0.1*G_S + 0.9*G_L` with `G_S=S_i` and `G_L=(G_i−0.1*S_i)/0.9 = 1−L_i/400`. The raw transition tuple is never modified; decomposition is recorded alongside.

## 3. Single-Critic advantage decomposition

Original joint value `V_total(s)` is a single scalar Critic; true sub-values `V_S,V_L` are not uniquely identifiable. We require an explicit decomposition satisfying pointwise `V_total = 0.1*V_S_proxy + 0.9*V_L_proxy` and hence `A_total_raw = 0.1*A_S_raw + 0.9*A_L_raw` under identical γ, λ, chunk/terminal/truncation masks and bootstrap states:

### Main M1 (causal cross-fitted success value proxy + exact residual allocation)
- Maintain sufficient statistics of completed episodes from this run only (`states → success indicator`, because γ=1 and r_S is only terminal 1 → future return from any state of an episode =1 if that episode eventually succeeds else 0).
- Fold rule: `fold(task_index) = task_index % 5`. Completed-episode ridge regression (`λ=10`, augmented bias unregularized) is fit on totals excluding fold f (`Σ_{f'≠f} XtX`, `Σ_{f'≠f} Xty`), and used to predict states whose task belongs to fold f. A state's own task/episode fold is therefore never used to fit its baseline (no future-return leakage into own baseline). If training samples in excluded complement <100, fold falls back to the prior mean (0.0 before any completed episode), logged per update.
- `V_S_proxy(s) = clip(pred_f(s), 0, 1)` for row states; bootstrap next-state uses same fold rule.
- `V_L_proxy(s) = (V_total(s) − 0.1*V_S_proxy(s)) / 0.9` pointwise; bootstrap next-state uses `V_L(s2)=(V_total_bootstrap(s2)−0.1*V_S(s2))/0.9`.
- GAE for each stream uses the original chunk segmentation and identical bootstrap/terminal rules.

### Alternative M2 (strict algebraic zero-success-baseline reference)
- `V_S=0`, `V_L=V_total/0.9`; `A_S_raw` uses GAE on r_S with zero baseline; `A_L_raw` uses GAE on r_L with V_total/0.9. This is an exact algebraic decomposition reference, NOT interpreted as a unique/true sub-value function.
- Both M1 and M2 gradients/conflict statistics are computed; conclusions that flip between M1/M2 are reported explicitly.

## 4. Preserving original advantage normalization and clamp identity

Let joint raw advantages be `A_T` (length n). Original global statistics: `μ_T=mean(A_T)`, `σ_T=std(A_T, unbiased=False)`, denominator `d=σ_T+1e-8`; preclamp joint `p_T=(A_T−μ_T)/d`; clamp `c(p)=min(max(p,−10),10)`.
For sub stream `A_k` (`S` or `L`):
- `p_k = (A_k − mean(A_k)) / d` (joint denominator; never independently standardized).
- Common clamp factor `s_T = 10/|p_T|` when `|p_T|>10`, else 1.
- `A_k_used = p_k * s_T`.
Then `0.1*A_S_used + 0.9*A_L_used = c(p_T) = A_T_used` exactly (up to floating error), so the sub-objectives share the exact original joint standardized/clamped advantages. Clamp trigger fraction and identity error are recorded per update. Separate sub-clamping is forbidden.

## 5. PPO-Clip branch-preserving gradient identity

Original forward: `surr1 = ratio*A_T_used`, `surr2 = clip(ratio,1−ε,1+ε)*A_T_used`, `surr_joint = min(surr1,surr2)`, `J_pol = mean(surr_joint)`. `g_policy = ∇_θ J_pol` (ascent direction; pure policy surrogate, excluding entropy/value).
Joint active branch mask is fixed from the original joint graph: `branch = (surr1 <= surr2)` (matching PyTorch elementwise min tie behavior). Sub-surrogates: `surr_k = where(branch, ratio*A_k_used, clamp(ratio)*A_k_used)`, `J_k=mean(surr_k)`, `g_k=∇_θ J_k` for k∈{S,L}. This uses the same clipping branch and clip operator for both objectives; no independent sign-based branch selection. Identity checked on every minibatch: `||g_policy − (0.1*g_S + 0.9*g_L)||` absolute/relative and scalar `0.1*J_S+0.9*J_L−J_pol`.

## 6. Gradients, actual Adam update, shared-network terms

All gradients are ascent gradients (`g_S,g_L,g_policy,g_entropy=0.001∇entropy,g_value=∇(−0.5*MSE)`), with original total ascent `g_total=g_policy+g_entropy+g_value`; original descent gradient = `−g_total`. Diagnostics use `torch.autograd.grad` on the same forward graph with `retain_graph=True`; they never write `.grad`, never call optimizer, never consume torch RNG. Actual update then executes original sequence exactly: `opt.zero_grad() → loss.backward() → base.grad_norm → clip_grad_norm_(1.0) → Adam.step()`.
- `g_joint = 0.1*g_S + 0.9*g_L`; `cos_SL=dot(g_S,g_L)/(||g_S||||g_L||)` only when both norms above threshold; zero/near-zero samples are excluded from conflict ratios and reported separately at thresholds 1e-12/1e-10/1e-8/1e-6 (main 1e-8).
- Cancellation `C=||g_joint||/(0.1||g_S||+0.9||g_L||)`; scale ratio `R_grad=0.9||g_L||/(0.1||g_S||)` and unweighted `||g_L||/||g_S||`.
- Actual parameter change `Δθ=θ_after−θ_before` from real optimizer update; `I_S=dot(g_S,Δθ)`, `I_L=dot(g_L,Δθ)`, `I_joint=dot(g_joint,Δθ)`. Type I (I_S>0,I_L>0), II (I_S>0,I_L<0), III (I_S<0,I_L>0), IV (I_S<0,I_L<0); near-zero/undefined separate (relative dot tolerance + zero-gradient flag). Type III is the primary adverse-success update category; first-order proxy interpretation only, not guaranteed closed-loop SR.
- Shared network groups: body (Linear0 w/b, Linear2 w/b), actor head pi (w/b), critic head v (w/b); per-layer norms/cosines logged. Shared interference metrics: `cos(g_policy,g_value)`, `cos(g_S,g_value)`, `cos(g_L,g_value)`, `cos(g_policy,g_entropy)`, actor/critic norm ratio.

## 7. Offline asymmetric success-protective projection (simulation only)

For each real minibatch with both gradients valid and `dot(g_S,g_L)<0` and `||g_S||>1e-8`:
`g_L_proj = g_L − [dot(g_L,g_S)/(||g_S||²+1e-12)] g_S`; `g_proj = 0.1*g_S + 0.9*g_L_proj`. If not conflicting, `g_proj=g_joint`; if success gradient near zero, no projection (reason logged). Projection is NEVER applied to the real optimizer.

Shadow Adam simulation: from cloned `θ_before`, cloned actual Adam state/lr/betas/eps/step, actual entropy/value gradients, actual parameter groups and identical gradient clipping, we simulate:
- Scheme 0 original: descent gradient `−(g_policy+g_entropy+g_value)`, clip 1.0, Adam step → `Δθ_orig_shadow`; verify against actual `Δθ_actual` (absolute/relative error logged).
- Scheme 1 projected: descent gradient `−(g_proj+g_entropy+g_value)`, same clip/state/step → `Δθ_proj`.
Compare `dot(g_S,Δθ)`, `dot(g_L,Δθ)`, `dot(g_joint,Δθ)` between schemes; record projected success improvement/latency change/joint change. For non-triggered minibatches, scheme 1 equals scheme 0 (zero difference by construction, included in population statistics).
Independent held-out proxy validation: for triggered minibatches, take up to 128 rows from different episodes/tasks in the same rollout not in the current minibatch, evaluate surrogate objectives J_S/J_L/J_total at θ_before and θ_proj_shadow with `torch.func.functional_call` (no_grad); report availability/limitations; these are proxy-objective changes only, not closed-loop or long-term training gains.

## 8. Credit assignment & logging

Per rollout update we log `gradient_logs/updates/update_XXXX.json` (update metadata + all minibatch diagnostics + per-layer diagnostics) and `gradient_logs/transitions/update_XXXX_transitions.csv.gz` (per-transition r_S,r_L, A_S/A_L raw & normalized, progress/remaining bins, episode outcome; post-hoc only, never model input). Navigation progress = transition index / completed episode chunk length (0–20/20–40/40–60/60–80/80–100%); remaining steps bins 1–10/11–25/26–50/51–100/100+. Incomplete tail chunks are marked incomplete and excluded from progress/remaining aggregates. Theoretical GAE decay `λ^k` vs actual success advantage magnitude by remaining steps is analyzed offline.

## 9. Non-interference guarantees

- Diagnostics run on the same forward graph before actual backward with `torch.autograd.grad`; `.grad` untouched; actual loss computed by original formulas; actual backward/clip/Adam.step executed in original order; extra diagnostics do not call torch RNG (the only per-epoch `torch.randperm` is the original call); shadow uses cloned params/state and separate Adam objects.
- Historical stage_500 residual-buffer test: original `ppo_update_p9` vs instrumented update under identical seed/params/optimizer/buffer → params & optimizer state max abs error 0.0, logits/probabilities ~0, PPO metrics ~0; raw/decomposed advantages, clip gradient identity (~1e-5 rel), shadow original Adam update (~3e-6 rel) all pass (see `audit/DIAGNOSTIC_NON_INTERFERENCE_AUDIT.md`, `REWARD_ADVANTAGE_DECOMPOSITION_AUDIT.md`, `PPO_CLIP_GRADIENT_IDENTITY_AUDIT.md`).
- Any diagnostic failure that could affect training triggers audit/isolate; watchdog only manages this experiment's process; no other user/experiment process touched.
