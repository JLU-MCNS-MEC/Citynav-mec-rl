# Reward and Advantage Decomposition Audit

- Time: 2026-12-26 08:49:03
- Test source: real historical K11-A PPO stage_500 residual buffer (read-only), rows=1004, chunks=19, minibatches=32
- Main decomposition M1: V_total=0.1*V_S_proxy+0.9*V_L_proxy pointwise; V_S_proxy from causal cross-fitted task-fold ridge model on previously completed episodes (fold=task_index%5); V_L_proxy=(V_total-0.1*V_S_proxy)/0.9.
- Alternative decomposition M2: V_S=0, V_L=V_total/0.9 (strict algebraic reference; not interpreted as a unique true sub-value).
- Reward decomposition: r_total=0.1*r_S+0.9*r_L; r_S=unit success terminal only (T>0); r_L=(r_total-0.1*r_S)/0.9. Exact on every transition/episode (zero-service failure r_S=r_L=0).
- Advantage normalization/clamp: same global mean/std (unbiased=False +1e-8) as original joint advantage; sub advantages centered/scaled by the joint std denominator and multiplied by the same common clamp factor c=10/|a_joint_preclamp| when |a_joint_pre|>10; never separately clamped.

| Check | Max Abs Error | Status |
|---|---:|---|
| Reward row identity max error | 1.192e-07 | PASS |
| Reward transition identity max error | 4.768e-08 | PASS |
| Pointwise V identity max error | 1.192e-07 | PASS |
| Adv raw identity max error (M1) | 2.608e-07 | PASS |
| Adv used identity max error (M1) | 4.768e-06 | PASS |
| Adv raw identity max error (M2) | 3.204e-07 | PASS |
| Adv used identity max error (M2) | 6.199e-06 | PASS |
| Clamp fraction (joint preclamp |a|>10) | 0.0000 | recorded |
| Value proxy info | {"n_total": 1004, "n_by_fold": [257, 173, 137, 226, 211], "fallback_folds": [], "clip_frac": 0.0, "ridge_lambda": 10.0, "prior_mean": 0.6812749003984063, "n_folds_fitted": 5, "n": 1004, "fallback_rows": 0, "clipped_rows": 325} | recorded |

Overall Reward/Advantage Audit: **PASS**

LIMITATION: single-Critic V_total cannot uniquely identify true V_S/V_L. M1 is a causal cross-fitted proxy for success value plus exact residual allocation; M2 is an algebraic reference. Conclusions must be checked for sensitivity across M1/M2.
