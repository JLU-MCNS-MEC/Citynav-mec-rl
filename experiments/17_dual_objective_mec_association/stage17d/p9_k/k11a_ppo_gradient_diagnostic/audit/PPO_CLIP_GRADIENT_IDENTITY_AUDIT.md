# PPO-Clip Gradient Identity Audit

- Time: 2026-12-26 08:49:03
- Surrogate: J_pol = mean(min(ratio*A_total, clip(ratio)*A_total)); g_policy = ∇_theta J_pol (ascent direction, excluding entropy/value).
- Sub-objectives use the SAME joint branch mask (surr1 <= surr2) and SAME joint clip/clamp schedule: J_S/J_L = mean(where(branch, ratio*A_sub, clip(ratio)*A_sub)); no independent sign-based branch selection.
- Max ||g_policy - (0.1 g_S + 0.9 g_L)||_2 (M1): 1.313e-06; relative: 3.901e-06
- Max ||g_policy - (0.1 g_S2 + 0.9 g_L2)||_2 (M2): 1.360e-06; relative: 3.990e-06
- Max scalar surrogate identity error M1: 1.3125720670359442e-06 (abs), M2: 1.359770863018639e-06
- Max total gradient reconstruction error vs -∇loss_original: 1.793e-07
- Projection unit test: dot<0=True, |dot(g_L_projected,g_S)|=8.583e-06

Overall Clip Gradient Identity Audit: **PASS**

All gradients are ascent gradients for their corresponding objective; original model update uses -∇loss exactly as original code.
