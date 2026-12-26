# K11-A-PPO-Gradient-Diagnostic — Episode Extension to 5000 (User Authorization)

- Authorized: 2026-12-26 10:04 BJT
- User instruction: "上面相关的训练还是延长到5000episode吧，其余保持不变"
- Scope: **K11-A-PPO-Gradient-Diagnostic formal reproduction training only** (Original K11-A PPO with synchronous gradient diagnostics).
- Change: formal training length extended from initial design **4000** to **5000 episodes**; current run resumed from the next durable checkpoint and continues to Episode 5000.
- Unchanged: all original K11-A PPO algorithm/state/action/network/hyperparameters, seed 42, fresh Episode-0 initialization, original LR schedule (`3e-4 -> 1e-4` linearly over 4000 episodes, constant `1e-4` afterwards), GAE lambda 0.99, clip 0.2, rollout 2048, minibatch 128, 4 epochs, entropy 0.001, target KL 0.02, value coef 0.5, grad clip 1.0; all diagnostic definitions/protocols/non-interference rules unchanged.
- Not changed: K11-A-NetDepth-FixedLR remains 4000 episodes per algorithm per its own directive; no PPO improvement/closed-loop runs added.
- Note: initial historical audit/reuse decision recorded 4000; this amendment supersedes only the formal training length. LR schedule period remains 4000 (unchanged), so episodes 4001–5000 continue at LR 1e-4 exactly as original historical 5000-episode K11-A PPO.
- Reporting: all subsequent progress reports and final report use 5000 as the official episode target.
