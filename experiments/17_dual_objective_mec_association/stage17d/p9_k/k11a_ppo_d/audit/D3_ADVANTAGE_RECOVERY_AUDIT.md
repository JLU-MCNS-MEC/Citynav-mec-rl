# D3 Advantage Recovery & Differential GAE Audit
- Time: 2026-12-26 16:01:16
- Historical real residual buffer source (read-only): `/data/citynav_mec/runs/p9_k/k11/K11-A/D_ppo/stage_500.pt` full rows=1004 chunks=19; truncated-prefix rows=900 chunks=16 (ends nonterminal, exercises rollout-boundary bootstrap)
- Method: original ActorCritic17 2-hidden; M1 Value proxy + exact residual allocation; actor advantage A_D3_raw=0.1*A_S(lambda_S)+0.9*A_L(lambda_L); critic target remains original total reward GAE lambda=0.99 returns=A_total_raw+V.

## lambda_S=lambda_L=0.99 recovery vs original PPO
### full buffer (rows=1004, chunks=19)
- Param max abs error: 1.118e-07 (rel 7.402e-07); optimizer state max abs: 3.469e-08
- Raw adv recon error: 2.608e-07; normalized adv used error: 4.888e-06; chunk-boundary error: 2.286e-07
- Per-minibatch max abs errors: policy_loss=4.508e-07, value_loss=5.355e-09, entropy=4.768e-07
- First-minibatch policy grad cos=1.000000477, norm rel err=9.797e-08
- Single Adam step param max abs err=7.451e-09 (rel 4.933e-08)
- PASS: True

### truncated prefix (rows=900, chunks=16)
- Param max abs error: 7.451e-08 (rel 4.982e-07); optimizer state max abs: 4.424e-08
- Raw adv recon error: 2.645e-07; normalized adv used error: 5.662e-06; chunk-boundary error: 1.732e-07
- Per-minibatch max abs errors: policy_loss=1.401e-06, value_loss=2.887e-08, entropy=4.768e-07
- First-minibatch policy grad cos=1.000000954, norm rel err=4.910e-07
- Single Adam step param max abs err=7.451e-09 (rel 4.979e-08)
- PASS: True

## Formal lambda_S=1.0, lambda_L=0.99 effect check
- A_D3_raw vs original total raw max abs diff: 6.821e-02; normalized used max diff: 1.067e+00
- Critic returns (original total GAE) max abs diff: 0.000e+00
- Remaining-bin mean |A_S| lambda0.99 -> lambdaS1: 1-10: 0.3657->0.3814 (delta +0.0157); 11-25: 0.3983->0.4660 (delta +0.0677); 26-50: 0.3257->0.4514 (delta +0.1257); 51-100: 0.1989->0.4003 (delta +0.2014); 100+: 0.1711->0.5229 (delta +0.3518)
- PASS: True
