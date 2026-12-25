# K11-A-NetSize — Network Architecture Audit

Generated at: 2026-12-25 20:25:14

## Scope and implementation

- Independent classes `QNetNetSize` and `ActorCriticNetSize` in `scripts/netsize_nets.py`; only two hidden widths (`hidden_dims=[h1,h2]`) are configurable. Layer sequence for QNet: `159 -> Linear(h1) -> ReLU -> Linear(h2) -> ReLU -> Linear(10)`; for ActorCritic: body `159 -> Linear(h1) -> ReLU -> Linear(h2) -> ReLU`, then `pi: Linear(h2,10)` and original auxiliary `v: Linear(h2,1)` head retained. No LayerNorm/BatchNorm/Dropout/Attention/Residual/Dueling/new encoder/extra branch.
- Compatibility: with `hidden_dims=[256,256]`, `state_dict` keys are identical to original `QNet17`/`ActorCritic17`; smoke test loads original state_dict and verifies exact forward equality (max abs diff 0.0).
- Actual PyTorch parameter counts:
  - QNet: [256,256] = 109,322; [128,128] = 38,282; [256,128] = 75,146 (theoretical expected values all match).
  - ActorCritic17 (body+pi+v head retained): [256,256] = 109,579; [128,128] = 38,411; [256,128] = 75,275.

## Conventions

- **Deployment decision parameters** = parameters needed to compute the action logits used by the UAV MEC association decision: DDQN uses online Q network (`q`); DDPG/TD3/SAC use actor body + `pi` head. The historical `ActorCritic17.forward` also computes the auxiliary `v` head; that head is retained unchanged (no deletion/branch change) and its cost is reported separately as `deployment_forward_executed_parameters` / `actor_full_forward_flops_with_v_head`. Deployment action-path parameters/flops exclude Critic/Target networks entirely; SAC's scalar `log_alpha` is a training scalar (1 parameter) not a deployment network parameter.
- **Theoretical MACs**: sum of `in_features * out_features` over Linear layers for one sample; **FLOPs** convention: 1 multiply-accumulate (MAC) = 2 FLOPs; bias addition, ReLU, masking, argmax/softmax/sampling are not counted. This is a theoretical decision computation measure, **not measured inference latency**; do not infer actual latency from parameter count/FLOPs alone.
- DDQN deployment uses the online Q network (`q`); target Q is training-only. DDPG/TD3/SAC Critic(s), target networks are training-only.

## Parameter and theoretical computation comparison (actual PyTorch modules)

| Algorithm | Hidden | QNet params | Actor full (pi+v) | Actor action path (body+pi) | Single Critic | Online network params | Target network params | Total training network params | Deployment decision params | Decision MACs | Decision FLOPs | Online reduction vs 256-256 | Deployment param reduction | Decision FLOPs reduction |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DDQN | [128,128] | 38,282 |  |  |  | 38,282 | 38,282 | 76,564 | 38,282 | 38,016 | 76,032 | 64.98% | 64.98% | 65.06% |
| DDQN | [256,128] | 75,146 |  |  |  | 75,146 | 75,146 | 150,292 | 75,146 | 74,752 | 149,504 | 31.26% | 31.26% | 31.29% |
| DDQN | [256,256] | 109,322 |  |  |  | 109,322 | 109,322 | 218,644 | 109,322 | 108,800 | 217,600 | 0.00% | 0.00% | 0.00% |
| DDPG | [128,128] | 38,282 | 38,411 | 38,282 | 38,282 | 76,693 | 76,693 | 153,386 | 38,282 | 38,016 | 76,032 | 64.96% | 64.98% | 65.06% |
| DDPG | [256,128] | 75,146 | 75,275 | 75,146 | 75,146 | 150,421 | 150,421 | 300,842 | 75,146 | 74,752 | 149,504 | 31.28% | 31.26% | 31.29% |
| DDPG | [256,256] | 109,322 | 109,579 | 109,322 | 109,322 | 218,901 | 218,901 | 437,802 | 109,322 | 108,800 | 217,600 | 0.00% | 0.00% | 0.00% |
| TD3 | [128,128] | 38,282 | 38,411 | 38,282 | 38,282 | 114,975 | 114,975 | 229,950 | 38,282 | 38,016 | 76,032 | 64.97% | 64.98% | 65.06% |
| TD3 | [256,128] | 75,146 | 75,275 | 75,146 | 75,146 | 225,567 | 225,567 | 451,134 | 75,146 | 74,752 | 149,504 | 31.28% | 31.26% | 31.29% |
| TD3 | [256,256] | 109,322 | 109,579 | 109,322 | 109,322 | 328,223 | 328,223 | 656,446 | 109,322 | 108,800 | 217,600 | 0.00% | 0.00% | 0.00% |
| SAC | [128,128] | 38,282 | 38,411 | 38,282 | 38,282 | 114,975 | 76,564 | 191,539 | 38,282 | 38,016 | 76,032 | 64.97% | 64.98% | 65.06% |
| SAC | [256,128] | 75,146 | 75,275 | 75,146 | 75,146 | 225,567 | 150,292 | 375,859 | 75,146 | 74,752 | 149,504 | 31.28% | 31.26% | 31.29% |
| SAC | [256,256] | 109,322 | 109,579 | 109,322 | 109,322 | 328,223 | 218,644 | 546,867 | 109,322 | 108,800 | 217,600 | 0.00% | 0.00% | 0.00% |

Notes: DDQN Actor columns are N/A; DDPG/TD3 have one online actor + target actor (`pit`), SAC has online actor `ac` and no actor target (only target critics). SAC has one trainable scalar `log_alpha` outside network modules. `ActorCritic17` retains the original auxiliary `v` head; its parameters are included in `Actor full (pi+v)` and total training network parameters, but excluded from the action-path deployment measure. Full model files: `audit/network_parameter_comparison.csv`, `audit/network_architecture_audit.json`.
