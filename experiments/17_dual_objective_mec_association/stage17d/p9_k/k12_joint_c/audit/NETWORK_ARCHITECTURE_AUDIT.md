# NETWORK_ARCHITECTURE_AUDIT — K12-Joint-C

- Time: 2026-12-30 21:02:35 (Beijing)
- Result: architecture tests T02-T05 pass = **True**

## Actual nn.Linear layers and shapes (new K12-C)

### PPO-3x256 (hidden_dims=[256, 256, 256])
- body.0: weight [256, 159]
- body.2: weight [256, 256]
- body.4: weight [256, 256]
- mec_head: weight [10, 256]
- res_head: weight [4, 256]
- v_head: weight [1, 256]
- Outputs: {'logits': [2, 10], 'mu_p': [2], 'logstd_p': [2], 'mu_b': [2], 'logstd_b': [2], 'value': [2]}; shared ActorCritic trunk 159→256→256→256 retained; heads unchanged (10 MEC logits, 4 Gaussian resource params, 1 value).

### DDPG-2x256 (hidden_dims=[256, 256])
- pi: [[256, 159], [256, 256]]; heads mec=[10, 256], res=[2, 256]
- pit: [[256, 159], [256, 256]]; heads mec=[10, 256], res=[2, 256]
- q: [[256, 171], [256, 256], [1, 256]]; input [159, 12] output [1]
- qt: [[256, 171], [256, 256], [1, 256]]; input [159, 12] output [1]

### TD3-2x256 (hidden_dims=[256, 256])
- pi: [[256, 159], [256, 256]]; heads mec=[10, 256], res=[2, 256]
- pit: [[256, 159], [256, 256]]; heads mec=[10, 256], res=[2, 256]
- q1: [[256, 171], [256, 256], [1, 256]]; input [159, 12] output [1]
- q2: [[256, 171], [256, 256], [1, 256]]; input [159, 12] output [1]
- q1t: [[256, 171], [256, 256], [1, 256]]; input [159, 12] output [1]
- q2t: [[256, 171], [256, 256], [1, 256]]; input [159, 12] output [1]

## Parameter and complexity comparison (historical vs new)

| Algorithm | Depth old→new | Actor params old→new (Δ%) | Critic params old→new (Δ%) | Target params old→new (Δ%) | Online total old→new (Δ%) | Training total old→new (Δ%) | Deployment decision params old→new (Δ%) | Deploy MACs old→new (Δ%) | Deploy FLOPs est old→new | Train MACs old→new (Δ%) |
|---|---|---|---|---|---|---|---|---|---|---|
| PPO-3x256 | 256x256→256x256x256 | 110350→176142 (59.62120525600363) | 107009→172801 (61.48267902699773) | 0→0 () | 110607→176399 (59.48267288688781) | 110607→176399 (59.48267288688781) | 110350→176142 (59.62120525600363) | 109824→175360 (59.67365967365967) | 219648→350720 | 110080→175616 (59.53488372093023) |
| DDPG-2x256 | 256x256x256→256x256 | 175628→109836 (-37.460997107522715) | 175873→110081 (-37.408812040506504) | 351501→219917 (-37.43488638723645) | 351501→219917 (-37.43488638723645) | 703002→439834 (-37.43488638723645) | 175628→109836 (-37.460997107522715) | 174848→109312 (-37.48169838945827) | 349696→218624 | 349952→218880 (-37.454279444038036) |
| TD3-2x256 | 256x256x256→256x256 | 175628→109836 (-37.460997107522715) | 351746→220162 (-37.408812040506504) | 527374→329998 (-37.42619090057531) | 527374→329998 (-37.42619090057531) | 1054748→659996 (-37.42619090057531) | 175628→109836 (-37.460997107522715) | 174848→109312 (-37.48169838945827) | 349696→218624 | 525056→328448 (-37.44514870794734) |

Notes: PPO has a single shared ActorCritic trunk (no separate actor/critic encoders and no target network); actor-path params include shared trunk+decision heads, critic-path params include shared trunk+value head, online/training total counts shared trunk once; deployment decision excludes value head. MACs=sum(in_features×out_features) per single-sample forward; FLOPs estimate≈2×MACs (multiply+add). DDPG/TD3 deployment decision = deterministic actor π forward (state159→hidden→MEC logits10 + continuous tanh heads2); training forward adds critic(s) input171. Full exact layer shapes and counts are in `audit/network_architecture_detail.json` and `NETWORK_PARAMETER_COMPARISON.csv`.

