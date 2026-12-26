# Network Architecture Audit — K11-A-PPO-D
- Time: 2026-12-26 16:01:16
- No LayerNorm/BatchNorm/Dropout/Attention/Residual/Dueling/extra heads; ReLU; shared Actor-Critic backbone.

- **K11-A-PPO-NetDepth-FixedLR** (`netdepth_fixedlr`): `ActorCriticPPONetDepth`, hidden=[256, 256, 256], total_params=175371, trainable=175371, forbidden=[], architecture_ok=True
- **K11-A-PPO-D1** (`d1`): `ActorCritic17`, hidden=[256, 256], total_params=109579, trainable=109579, forbidden=[], architecture_ok=True
- **K11-A-PPO-D3** (`d3`): `ActorCritic17`, hidden=[256, 256], total_params=109579, trainable=109579, forbidden=[], architecture_ok=True

- NetDepth actor-critic parameter split: body 172544 + pi 2570 + v 257 = 175371 (matches K11-A-NetDepth-FixedLR class).
- D1/D3 use historical `nets17.ActorCritic17` 2-hidden-layer network (109579 trainable parameters), read-only import.
