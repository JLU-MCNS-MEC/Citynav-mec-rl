# K11-A-PPO-FixedLR Implementation & Pre-flight Audit
- Time: 2026-12-26 20:36:54
- Original PPO implementation reused: `train_p9k11.py`, `updates_p9.py`, `nets17.py`, `train17c.py`, `train_p7.py`, `k10_common.py`, `k10_ext_common.py`; own `fl_core.ppo_update_fixedlr` copies exact original `ppo_update_p9` operation order and adds logging only.
- Only change vs Original K11-A PPO: optimizer LR fixed at 2e-4 or 3e-4 for all epochs/episodes; linear decay disabled; no scheduler. All other hyperparameters/env/state/action/reward/network unchanged.
- State dim=159, action dim=10, hidden=[256,256], ActorCritic17 109579 params, Adam betas=(0.9,0.999), eps=1e-8, weight_decay=0; rollout 2048, minibatch 128, epochs 4, clip 0.2, entropy 0.001, value coef 0.5, target KL 0.02 (early stop 1.5x=0.03 preserved), grad clip 1.0, gamma 1.0, GAE lambda 0.99, seed 42.
- Task order files identical to original K11-A PPO: tasks_sha256=651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af, orders_sha256=83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d.
- Historical Original PPO 6000 audit: pass=True (see HISTORICAL_PPO_REFERENCE_AUDIT.md).
- Update identity on real historical stage_500 residual buffer: lr=0.0002: param_err=0.000e+00, opt_err=0.000e+00, logits_err=0.000e+00, pass=True; lr=0.0003: param_err=0.000e+00, opt_err=0.000e+00, logits_err=0.000e+00, pass=True

## Checks

- PASS — fixedlr_2_Architecture_ActorCritic17_256_256: {'params': 109579, 'hidden': [256, 256]}
- PASS — fixedlr_2_Initial_Optimizer_LR_0.0002: {'lr': [0.0002], 'betas': '[(0.9, 0.999)]', 'eps': [1e-08], 'wd': [0.0]}
- PASS — fixedlr_3_Architecture_ActorCritic17_256_256: {'params': 109579, 'hidden': [256, 256]}
- PASS — fixedlr_3_Initial_Optimizer_LR_0.0003: {'lr': [0.0003], 'betas': '[(0.9, 0.999)]', 'eps': [1e-08], 'wd': [0.0]}
- PASS — Fixed_LR_6000_episode_simulation: {'fixedlr_2': 0.0002, 'fixedlr_3': 0.0003}
- PASS — Historical_Original_PPO_6000_same_trajectory_contiguous: {'diffs': {'d_e': {}, 'g_d': {}, 'g_e': {}}, 'lr_dev': 0}
- PASS — Original_vs_new_update_identity_lr_0.0002: {'param_err': 0.0, 'opt_err': 0.0, 'out_err': 0.0}
- PASS — Original_vs_new_update_identity_lr_0.0003: {'param_err': 0.0, 'opt_err': 0.0, 'out_err': 0.0}
- PASS — checkpoint_save_load_roundtrip_both_variants: [{'variant': 'fixedlr_2', 'fixed_lr': 0.0002, 'param_err': 0.0, 'optimizer_err': 0.0, 'buffer_roundtrip': True, 'lr_restored': True, 'meta_roundtrip': True, 'pass': True}, {'variant': 'fixedlr_3', 'fixed_lr': 0.0003, 'param_err': 0.0, 'optimizer_err': 0.0, 'buffer_roundtrip': True, 'lr_restored': True, 'meta_roundtrip': True, 'pass': True}]
- PASS — Config_and_scope_consistency: {'tasks_sha256': '651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af', 'orders_sha256': '83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d', 'cfg_ok': True, 'scope_ok': True}
