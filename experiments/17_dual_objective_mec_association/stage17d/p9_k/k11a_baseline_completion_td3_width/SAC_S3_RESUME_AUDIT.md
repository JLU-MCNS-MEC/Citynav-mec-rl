# SAC-S3 Resume Audit (Episode 4000 → 6000)

- Generated: 2026-12-29 00:20:29
- Status: **complete**
- Source S3 checkpoint: `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-SAC-S3-Eta03-AlphaMax003/stage_4000.pt`; SHA256 `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1`
- Source `last.pt` SHA256: `d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1` (stage_4000 == last: True)
- New run dir: `/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000`; target episodes: 6000; new episodes 4001–6000.
- Source episode/global_step/updates: 4000 / 218779 / 54195.
- Source history prefix 1–4000 unchanged in new run: **True** (`fc24f8c2ffecf530bf1247a6ee32f46ca32c7b298d48bcf0a9b632f89edbb6ec` vs `fc24f8c2ffecf530bf1247a6ee32f46ca32c7b298d48bcf0a9b632f89edbb6ec`).
- Current history rows: 6000; contiguous 1..n: True; last episode: 6000; DONE: True.
- Missing/failed required state items: none.
- Restored state verified by trainer at launch: policy q1/q2/q1t/q2t/ac + log_alpha, optimizers opt_q/opt_pi/opt_alpha, replay buffer (size50,000/ptr preserved), episode/global_step/updates, task perm/ptr, numpy/perm RNGs, torch CPU+CUDA RNG, python RNG, hist_sr window; alpha NOT reset; warmup NOT rerun; optimizer/replay NOT reinitialized; reward unchanged.
- Source config: sac_alpha_max=0.003, sac_eta=0.3, lr_actor=critic=alpha=1e-4, batch128, warmup2000, replay50000, target_sync200, update_every4, tau0.005, gamma1.0, seed42.
- New output checkpoints (saved every 500): {"4500": {"path": "/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/stage_4500.pt", "exists": true, "sha256": "69b323672396d2c87a20dcac4b7048a3619ee884e80beb043de8652ca6a48f27"}, "5000": {"path": "/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/stage_5000.pt", "exists": true, "sha256": "6f7065d4acaa8f756ab68591ec55310cf724c1e0714e564ecec57d0e63b0cb82"}, "5500": {"path": "/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/stage_5500.pt", "exists": true, "sha256": "bf5d6725c2ebbff4bed5c8793f1683e27cb6dbb013db450e237e358ac7187edb"}, "6000": {"path": "/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/stage_6000.pt", "exists": true, "sha256": "407d6f9c82858e74555e045ef176b03a8952738985cea9e13b1ad632f3e91569"}}

## Source state inventory
```json
{
  "actor_policy_keys": [
    "q1",
    "q2",
    "q1t",
    "q2t",
    "ac"
  ],
  "log_alpha_present": true,
  "optimizer_keys": [
    "opt_alpha",
    "opt_pi",
    "opt_q"
  ],
  "optimizer_opt_q_state_entries": 16,
  "optimizer_opt_pi_state_entries": 8,
  "optimizer_opt_alpha_state_entries": 1,
  "replay_present": true,
  "replay_size": 50000,
  "replay_ptr": 18779,
  "task_sampling_perm_len": 1000,
  "task_sampling_ptr": 1000,
  "np_rng_present": true,
  "perm_rng_present": true,
  "torch_rng_present": true,
  "cuda_rng_states": 1,
  "numpy_rng_present": true,
  "python_rng_present": true,
  "hist_sr_window_len": 100,
  "source_episode": 4000,
  "source_global_step": 218779,
  "source_updates": 54195,
  "source_critic_updates": 54195,
  "source_alpha_log_alpha": [
    -7.32945442199707
  ],
  "source_config_alpha_max": 0.003,
  "source_config_alpha_min": 1e-05,
  "source_config_alpha_init": 0.0003,
  "source_config_eta": 0.3,
  "source_config_lr_actor": 0.0001,
  "source_config_lr_critic": 0.0001,
  "source_config_lr_alpha": 0.0001,
  "source_config_batch": 128,
  "source_config_warmup": 2000,
  "source_config_replay_cap": 50000,
  "source_config_target_sync_steps": 200,
  "source_config_update_every": 4,
  "source_config_tau": 0.005,
  "source_config_gamma": 1.0,
  "source_config_seed": 42
}
```

## Resume load verification (written by trainer at resume time)
```json
{
  "resume_checkpoint_sha256": "d69959e53ec0459ccc5417e828461649e2ee258d590d43179cc90be3ecff43d1",
  "episode": 4000,
  "start_episode": 4000,
  "global_step": 218779,
  "updates": 54195,
  "hist_sr_len": 100,
  "replay_size": 50000,
  "replay_ptr": 18779,
  "optimizer_states": {
    "opt_q": 16,
    "opt_pi": 8,
    "opt_alpha": 1
  },
  "alpha_restored": 0.0006559313624165952,
  "log_alpha_restored": -7.32945442199707,
  "policy_tensor_exact_match": true,
  "cuda_rng_restored": true,
  "verified_at": "2026-12-28 20:34:59"
}
```

## Boundary continuity (if episode 4001 already logged)
```json
{
  "episode_4000": {
    "episode": 4000,
    "sac_alpha": 0.0006559313624165952,
    "alpha_max": 0.003,
    "target_entropy": 0.6897878646850586,
    "actual_policy_entropy_mean_updates": 0.7190179725488027,
    "episode_reward": 0.664989480445374,
    "success": true,
    "actor_lr": 0.0001,
    "critic_lr": 0.0001,
    "actual_batch_size": 128
  },
  "episode_4001": {
    "episode": 4001,
    "sac_alpha": 0.0006555796135216951,
    "alpha_max": 0.003,
    "target_entropy": 0.6892939805984497,
    "actual_policy_entropy_mean_updates": 0.7028016679816775,
    "episode_reward": 0.6432100525204939,
    "success": false,
    "actor_lr": 0.0001,
    "critic_lr": 0.0001,
    "actual_batch_size": 128
  },
  "alpha_max_continuous": true,
  "lr_continuous": true
}
```

