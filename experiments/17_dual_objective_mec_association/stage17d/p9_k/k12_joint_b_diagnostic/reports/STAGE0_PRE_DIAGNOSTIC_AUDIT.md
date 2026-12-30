# PRE_DIAGNOSTIC_AUDIT — K12-Joint-B-Diagnostic Stage 0

- Time: 2026-12-30 22:55:11 (Beijing)
- Scope: read-only audit of K12-Joint-B training artifacts (K12-A historical controls); no new training, no optimizer step, no closed-loop tests.

## Data assets (K12-Joint-B)

| Algorithm | History rows | Steps rows | Offline states | Updates rows | Step reward-sum max err | Invalid action / ID mismatch / explore mismatch |
|---|---:|---:|---:|---:|---:|---|
| PPO | 6000 | 135352 | 70 | 66 | 0.0 | 0 / 0 / 0 |
| SAC | 4000 | 289990 | 146 | 71998 | 0.0 | 0 / 0 / 0 |
| DDQN | 4000 | 272010 | 149 | 67502 | 0.0 | 0 / 0 / 0 |
| DDPG | 6000 | 142027 | 69 | 35507 | 0.0 | 0 / 0 / 0 |
| DQN | 4000 | 269524 | 150 | 66881 | 0.0 | 0 / 0 / 0 |
| TD3 | 6000 | 101051 | 54 | 25262 | 0.0 | 0 / 0 / 0 |

## Key findings

- Action encode/decode bijective over 240 actions: **True**; order id=m*24+p*6+b: **True**; DQN/DDQN step action-id decode mismatches: 0 expected (actual table above).
- DQN vs DDQN Bellman backup difference on final-checkpoint replay samples: DQN mean|double-standard|=8.98386; DDQN=0.0097243; source uses is_ddqn branch (trainer passes algo=='ddqn').
- K10NStep(5,K10Replay): replay reward identity max abs err={'dqn': 0.0, 'ddqn': 0.0}; terminal suffix handling audit recorded.
- Replay buffers: DQN/DDQN store full 159-d s/s2, 240 mask m/m2, action id a, 5-step reward, terminal flag; SAC stores s/mask/mec/pn/bn/up/ub/p_lo/b_lo/s2/mask2/p_lo2/b_lo2/r/d. PPO/DDPG/TD3 checkpoints store policy/optimizer/buffer/replay metadata per checkpoint inventory; steps logs store full physical fields for all six algorithms.
- Reward identity K12-B: max abs error={'ppo': 6.661338147750939e-16, 'sac': 6.661338147750939e-16, 'ddqn': 1.1657341758564144e-15, 'ddpg': 6.661338147750939e-16, 'dqn': 9.43689570931383e-16, 'td3': 7.771561172376096e-16}; K12-A controls all finite/identity consistent: True
- Physical model Case0 recomputation max errors: {"ppo": {"rate": 0.0, "uplink": 0.0, "service": 0.0, "total_energy": 0.0}, "sac": {"rate": 0.0, "uplink": 0.0, "service": 0.0, "total_energy": 0.0}, "ddqn": {"rate": 0.0, "uplink": 0.0, "service": 0.0, "total_energy": 0.0}, "ddpg": {"rate": 0.0, "uplink": 0.0, "service": 0.0, "total_energy": 0.0}, "dqn": {"rate": 0.0, "uplink": 0.0, "service": 0.0, "total_energy": 0.0}, "td3": {"rate": 0.0, "uplink": 0.0, "service": 0.0, "total_energy": 0.0}}.
- Offline mask240 physical feasibility match rates: {'dqn': 0.9984444444444445, 'ddqn': 0.9984340044742729, 'sac': 'mask240_not_stored_for_SAC_continuous'}
- State feature audit: 159-d K11-A state uses reference P_ref=0.1W/B_ref=5MHz for candidate latency/energy features; state lacks explicit selected-action P/B, per-node channel gains, feasible P/B lower bounds, and resource-sensitivity features. Reference latency reconstruction from state features max abs error=5.684341886080802e-14 ms.

## Data gaps / Unavailable fields

- steps.jsonl.gz does not store full 159-d state vector or full 240 mask for arbitrary historical steps; full masks/states are available in offline_states and checkpoint Replay Buffers (used for Q diagnostics); per-step exploration/action/resource/physical fields are complete for all six algorithms.
- PPO/DDPG/TD3 offline_states are only saved for Ep4500–6000 in K12-B (54–70 rows/algo); their Ep1–4000 counterfactual analysis uses complete steps logs; association-regret state decomposition for PPO/DDPG/TD3 uses available offline_states Ep4500–6000 separately (flagged, not mixed with Ep1–4000).
- Checkpoint weights/replay are read-only server-side; only manifests/SHA and diagnostic statistics are versioned in Git.

## Outputs

- audit/data_inventory.json/.csv, checkpoint_inventory.csv, action_mapping_audit.json, replay_buffer_audit.json, state_feature_audit.json, reward_identity_audit.json, physical_model_audit.json; scripts/d00_stage0_audit.py, configs/diagnostic_config.json, README.md, RECOVERY_LOG.md.
