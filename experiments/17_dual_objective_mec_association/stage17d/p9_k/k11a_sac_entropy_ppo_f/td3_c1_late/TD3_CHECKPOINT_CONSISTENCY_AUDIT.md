# TD3 Checkpoint Consistency Audit (Late C1 3500–6000)

- Generated: 2026-12-28 10:32:03
- Scope: no retraining; read-only reuse of six checkpoints and existing Dev-300 complete/per-task/journals; independent CPU load and actor-logit probe.

## Key conclusion

- The six checkpoints have **different checkpoint SHA256, different actor parameter hashes, different model_param_sha256 in each separate eval process, and different logits on the seeded 500-state probe**.
- Yet every checkpoint's deterministic Dev-300 trajectory is identical because **the actor selects MEC node 5 / expert small at every service decision** (max_node_share=1.0, entropy=0, 15972 decisions each). Training also shows severe concentration late (5501–6000 max_node_share mean=0.954583).
- Therefore identical Dev-300 metrics are genuine policy saturation/concentration, not a loading/cache/export/action-mapping bug.

## 12 required checks

| Check | Pass | Evidence |
|---|---|---|
| 01_each_checkpoint_actually_loaded | ✅ | {'3500': {'complete_path': '/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt', 'sha_match': True, 'audit_pass': True, 'n_rows': 300}, '4000': {'complete_path': '/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_4000.pt', 'sha_match': True, 'audit_pass': True, 'n_rows': 300}, '4500': {'complete_path': '/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_4500.pt', 'sha_match': True, 'audit_pass': True, 'n_rows': 300}, '5000': {'complete_path': '/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_5000.pt', 'sha_match': True, 'audit_pass': T |
| 02_checkpoint_sha256_distinct | ✅ | {'3500': '767c64db7564ecdc7a11', '4000': '6cf537bae9e2fb66c7b9', '4500': 'd0484ffb561f771c3fea', '5000': 'e26911317e6ab5145f13', '5500': 'c182af86c9610986dd67', '6000': '13be23afd35e03f408da'} |
| 03_actor_parameters_distinct | ✅ | {'3500': 'a7e7660fb8f3465562b6', '4000': '36e2ab9a44abad825193', '4500': 'efcda97a668e5f0334a2', '5000': '095868f7535cec9f4d56', '5500': '6f606427713c46f5e767', '6000': '2d86f7cc8ee1dda7903d'} |
| 04_no_same_actor_instance_reused | ✅ | {'3500': 'a5efd276f9b0e55f2031', '4000': '0046317824110faca479', '4500': 'ca0839240ee20e0eb4d5', '5000': '3310a275d6c35784b6c0', '5500': '6002668b2868dd21c07c', '6000': '05c775f841f288dc206d'} |
| 05_loading_paths_and_sha_correct | ✅ | {'3500': True, '4000': True, '4500': True, '5000': True, '5500': True, '6000': True} |
| 06_no_reused_same_eval_cache | ✅ | {'3500': {'journal_path': '/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep3500/journal.jsonl', 'journal_sha256': 'b7ca58b8143b0e8096a0', 'rows': 300}, '4000': {'journal_path': '/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep4000/journal.jsonl', 'journal_sha256': '2202aaf20d32f5168357', 'rows': 300}, '4500': {'journal_path': '/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep4500/journal.jsonl', 'journal_sha256': '61aa7fd8bf1e70f1243c', 'rows': 300}, '5000': {'journal_path': '/data/citynav_mec/runs/p9_k/k11a_baseline_final/dev300/td3/ep5000/journal.jsonl', 'journal_sha256': 'd6420e00cb021f37d81c', 'rows': 300}, '5500': {'journal_path': '/data/citynav_mec |
| 07_no_duplicate_result_export | ✅ | {'3500': {'job_id': 'dev300:td3:ep3500', 'n_rows': 300, 'per_task_gz_sha256': 'f7fe1c7d7922a258'}, '4000': {'job_id': 'dev300:td3:ep4000', 'n_rows': 300, 'per_task_gz_sha256': '75ddce678538e009'}, '4500': {'job_id': 'dev300:td3:ep4500', 'n_rows': 300, 'per_task_gz_sha256': '36239492facba674'}, '5000': {'job_id': 'dev300:td3:ep5000', 'n_rows': 300, 'per_task_gz_sha256': '42535f3db339397a'}, '5500': {'job_id': 'dev300:td3:ep5500', 'n_rows': 300, 'per_task_gz_sha256': '241f037c900625a5'}, '6000': {'job_id': 'dev300:td3:ep6000', 'n_rows': 300, 'per_task_gz_sha256': 'fa7fb67b50e5f9bf'}} |
| 08_deterministic_actor_long_term_concentrated_one_mec | ✅ | {'3500': {'mec_selection_counts': {'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 15972, '6': 0, '7': 0, '8': 0, '9': 0}, 'expert_selection_counts': {'large': 0, 'medium': 0, 'small': 15972, 'tm': 0, 'ts': 0}, 'total_service_decisions': 15972, 'max_node_share': 1.0, 'node_with_max_share': '5', 'expert_with_max_share': 'small', 'action_entropy_norm': -0.0, 'unique_actions_used': ['5']}, '4000': {'mec_selection_counts': {'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 15972, '6': 0, '7': 0, '8': 0, '9': 0}, 'expert_selection_counts': {'large': 0, 'medium': 0, 'small': 15972, 'tm': 0, 'ts': 0}, 'total_service_decisions': 15972, 'max_node_share': 1.0, 'node_with_max_share': '5', 'expert_with_max_shar |
| 09_logits_different_across_checkpoints | ✅ | {'4000': {'max_abs_diff': 0.3251514434814453, 'mean_abs_diff': 0.03395513445138931}, '4500': {'max_abs_diff': 0.5291967391967773, 'mean_abs_diff': 0.05507817491889}, '5000': {'max_abs_diff': 0.5956153869628906, 'mean_abs_diff': 0.061931245028972626}, '5500': {'max_abs_diff': 0.7693576812744141, 'mean_abs_diff': 0.0798347070813179}, '6000': {'max_abs_diff': 0.9584550857543945, 'mean_abs_diff': 0.09927461296319962}} |
| 10_discrete_actions_same_across_checkpoints | ✅ | {'4000': {'argmax_agreement_probe': 1.0, 'task_rows_different': 0}, '4500': {'argmax_agreement_probe': 1.0, 'task_rows_different': 0}, '5000': {'argmax_agreement_probe': 1.0, 'task_rows_different': 0}, '5500': {'argmax_agreement_probe': 1.0, 'task_rows_different': 0}, '6000': {'argmax_agreement_probe': 1.0, 'task_rows_different': 0}} |
| 11_dev300_task_actions_identical | ✅ | {'4000': {'journal_values_equal': True, 'per_task_values_equal': True}, '4500': {'journal_values_equal': True, 'per_task_values_equal': True}, '5000': {'journal_values_equal': True, 'per_task_values_equal': True}, '5500': {'journal_values_equal': True, 'per_task_values_equal': True}, '6000': {'journal_values_equal': True, 'per_task_values_equal': True}} |
| 12_no_action_mapping_anomaly | ✅ | {'node5_mechanism_expert': 'small (consistent for all tasks)', 'all_rows_no_feasible_count_zero': True, 'total_service_decisions': '15972 per checkpoint'} |

## Candidate metrics and selection

| Episode | AvgReward | SR% | Success L(ms) | Cum L(ms) | SLE(aux) | Checkpoint SHA256 |
|---:|---:|---:|---:|---:|---:|---|
| 3500 | 0.622920958657 | 46.333333 | 139.358460 | 5548.842827 | 0.318052 | `767c64db7564ecdc7a11d681...` |
| 4000 | 0.622920958657 | 46.333333 | 139.358460 | 5548.842827 | 0.318052 | `6cf537bae9e2fb66c7b95497...` |
| 4500 | 0.622920958657 | 46.333333 | 139.358460 | 5548.842827 | 0.318052 | `d0484ffb561f771c3fea4651...` |
| 5000 | 0.622920958657 | 46.333333 | 139.358460 | 5548.842827 | 0.318052 | `e26911317e6ab5145f1316f6...` |
| 5500 | 0.622920958657 | 46.333333 | 139.358460 | 5548.842827 | 0.318052 | `c182af86c9610986dd670218...` |
| 6000 | 0.622920958657 | 46.333333 | 139.358460 | 5548.842827 | 0.318052 | `13be23afd35e03f408da77e2...` |

- **Selected**: Episode **3500** — `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_3500.pt`; SHA256 `767c64db7564ecdc7a11d681482342428d863c3442ec9e698a67e4304b414433`.
- Val-Seen full 2498 test for this selected checkpoint will be run fresh and stored separately under `/data/citynav_mec/runs/p9_k/k11a_sac_entropy_ppo_f/td3_c1_late/val_seen_2498_ep3500`; old Episode 1000 test is not overwritten.
