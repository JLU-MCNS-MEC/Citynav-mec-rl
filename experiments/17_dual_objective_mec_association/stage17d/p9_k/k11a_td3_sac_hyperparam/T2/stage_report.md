# K11-A-TD3-T2-LR1e4-B64 — Stage Report Episode 1000

- Generated: 2026-12-28 16:01:46
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 1000/5000 episodes; last episode=1000; DONE=False
- Actual config: algorithm=td3; hidden_dims=[256, 256, 256]; LR=0.0001/0.0001 fixed; batch=64; episodes=5000; seed=42; TD3 policy_delay=2; target policy smoothing categorical; exploration epsilon schedule unchanged
- Last row actual LR actor/critic=0.0001/0.0001; actual_batch_size=64; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=6.661338147750939e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.549058, SR=47.60%, L=176.43263233674915 ms, C=7746.9007067730145 ms, SLE_train=0.28704065076734164, max_node_share_mean=0.20033128087945842, action_entropy=0.9224267243740112
- Last100 (n=100): Reward=0.561304, SR=45.00%, L=168.5125938691076 ms, C=8516.627131902818 ms, SLE_train=0.2793809987075285, max_node_share_mean=0.3146038186052914, action_entropy=0.8631060200038774
- Last200 (n=200): Reward=0.568427, SR=47.50%, L=166.35114934660314 ms, C=7994.3363113399755 ms, SLE_train=0.2972122091358179, max_node_share_mean=0.31009230215385103, action_entropy=0.8604399024831801
- Last500 (n=500): Reward=0.570977, SR=52.40%, L=166.60028205801092 ms, C=7499.7433156370125 ms, SLE_train=0.3275782674536052, max_node_share_mean=0.27941283692976515, action_entropy=0.8796349588051009
- Last1000 (n=1000): Reward=0.560018, SR=50.00%, L=171.2804807906903 ms, C=7617.390233817749 ms, SLE_train=0.3073094591104734, max_node_share_mean=0.23987205890461177, action_entropy=0.901030841589556
- Last500 action concentration: {"max_node_share_mean": 0.27942623485401863, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.8795577677944151, "expert_selection_counts": {"small": 10733, "medium": 5301, "ts": 5338, "tm": 5167, "large": 5333}, "feasible_action_count_mean": 9.97944954238517}

## TD3 diagnostics (last500 means unless noted)

- Q_mean=0.3325651043492166; Q_max max=1.3712456226348877; Q1_mean=0.33940948642009683; Q2_mean=0.33943623967536996; Q1-Q2 abs diff=0.013447501866514075; TargetQ_mean=0.33963629989036664; TD_error=0.03610274432574467; critic_loss=0.005404783931848972; actor_loss=-0.3363197609189761; grad_norm=0.1021945486829621
- policy_delay=2; total critic_updates=15882.0; actor_updates=7941.0; target_updates=7941.0
- exploration_noise(last)=0.7626781695423857; deterministic max_prob mean=0.9999920863951572; action agreement(executed vs deterministic) mean=0.26081495545915817; exploration step fraction=0.8225938860360461
- last row executed_actions/deterministic_actions counts: executed={'0': 5, '1': 7, '2': 6, '3': 8, '4': 9, '5': 33, '6': 6, '7': 9, '8': 6, '9': 8}; deterministic={'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 97, '6': 0, '7': 0, '8': 0, '9': 0}; actor_output_distribution_mean(last)=[1.1374155248812508e-09, 1.225592733444688e-06, 3.05575791703535e-09, 9.473242021299156e-09, 7.730372953446656e-09, 0.999998688083334, 8.24491664128725e-08, 1.1518442608650355e-09, 1.1375174110210966e-09, 3.0411338145622563e-10]
- Note: exploration noise is original epsilon-greedy exploration; deterministic action is argmax of actor logits after removing exploration. Offline deterministic action diagnostics at checkpoints 3000/3500/4000/4500/5000 are generated separately (fixed seeded probe set from prior TD3 audit, no new environment rollout).

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', '7b847834dc23b400'), ('stage_1000.pt', '3dd76102aaf48cfa')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/T2_ep1000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`
