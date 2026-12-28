# K11-A-TD3-T2-LR1e4-B64 — Stage Report Episode 4000

- Generated: 2026-12-28 18:23:29
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 4000/5000 episodes; last episode=4000; DONE=False
- Actual config: algorithm=td3; hidden_dims=[256, 256, 256]; LR=0.0001/0.0001 fixed; batch=64; episodes=5000; seed=42; TD3 policy_delay=2; target policy smoothing categorical; exploration epsilon schedule unchanged
- Last row actual LR actor/critic=0.0001/0.0001; actual_batch_size=64; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=8.881784197001252e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.549058, SR=47.60%, L=176.43263233674915 ms, C=7746.9007067730145 ms, SLE_train=0.28704065076734164, max_node_share_mean=0.20033128087945842, action_entropy=0.9224267243740112
- Last100 (n=100): Reward=0.613669, SR=42.00%, L=136.84823596314112 ms, C=5456.369125218273 ms, SLE_train=0.29067841701483166, max_node_share_mean=0.9436442687887644, action_entropy=0.11089912532751857
- Last200 (n=200): Reward=0.600485, SR=41.50%, L=151.20843106559775 ms, C=6453.608005633268 ms, SLE_train=0.27380912749249803, max_node_share_mean=0.9348655972625582, action_entropy=0.12741791551147094
- Last500 (n=500): Reward=0.595800, SR=40.00%, L=152.51376924977419 ms, C=6510.232180083907 ms, SLE_train=0.2627376076752032, max_node_share_mean=0.9030760238590299, action_entropy=0.18471703923495475
- Last1000 (n=1000): Reward=0.596775, SR=42.80%, L=150.29873412471764 ms, C=6334.051553233661 ms, SLE_train=0.2832623190378969, max_node_share_mean=0.8513949089921007, action_entropy=0.267758168701914
- Last500 action concentration: {"max_node_share_mean": 0.9031460522272206, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.18454221450921918, "expert_selection_counts": {"small": 26870, "medium": 628, "ts": 673, "tm": 657, "large": 638}, "feasible_action_count_mean": 9.978699075268315}

## TD3 diagnostics (last500 means unless noted)

- Q_mean=0.6752540671115875; Q_max max=1.3712456226348877; Q1_mean=0.6827641971960059; Q2_mean=0.6827810064689368; Q1-Q2 abs diff=0.013433689469747262; TargetQ_mean=0.6840883647993854; TD_error=0.01876604935791644; critic_loss=0.0009971309750884969; actor_loss=-0.6784652663796442; grad_norm=0.054655530711574925
- policy_delay=2; total critic_updates=63636.0; actor_updates=31818.0; target_updates=31818.0
- exploration_noise(last)=0.050000000000000044; deterministic max_prob mean=0.9999999999956651; action agreement(executed vs deterministic) mean=0.9010760238590299; exploration step fraction=0.11005280201120674
- last row executed_actions/deterministic_actions counts: executed={'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 49, '6': 1, '7': 0, '8': 0, '9': 0}; deterministic={'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 50, '6': 0, '7': 0, '8': 0, '9': 0}; actor_output_distribution_mean(last)=[3.461381612107975e-12, 4.5590526631666963e-10, 8.407096005686245e-12, 2.8863631281079992e-11, 2.262195638279285e-11, 1.0, 4.3934080498631013e-10, 3.0502019302252466e-12, 2.7511843115625956e-12, 7.68071556266829e-13]
- Note: exploration noise is original epsilon-greedy exploration; deterministic action is argmax of actor logits after removing exploration. Offline deterministic action diagnostics at checkpoints 3000/3500/4000/4500/5000 are generated separately (fixed seeded probe set from prior TD3 audit, no new environment rollout).

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', '7b847834dc23b400'), ('stage_1000.pt', '3dd76102aaf48cfa'), ('stage_1500.pt', '18ad4a8d3a945bb2'), ('stage_2000.pt', '48daeee34e41a6e6'), ('stage_2500.pt', 'be40d8e19dc6119f'), ('stage_3000.pt', '0ad54dff12c0373b'), ('stage_3500.pt', '3cf8e27ddcd32b25'), ('stage_4000.pt', '186003239b710f6e')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/T2_ep4000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`
