# K11-A-TD3-T1-LR5e5-B128 — Stage Report Episode 4000

- Generated: 2026-12-28 18:20:11
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 4000/5000 episodes; last episode=4000; DONE=False
- Actual config: algorithm=td3; hidden_dims=[256, 256, 256]; LR=5e-05/5e-05 fixed; batch=128; episodes=5000; seed=42; TD3 policy_delay=2; target policy smoothing categorical; exploration epsilon schedule unchanged
- Last row actual LR actor/critic=5e-05/5e-05; actual_batch_size=128; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=8.881784197001252e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.549082, SR=47.60%, L=176.4183057115865 ms, C=7746.571194394273 ms, SLE_train=0.2870559945828909, max_node_share_mean=0.20031624328547348, action_entropy=0.922505839035492
- Last100 (n=100): Reward=0.613669, SR=42.00%, L=136.84823596314112 ms, C=5456.369125218273 ms, SLE_train=0.29067841701483166, max_node_share_mean=0.9436442687887644, action_entropy=0.11089912532751857
- Last200 (n=200): Reward=0.600485, SR=41.50%, L=151.20843106559775 ms, C=6453.608005633268 ms, SLE_train=0.27380912749249803, max_node_share_mean=0.9348655972625582, action_entropy=0.12741791551147094
- Last500 (n=500): Reward=0.595800, SR=40.00%, L=152.51376924977419 ms, C=6510.232180083907 ms, SLE_train=0.2627376076752032, max_node_share_mean=0.9030760238590299, action_entropy=0.18471703923495475
- Last1000 (n=1000): Reward=0.596775, SR=42.80%, L=150.29873412471764 ms, C=6334.051553233661 ms, SLE_train=0.2832623190378969, max_node_share_mean=0.8513949089921007, action_entropy=0.267758168701914
- Last500 action concentration: {"max_node_share_mean": 0.9031460522272206, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.18454221450921918, "expert_selection_counts": {"small": 26870, "medium": 628, "ts": 673, "tm": 657, "large": 638}, "feasible_action_count_mean": 9.978699075268315}

## TD3 diagnostics (last500 means unless noted)

- Q_mean=0.6794675245085632; Q_max max=1.2150033712387085; Q1_mean=0.6862472867785662; Q2_mean=0.6862342470599374; Q1-Q2 abs diff=0.011994242224737653; TargetQ_mean=0.6867388637364992; TD_error=0.017171866187865197; critic_loss=0.000945647675728366; actor_loss=-0.6815334481264644; grad_norm=0.07118943910450463
- policy_delay=2; total critic_updates=63636.0; actor_updates=31818.0; target_updates=31818.0
- exploration_noise(last)=0.050000000000000044; deterministic max_prob mean=0.9999999946174772; action agreement(executed vs deterministic) mean=0.9010760238590299; exploration step fraction=0.11005280201120674
- last row executed_actions/deterministic_actions counts: executed={'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 49, '6': 1, '7': 0, '8': 0, '9': 0}; deterministic={'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 50, '6': 0, '7': 0, '8': 0, '9': 0}; actor_output_distribution_mean(last)=[1.5097821721987704e-10, 4.2691978424658217e-10, 1.0109080766929068e-10, 1.2520741266702772e-10, 3.0548813499675643e-10, 1.0, 7.990920385392286e-09, 6.057392741912194e-11, 7.21493213264035e-11, 3.8503160399577794e-11]
- Note: exploration noise is original epsilon-greedy exploration; deterministic action is argmax of actor logits after removing exploration. Offline deterministic action diagnostics at checkpoints 3000/3500/4000/4500/5000 are generated separately (fixed seeded probe set from prior TD3 audit, no new environment rollout).

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', 'a95a903cf5179325'), ('stage_1000.pt', '8bc7d6623c36bd36'), ('stage_1500.pt', 'e6fec7386bf8b70b'), ('stage_2000.pt', 'f148b049d613261f'), ('stage_2500.pt', 'dca957d0deac78e9'), ('stage_3000.pt', '72a6c6e441da94d1'), ('stage_3500.pt', 'faeb6f3d2d5272c1'), ('stage_4000.pt', '0a62d09b47355861')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/T1_ep4000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`
