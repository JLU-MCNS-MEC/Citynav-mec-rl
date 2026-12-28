# K11-A-TD3-T1-LR5e5-B128 — FINAL Task Report

- Generated: 2026-12-28 19:04:45
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 5000/5000 episodes; last episode=5000; DONE=True
- Actual config: algorithm=td3; hidden_dims=[256, 256, 256]; LR=5e-05/5e-05 fixed; batch=128; episodes=5000; seed=42; TD3 policy_delay=2; target policy smoothing categorical; exploration epsilon schedule unchanged
- Last row actual LR actor/critic=5e-05/5e-05; actual_batch_size=128; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=8.881784197001252e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.549082, SR=47.60%, L=176.4183057115865 ms, C=7746.571194394273 ms, SLE_train=0.2870559945828909, max_node_share_mean=0.20031624328547348, action_entropy=0.922505839035492
- Last100 (n=100): Reward=0.594506, SR=36.00%, L=149.9609057229069 ms, C=5925.432273327917 ms, SLE_train=0.23853166636444542, max_node_share_mean=0.9535387680618548, action_entropy=0.0949552585749244
- Last200 (n=200): Reward=0.604343, SR=37.00%, L=144.04540466719249 ms, C=5363.003607249344 ms, SLE_train=0.25008220061456227, max_node_share_mean=0.9537025514981847, action_entropy=0.09323859743473871
- Last500 (n=500): Reward=0.607011, SR=42.80%, L=146.02191658077595 ms, C=5871.276821053337 ms, SLE_train=0.28738089433271274, max_node_share_mean=0.9538107544386019, action_entropy=0.09198063760886083
- Last1000 (n=1000): Reward=0.602494, SR=40.10%, L=147.3985822343769 ms, C=6012.60102258301 ms, SLE_train=0.2680096291790335, max_node_share_mean=0.9541706186230292, action_entropy=0.09198112414747703
- Last500 action concentration: {"max_node_share_mean": 0.9537574850950664, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.09208097293653021, "expert_selection_counts": {"small": 27664, "medium": 291, "ts": 318, "tm": 274, "large": 293}, "feasible_action_count_mean": 9.978883993848742}

## TD3 diagnostics (last500 means unless noted)

- Q_mean=0.6765160525031478; Q_max max=1.2150033712387085; Q1_mean=0.683977535037367; Q2_mean=0.6838896068662662; Q1-Q2 abs diff=0.012120396930387904; TargetQ_mean=0.6852933407747371; TD_error=0.016805838934583008; critic_loss=0.000845567272819458; actor_loss=-0.6797968313193121; grad_norm=0.07068023447905995
- policy_delay=2; total critic_updates=78400.0; actor_updates=39200.0; target_updates=39200.0
- exploration_noise(last)=0.05; deterministic max_prob mean=0.9999999989285562; action agreement(executed vs deterministic) mean=0.9518107544386019; exploration step fraction=0.05331510439931489
- last row executed_actions/deterministic_actions counts: executed={'0': 1, '1': 0, '2': 1, '3': 0, '4': 0, '5': 76, '6': 2, '7': 0, '8': 0, '9': 0}; deterministic={'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 80, '6': 0, '7': 0, '8': 0, '9': 0}; actor_output_distribution_mean(last)=[1.6221262670763903e-10, 4.1762289564040155e-10, 1.1119097964411295e-10, 1.3607326901539375e-10, 3.2266390540339197e-10, 1.0, 6.768043203653207e-09, 6.728192215605527e-11, 7.764664078802746e-11, 4.2161475265894977e-11]
- Note: exploration noise is original epsilon-greedy exploration; deterministic action is argmax of actor logits after removing exploration. Offline deterministic action diagnostics at checkpoints 3000/3500/4000/4500/5000 are generated separately (fixed seeded probe set from prior TD3 audit, no new environment rollout).

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', 'a95a903cf5179325'), ('stage_1000.pt', '8bc7d6623c36bd36'), ('stage_1500.pt', 'e6fec7386bf8b70b'), ('stage_2000.pt', 'f148b049d613261f'), ('stage_2500.pt', 'dca957d0deac78e9'), ('stage_3000.pt', '72a6c6e441da94d1'), ('stage_3500.pt', 'faeb6f3d2d5272c1'), ('stage_4000.pt', '0a62d09b47355861'), ('stage_4500.pt', '01516e2126a80241'), ('stage_5000.pt', '658a676ae2127c1f')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/T1_ep5000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`

## Final task status

- Task reached target episodes: 5000/5000; no automatic extension. Training-only; no Dev-300/C1/Val-Seen/Test/closed-loop.
- Server run dir: `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-TD3-T1-LR5e5-B128` (large checkpoints stay on server; SHA manifest above).
