# K11-A-TD3-T2-LR1e4-B64 — FINAL Task Report

- Generated: 2026-12-28 19:09:02
- Scope: K11-A training-only (fresh Episode 0, seed42); **no Dev-300/C1/Val-Seen/Val-Unseen/Test/closed-loop**. Not closed-loop performance.
- Progress: 5000/5000 episodes; last episode=5000; DONE=True
- Actual config: algorithm=td3; hidden_dims=[256, 256, 256]; LR=0.0001/0.0001 fixed; batch=64; episodes=5000; seed=42; TD3 policy_delay=2; target policy smoothing categorical; exploration epsilon schedule unchanged
- Last row actual LR actor/critic=0.0001/0.0001; actual_batch_size=64; lr_check_ok=True
- Integrity: nonfinite update diagnostics count=0; reward identity max abs error=8.881784197001252e-16

## Current windows (original episode reward; strict complete windows)

- First500 (n=500): Reward=0.549058, SR=47.60%, L=176.43263233674915 ms, C=7746.9007067730145 ms, SLE_train=0.28704065076734164, max_node_share_mean=0.20033128087945842, action_entropy=0.9224267243740112
- Last100 (n=100): Reward=0.594506, SR=36.00%, L=149.9609057229069 ms, C=5925.432273327917 ms, SLE_train=0.23853166636444542, max_node_share_mean=0.9535387680618548, action_entropy=0.0949552585749244
- Last200 (n=200): Reward=0.604343, SR=37.00%, L=144.04540466719249 ms, C=5363.003607249344 ms, SLE_train=0.25008220061456227, max_node_share_mean=0.9537025514981847, action_entropy=0.09323859743473871
- Last500 (n=500): Reward=0.607011, SR=42.80%, L=146.02191658077595 ms, C=5871.276821053337 ms, SLE_train=0.28738089433271274, max_node_share_mean=0.9538107544386019, action_entropy=0.09198063760886083
- Last1000 (n=1000): Reward=0.602494, SR=40.10%, L=147.3985822343769 ms, C=6012.60102258301 ms, SLE_train=0.2680096291790335, max_node_share_mean=0.9541706186230292, action_entropy=0.09198112414747703
- Last500 action concentration: {"max_node_share_mean": 0.9537574850950664, "max_node_share_max": 1.0, "normalized_action_entropy_mean": 0.09208097293653021, "expert_selection_counts": {"small": 27664, "medium": 291, "ts": 318, "tm": 274, "large": 293}, "feasible_action_count_mean": 9.978883993848742}

## TD3 diagnostics (last500 means unless noted)

- Q_mean=0.6716811934062809; Q_max max=1.3712456226348877; Q1_mean=0.6800316820958324; Q2_mean=0.680575231864896; Q1-Q2 abs diff=0.014013462452699956; TargetQ_mean=0.6823632534990945; TD_error=0.018581037075981126; critic_loss=0.0009428969265311397; actor_loss=-0.6756174892930867; grad_norm=0.053535296185254815
- policy_delay=2; total critic_updates=78400.0; actor_updates=39200.0; target_updates=39200.0
- exploration_noise(last)=0.05; deterministic max_prob mean=1.0; action agreement(executed vs deterministic) mean=0.9518107544386019; exploration step fraction=0.05331510439931489
- last row executed_actions/deterministic_actions counts: executed={'0': 1, '1': 0, '2': 1, '3': 0, '4': 0, '5': 76, '6': 2, '7': 0, '8': 0, '9': 0}; deterministic={'0': 0, '1': 0, '2': 0, '3': 0, '4': 0, '5': 80, '6': 0, '7': 0, '8': 0, '9': 0}; actor_output_distribution_mean(last)=[5.523840323411015e-12, 5.235609772114014e-10, 1.3200542861493276e-11, 4.362402381604541e-11, 3.3412411986483146e-11, 1.0, 4.773917879064004e-10, 4.88682059228418e-12, 4.376772907857887e-12, 1.264866147612136e-12]
- Note: exploration noise is original epsilon-greedy exploration; deterministic action is argmax of actor logits after removing exploration. Offline deterministic action diagnostics at checkpoints 3000/3500/4000/4500/5000 are generated separately (fixed seeded probe set from prior TD3 audit, no new environment rollout).

## Checkpoints and artifacts

- Checkpoints saved (server): [('stage_500.pt', '7b847834dc23b400'), ('stage_1000.pt', '3dd76102aaf48cfa'), ('stage_1500.pt', '18ad4a8d3a945bb2'), ('stage_2000.pt', '48daeee34e41a6e6'), ('stage_2500.pt', 'be40d8e19dc6119f'), ('stage_3000.pt', '0ad54dff12c0373b'), ('stage_3500.pt', '3cf8e27ddcd32b25'), ('stage_4000.pt', '186003239b710f6e'), ('stage_4500.pt', 'b34065774b21dc6c'), ('stage_5000.pt', '0477c6633219e192')]
- Files: `training_reward_raw.csv`, `training_curves_source.csv`, `training_metrics.csv`, `history.jsonl.gz`, `config.json`, `checkpoint_manifest.csv`
- Stage/final curves: `plots/stages/T2_ep5000_stage_curves.png` / `.pdf`; source CSV `training_curves_source.csv`; export script `scripts/hp_export.py`

## Final task status

- Task reached target episodes: 5000/5000; no automatic extension. Training-only; no Dev-300/C1/Val-Seen/Test/closed-loop.
- Server run dir: `/data/citynav_mec/runs/p9_k/k11a_td3_sac_hyperparam/runs/K11-A-TD3-T2-LR1e4-B64` (large checkpoints stay on server; SHA manifest above).
