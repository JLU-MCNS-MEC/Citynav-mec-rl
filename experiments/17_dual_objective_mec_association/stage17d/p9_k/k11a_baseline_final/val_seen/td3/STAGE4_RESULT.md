# K11-A-Baseline-Final Stage 4 — Val-Seen Result: TD3-NetDepth-FixedLR-C1

- Generated (Beijing): 2026-12-27 23:47:01
- Algorithm: TD3; C1-selected checkpoint: Episode 1000; `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_1000.pt` SHA256 `83541e9d973a58182c2daf7412c4654320685706288615fc9fa4bc2e41a57e93`
- Val-Seen tasks: 2498/2498 continuous (no sharding), deterministic closed-loop, original K11-A 159-d state, frozen experts/predictors, original K10-A reward.
- AvgReward = 0.6081866908; SR = 41.7934% (1044/2498); L_success = 144.9441 ms; C_success = 6103.17 ms; SLE = 0.281636
- Success+failure=2498; zero-service=0; reward formula max abs err=8.327e-16; SLE two-formula abs diff=5.551e-17.
- Action distribution: max node share=1.0000, high-concentration task share=1.0000, expert frequencies={"small": 1.0, "medium": 0.0, "ts": 0.0, "tm": 0.0, "large": 0.0}
- Detailed metrics JSON: `val_seen/{algo}/stage4_metrics.json`; per-task log: `val_seen/per_task/{algo}.csv.gz`; server raw journal: `/data/citynav_mec/runs/p9_k/k11a_baseline_final/val_seen/td3/journal.jsonl`.
