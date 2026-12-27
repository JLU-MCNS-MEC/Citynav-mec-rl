# K11-A-Baseline-Final Stage 4 — Val-Seen Result: DDPG-NetDepth-FixedLR-C1

- Generated (Beijing): 2026-12-28 00:16:56
- Algorithm: DDPG; C1-selected checkpoint: Episode 6000; `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-DDPG/stage_6000.pt` SHA256 `e41057fa57ce4c4c7a489b13f831b9c8ecb76e018cb1adac4666ac3f05272b60`
- Val-Seen tasks: 2498/2498 continuous (no sharding), deterministic closed-loop, original K11-A 159-d state, frozen experts/predictors, original K10-A reward.
- AvgReward = 0.7068820446; SR = 50.2002% (1254/2498); L_success = 107.2138 ms; C_success = 5061.78 ms; SLE = 0.380903
- Success+failure=2498; zero-service=0; reward formula max abs err=5.551e-16; SLE two-formula abs diff=5.551e-17.
- Action distribution: max node share=0.2355, high-concentration task share=0.4363, expert frequencies={"small": 0.23552432180386018, "medium": 0.20825214963335498, "ts": 0.1819069981737137, "tm": 0.37431653038907114, "large": 0.0}
- Detailed metrics JSON: `val_seen/{algo}/stage4_metrics.json`; per-task log: `val_seen/per_task/{algo}.csv.gz`; server raw journal: `/data/citynav_mec/runs/p9_k/k11a_baseline_final/val_seen/ddpg/journal.jsonl`.
