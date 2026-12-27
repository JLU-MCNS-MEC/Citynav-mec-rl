# K11-A-Baseline-Final Stage 4 — Val-Seen Result: DDQN-NetDepth-FixedLR-C1

- Generated (Beijing): 2026-12-28 00:30:33
- Algorithm: DDQN; C1-selected checkpoint: Episode 5500; `/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-DDQN/stage_5500.pt` SHA256 `2756957aa0b9c0e736cabed3ed0ae3213fc028f6b2c7132ad12d85e4a38e961a`
- Val-Seen tasks: 2498/2498 continuous (no sharding), deterministic closed-loop, original K11-A 159-d state, frozen experts/predictors, original K10-A reward.
- AvgReward = 0.6800898861; SR = 51.5212% (1287/2498); L_success = 117.9754 ms; C_success = 5816.50 ms; SLE = 0.378452
- Success+failure=2498; zero-service=0; reward formula max abs err=7.772e-16; SLE two-formula abs diff=5.551e-17.
- Action distribution: max node share=0.2937, high-concentration task share=0.2378, expert frequencies={"small": 0.17415071385317046, "medium": 0.18616919711294538, "ts": 0.20884774223817656, "tm": 0.10145607498049657, "large": 0.32937627181521106}
- Detailed metrics JSON: `val_seen/{algo}/stage4_metrics.json`; per-task log: `val_seen/per_task/{algo}.csv.gz`; server raw journal: `/data/citynav_mec/runs/p9_k/k11a_baseline_final/val_seen/ddqn/journal.jsonl`.
