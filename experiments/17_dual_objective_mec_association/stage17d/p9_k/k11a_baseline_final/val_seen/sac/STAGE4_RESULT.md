# K11-A-Baseline-Final Stage 4 — Val-Seen Result: SAC-NetDepth-FixedLR-C1

- Generated (Beijing): 2026-12-28 00:15:38
- Algorithm: SAC; C1-selected checkpoint: Episode 3000; `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-SAC/stage_3000.pt` SHA256 `a71fae4138f00f86debb81736f1f4ce22fd311a893244ebb69f778c54f840782`
- Val-Seen tasks: 2498/2498 continuous (no sharding), deterministic closed-loop, original K11-A 159-d state, frozen experts/predictors, original K10-A reward.
- AvgReward = 0.7013880125; SR = 46.3571% (1158/2498); L_success = 106.8949 ms; C_success = 4433.76 ms; SLE = 0.352076
- Success+failure=2498; zero-service=0; reward formula max abs err=6.661e-16; SLE two-formula abs diff=0.000e+00.
- Action distribution: max node share=0.2603, high-concentration task share=0.3619, expert frequencies={"small": 0.16978681278492747, "medium": 0.1916099701752284, "ts": 0.19323047044951544, "tm": 0.34985781213546624, "large": 0.09551493445486245}
- Detailed metrics JSON: `val_seen/{algo}/stage4_metrics.json`; per-task log: `val_seen/per_task/{algo}.csv.gz`; server raw journal: `/data/citynav_mec/runs/p9_k/k11a_baseline_final/val_seen/sac/journal.jsonl`.
