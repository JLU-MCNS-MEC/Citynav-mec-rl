# Stage 14 Small-R3 · Val-Seen Closed Loop

- Best checkpoint: `/mnt/hdd2t/workspaces/Citynav-mec-rl-fixed50m/experiments/14_mec_expert_retraining/small_r3_original_architecture/checkpoints/Small-R3/best.pt`
- SHA256: `b875e5a894308ff8143b9f28c154f7e00c95b0a72e5a95093855b9cb36e13c12`
- Best epoch: 16 · Train-Dev Macro-F1: 0.6107223211721821
- Eval: 2,498 Val-Seen (two 1,249 shards + merge)

| Metric | Small-R3 | Old Small (Stage-11) |
|---|---:|---:|
| SR | 0.43755004003202563 | 0.3467 |
| OSR | 0.4463570856685348 | 0.3519 |
| SPL | 0.4084101358384625 | 0.3269 |
| NE (m) | 92.89608614094968 | 91.61 |
| Mean steps | 70.25340272217774 | 63.02 |

Old Small was selected on Val-Seen; Small-R3 on Train-internal Dev. The two selection protocols differ.
