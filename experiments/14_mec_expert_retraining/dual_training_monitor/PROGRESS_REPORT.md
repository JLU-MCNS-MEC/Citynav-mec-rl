Stage 14 · Large-R4 / Small-R3

Timestamp: 2026-12-01T09:11:30+08:00

[Large-R4]
Status: STOPPED
Current Epoch: 18 / 19
Current Step: 9800 / 9804
Latest Dev Macro-F1: 0.6233
Best Dev Macro-F1: 0.6305
Best Epoch: 16
Current LR: 5.340e-07
Optimizer Steps/s: 1.097
Estimated Epoch Duration: 2h 28m
Estimated Remaining Time: —
Estimated Completion Time: —

[Small-R3]
Status: FINISHED
Current Epoch: 19 / 19
Current Step: 9000 / 9804
Latest Train Loss: 0.5277
Latest Dev Macro-F1: 0.6051
Best Dev Macro-F1: 0.6107
Best Epoch: 16
Current LR: 1.200e-09
Optimizer Steps/s: 5.115
Estimated Remaining Time: —
Estimated Completion Time: —

[GPU]
GPU Memory: 28074 / 32607 MiB used, 4028 MiB free (Large — / Small — / other 28074)
GPU Utilization: 32% · 44°C · 145 W
CPU RAM: 51.7 GB available / 62.6 GB · load1 70.77 (32 cores) · disk free 1396 GB
Large Slowdown: — (Large training stopped)
Parallel Training: NO

[Decision]
Hold

[Evaluation]
Large-R4: FINISHED 2498 / 2498 tasks
out: /mnt/hdd2t/workspaces/Citynav-mec-rl-fixed50m/experiments/14_mec_expert_retraining/large_r4_lr_continuation/evaluation

## Large-R4 four-model table

| Ep | 旧 Large | TS | 新 TM | **新 Large** |
|---:|---:|---:|---:|---:|
| 0 | 0.5502 | 0.5820 | — | — |
| 1 | 0.6105 | 0.6249 | — | — |
| 2 | 0.5957 | 0.6010 | 0.6222 | 0.6154 |
| 3 | 0.5880 | 0.6120 | 0.6208 | 0.6105 |
| 4 | 0.5716 | 0.6119 | 0.6309 | 0.6151 |
| 5 | 0.5643 | 0.5905 | 0.6142 | 0.6061 |
| 6 | 0.5971 | 0.6286 | 0.6246 | 0.6142 |
| 7 | 0.5666 | 0.6020 | 0.6193 | 0.6144 |
| 8 | 0.5804 | 0.6219 | 0.6350 | 0.6256 |
| 9 | 0.5818 | 0.6255 | 0.6316 | 0.6194 |
| 10 | 0.6006 | 0.6218 | 0.6330 | 0.6214 |
| 11 | 0.5887 | 0.6300 | 0.6340 | 0.6244 |
| 12 | — | 0.6275 | 0.6355 | 0.6240 |
| 13 | — | 0.6454 | 0.6401 | 0.6264 |
| 14 | — | 0.6293 | 0.6247 | 0.6120 |
| 15 | — | 0.6412 | 0.6407 | 0.6266 |
| 16 | — | 0.6500 | 0.6380 | 0.6305 |
| 17 | — | 0.6454 | 0.6395 | 0.6288 |
| 18 | — | 0.6444 | 0.6331 | 0.6233 |
| 19 | — | 0.6459 | 0.6399 | — |

## Small: old Small vs Small-R3

> Old Small `val_seen` F1 is not comparable to Small-R3's internal Dev F1 (different splits).

| Ep | 旧 Small Loss | 旧 Small Acc | 新 Small Loss | 新 Small Acc | 新 Small Dev F1 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.6839 | 0.7516 | 0.6812 | 0.7527 | 0.4920 |
| 1 | 0.6262 | 0.7681 | 0.6237 | 0.7685 | 0.5591 |
| 2 | 0.6074 | 0.7719 | 0.6070 | 0.7719 | 0.5533 |
| 3 | 0.5974 | 0.7741 | 0.5974 | 0.7742 | 0.5569 |
| 4 | 0.5901 | 0.7754 | 0.5905 | 0.7753 | 0.5690 |
| 5 | 0.5841 | 0.7769 | 0.5846 | 0.7765 | 0.5677 |
| 6 | 0.5787 | 0.7782 | 0.5784 | 0.7788 | 0.5937 |
| 7 | 0.5742 | 0.7797 | 0.5738 | 0.7797 | 0.5776 |
| 8 | 0.5695 | 0.7809 | 0.5686 | 0.7811 | 0.5880 |
| 9 | 0.5645 | 0.7826 | 0.5635 | 0.7826 | 0.5938 |
| 10 | 0.5597 | 0.7837 | 0.5582 | 0.7843 | 0.5900 |
| 11 | 0.5549 | 0.7853 | 0.5532 | 0.7856 | 0.5985 |
| 12 | 0.5493 | 0.7871 | 0.5482 | 0.7878 | 0.5930 |
| 13 | 0.5438 | 0.7889 | 0.5431 | 0.7891 | 0.5980 |
| 14 | 0.5383 | 0.7906 | 0.5387 | 0.7906 | 0.5914 |
| 15 | 0.5328 | 0.7926 | 0.5351 | 0.7919 | 0.6053 |
| 16 | 0.5266 | 0.7947 | 0.5317 | 0.7930 | 0.6107 |
| 17 | — | — | 0.5298 | 0.7937 | 0.6079 |
| 18 | — | — | 0.5281 | 0.7941 | 0.6025 |
| 19 | — | — | 0.5277 | 0.7944 | 0.6051 |
