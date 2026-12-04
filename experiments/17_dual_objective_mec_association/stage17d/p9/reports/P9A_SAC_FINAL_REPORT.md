# P9-A SAC final report (linear reward, delay weight 0.3)

Completed 4,000 episodes after the 2026-12-04 host-outage recovery.
Resume: last valid checkpoint ep3200; history was backed up and trimmed to
3200; the run continued from 3201. No episode was retrained from zero.

## Final 500 blocks

| Block | Reward | SR | Cumulative E2E | Step latency | Regret |
|---|---:|---:|---:|---:|---:|
| 1 (1–500) | 0.2357 | 57.4% | 11.28 s | 160.0 ms | 69.4 ms |
| 2 (501–1000) | 0.1742 | 50.4% | 10.99 s | 154.7 ms | 63.7 ms |
| 3 (1001–1500) | 0.1832 | 53.6% | 11.76 s | 153.9 ms | 62.1 ms |
| 4 (1501–2000) | 0.1965 | 53.2% | 11.19 s | 150.8 ms | 59.4 ms |
| 5 (2001–2500) | 0.2014 | 53.0% | 10.96 s | 150.6 ms | 60.2 ms |
| 6 (2501–3000) | 0.2321 | 54.4% | 10.40 s | 149.6 ms | 59.4 ms |
| 7 (3001–3500) | 0.2292 | 53.2% | 10.09 s | ~149 ms | 55.2 ms |
| 8 (3501–4000) | **0.2291** | **51.4%** | **9.50 s** | ~149 ms | **53.1 ms** |

Last vs first: reward −0.0065 (−2.8%), SR −6.0 pp, E2E −1.78 s (−15.8%),
Regret −16.3 ms. Final MA100: reward 0.209±0.069, SR 0.533±0.052,
E2E 10772 ms, Regret 60.1 ms.

## Dev-300

| Episode | Reward | SR | E2E | Regret |
|---:|---:|---:|---:|---:|
| 500 | 0.2705 | 57.3% | 10.10 s | 56.3 ms |
| 1000 | 0.2312 | 56.0% | 10.96 s | 57.8 ms |
| 1500 | **0.2775** | **60.7%** | 10.97 s | 61.7 ms |
| 2000 | 0.2231 | 54.3% | 10.68 s | 57.5 ms |
| 2500 | 0.2419 | 55.7% | 10.49 s | 61.2 ms |
| 3000 | 0.2708 | 58.0% | 10.31 s | 54.1 ms |
| 3500 | 0.2042 | 48.7% | 9.41 s | 52.1 ms |
| **4000** | **0.2648** | **55.0%** | **9.51 s** | 56.4 ms |

Final Dev: success delay 6.97 s, failure delay 12.61 s; 165 successes,
102 out-of-bounds, 24 premature-stop, 9 step-cap.

Paired successful-task delay difference vs fixed references:
Fixed-Large **+266.7 ms**, Max-Quality +378.0 ms, Max-Rate +2280.1 ms,
Min-Latency +2451.1 ms, Random −1248.9 ms.

## Interpretation

- Cumulative E2E and Regret decline together, but SR also declines from the
  first block (57.4%→51.4%) and the final Dev SR is 55.0%. The lower E2E is
  therefore not a clean joint SR+latency improvement; failures end earlier
  (failure delay 12.61 s vs success 6.97 s).
- The final policy is still slower than Fixed-Large/Max-Quality on paired
  successful Dev tasks (+0.27/+0.38 s) and lower in Dev Reward
  (0.2648 vs 0.3151/0.2831).
- Alpha remained at its upper bound 0.001; entropy fell to ~0.27 while the
  target was ~1.15. Entropy bonus (~2e-4) is far below environmental reward
  magnitude and no longer dominates; no NaN/Inf/OOM or node collapse.
- Conclusion: linear 0.3 SAC reduces measured latency but does not achieve
  stable joint success-rate and latency improvement over fixed association.

Figures: `figures/p9_sac_final_ma100.png`; data: `runs/sac/history.jsonl`,
`dev.jsonl`, `dev_tasks.jsonl`, `reports/P9_SNAPSHOT.json`.
