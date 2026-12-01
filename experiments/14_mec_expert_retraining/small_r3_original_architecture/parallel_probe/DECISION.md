# Parallel probe decision — 2026-11-30

## Rule (from the task spec)

Continue in parallel only if GPU memory is safe, no CUDA OOM, Large-R4
throughput does not sustain a >5% drop, its per-epoch ETA does not rise,
CPU/data-loading/storage do not contend, and Large checkpoints keep saving.
Any failure → stop Small and switch to serial. Large first.

## Baseline — Large-R4 alone

10-minute sample `baseline_large_alone.jsonl`, 2026-11-30 10:45:44–10:55:34:

| Metric | Value |
|---|---|
| Large sec/update | 0.8712 |
| Large epoch estimate | 142.36 min |
| GPU used / free | 26,508 / 5,593 MiB |
| GPU util mean | 91.7% |
| Temp / power mean | 63.2°C / 438 W |

## Probe — Large-R4 + Small-R3

2026-11-30 10:58:40 → 11:08 (stopped at the threshold, before the 15-min cap):

| Metric | Value |
|---|---|
| Large sec/update (updates 3800→4200) | **0.92** |
| Large epoch estimate | **150.33 min** |
| **Large slowdown** | **+5.60%** (> 5% limit) |
| Small sec/update / rate | 0.1575 / 6.35 updates/s |
| Small GPU memory | 854 MiB |
| GPU used / free (min) | 27,368 / 4,733 MiB |
| System load | ~22–25 (32 cores), **~40% iowait**, 8 D-state |
| OOM / NaN / CUDA error | none |

## Decision

**STOP Small-R3 and switch to serial.** The sustained +5.60% Large slowdown
crosses the 5% threshold; the probe also showed ~40% I/O wait from the two
trainers reading the same memmap. Small-R3 stays `QUEUED` until Large-R4
completes all epochs and the 2,498-task Val-Seen closed-loop evaluation.

Large-R4 was not modified. After the probe stopped, GPU usage returned to
26,509 MiB used / 5,593 MiB free (Large + the 558 MiB llama-server only).

Artifacts: `probe_gpu.jsonl`, `probe_meta.txt`, `train.log`, `verdict.json`,
`../baseline_large_alone.jsonl`, `../../dual_training_monitor/baseline.json`.

## 2026-11-30 ~16:01 — user override: parallel authorized

The user reviewed the +5.60% probe slowdown and explicitly accepted it.
Parallel training of Large-R4 and Small-R3 is now authorized. Small-R3 starts
from random init with the Stage 14 protocol (batch 128 × accum 1, 8 workers).
Monitoring continues; if Large slowdown exceeds ~10%, or OOM/CUDA errors
appear, reassess immediately and report to the user.

## Post-probe recovery

After the probe stopped, the next Large interval (update 4400→4600) was
0.885 s/update (+1.6% vs baseline), and GPU usage returned to
26,509 MiB used / 5,593 MiB free. The last-5-point average still includes
probe-tail points; it converges back to ~0.87 as clean intervals accumulate.
