# Stage 14 MEC experts — final summary (2026-12-10)

All five experts were retrained on the 2026-12 protocol; each best checkpoint was evaluated on the full 2,498-task Val-Seen set. TS includes the 2026-12 extension to 19 epochs (best ep17); TM includes the 19-epoch extension (best unchanged).

| Model | Epochs | Current best (ep/F1) | Historical best (ep/F1) | Current SR | Historical SR | ΔSR |
|---|---:|---|---|---:|---:|---:|
| Small-R3 | 19 | 0.6132@15 | 0.6107@16 | 41.79% | 43.76% | -1.96pp |
| Medium | 20 | 0.5995@13 | 0.6025@15 | 35.43% | 31.95% | +3.48pp |
| Transformer-S | 19 | 0.6456@17 | 0.6500@16 | 58.81% | 63.01% | -4.20pp |
| Transformer-M-R3 | 19 | 0.6421@8 | 0.6407@15 | 56.12% | 56.04% | +0.08pp |
| Large-R4 | 19 | 0.6395@16 | 0.6305@16 | 53.68% | 59.21% | -5.52pp |

## Closed-loop details (current / historical)

| Model | OSR | SPL | NE (m) |
|---|---:|---:|---:|
| Small-R3 | 42.83% / 44.64% | 39.42% / 40.84% | 97.55 / 92.90 |
| Medium | 37.47% / 32.59% | 35.19% / 31.84% | 87.34 / 91.20 |
| Transformer-S | 59.33% / 63.97% | 52.11% / 54.50% | 74.07 / 64.23 |
| Transformer-M-R3 | 58.05% / 56.85% | 49.76% / 49.14% | 85.10 / 72.51 |
| Large-R4 | 57.89% / 64.09% | 47.38% / 51.89% | 76.15 / 72.21 |

## Checkpoints (SHA256 verified)

| Model | Checkpoint | SHA256 | Size |
|---|---|---|---:|
| Small-R3 | `/data/citynav_mec/runs/stage14/small_r3/checkpoints/Small-R3/best.pt` | `7c683276568610e8beb1119655ce368d95ba888ac4e6d6707e3df07f2a214c7b` | 9.0 MB |
| Medium | `/data/citynav_mec/runs/stage14/medium/checkpoints/Medium/best.pt` | `ed025abc40ebc56f8a35fa182073373fc4feed7143c3072da680bd54a4e9c2a9` | 664.1 MB |
| Transformer-S | `/data/citynav_mec/runs/stage14/ts_ext/ts/seed42/checkpoints/best.pt` | `3db3b23abd63f5cff3331b8660247e246d0c20ee4ba951fba618af23c91021ed` | 844.8 MB |
| Transformer-M-R3 | `/data/citynav_mec/runs/stage14/tm_r3/tm/seed42/checkpoints/best.pt` | `2adda2fd88f3eb4c79d27acc7ae2c5410be4a6bbf2bf26d1f8c5446f3b292fe9` | 1994.3 MB |
| Large-R4 | `/data/citynav_mec/runs/stage14/large_r4/large/seed42/checkpoints/best.pt` | `3296183d2426ba16a6d037fd69e17c3b06190140ceb54ebd8507d80805a38d0b` | 4139.6 MB |

## Notes
- TS best after 19-epoch extension: 0.6456@17, SR 58.81% (up from 56.73% at ep16, still below historical 63.01%).
- TM extension ep16-18 F1: 0.6387 / 0.6362 / 0.6302; best stays 0.6421@8.
- P9-G revised loads exactly these five checkpoints via `expert_pool_stage14r.json` (pool version `stage14r`); TS entry points at the ep17 best.
