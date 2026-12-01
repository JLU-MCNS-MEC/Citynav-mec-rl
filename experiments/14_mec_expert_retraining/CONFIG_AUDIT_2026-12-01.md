# Small-R3 / Five-Model Training-Config Audit (2026-12-01, read-only)

All epoch numbers are the trainers' 0-indexed `epoch` field. No model,
checkpoint, training process or Stage 17-P4 artifact was modified.

## Small-R3 actual configuration / launch / epoch-16 best

| Item | Value | Evidence |
|---|---|---|
| Architecture | **SmallMEC4** `d_model=256, dropout=0.1` | `small_r3_original_architecture/config.json`, `architecture_audit.json` |
| Params / FLOPs | **2,239,236 / 4,473,344 (0.004473344 GFLOPs)** | audit + `train.log` |
| Source | `11B_transformer_m_v4/scripts/model11_small.py`, SHA `f2c8b9ca…633e` | `ARCHITECTURE_AUDIT.md` |
| Launch | `run_small_r3.sh` → `train_small_r3.py --epochs 20 --patience 10 --workers 8` | `run_small_r3.sh:8-9`, `train.log:1-3` |
| Trainer | Stage-14 `train_expert.py` unchanged; only the model registry is injected | `train_small_r3.py:59-92` |
| Max LR | **3e-4** exactly | `train_expert.py:60,245`; `results/Small-R3/config.json` |
| Scheduler | OneCycleLR `pct_start=0.03`, `total_steps=20×9804=196,080` | `train_expert.py:243-246` |
| Batch / precision / clip / seed | 128×1 / BF16 / 1.0 / 42 | config |
| Epochs / patience | 20 / 10 (ran 0–19) | `train_progress.json` |
| Dev split / selection | 2% train-pool episode hold-out: **370 ep / 25,089 states**, seed 42; Dev Macro-F1 | `train_expert.py:74-88,91-112` |
| 5% blank synthesis | yes (`BLANK_FRAC=0.05`) | `train_expert.py:289` |
| Normalization | **none** | no `normalize_np` in `train_expert.py` |
| Init | random (no old Small weights/optimizer) | `train_small_r3.py` |
| Best | **epoch 16 / Dev Macro-F1 0.6107223211721821** | `best_epoch.json`, history, `best.pt` |
| best.pt | 8,965,401 B, SHA `b875e5a894308ff8143b9f28c154f7e00c95b0a72e5a95093855b9cb36e13c12` | file |

**Epoch-16 selection proof**: `train_expert.py:357-363` saves `best.pt`
only when `dev["macro_f1"] > best`; `dev` comes from `evaluate_dev` on the 2%
train-pool hold-out (`:91-112`). There is no Val-Seen selection path.
`best_epoch.json` → `best_epoch: 16, best_dev_macro_f1: 0.6107223211721821`.

## Small-R3 vs Medium (same `train_expert.py` protocol)

| Item | Small-R3 | Medium |
|---|---|---|
| Architecture / params | SmallMEC4 / 2,239,236 | MediumPreset / 166,011,908 |
| Init | scratch | scratch |
| Optimizer / WD | AdamW / 0.01 | same |
| LR / scheduler | 3e-4 / OneCycle 3% | same |
| Batch / BF16 / clip / seed | 128×1 / 1.0 / 42 | same |
| Epoch / patience | 20 / 10 | 20 / 10 |
| Dev split / selection | 2% Train-pool Dev, Dev F1 | same |
| Blank / normalization | 5% / none | same |
| Completion | **20/20** | 17 complete + interrupted in epoch 17 (no DONE) |
| Best | **ep16 / 0.6107223** | **ep15 / 0.6025219** |

The two protocols are item-for-item identical; only architecture scale and
Medium's incomplete run differ.

## Unified five-model parameter table

| Parameter | Small-R3 | Medium | TS | TM-R3 | Large-R4 |
|---|---|---|---|---|---|
| Architecture | SmallMEC4 | MediumPreset | TP 1408/8/8 | M12Fix 2048/10/16 | TP 2560/12/16 |
| Params / GFLOPs | 2.239M / 0.00447 | 166.0M / 14.9785 | 211.2M / 39.6711 | 498.6M / 100.0254 | 1,034.9M / 199.7240 |
| Init | scratch | scratch | 2-ep scratch → continuation | stability 2-ep last.pt | stability 2-ep last.pt |
| Optimizer / WD | AdamW / 0.01 | AdamW / 0.01 | AdamW / 0.01 | AdamW / 0.01 | AdamW / 0.01 |
| Max LR | **3e-4** | **3e-4** | **5e-5** | **5e-6 → 5e-7** | **5e-6 → 5e-7** |
| Batch | 128×1 | 128×1 | 128×1 | 128×1 | **64×2** |
| Scheduler | OneCycle 3% | OneCycle 3% | OneCycle warmup 0.10, 176,472 | Cosine, no warmup, offset 98,040 | Cosine, no warmup |
| Precision / clip / seed | BF16 / 1.0 / 42 | same | same | same | same |
| Epochs / patience | 20 / 10 | 20 / 10 (incomplete) | 20 / 10 | 20 (2+18) / final 0 | 20 / **0** |
| Loss | 4-class CE | same | same | same | same |
| Dev split / selection | 2% Train-pool Dev, Dev F1 | same | same | same | same |
| Normalization | none | none | belief/match/history_pose | same | same |
| 5% blank | yes | yes | yes | yes | yes |
| Best epoch / Dev F1 | 16 / 0.6107223 | 15 / 0.6025219 | 16 / 0.6499585 | 15 / 0.6407195 | 16 / 0.6304786 |
| best.pt SHA | b875e5a8… | 68f9250f… | 9f959616… | abbfbfe8… | 6dce35bc… |

## Special settings and caveats

- **TS/TM/Large** use the Stage-14 stability protocol: normalization on
  `belief/match/history_pose`, 5% blank, same 2% Dev split. TS uses OneCycle
  5e-5 with 0.10 warmup over 18×9804; TM-R3 and Large-R4 use cosine
  5e-6→5e-7 without warmup.
- **Large-R4** additionally uses batch 64×2 (effective 128) and gradient
  checkpointing; patience 0. It was stopped after epoch 18 by user
  instruction (exit 143, no DONE); best remains epoch 16.
- **Medium** did not finish: 17 complete epochs, interrupted mid epoch 17,
  no DONE file; best already fixed at epoch 15.
- TM-R3 `config.json` says early stopping disabled, but the first pass used
  `--min-epochs 16 --patience 10`; only the final resume used patience 0.
- Epoch numbering differs between artifacts (0-indexed) and some historical
  comparison tables (1-indexed); this audit uses 0-indexed.
- Medium/TS GFLOPs are recomputed with the Stage-13 counter; the P4 pool uses
  the canonical recorded values (14.978528 / 39.671126).

## Key checks

1. SmallMEC4 fully preserved: **yes** (2,239,236 params, d=256, dropout 0.1,
   4,473,344 FLOPs); Stage-14 SmallPreset (61.1M) not used.
2. Max LR exactly **3e-4**: yes, with OneCycleLR `pct_start=0.03`.
3. Epoch-16 `best.pt` saved **only** by independent Train-Dev Macro-F1:
   yes; Dev = 2% train-pool hold-out (370 ep / 25,089 states); no Val-Seen
   in the selection path.
4. Small-R3 normalization: none.
