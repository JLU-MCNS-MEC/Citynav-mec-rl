# Small-R3 Training Protocol

Stage 14 formal Small protocol, with the architecture replaced by Stage-11
`SmallMEC4`. `train_expert.py` is imported **unchanged**; only the model
registry is injected at runtime. No shared Stage 14 file is edited.

## Reuse map

| Protocol item | Implementation (reused verbatim) |
|---|---|
| Dataset | 11B `train_seen` memmap, 18,521 eps / 1,279,882 states |
| Split | `train_expert.py:66-88` — episode-level 2% hold-out, seed 42 → Dev 370 eps / 25,089 states |
| Blank episodes | `train_expert.py:289` → `build_blank_mask(seed*10000+epoch, 0.05)` |
| Shuffle | episode-block shuffle, `rng(seed*1000+epoch)` |
| Batch construction | `collate11` / `to_model_batch11` (`train_11b.py:99,120`), pre-materialised `current` |
| Optimizer | AdamW, lr 3e-4, wd 0.01 (`train_expert.py:241`) |
| Scheduler | OneCycleLR, `total_steps=epochs*updates_per_epoch`, `pct_start=0.03`, cosine (`:244-246`) |
| Batch | 128 × accum 1 (updates/epoch = 9,804) |
| Precision / clipping | BF16 autocast, grad clip 1.0 |
| Seed / epochs / patience | 42 / 20 / 10 |
| Loss | four-class cross-entropy, no weights, no smoothing |
| Selection | Train-internal Dev Macro-F1; best.pt + early stop |
| Logging | `training_history.jsonl`, `train_progress.json`, `gpu_util.jsonl`, `best_epoch.json`, `status.json` |
| Normalization | **none** — `train_expert.py` has no `normalize_np`; Small receives raw cached features |
| Initialization | PyTorch default; no old Small weights/optimizer are loaded |

## The only injection

`train_small_r3.py`:

```python
models.MODEL_NAMES["small_r3"] = "Small-R3"
models.build_model = lambda name: SmallMEC4(d_model=256, dropout=0.1) \
                     if name == "small_r3" else original(name)
# then patch train_expert.KEYS / BATCH_CFG with ("small_r3", (128, 1))
```

CLI `--model small_r3` therefore selects `SmallMEC4`, while `small` still
selects the Stage 14 `SmallPreset`.

## Formal launch

```bash
cd experiments/14_mec_expert_retraining/small_r3_original_architecture
./run_small_r3.sh
```

or, detached:

```bash
setsid nohup ./run_small_r3.sh >/dev/null 2>&1 </dev/null &
```

Outputs:

```
checkpoints/Small-R3/best.pt
checkpoints/Small-R3/last.pt
results/Small-R3/training_history.jsonl
results/Small-R3/config.json
results/Small-R3/train_progress.json
dev_split/seed42_dev0.020.json
train.log
```

## Smoke / engineering knobs

```bash
SMALL_R3_OUT_ROOT=$PWD/smoke python -I train_small_r3.py \
    --epochs 1 --max-train-steps 30 --dev-limit 512 --workers 2
```

`--max-train-steps` caps micro-steps per epoch; `--dev-limit` caps Dev
states. These are engineering-only and never used for the formal run.

## Parallel policy (protect Large-R4 first)

1. Record the Large-alone baseline (done: 0.8712 s/update, ~142.4 min/epoch,
   26,508 MiB, mean 91.7% util over 10 min).
2. Run a 10–15 min Small parallel probe while Large runs.
3. Stop Small immediately if Large throughput drops >5%, its per-epoch ETA
   rises beyond the baseline band, CUDA OOM/NaN appears, or GPU free memory
   becomes unsafe.
4. Once Large enters its Val-Seen closed-loop evaluation, Small does not
   occupy the same GPU.
