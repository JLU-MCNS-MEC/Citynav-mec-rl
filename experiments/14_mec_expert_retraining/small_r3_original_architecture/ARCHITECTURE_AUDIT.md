# Small-R3 Architecture Audit

Stage 14 · Small-R3 · original Stage-11 `SmallMEC4` under the Stage-14 protocol.

## Source

| Item | Value |
|---|---|
| File | `experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/scripts/model11_small.py` |
| SHA256 | `f2c8b9ca63854d73bddbd61c4158922b53f2bf1107fa7dd432c0c44d9bf3633e` |
| Class | `SmallMEC4(d_model=256, dropout=0.1)` |
| Params | **2,239,236** |
| Forward FLOPs | **4,473,344** (0.004473344 GFLOPs) |
| Output | 4 logits (Stop / Forward / TurnLeft / TurnRight) |

The Stage-11 class is imported directly. Stage 14 `SmallPreset` (d=512,
61,121,028 params) is **not** used.

## Module structure

Input `current` is `49 × 2048`; the model mean-pools the 49 spatial tokens
**before** any projection (no per-token MLP). History `history_vis`
(16×2048), `history_pose` (16×3) and `history_action` (16×4) are masked
mean-pooled with `denom = history_mask.sum(1).clamp(min=1.0)`. The goal
descriptor `target_emb` (512) is projected independently. Belief/match are
deduplicated to 12 dims (`BELIEF_IDX=[0,1,2,3,5,6,7]`,
`MATCH_IDX=[0,1,2,3,4]`) and projected. Landmark/relation features come
from `TransformerM12Fix.landmark_geometry` (8 landmark slots, 28 pairs,
distance/50 and bearing/π), each projected and mean-pooled.

All eight modality projections are concatenated (8 × 256) and passed to a
late-fusion MLP:

```
Linear(2048 -> 256) GELU           # 8 parts
concat 8*256 = 2048
Linear(2048 -> 512) GELU Dropout(0.1)
Linear(512 -> 4)
```

- No attention, no transformer, no token-wise MLP.
- No modality is added or removed; geometry handling is unchanged.
- Four-action labels unchanged.

## FLOPs breakdown (2 × MACs; LayerNorm/GELU/Softmax excluded)

| Module | FLOPs |
|---|---:|
| `cur_proj.0` (2048→256) | 1,048,576 |
| `target_proj.0` (512→256) | 262,144 |
| `hist_vis_proj.0` (2048→256) | 1,048,576 |
| `hist_pose_proj.0` (3→256) | 1,536 |
| `hist_act_proj.0` (4→256) | 2,048 |
| `state_proj.0` (12→256) | 6,144 |
| `lm_proj.0` (3→256) | 1,536 |
| `rel_proj.0` (3→256) | 1,536 |
| `head.0` (2048→512) | 2,097,152 |
| `head.3` (512→4) | 4,096 |
| **Total** | **4,473,344** |

## Data split verification

Derived exactly as `train_expert.py:66-88` (seed 42, dev_frac 0.02,
episode-level hold-out):

| Item | Value |
|---|---:|
| Total episodes / states | 18,521 / 1,279,882 |
| Train episodes / states | 18,151 / 1,254,793 |
| Internal Dev episodes / states | 370 / 25,089 |

The Dev split is disjoint from the 2,498 Val-Seen test tasks; Val-Seen is
never used for training, early stopping, LR, or checkpoint selection.

## Reproduce

```bash
python -I small_r3_original_architecture/audit_small_r3.py
```

Expected: every check `PASS`, `architecture_audit.json` written with
`"PASS": true`.
