#!/usr/bin/env python3
"""Stage 14 Small-R3: Stage 11 `SmallMEC4` under the formal Stage 14 protocol.

Reuses `train_expert.py` UNCHANGED for everything except the architecture:
data memmap, deterministic 2% episode hold-out, 5% blank-episode synthesis,
episode-block shuffle, AdamW/OneCycleLR/BF16/clip, dev Macro-F1 selection,
early stopping, logging and checkpoints.  The only injection is the model
registry entry: `small_r3 -> SmallMEC4(d_model=256, dropout=0.1)`.

This keeps the shared Stage 14 files byte-identical while training the
original Small architecture (2,239,236 params / 4,473,344 FLOPs).

Outputs (defaults to this directory as --out-root):
  checkpoints/Small-R3/{best.pt,last.pt}
  results/Small-R3/{training_history.jsonl,config.json,train_progress.json,...}
  dev_split/seed42_dev0.020.json
  status.json

Engineering overrides (not formal): SMALL_R3_OUT_ROOT, plus the usual
train_expert flags (--epochs, --max-train-steps, --dev-limit, --workers, ...).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parents[1]
SCRIPTS_11B = (REPO / "experiments/11_teacher_geometry_ablation"
               "/11B_transformer_m_v4/scripts")

sys.path.insert(0, str(EXP))
sys.path.insert(0, str(SCRIPTS_11B))

import models  # noqa: E402
from model11_small import SmallMEC4  # noqa: E402

MODEL_KEY = "small_r3"
MODEL_NAME = "Small-R3"
D_MODEL = 256
DROPOUT = 0.1
EXPECTED_PARAMS = 2_239_236
EXPECTED_FLOPS = 4_473_344

_orig_build_model = models.build_model


def build_model(name: str):
    if name == MODEL_KEY:
        return SmallMEC4(d_model=D_MODEL, dropout=DROPOUT)
    return _orig_build_model(name)


# Inject BEFORE train_expert binds the registry via `from models import ...`.
models.build_model = build_model
models.MODEL_NAMES[MODEL_KEY] = MODEL_NAME

import train_expert as te  # noqa: E402

te.build_model = build_model
te.MODEL_NAMES = models.MODEL_NAMES
te.KEYS = list(te.KEYS) + [MODEL_KEY]
te.BATCH_CFG = dict(te.BATCH_CFG)
te.BATCH_CFG[MODEL_KEY] = (128, 1)   # Stage 14 Small: batch 128 x accum 1


def _strip_fixed_flags(argv: list[str]) -> list[str]:
    """Remove caller-supplied --model/--out-root so this entry stays fixed."""
    out: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in ("--model", "--out-root"):
            skip = True
            continue
        if a.startswith("--model=") or a.startswith("--out-root="):
            continue
        out.append(a)
    return out


def main() -> int:
    probe = build_model(MODEL_KEY)
    n_params = sum(p.numel() for p in probe.parameters())
    if n_params != EXPECTED_PARAMS:
        raise SystemExit(
            f"[Small-R3] architecture audit failed: params={n_params:,}, "
            f"expected {EXPECTED_PARAMS:,}")
    print(f"[Small-R3] architecture=SmallMEC4 d_model={D_MODEL} "
          f"dropout={DROPOUT} params={n_params:,} "
          f"(expected {EXPECTED_PARAMS:,}, {EXPECTED_FLOPS:,} FLOPs)",
          flush=True)

    os.environ.setdefault("CITYNAV_DATA", "/home/20261024_1/Workspace/DATA")
    out_root = Path(os.environ.get("SMALL_R3_OUT_ROOT", str(HERE)))
    extra = _strip_fixed_flags(sys.argv[1:])
    sys.argv = [sys.argv[0], "--model", MODEL_KEY,
                "--out-root", str(out_root), *extra]
    return te.main()


if __name__ == "__main__":
    raise SystemExit(main())
