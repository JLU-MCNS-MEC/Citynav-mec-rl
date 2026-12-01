#!/usr/bin/env python3
"""Stage 14 Small-R3 closed-loop Val-Seen evaluation entry.

Reuses `eval_val_seen.py` UNCHANGED (same manifest, 2,498 val_seen tasks,
success radius 20 m, step cap 200, four actions, model-predicted Stop) and
only injects the SmallMEC4 builder.  Using the Stage 14 `SmallPreset` here
would be a bug: the Small-R3 checkpoint contains SmallMEC4 weights.

Defaults: --model small_r3, --out-dir <this dir>/evaluation.
Pass the checkpoint and manifest explicitly, e.g.
  eval_small_r3.py --ckpt checkpoints/Small-R3/best.pt \
      --manifest .../06_closed_loop_success_rate/results/seed42/manifest.json \
      --task-file /home/jlu-mcns/Workspace/zhangty/task_status/val_seen_ids.txt \
      --step-cap 200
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

_orig_build_model = models.build_model


def build_model(name: str):
    if name == MODEL_KEY:
        return SmallMEC4(d_model=D_MODEL, dropout=DROPOUT)
    return _orig_build_model(name)


# Inject BEFORE eval_val_seen binds `build_model as build_preset_model`.
models.build_model = build_model
models.MODEL_NAMES[MODEL_KEY] = MODEL_NAME

import eval_val_seen as ev  # noqa: E402

ev.build_preset_model = build_model
ev.STAGE14_CONTROLLERS = dict(ev.STAGE14_CONTROLLERS)
ev.STAGE14_CONTROLLERS[MODEL_KEY] = "small_mec4_original"
ev.NAMES = dict(ev.NAMES)
ev.NAMES[MODEL_KEY] = MODEL_NAME
ev.GEOM_MODELS = tuple(ev.GEOM_MODELS) + (MODEL_KEY,)


def main() -> int:
    os.environ.setdefault("CITYNAV_DATA", "/home/20261024_1/Workspace/DATA")
    extra: list[str] = []
    skip = False
    has_out = False
    for a in sys.argv[1:]:
        if skip:
            skip = False
            continue
        if a == "--model":
            skip = True
            continue
        if a.startswith("--model="):
            continue
        if a == "--out-dir" or a.startswith("--out-dir="):
            has_out = True
        extra.append(a)
    out_dir = HERE / "evaluation"
    argv = [sys.argv[0], "--model", MODEL_KEY]
    if not has_out:
        argv += ["--out-dir", str(out_dir)]
    sys.argv = argv + extra
    return ev.main()


if __name__ == "__main__":
    raise SystemExit(main())
