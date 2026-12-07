#!/usr/bin/env python3
"""Verify a Stage 14 checkpoint: architecture, parameter count, SHA256 and
the presence of the full resume state (model/optimizer/scheduler/epoch/RNG).

best.pt only needs the model weights; last.pt must be fully resumable.
Run with the citynav-mec venv python.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
sys.path.insert(0, str(REPO / "experiments/14_mec_expert_retraining"))
sys.path.insert(0, str(REPO / "experiments/11_teacher_geometry_ablation"
                       "/11B_transformer_m_v4/scripts"))

import models  # noqa: E402
from model11_small import SmallMEC4  # noqa: E402


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_model(key: str):
    if key == "small_r3":
        return SmallMEC4(d_model=256, dropout=0.1)
    return models.build_model(key)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", required=True,
                    choices=["small_r3", "medium", "ts", "tm", "large"])
    ap.add_argument("--kind", choices=["best", "last"], default="best")
    ap.add_argument("--expected-params", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    t0 = time.time()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    required = {"model"}
    if args.kind == "last":
        required |= {"optimizer", "scheduler", "epoch", "global_step", "rng"}
    missing = sorted(required - set(ck))
    if missing:
        raise SystemExit(f"{ckpt}: missing required keys {missing}")

    model = build_model(args.model)
    model.load_state_dict(ck["model"], strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    if args.expected_params and n_params != args.expected_params:
        raise SystemExit(f"{ckpt}: params={n_params:,} expected={args.expected_params:,}")

    result = {
        "ckpt": str(ckpt.resolve()),
        "kind": args.kind,
        "model": args.model,
        "sha256": sha256(ckpt),
        "bytes": ckpt.stat().st_size,
        "params": n_params,
        "epoch": ck.get("epoch"),
        "global_step": ck.get("global_step"),
        "best": ck.get("best"),
        "epoch_done": ck.get("epoch_done"),
        "has_optimizer": "optimizer" in ck,
        "has_scheduler": "scheduler" in ck,
        "has_rng": "rng" in ck,
        "has_config": "config" in ck,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seconds": round(time.time() - t0, 2),
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
