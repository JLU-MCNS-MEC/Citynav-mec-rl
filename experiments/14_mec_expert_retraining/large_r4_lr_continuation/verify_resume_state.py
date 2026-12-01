#!/usr/bin/env python3
"""Dry-run the exact resume startup path without training or writing checkpoints.

Loads last.pt into the real Large model / AdamW / CosineAnnealingLR, verifies
strict state-dict compatibility, and reproduces the starting LR.
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "stability_revision"))
import train_stable as T  # noqa: E402

CKPT = HERE / "runs/large/seed42/checkpoints/last.pt"
REC = HERE / "runs/large/seed42/training_history.jsonl"
LR_MAX, LR_END, TOTAL = 5e-6, 5e-7, 176472


def main() -> int:
    ck = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)
    model = T.build_model("large")
    res = model.load_state_dict(ck["model"], strict=True)
    out = {"model_missing": list(res.missing_keys),
           "model_unexpected": list(res.unexpected_keys),
           "n_params": sum(p.numel() for p in model.parameters()),
           "n_param_tensors": len(list(model.parameters()))}

    opt = torch.optim.AdamW(model.parameters(), lr=LR_MAX, weight_decay=0.01)
    opt.load_state_dict(ck["optimizer"])
    pg = opt.param_groups[0]
    out["optimizer_groups"] = len(opt.param_groups)
    out["optimizer_state_entries"] = len(opt.state)
    out["optimizer_initial_lr_after_load"] = pg["initial_lr"]
    out["optimizer_lr_after_load"] = pg["lr"]
    steps = [int(v["step"].item()) for v in opt.state.values()
             if torch.is_tensor(v.get("step"))]
    out["optimizer_step_min"] = min(steps) if steps else None
    out["optimizer_step_max"] = max(steps) if steps else None

    # exact train_stable.py resume branch; offset = real R4 optimizer updates
    hist = [json.loads(l) for l in REC.read_text().splitlines() if l.strip()]
    offset = sum(int(h["optimizer_steps"]) for h in hist)
    out["ckpt_epoch"] = int(ck["epoch"])
    out["history_last_epoch"] = int(hist[-1]["epoch"])
    out["sched_offset_steps"] = offset
    for g in opt.param_groups:
        g["lr"] = LR_MAX
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=TOTAL, eta_min=LR_END)
    for _ in range(offset):
        sch.step()
    lr0 = float(sch.get_last_lr()[0])
    last_epoch = int(sch.last_epoch)
    sch.step()
    lr1 = float(sch.get_last_lr()[0])
    rec_lr = float(hist[-1]["lr"])
    out.update({"start_lr": lr0, "recorded_epoch11_lr": rec_lr,
                "next_lr": lr1, "scheduler_last_epoch": last_epoch})
    out["load_ok"] = (not res.missing_keys and not res.unexpected_keys
                      and out["optimizer_state_entries"] == out["n_param_tensors"]
                      and out["optimizer_step_min"] == ck["global_step"]
                      and out["ckpt_epoch"] == out["history_last_epoch"])
    out["lr_continuous"] = (abs(lr0 - rec_lr) < 1e-12 and lr1 < lr0)
    out["PASS"] = bool(out["load_ok"] and out["lr_continuous"])
    print(json.dumps(out, indent=2))
    return 0 if out["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
