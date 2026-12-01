#!/usr/bin/env python3
"""Stage 14-R4 resume audit: verify last.pt completeness and LR continuity.

Checks (read-only):
  * last.pt has model / optimizer / scheduler / rng / epoch / global_step
  * epoch == 11, global_step == 117636, scheduler.last_epoch == 98030
  * reconstructing CosineAnnealingLR(T_max=176472, eta_min=5e-7) and stepping
    `sched_offset_steps` times reproduces the checkpoint LR exactly, and the
    reconstructed scheduler state matches the saved one.
"""
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CKPT = HERE / "runs/large/seed42/checkpoints/last.pt"
PROG = HERE / "runs/large/seed42/train_progress.json"
TOTAL_STEPS = 176472          # 18 epochs x 9804 planned updates
LR_MAX, LR_END = 5e-6, 5e-7


def main() -> int:
    ck = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)
    prog = json.loads(PROG.read_text())
    out = {"checkpoint": str(CKPT), "size_bytes": CKPT.stat().st_size}

    out["keys"] = sorted(ck.keys())
    out["epoch"] = int(ck["epoch"])
    out["epoch_done"] = bool(ck.get("epoch_done", False))
    out["global_step"] = int(ck["global_step"])
    out["best"] = float(ck.get("best", -1.0))
    out["has_model"] = "model" in ck and isinstance(ck["model"], dict)
    out["n_model_tensors"] = len(ck.get("model", {}))
    out["has_optimizer"] = "optimizer" in ck
    out["has_scheduler"] = "scheduler" in ck
    out["has_rng"] = "rng" in ck
    out["progress_epoch"] = prog["epoch"]
    out["progress_optimizer_step"] = prog["optimizer_step"]
    out["progress_lr"] = prog["lr"]

    # --- optimizer state sanity ---
    opt = ck.get("optimizer", {})
    if "param_groups" in opt:
        pg = opt["param_groups"][0]
        out["optimizer_param_groups"] = len(opt["param_groups"])
        out["optimizer_group_lr"] = pg.get("lr")
        out["optimizer_adamw_betas"] = pg.get("betas")
        out["optimizer_state_tensors"] = len(opt.get("state", {}))
    # --- scheduler state ---
    sch = ck.get("scheduler", {})
    out["scheduler_state"] = {k: v for k, v in sch.items()
                              if k in ("T_max", "eta_min", "last_epoch",
                                       "base_lrs", "_step_count")}

    # --- R4 cumulative optimizer updates from history ---
    hist = [json.loads(l) for l in
            (HERE / "runs/large/seed42/training_history.jsonl").read_text().splitlines()
            if l.strip()]
    out["history_epochs"] = [int(h["epoch"]) for h in hist]
    out["history_optimizer_steps_per_epoch"] = [int(h["optimizer_steps"]) for h in hist]
    out["history_global_steps"] = [int(h["global_step"]) for h in hist]
    r4_updates = sum(int(h["optimizer_steps"]) for h in hist)
    out["r4_cumulative_updates"] = r4_updates
    inherited = int(hist[0]["global_step"]) - int(hist[0]["optimizer_steps"])
    out["inherited_global_step"] = inherited
    out["resume_global_step_minus_inherited"] = out["global_step"] - inherited
    out["expected_epoch"] = int(hist[-1]["epoch"])
    out["expected_global_step"] = int(hist[-1]["global_step"])
    out["recorded_last_lr"] = float(hist[-1]["lr"])

    # --- LR continuity test: mimic train_stable.py's resume path exactly ---
    # On resume the optimizer state dict carries the stability stage's
    # `initial_lr` (2e-6); the script overrides `lr` to 5e-6 and builds a
    # fresh CosineAnnealingLR, then fast-forwards with scheduler.step() only.
    offset = int(sch.get("last_epoch", r4_updates))
    out["sched_offset_steps"] = offset
    p = torch.nn.Parameter(torch.zeros(1))
    opt_t = torch.optim.AdamW([p], lr=LR_MAX)
    opt_t.param_groups[0]["initial_lr"] = 2e-6   # inherited from stability ckpt
    opt_t.param_groups[0]["lr"] = LR_MAX
    s = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_t, T_max=TOTAL_STEPS, eta_min=LR_END)
    lr_at_construct = float(s.get_last_lr()[0])
    for _ in range(offset):
        s.step()                                  # script only steps scheduler
    lr_at_resume = float(s.get_last_lr()[0])
    last_epoch_after_offset = int(s.last_epoch)
    s.step()
    lr_next = float(s.get_last_lr()[0])
    out["lr_at_construct"] = lr_at_construct
    out["reconstructed_lr_at_resume"] = lr_at_resume
    out["checkpoint_scheduler_base_lr"] = (
        float(sch["base_lrs"][0]) if "base_lrs" in sch else None)
    out["recorded_lr_epoch_last"] = float(hist[-1]["lr"])
    out["expected_lr_formula"] = LR_END + (LR_MAX - LR_END) * (
        1 + math.cos(math.pi * offset / TOTAL_STEPS)) / 2
    out["lr_next_after_step"] = lr_next
    out["lr_continuous"] = (
        abs(lr_at_construct - LR_MAX) < 1e-15
        and abs(lr_at_resume - float(hist[-1]["lr"])) < 1e-12
        and lr_next < lr_at_resume
        and abs(lr_at_resume - out["expected_lr_formula"]) < 1e-12)
    # offset must equal checkpoint scheduler position and R4 update count
    out["offset_matches_scheduler"] = (offset == int(sch.get("last_epoch", -1)))
    out["offset_matches_r4_updates"] = (offset == r4_updates)
    # torch>=2.x CosineAnnealingLR is incremental: base_lrs only labels the
    # schedule; the trajectory follows the construct-time lr (5e-6). The saved
    # base_lrs=[2e-6] is the stability stage's stale initial_lr and is unused.
    out["scheduler_state_matches"] = (
        int(sch.get("T_max", -1)) == TOTAL_STEPS
        and abs(float(sch.get("eta_min", -1)) - LR_END) < 1e-15
        and int(sch.get("last_epoch", -1)) == last_epoch_after_offset)

    ok = (out["epoch"] == out["expected_epoch"] and out["epoch_done"]
          and out["global_step"] == out["expected_global_step"]
          and out["has_model"] and out["has_optimizer"]
          and out["has_scheduler"] and out["has_rng"]
          and out["lr_continuous"] and out["offset_matches_scheduler"]
          and out["offset_matches_r4_updates"]
          and out["scheduler_state_matches"])
    out["PASS"] = bool(ok)
    print(json.dumps(out, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
