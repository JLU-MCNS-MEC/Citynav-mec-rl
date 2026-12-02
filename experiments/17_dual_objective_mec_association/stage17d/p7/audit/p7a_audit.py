#!/usr/bin/env python3
"""P7-A numerical audit of P6 histories and checkpoints (read-only)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P7 = HERE.parent
P6 = P7.parent / "p6"
OUT = P7 / "audit"
OUT.mkdir(exist_ok=True)

RUNS = {
    "R1_dqn": P6 / "runs/stage1/R1_dqn",
    "R1_ppo": P6 / "runs/stage1/R1_ppo",
    "R2_dqn": P6 / "runs/stage2/R2_dqn",
    "R2_ppo_fixed": P6 / "runs/stage2/R2_ppo_fixed",
    "R3_dqn": P6 / "runs/stage3/R3_dqn",
    "R3_ppo_fixed": P6 / "runs/stage3/R3_ppo_fixed",
    "R4_dqn": P6 / "runs/stage1/R4_dqn",
    "R4_ppo": P6 / "runs/stage1/R4_ppo",
    "R2_ppo_old": P6 / "runs/stage1/R2_ppo",
    "DDPG_pre_fix": P6 / "runs/stage4_pre_fix/ddpg",
    "TD3_pre_fix": P6 / "runs/stage4_pre_fix/td3",
    "DDPG_paused": P6 / "runs/stage4_paused_20261202_0913/ddpg",
    "TD3_paused": P6 / "runs/stage4_paused_20261202_0913/td3",
}
FIELDS = ["reward", "reward_base", "loss_q", "grad_q", "mean_q",
          "mean_target_q", "loss_pi", "loss_v", "grad_pi", "approx_kl",
          "policy_entropy", "entropy", "alpha", "phi_start", "shaping_sum",
          "d_sum_ms", "energy_j"]


def nonfinite(x):
    return isinstance(x, (int, float)) and not math.isfinite(float(x))


def audit_history(name, d):
    hp = d / "history.jsonl"
    if not hp.exists():
        return {"history": "missing"}
    rows = [json.loads(x) for x in hp.read_text().splitlines() if x.strip()]
    bad = {}
    for r in rows:
        for k in FIELDS:
            if nonfinite(r.get(k)):
                bad.setdefault(k, []).append(r["episode"])
    zero = [r["episode"] for r in rows
            if r.get("steps") == 0 and r.get("reward_base") == 0]
    invalid = [r["episode"] for r in rows if r.get("failure") == "invalid_mec_action"]
    dev = []
    dp = d / "dev.jsonl"
    if dp.exists():
        dev = [json.loads(x) for x in dp.read_text().splitlines() if x.strip()]
    dev_tail = dev[-1] if dev else {}
    return {"episodes": len(rows), "nonfinite": {k: v[:5] for k, v in bad.items()},
            "first_nonfinite_episode": min((v[0] for v in bad.values()), default=None),
            "zero_step_episodes": zero[:5], "invalid_mec_episodes": invalid[:5],
            "dev_last": {k: dev_tail.get(k) for k in
                         ("episode", "sr", "d_sum_ms", "policy_entropy_dev",
                          "max_prob_dev", "action_hist")} if dev_tail else None}


def tensor_bad(obj):
    bad = 0
    total = 0
    def rec(x):
        nonlocal bad, total
        if torch.is_tensor(x):
            total += int(x.numel())
            if x.is_floating_point() and not torch.isfinite(x).all():
                bad += int((~torch.isfinite(x)).sum())
        elif isinstance(x, dict):
            for v in x.values(): rec(v)
        elif isinstance(x, (list, tuple)):
            for v in x: rec(v)
    rec(obj)
    return bad, total


def audit_ckpt(name, d):
    out = {}
    for which in ("best.pt", "last.pt"):
        p = d / which
        if not p.exists():
            out[which] = "missing"; continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        pol_bad, pol_n = tensor_bad(ck.get("policy", {}))
        opt_bad, opt_n = tensor_bad(ck.get("optimizers", {}))
        rec = {"episode": ck.get("episode"), "policy_bad": pol_bad,
               "policy_numel": pol_n, "optimizer_bad": opt_bad,
               "optimizer_numel": opt_n}
        rp = ck.get("replay")
        if rp:
            s = rp.get("s"); r = rp.get("r"); darr = rp.get("d")
            rec["replay"] = {"size": int(rp.get("size", 0)),
                             "s_bad": int(np.sum(~np.isfinite(s))) if s is not None else None,
                             "r_bad": int(np.sum(~np.isfinite(r))) if r is not None else None,
                             "d_bad": int(np.sum(~np.isfinite(darr))) if darr is not None else None}
        pb = ck.get("ppo_buffer")
        if pb:
            rb = [x[3] for x in pb]
            rec["ppo_buffer_rows"] = len(pb)
            rec["ppo_buffer_reward_bad"] = int(sum(not math.isfinite(float(x)) for x in rb))
        out[which] = rec
    return out


def main():
    report = {}
    for name, d in RUNS.items():
        report[name] = {"history": audit_history(name, d),
                        "checkpoints": audit_ckpt(name, d)}
    (OUT / "p7a_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1)[:12000])


if __name__ == "__main__":
    main()
