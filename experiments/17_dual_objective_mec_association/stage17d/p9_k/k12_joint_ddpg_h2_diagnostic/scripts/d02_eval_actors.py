#!/usr/bin/env python3
"""Evaluate deterministic Actor checkpoints on the common frozen H2 state set (protocol B) for H2/C/D."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp, d_models as dm


def summarize(g, ep, res, elapsed):
    node = res["node"].astype(np.int64); N = len(node)
    counts = np.bincount(node, minlength=10)
    expert_counts = np.zeros(5, np.int64)
    for i in range(10): expert_counts[dp.MODEL_IDX_PER_NODE[i]] += counts[i]
    def rate(x): return float(np.mean(x)) if len(x) else None
    n_eff = res["n_eff"]; valid = res["valid"].astype(bool); hit = res["hit"].astype(bool)
    ge2 = n_eff >= 2
    reg = res["regret_ms"].astype(np.float64)
    up = res["raw_u_p"]; ub = res["raw_u_b"]; P = res["P_phys"]; B = res["B_phys"]
    valid_reg = np.isfinite(reg)
    return {"group": g, "checkpoint": ep, "N": int(N), "elapsed_eval_sec": elapsed,
            "node_counts": {str(i): int(counts[i]) for i in range(10)},
            "expert_counts": {dc.CONFIG["common"]["expert_order"][i]: int(expert_counts[i]) for i in range(5)},
            "hit_all": rate(hit[valid]), "hit_ge2": rate(hit[valid & ge2]),
            "n_eff1_fraction": rate(n_eff == 1), "n_eff2_fraction": rate(n_eff >= 2),
            "regret_mean_all_ms": float(np.mean(reg[valid])) if valid.any() else None,
            "regret_mean_ge2_ms": float(np.mean(reg[valid & ge2])) if (valid & ge2).any() else None,
            "regret_median_all_ms": float(np.median(reg[valid])) if valid.any() else None,
            "random_hit_prob_mean": float(np.nanmean(res["random_hit_prob"])) if len(res["random_hit_prob"]) else None,
            "max_node_share": float(counts.max() / max(N, 1)), "node_entropy_norm": float((-(counts[counts > 0] / N * np.log(counts[counts > 0] / N)).sum()) / np.log(10)),
            "mean_max_prob": float(res["max_prob"].mean()), "mean_actor_entropy": float(res["entropy"].mean()),
            "mean_top1_minus_top2_logit": float(np.nanmean(res["top1_minus_top2"])),
            "raw_u_p_mean": float(up.mean()), "raw_u_p_std": float(up.std()), "raw_u_b_mean": float(ub.mean()), "raw_u_b_std": float(ub.std()),
            "raw_u_p_lower_sat_frac": float(np.mean(up <= -0.99)), "raw_u_p_upper_sat_frac": float(np.mean(up >= 0.99)),
            "raw_u_b_lower_sat_frac": float(np.mean(ub <= -0.99)), "raw_u_b_upper_sat_frac": float(np.mean(ub >= 0.99)),
            "P_mean_w": float(P.mean()), "P_std_w": float(P.std()), "B_mean_mhz": float(B.mean() / 1e6), "B_std_mhz": float(B.std() / 1e6),
            "P_at_min_frac": float(np.mean(P <= dp.ja.P_MIN_W + 1e-6)), "P_at_max_frac": float(np.mean(P >= dp.ja.P_MAX_W - 1e-6)),
            "B_at_min_frac": float(np.mean(B <= dp.ja.B_MIN_HZ + 1.0)), "B_at_max_frac": float(np.mean(B >= dp.ja.B_MAX_HZ - 1.0)),
            "node3_share": float(counts[3] / N), "expert_tm_share": float(expert_counts[dp.MODEL_INDEX["tm"]] / N)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", choices=dc.GROUPS, required=True); ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args(); dc.ensure_dirs()
    out = {"time": dc.now_bjt(), "group": args.group, "device": args.device, "checkpoints": [], "status": "running"}
    dc.write_json_atomic(dc.OPS / f"actor_eval_{args.group}_status.json", out)
    for ep in dc.CHECKPOINTS:
        cache = dc.CACHE / "actor_eval" / f"actor_{args.group}_ep{ep}.npz"
        if cache.exists():
            z = np.load(cache)
            res = {k: z[k] for k in z.files}
            elapsed = 0.0; note = "loaded_cache"
        else:
            res, info = dm.eval_actor_checkpoint_full(args.group, ep, device=args.device, save=True, need_logits=False)
            elapsed = info["elapsed"]; note = "computed"
        s = summarize(args.group, ep, res, elapsed); s["note"] = note
        out["checkpoints"].append(s)
        out["n_done"] = len(out["checkpoints"]); out["last_checkpoint"] = ep
        dc.write_json_atomic(dc.OPS / f"actor_eval_{args.group}_status.json", out)
        dc.log_line(dc.SERVER_LOG / "actor_eval.log", f"{args.group} ep{ep} {note} hit_all={s['hit_all']} hit_ge2={s['hit_ge2']} regret={s['regret_mean_all_ms']} node_ct={s['node_counts']}")
        print(json.dumps({"group": args.group, "ep": ep, "hit_all": s["hit_all"], "hit_ge2": s["hit_ge2"], "regret_ms": s["regret_mean_all_ms"], "elapsed": elapsed}), flush=True)
    out["status"] = "completed"; out["completed_time"] = dc.now_bjt()
    dc.write_json_atomic(dc.OPS / f"actor_eval_{args.group}_status.json", out)
    dc.write_json_atomic(dc.DIAG / f"actor_eval_summary_{args.group}.json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
