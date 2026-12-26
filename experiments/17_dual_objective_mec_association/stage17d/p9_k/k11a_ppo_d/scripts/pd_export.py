#!/usr/bin/env python3
"""Export and audit K11-A-PPO-D training records (history gz, audits, diagnostics summary).

Large checkpoints/replay buffers stay on the server; raw update JSON/transitions
stay in server run dirs and are summarized/exported compactly here.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pd_common as pd

TARGET = 5000
update_every = 1


def read_hist(path):
    rows = []
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    rows.append(json.loads(ln))
    return rows


def expected_lr(variant, ep, schedule=4000):
    if variant == "netdepth_fixedlr":
        return 1e-4
    frac = min((ep - 1) / (schedule - 1), 1.0)
    return 3e-4 + (1e-4 - 3e-4) * frac


def export_diag_summary(task, local_dir):
    variant = task["variant"]
    run_dir = Path(task["run_dir"])
    gl = run_dir / "gradient_logs"
    upd_files = sorted((gl / "updates").glob("update_*.json"))
    if not upd_files:
        return {"n_update_files": 0, "minibatches_csv": None, "updates_summary_csv": None}
    out_mb = local_dir / f"{variant}_minibatches.csv.gz"
    out_up = local_dir / f"{variant}_updates_summary.csv.gz"
    mb_fields = ["update_id", "rollout_id", "update_count", "global_env_step", "episode_start", "episode_end",
                 "ppo_epoch", "minibatch_in_epoch", "minibatch_id", "minibatch_count", "minibatch_size",
                 "learning_rate", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                 "gradient_norm", "gradient_clip_triggered", "update_skipped_nonfinite_grad",
                 "explained_variance_mb", "ratio_mean", "ratio_std", "advantage_mean_mb", "advantage_std_mb",
                 "active_clipped_branch_fraction",
                 "norm_gS", "norm_gL", "weighted_norm_gS", "weighted_norm_gL", "norm_joint", "R_grad", "cancellation_ratio",
                 "cos_SL", "dot_SL", "conflict_flag", "strong_conflict_flag", "valid_subgradient",
                 "zero_success_grad_flag", "zero_latency_grad_flag",
                 "projection_triggered", "projection_applied", "projection_reason",
                 "projected_policy_grad_norm", "projection_grad_change_norm", "projection_grad_change_ratio",
                 "cos_SL_after_projection", "actual_backward_source", "applied_descent_grad_recon_err",
                 "norm_actual_parameter_update", "dot_success_actual_update", "dot_latency_actual_update",
                 "dot_joint_actual_update", "cos_S_delta", "cos_L_delta", "cos_J_delta", "actual_update_type",
                 "grad_identity_err_m1", "grad_identity_rel_err_m1", "scalar_policy_identity_err_m1",
                 "vS_proxy_mean", "adv_D3_mean", "adv_D3_std", "adv_D3_used_mean", "adv_D3_used_std",
                 "adv_S_raw_mean", "adv_S_raw_absmean", "adv_L_raw_mean", "adv_L_raw_absmean",
                 "adv_total_raw_mean", "lambda_S", "lambda_L"]
    up_fields = ["update_id", "rollout_id", "update_count", "global_env_step", "episode_start", "episode_end",
                 "n_rows", "minibatch_count", "ppo_epochs_done", "early_stopped_target_kl",
                 "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "gradient_norm",
                 "policy_loss_mean", "value_loss_mean", "entropy_mean", "approx_kl_mean", "clip_fraction_mean",
                 "gradient_norm_mean", "gradient_clip_trigger_ratio", "learning_rate",
                 "reward_row_identity_max_err", "val_pointwise_identity_max_err", "adv_raw_identity_max_err_m1",
                 "adv_used_identity_max_err_m1", "clamp_fraction", "grad_identity_max_err_m1",
                 "grad_identity_max_rel_err_m1", "max_applied_descent_grad_recon_err",
                 "n_valid", "n_conflict", "n_strong_conflict", "conflict_frac_valid", "strong_conflict_frac_valid",
                 "n_projection_triggered", "projection_trigger_ratio", "n_projection_applied", "projection_applied_ratio",
                 "projection_enabled", "lambda_S", "lambda_L", "critic_gae_lambda_original",
                 "adv_D3_diag_identity_max_err", "adv_restore_identity_max_err_vs_original_total_gae",
                 "adv_D3_vs_total_raw_max_err", "clamp_fraction_D3", "adv_D3_raw_mean", "adv_D3_raw_std",
                 "adv_D3_raw_var", "adv_D3_used_mean", "adv_D3_used_std", "adv_total_raw_var",
                 "adv_S_raw_mean", "adv_S_raw_absmean", "adv_L_raw_mean", "adv_L_raw_absmean",
                 "reward_rollout_mean", "done_flag", "variant"]
    mbs = []
    ups = []
    n_mb = 0
    for p in upd_files:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        u = d.get("update") or {}
        ups.append(u)
        for mb in (d.get("minibatches") or []):
            row = dict(mb)
            row["_update_episode_end"] = u.get("episode_end")
            if "update_count" not in row:
                row["update_count"] = u.get("update_id")
            if "minibatch_count" not in row:
                row["minibatch_count"] = row.get("minibatch_id")
            mbs.append(row); n_mb += 1
    fields_mb = list(mb_fields) + ["_update_episode_end"]
    with gzip.open(out_mb, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields_mb, extrasaction="ignore")
        w.writeheader(); w.writerows(mbs)
    # updates summary: include chosen fields; keep only keys present or write blanks
    with gzip.open(out_up, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=up_fields, extrasaction="ignore", restval="")
        w.writeheader()
        for u in ups:
            w.writerow(u)
    # combined D3 transitions (if present)
    trans_out = None
    if variant == "d3":
        tdir = gl / "transitions"
        tfiles = sorted(tdir.glob("update_*_transitions.csv.gz"))
        if tfiles:
            trans_out = local_dir / "d3_transitions.csv.gz"
            first = True
            with gzip.open(trans_out, "wt", encoding="utf-8", newline="") as out_f:
                w = None
                for p in tfiles:
                    with gzip.open(p, "rt", encoding="utf-8", newline="") as in_f:
                        rd = csv.DictReader(in_f)
                        if w is None:
                            w = csv.DictWriter(out_f, fieldnames=list(rd.fieldnames))
                            w.writeheader()
                        for row in rd:
                            w.writerow(row)
    return {"n_update_files": len(upd_files), "n_minibatches": n_mb,
            "minibatches_csv": out_mb.name, "updates_summary_csv": out_up.name,
            "transitions_csv": trans_out.name if trans_out else None,
            "minibatches_bytes": out_mb.stat().st_size,
            "transitions_bytes": trans_out.stat().st_size if trans_out else 0}


def compress_history(src, dst):
    tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    with open(src, "rb") as fin, gzip.open(tmp, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    os.replace(tmp, dst)


def export_task(task, allow_partial=False):
    v = task["variant"]
    run_dir = Path(task["run_dir"])
    local_dir = pd.ROOT / task["local_dir"]
    local_dir.mkdir(parents=True, exist_ok=True)
    hist_src = run_dir / "history.jsonl"
    rows = read_hist(hist_src)
    errors = []
    warnings = []
    done = (run_dir / "DONE").exists()
    n = len(rows)
    eps = [int(r.get("episode", -1)) for r in rows]
    contiguous = eps == list(range(1, n + 1))
    target_ok = (n == TARGET) if not allow_partial else (0 < n <= TARGET)
    if not contiguous:
        errors.append(f"history episodes not contiguous 1..{n}: first={eps[:3]} last={eps[-3:]}")
    if not target_ok:
        errors.append(f"history rows {n} != target {TARGET}")
    if not done and not allow_partial:
        errors.append("DONE file missing")
    # LR audit over history
    lr_dev = []
    for r in rows:
        ep = int(r.get("episode", -1))
        lr = r.get("learning_rate")
        if lr is None:
            errors.append(f"missing learning_rate at ep {ep}"); continue
        exp = expected_lr(v, ep)
        if abs(float(lr) - exp) > 1e-12:
            lr_dev.append((ep, float(lr), exp))
    if lr_dev:
        errors.append(f"LR deviation episodes={len(lr_dev)} first={lr_dev[:3]}")
    lr_vals = [float(r.get("learning_rate")) for r in rows if r.get("learning_rate") is not None]
    # reward/finite checks
    nonfinite = 0
    for r in rows:
        for k in ("episode_reward", "avg_single_step_latency_ms", "cumulative_e2e_ms", "learning_rate"):
            x = r.get(k)
            if x is not None:
                try:
                    if not math.isfinite(float(x)):
                        nonfinite += 1
                except Exception:
                    pass
    if nonfinite:
        errors.append(f"nonfinite values in history: {nonfinite}")
    # checkpoint audit
    ckpt_rows = []
    last_pt = run_dir / "last.pt"
    ck_meta = {}
    if last_pt.exists():
        try:
            import torch
            ck = torch.load(last_pt, map_location="cpu", weights_only=False)
            ck_meta = {"episode": int(ck.get("episode", -1)), "updates": int(ck.get("updates", -1)),
                       "variant": ck.get("variant"), "hidden_dims": list(ck.get("hidden_dims", [])),
                       "optimizer_lrs": [float(g.get("lr")) for g in ck.get("optimizers", {}).get("opt", {}).get("param_groups", [])],
                       "has_ppo_buf": ck.get("ppo_buf") is not None,
                       "has_value_proxy": ck.get("diag_value_proxy") is not None,
                       "lr_meta": ck.get("lr_meta"),
                       "rng_keys": sorted((ck.get("rng") or {}).keys())}
            if ck_meta["episode"] != (TARGET if not allow_partial else n):
                errors.append(f"last.pt episode {ck_meta['episode']} != expected")
            if ck_meta["hidden_dims"] != task["hidden_dims"]:
                errors.append(f"checkpoint hidden_dims {ck_meta['hidden_dims']} != {task['hidden_dims']}")
            if v == "netdepth_fixedlr" and any(abs(x - 1e-4) > 1e-15 for x in ck_meta["optimizer_lrs"]):
                errors.append(f"netdepth checkpoint optimizer lr not 1e-4: {ck_meta['optimizer_lrs']}")
            if v in ("d1", "d3") and not ck_meta["has_value_proxy"]:
                errors.append("value proxy state missing in checkpoint")
        except Exception as e:
            errors.append(f"checkpoint load failed: {type(e).__name__}: {e}")
    elif not allow_partial:
        errors.append("last.pt missing")
    ckpts = [("last.pt", last_pt)] + [(f"stage_{e}.pt", run_dir / f"stage_{e}.pt")
                                      for e in range(500, TARGET + 1, 500)] + \
            [(f"milestone_{e}.pt", run_dir / "checkpoints" / f"milestone_{e}.pt")
             for e in range(1000, TARGET + 1, 1000)]
    seen = set()
    for name, p in ckpts:
        if name in seen:
            continue
        seen.add(name)
        exists = p.exists()
        size = p.stat().st_size if exists else 0
        mtime = pd.now_bjt()  # replaced below
        if not allow_partial and not exists:
            errors.append(f"missing checkpoint {name}")
        if exists:
            import datetime
            mtime = datetime.datetime.fromtimestamp(p.stat().st_mtime, pd.BJ).strftime("%Y-%m-%d %H:%M:%S")
        ckpt_rows.append({"checkpoint": name, "server_path": str(p), "exists": exists,
                          "size_bytes": size, "mtime_bjt": mtime})
    pd.write_csv(local_dir / "checkpoint_manifest.csv", ckpt_rows)
    # export config/meta files
    for fn in ("effective_config.json", "run_meta.json", "training_summary.json", "fresh_origin.json",
               "training_state.json"):
        p = run_dir / fn
        if p.exists():
            shutil.copy2(p, local_dir / fn)
    if hist_src.exists():
        compress_history(hist_src, local_dir / "history.jsonl.gz")
    diag = export_diag_summary(task, local_dir) if (not allow_partial) else {"skipped": "partial"}
    audit = {"time": pd.now_bjt(), "task_name": task["task_name"], "variant": v, "run_dir": str(run_dir),
             "history_rows": n, "episodes_contiguous": contiguous, "target_ok": target_ok,
             "done_file": done, "lr_mode": task["lr_mode"],
             "lr_min": min(lr_vals) if lr_vals else None, "lr_max": max(lr_vals) if lr_vals else None,
             "lr_deviation_episodes": len(lr_dev),
             "expected_lr_ep1": expected_lr(v, 1), "expected_lr_ep4000": expected_lr(v, 4000),
             "expected_lr_ep4001": expected_lr(v, 4001), "expected_lr_ep5000": expected_lr(v, 5000),
             "hidden_dims_expected": task["hidden_dims"], "checkpoint_last": ck_meta,
             "n_stage_checkpoints_found": sum(1 for r in ckpt_rows if r["exists"] and r["checkpoint"].startswith("stage_")),
             "diagnostics": diag, "errors": errors, "warnings": warnings, "pass": len(errors) == 0}
    pd.write_json_atomic(local_dir / "training_audit.json", audit)
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--variant", default="")
    args = ap.parse_args()
    pd.ensure_dirs()
    out = {}
    for t in pd.TASKS:
        if args.variant and t["variant"] != args.variant:
            continue
        out[t["variant"]] = export_task(t, allow_partial=args.allow_partial)
    print(json.dumps({k: {"pass": v["pass"], "rows": v["history_rows"], "errors": v["errors"],
                          "lr_dev": v["lr_deviation_episodes"], "diag": v.get("diagnostics")}
                      for k, v in out.items()}, ensure_ascii=False, indent=2))
    if not args.allow_partial and not all(v["pass"] for v in out.values()):
        raise SystemExit("EXPORT AUDIT FAILED")


if __name__ == "__main__":
    main()
