#!/usr/bin/env python3
"""Export and audit K11-A-PPO-FixedLR training records (6000 episodes each)."""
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
import fl_common as fl

TARGET = 6000


def expected_lr(task, ep):
    return float(task["fixed_lr"])


def export_diag_summary(task, local_dir):
    run_dir = Path(task["run_dir"]); gl = run_dir / "gradient_logs"
    upd_files = sorted((gl / "updates").glob("update_*.json"))
    if not upd_files:
        return {"n_update_files": 0}
    out_mb = local_dir / "minibatches.csv.gz"
    out_up = local_dir / "updates_summary.csv.gz"
    mb_fields = ["update_id", "rollout_id", "update_count", "global_env_step", "episode_start", "episode_end",
                 "ppo_epoch", "minibatch_in_epoch", "minibatch_id", "minibatch_count", "minibatch_size",
                 "learning_rate", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                 "gradient_norm_before_clip", "gradient_norm_after_clip", "gradient_clipping_triggered",
                 "update_skipped_nonfinite_grad", "explained_variance", "ratio_mean", "ratio_std",
                 "advantage_mean", "advantage_std", "return_mean", "return_std"]
    up_fields = ["update_id", "rollout_id", "update_count", "global_env_step", "episode_start", "episode_end",
                 "n_rows", "minibatch_count", "actual_minibatch_count", "actual_ppo_epochs", "ppo_epochs_done",
                 "target_kl_early_stop", "early_stopped_target_kl", "policy_loss", "value_loss", "entropy",
                 "approx_kl", "clip_fraction", "gradient_norm_before_clip", "gradient_norm_after_clip",
                 "gradient_clipping_triggered", "gradient_clipping_triggered_ratio", "learning_rate",
                 "explained_variance", "advantage_mean", "advantage_std", "normalized_advantage_mean",
                 "normalized_advantage_std", "return_mean", "return_std", "clamp_fraction",
                 "n_mb_skipped_nonfinite", "policy_loss_last", "value_loss_last", "entropy_last",
                 "approx_kl_last", "clip_fraction_last", "gradient_norm_before_clip_last",
                 "gradient_norm_after_clip_last", "done_flag"]
    mbs = []; ups = []; n_mb = 0
    for p in upd_files:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        u = d.get("update") or {}
        ups.append(u)
        for mb in (d.get("minibatches") or []):
            row = dict(mb)
            if "update_count" not in row:
                row["update_count"] = u.get("update_id")
            if "minibatch_count" not in row:
                row["minibatch_count"] = row.get("minibatch_id")
            mbs.append(row); n_mb += 1
    with gzip.open(out_mb, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=mb_fields, extrasaction="ignore", restval="")
        w.writeheader(); w.writerows(mbs)
    with gzip.open(out_up, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=up_fields, extrasaction="ignore", restval="")
        w.writeheader(); w.writerows(ups)
    return {"n_update_files": len(upd_files), "n_minibatches": n_mb,
            "minibatches_csv": out_mb.name, "updates_summary_csv": out_up.name,
            "minibatches_bytes": out_mb.stat().st_size, "updates_bytes": out_up.stat().st_size,
            "early_stop_updates": sum(1 for u in ups if u.get("target_kl_early_stop")),
            "mean_actual_ppo_epochs": (sum(int(float(u.get("actual_ppo_epochs") or 0)) for u in ups) / len(ups)) if ups else None}


def compress_history(src, dst):
    tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    with open(src, "rb") as fin, gzip.open(tmp, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    os.replace(tmp, dst)


def export_task(task, allow_partial=False):
    v = task["variant"]; run_dir = Path(task["run_dir"]); local_dir = fl.ROOT / task["local_dir"]
    local_dir.mkdir(parents=True, exist_ok=True)
    hist_src = run_dir / "history.jsonl"
    rows = fl.read_jsonl(hist_src) if hist_src.exists() else []
    errors = []
    n = len(rows); eps = [int(r.get("episode", -1)) for r in rows]
    contiguous = eps == list(range(1, n + 1))
    done = (run_dir / "DONE").exists()
    target_ok = (n == TARGET) if not allow_partial else (0 < n <= TARGET)
    if not contiguous:
        errors.append(f"history episodes not contiguous 1..{n}")
    if not target_ok:
        errors.append(f"history rows {n} != target {TARGET}")
    if not done and not allow_partial:
        errors.append("DONE missing")
    target_lr = float(task["fixed_lr"])
    lr_dev = []
    for r in rows:
        ep = int(r.get("episode", -1)); lr = r.get("learning_rate")
        if lr is None:
            errors.append(f"missing learning_rate ep {ep}"); continue
        if abs(float(lr) - target_lr) > 1e-15:
            lr_dev.append((ep, float(lr), target_lr))
    if lr_dev:
        errors.append(f"LR deviation episodes={len(lr_dev)} first={lr_dev[:3]}")
    lr_vals = [float(r.get("learning_rate")) for r in rows if r.get("learning_rate") is not None]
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
        errors.append(f"nonfinite history values={nonfinite}")
    # checkpoint audit
    ckpt_rows = []
    last_pt = run_dir / "last.pt"
    ck_meta = {}
    if last_pt.exists():
        try:
            import torch
            ck = torch.load(last_pt, map_location="cpu", weights_only=False)
            opt_lrs = [float(g.get("lr")) for g in ck.get("optimizers", {}).get("opt", {}).get("param_groups", [])]
            ck_meta = {"episode": int(ck.get("episode", -1)), "updates": int(ck.get("updates", -1)),
                       "variant": ck.get("variant"), "hidden_dims": list(ck.get("hidden_dims", [])),
                       "fixed_lr": ck.get("fixed_lr"),
                       "optimizer_lrs": opt_lrs, "has_ppo_buf": ck.get("ppo_buf") is not None,
                       "lr_meta": ck.get("lr_meta"),
                       "rng_keys": sorted((ck.get("rng") or {}).keys())}
            if ck_meta["episode"] != (TARGET if not allow_partial else n):
                errors.append(f"last.pt episode {ck_meta['episode']} != expected {n if allow_partial else TARGET}")
            if ck_meta["hidden_dims"] != [256, 256]:
                errors.append(f"last.pt hidden_dims {ck_meta['hidden_dims']} != [256, 256]")
            if abs(float(ck_meta.get("fixed_lr", -1)) - target_lr) > 1e-15:
                errors.append(f"last.pt fixed_lr {ck_meta.get('fixed_lr')} != {target_lr}")
            if any(abs(x - target_lr) > 1e-15 for x in opt_lrs):
                errors.append(f"last.pt optimizer lr {opt_lrs} != {target_lr}")
            if not ck_meta["lr_meta"] or ck_meta["lr_meta"].get("scheduler") is not None or not ck_meta["lr_meta"].get("lr_schedule_disabled"):
                errors.append("last.pt lr_meta missing/disable flag invalid")
        except Exception as e:
            errors.append(f"checkpoint load failed: {type(e).__name__}: {e}")
    elif not allow_partial:
        errors.append("last.pt missing")
    ckpts = [("last.pt", last_pt)] + [(f"stage_{e}.pt", run_dir / f"stage_{e}.pt") for e in range(500, TARGET + 1, 500)] + \
            [(f"milestone_{e}.pt", run_dir / "checkpoints" / f"milestone_{e}.pt") for e in range(1000, TARGET + 1, 1000)]
    seen = set()
    import datetime
    for name, p in ckpts:
        if name in seen:
            continue
        seen.add(name)
        exists = p.exists(); size = p.stat().st_size if exists else 0
        mtime = datetime.datetime.fromtimestamp(p.stat().st_mtime, fl.BJ).strftime("%Y-%m-%d %H:%M:%S") if exists else ""
        if not allow_partial and not exists:
            errors.append(f"missing checkpoint {name}")
        ckpt_rows.append({"checkpoint": name, "server_path": str(p), "exists": exists,
                          "size_bytes": size, "mtime_bjt": mtime})
    fl.write_csv(local_dir / "checkpoint_manifest.csv", ckpt_rows)
    for fn in ("effective_config.json", "run_meta.json", "training_summary.json", "fresh_origin.json", "training_state.json"):
        p = run_dir / fn
        if p.exists():
            shutil.copy2(p, local_dir / fn)
    if hist_src.exists():
        compress_history(hist_src, local_dir / "history.jsonl.gz")
    diag = export_diag_summary(task, local_dir) if not allow_partial else {"skipped": "partial"}
    audit = {"time": fl.now_bjt(), "task_name": task["task_name"], "variant": v, "run_dir": str(run_dir),
             "history_rows": n, "episodes_contiguous": contiguous, "target_ok": target_ok, "done_file": done,
             "hidden_dims_expected": [256, 256], "fixed_lr_configured": target_lr,
             "lr_min": min(lr_vals) if lr_vals else None, "lr_max": max(lr_vals) if lr_vals else None,
             "lr_distinct_values": sorted(set(lr_vals))[:10],
             "lr_deviation_episodes": len(lr_dev),
             "lr_abnormal_episodes": [x[0] for x in lr_dev[:20]],
             "checkpoint_last": ck_meta,
             "n_stage_checkpoints_found": sum(1 for r in ckpt_rows if r["exists"] and r["checkpoint"].startswith("stage_")),
             "n_required_stage_checkpoints": 12,
             "diagnostics": diag, "errors": errors, "pass": len(errors) == 0}
    fl.write_json_atomic(local_dir / "training_audit.json", audit)
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    fl.ensure_dirs()
    out = {t["variant"]: export_task(t, allow_partial=args.allow_partial) for t in fl.TASKS}
    print(json.dumps({k: {"pass": v["pass"], "rows": v["history_rows"], "errors": v["errors"],
                          "lr_dev": v["lr_deviation_episodes"], "diag": v.get("diagnostics")}
                      for k, v in out.items()}, ensure_ascii=False, indent=2))
    if not args.allow_partial and not all(v["pass"] for v in out.values()):
        raise SystemExit("EXPORT AUDIT FAILED")


if __name__ == "__main__":
    main()
