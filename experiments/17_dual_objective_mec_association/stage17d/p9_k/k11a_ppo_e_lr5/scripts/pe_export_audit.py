#!/usr/bin/env python3
"""Final training export & integrity/LR/checkpoint audit for K11-A-PPO-E-LR5."""
from __future__ import annotations

import gzip
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

TARGET = 6000


def audit_task(task, export=True):
    tid = task["id"]; rd = Path(task["run_dir"]); errs = []
    out = {"task_key": tid, "task_name": task["task_name"], "run_dir": str(rd), "errors": errs}
    rows = pc.read_history(rd / "history.jsonl")
    eps = [int(r.get("episode", -1)) for r in rows]
    out["history_rows"] = len(rows)
    if len(rows) != TARGET: errs.append(f"history rows {len(rows)} != {TARGET}")
    if eps != list(range(1, TARGET + 1)): errs.append("history episodes not contiguous/unique 1..6000")
    fo = pc.read_json(rd / "fresh_origin.json", {}) or {}
    so = pc.read_json(rd / "smoke_origin.json", None)
    if not fo: errs.append("fresh_origin.json missing")
    else:
        if fo.get("seed") != 42 or fo.get("episodes") != 6000 or fo.get("hidden_dims") != [256, 256]:
            errs.append(f"fresh origin fields mismatch: seed={fo.get('seed')} episodes={fo.get('episodes')} hidden={fo.get('hidden_dims')}")
        if fo.get("task_key") != tid or fo.get("task_name") != task["task_name"]: errs.append("fresh origin task mismatch")
        if fo.get("smoke") is not False or so is not None: errs.append("formal run marked smoke or smoke_origin exists")
        if "Episode 0" not in str(fo.get("initialization", "")): errs.append("fresh initialization not Episode 0")
        if bool(fo.get("dominance_mask", False)) != bool(task["dominance_mask"]): errs.append("fresh origin dominance_mask mismatch")
        if fo.get("lr_mode") != task["lr_mode"]: errs.append("fresh origin lr_mode mismatch")
    out["fresh_origin"] = fo
    # tasks/orders verification
    train_tasks, orders, tpth, opth = pc.load_train_data()
    rs = len(orders[0]); order_mis = 0; task_mis = 0; missing = 0; miss_ex = []
    max_rew_err = 0.0; max_lat_err = 0.0; nonfinite = 0; lr_bad = []; lr_group_bad = []; feas_bad = []
    req_common = ["episode", "task_id", "task_index", "task_order", "global_step", "success", "episode_reward",
                  "avg_single_step_latency_ms", "cumulative_e2e_ms", "valid_mec_service_count", "navigation_steps",
                  "termination_reason", "no_feasible_mec_count", "expert_selection_counts",
                  "max_node_share", "learning_rate", "expected_learning_rate", "lr_mode", "feasible_mean",
                  "actor_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction", "gradient_norm",
                  "updates", "elapsed_time", "episode_time_sec", "gpu_idx"]
    req_mask = ["pe_mask_triggered_steps", "pe_mask_trigger_rate_feasible_steps", "pe_deleted_actions_total",
                "pe_feasible_before_mean", "pe_feasible_after_mean", "pe_same_expert_min_hit_rate",
                "pe_same_expert_non_min_selection_rate", "pe_same_expert_regret_ms_mean", "pe_same_expert_regret_ms_p50",
                "pe_same_expert_regret_ms_p90", "pe_same_expert_regret_ms_p95"]
    updates_last = 0
    for i, r in enumerate(rows):
        ep = int(r["episode"])
        miss = [k for k in req_common if k not in r] + ([k for k in req_mask if k not in r] if task["dominance_mask"] else [])
        if "selected_mec_counts" not in r and "mec_node_selection_counts" not in r:
            miss.append("selected_mec_counts|mec_node_selection_counts")
        if miss:
            missing += 1
            if len(miss_ex) < 5: miss_ex.append({"episode": ep, "missing": miss})
        rnd = (ep - 1) // rs; rpos = (ep - 1) % rs
        oi = int(orders[rnd % len(orders)][rpos]); tsk = train_tasks[oi]
        exp_id = f"{tsk.get('map', 'unknown')}:{int(tsk['index'])}"
        if int(r.get("task_order", -999)) != oi: order_mis += 1
        if str(r.get("task_id")) != exp_id or int(r.get("task_index", -999)) != int(tsk["index"]): task_mis += 1
        S = bool(r.get("success")); T = int(r.get("valid_mec_service_count", 0) or 0)
        mc = r.get("selected_mec_counts") if "selected_mec_counts" in r else r.get("mec_node_selection_counts")
        if isinstance(mc, dict):
            try:
                if sum(int(v) for v in mc.values()) != T:
                    feas_bad.append(f"ep{ep}: mec selection counts sum {sum(int(v) for v in mc.values())} != valid_mec_service_count {T}")
            except Exception:
                feas_bad.append(f"ep{ep}: mec selection counts not integer-valued")
        elif mc is not None:
            feas_bad.append(f"ep{ep}: mec selection counts not dict")
        D = float(r.get("cumulative_e2e_ms", 0.0) or 0.0); R = float(r.get("episode_reward", 0.0) or 0.0)
        L = (D / T) if T > 0 else None
        Gformula = 0.0 if T <= 0 else 0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L / 400.0)
        max_rew_err = max(max_rew_err, abs(R - Gformula))
        logged_L = pc.fnum(r.get("avg_single_step_latency_ms"))
        if T > 0 and (logged_L is None or abs(logged_L - L) > 1e-7):
            max_lat_err = max(max_lat_err, abs((logged_L if logged_L is not None else -999) - L))
        if T <= 0 and logged_L is not None:
            max_lat_err = max(max_lat_err, abs(logged_L))
        for k in ("episode_reward", "avg_single_step_latency_ms", "cumulative_e2e_ms", "learning_rate"):
            v = r.get(k)
            if isinstance(v, float) and not math.isfinite(v): nonfinite += 1
        exp_lr = pc.lr_for_task(task, ep)
        lr_v = pc.fnum(r.get("learning_rate")); exp_v = pc.fnum(r.get("expected_learning_rate"))
        if lr_v is None or abs(lr_v - exp_lr) > 1e-12 or exp_v is None or abs(exp_v - exp_lr) > 1e-12:
            lr_bad.append(f"ep{ep}: lr={lr_v} exp_field={exp_v} expected={exp_lr}")
        lrs = r.get("lr_param_groups")
        if not isinstance(lrs, list) or not lrs or any(abs(float(x) - exp_lr) > 1e-12 for x in lrs):
            lr_group_bad.append(f"ep{ep}: {lrs} vs {exp_lr}")
        if not bool(r.get("lr_check_ok")):
            lr_bad.append(f"ep{ep}: lr_check_ok false")
        # feasibility / no-feasible sanity
        if T > 0 and pc.fnum(r.get("feasible_mean")) is not None and float(r["feasible_mean"]) <= 0:
            feas_bad.append(f"ep{ep}: feasible_mean<=0 with T>0")
        if S and T <= 0: feas_bad.append(f"ep{ep}: success T<=0")
        if T <= 0 and abs(R) > 1e-12: feas_bad.append(f"ep{ep}: zero-service reward nonzero")
        updates_last = max(updates_last, int(float(r.get("updates", 0) or 0)))
        if task["dominance_mask"]:
            if int(r.get("pe_n_feasible_steps", 0) or 0) > 0:
                if pc.fnum(r.get("pe_mask_trigger_rate_feasible_steps")) is None:
                    feas_bad.append(f"ep{ep}: missing mask trigger rate")
            if int(r.get("valid_mec_service_count", 0) or 0) <= 0 and int(r.get("pe_n_feasible_steps", 0) or 0) > 0:
                pass
    out.update({"task_order_mismatches": order_mis, "task_id_mismatches": task_mis,
                "missing_required_fields_rows": missing, "missing_examples": miss_ex,
                "max_reward_formula_error": max_rew_err, "max_latency_identity_error": max_lat_err,
                "nonfinite_count": nonfinite, "lr_deviation_count": len(lr_bad), "lr_examples": lr_bad[:5],
                "lr_param_group_deviation_count": len(lr_group_bad), "lr_group_examples": lr_group_bad[:5],
                "feasibility_errors": feas_bad[:10], "updates_last": updates_last})
    if missing: errs.append(f"missing fields rows={missing} ex={miss_ex[:2]}")
    if order_mis: errs.append(f"task_order mismatches {order_mis}")
    if task_mis: errs.append(f"task_id mismatches {task_mis}")
    if max_rew_err > 1e-9: errs.append(f"reward formula max err {max_rew_err}")
    if max_lat_err > 1e-5: errs.append(f"latency identity max err {max_lat_err}")
    if nonfinite: errs.append(f"nonfinite values {nonfinite}")
    if lr_bad: errs.append(f"LR deviations {len(lr_bad)} ex={lr_bad[:3]}")
    if lr_group_bad: errs.append(f"LR param group deviations {len(lr_group_bad)} ex={lr_group_bad[:3]}")
    if feas_bad: errs.append(f"feasibility errors {feas_bad[:3]}")
    # checkpoints
    ck_rows = []
    lastp = rd / "last.pt"; stages = [rd / f"stage_{ep}.pt" for ep in range(500, 6001, 500)]
    for p in stages:
        if not p.exists(): errs.append(f"missing checkpoint {p.name}")
    if not lastp.exists(): errs.append("last.pt missing")
    if lastp.exists() and (rd / "stage_6000.pt").exists() and pc.sha256_file(lastp) != pc.sha256_file(rd / "stage_6000.pt"):
        errs.append("last.pt != stage_6000.pt")
    ck_objs = {}
    for role, ep_exp, p in [("last.pt", 6000, lastp)] + [(f"stage_{e}.pt", e, rd / f"stage_{e}.pt") for e in range(500, 6001, 500)]:
        if not p.exists(): continue
        try:
            ck, ckerrs = pc.validate_ppo_checkpoint(p, task, ep_exp)
        except Exception as e:
            errs.append(f"{role} load/validate error {type(e).__name__}: {e}"); continue
        if ckerrs: errs.append(f"{role} validation errors: {ckerrs}")
        opt_lrs = {k: [float(g["lr"]) for g in v.get("param_groups", [])] for k, v in (ck.get("optimizers") or {}).items()}
        exp_lr = pc.lr_for_task(task, ep_exp)
        lr_ck_ok = all(abs(x - exp_lr) <= 1e-12 for arr in opt_lrs.values() for x in arr) and len(opt_lrs) == 1 and "opt" in opt_lrs
        if not lr_ck_ok: errs.append(f"{role} optimizer lr mismatch {opt_lrs} expected {exp_lr}")
        if not (ck.get("state") and ck.get("rng") and ck.get("hist_sr") is not None):
            errs.append(f"{role} missing resume state")
        if ck.get("lr_meta", {}).get("lr_mode") != task["lr_mode"]:
            errs.append(f"{role} lr_meta mode mismatch")
        if "ppo_buf" not in ck:
            errs.append(f"{role} missing ppo_buf")
        info = {"role": role, "episode_expected": ep_exp, "path": str(p), "size_bytes": p.stat().st_size,
                "sha256": pc.sha256_file(p), "episode": int(ck.get("episode", -1)),
                "algorithm": ck.get("algorithm"), "experiment_name": ck.get("experiment_name"),
                "task_name": ck.get("task_name"), "task_key": ck.get("task_key"),
                "hidden_dims": list(ck.get("hidden_dims") or []), "action_dim": ck.get("action_dim"),
                "dominance_mask": ck.get("dominance_mask"), "lr_mode": ck.get("lr_mode"),
                "param_count": pc.ppo_checkpoint_param_count(), "optimizer_keys": sorted(opt_lrs.keys()),
                "optimizer_param_group_lrs": opt_lrs, "expected_lr": exp_lr,
                "state_dim": ck.get("state_dim"), "seed": ck.get("seed"),
                "has_state": bool(ck.get("state")), "has_rng": bool(ck.get("rng")),
                "ppo_buf_rows": len((ck.get("ppo_buf") or {}).get("rows_raw") or []),
                "hist_sr_len": len(ck.get("hist_sr") or [])}
        ck_objs[role] = info; ck_rows.append(info)
    out["checkpoints"] = ck_rows
    out["last_pt"] = ck_objs.get("last.pt")
    if ck_objs.get("last.pt"):
        cp = ck_objs["last.pt"]
        # Optimizer (Adam) step counts minibatch updates = PPO epochs * minibatches per
        # PPO update, NOT the number of PPO update calls logged in history["updates"].
        # Derive the exact expected Adam step count from actual transitions and epochs.
        try:
            ckl = torch.load(lastp, map_location="cpu", weights_only=False)
            steps = []
            for st in (ckl.get("optimizers", {}).get("opt", {}).get("state") or {}).values():
                if isinstance(st, dict) and "step" in st:
                    steps.append(int(st["step"].item()) if hasattr(st["step"], "item") else int(st["step"]))
            out["optimizer_step_max"] = max(steps) if steps else None
            ecfg = pc.read_json(rd / "effective_config.json", {}) or {}
            pcfg = ecfg.get("config") or {}
            rollout = int(pcfg.get("ppo_rollout") or ecfg.get("ppo_rollout") or 2048)
            mb = int(pcfg.get("ppo_minibatch") or 128)
            update_rows = [r for r in rows if r.get("ppo_update_this_episode")]
            bad_ev = [r.get("episode") for r in update_rows if int(r.get("per_episode_ppo_updates", 0) or 0) != 1]
            total_trans = sum(int(r.get("n_learning_transitions", 0) or 0) for r in rows)
            reg_updates = sum(int(r.get("per_episode_ppo_updates", 0) or 0) for r in update_rows)
            residual = total_trans - reg_updates * rollout
            exp_updates_total = reg_updates + (1 if residual > 0 else 0)
            if bad_ev:
                errs.append(f"optimizer audit requires per_episode_ppo_updates==1 for epoch attribution; exceptions={bad_ev[:5]}")
            elif residual < 0:
                errs.append(f"optimizer audit: negative residual transitions {residual} (total={total_trans}, regular={reg_updates}x{rollout})")
            else:
                exp_steps = 0
                ep_missing = []
                for r in update_rows:
                    epd = r.get("ppo_epochs_done")
                    if epd is None:
                        ep_missing.append(r.get("episode"))
                    else:
                        exp_steps += int(round(float(epd))) * math.ceil(rollout / mb)
                res_epochs = 0
                if residual > 0:
                    fr = pc.read_json(rd / "final_residual_update.json", None)
                    if not fr:
                        errs.append("residual PPO transitions present but final_residual_update.json missing")
                    elif fr.get("ppo_epochs_done") is None:
                        errs.append("final_residual_update.json missing ppo_epochs_done")
                    else:
                        res_epochs = int(round(float(fr.get("ppo_epochs_done"))))
                        exp_steps += res_epochs * math.ceil(residual / mb)
                if ep_missing:
                    errs.append(f"update rows missing ppo_epochs_done at episodes {ep_missing[:5]}")
                out.update({"optimizer_step_expected": exp_steps, "optimizer_step_actual": out.get("optimizer_step_max"),
                            "ppo_regular_updates": reg_updates, "ppo_residual_transitions": residual,
                            "ppo_residual_epochs": res_epochs, "ppo_total_transitions": total_trans,
                            "ppo_updates_total_expected": exp_updates_total,
                            "optimizer_step_formula": f"regular={reg_updates}*epochs*ceil({rollout}/{mb}) + residual={residual}*{res_epochs} epochs"})
                if steps and not ep_missing and not (residual > 0 and not (rd / "final_residual_update.json").exists()):
                    if max(steps) != exp_steps:
                        errs.append(f"optimizer Adam steps {max(steps)} != expected {exp_steps} ({out['optimizer_step_formula']})")
                if int(ckl.get("updates", -1)) != exp_updates_total:
                    errs.append(f"checkpoint updates {ckl.get('updates')} != expected total PPO updates {exp_updates_total} (regular {reg_updates} + residual {1 if residual>0 else 0})")
        except Exception as e:
            errs.append(f"optimizer step inspect error {e}")
    # PPO-E mask diagnostics presence
    if task["dominance_mask"]:
        trig_steps = sum(int(r.get("pe_mask_triggered_steps", 0) or 0) for r in rows)
        out["pe_mask_triggered_steps_total"] = trig_steps
        out["pe_deleted_actions_total"] = sum(int(r.get("pe_deleted_actions_total", 0) or 0) for r in rows)
        out["pe_total_decision_steps"] = sum(int(r.get("pe_n_decision_steps", 0) or 0) for r in rows)
        out["pe_total_feasible_steps"] = sum(int(r.get("pe_n_feasible_steps", 0) or 0) for r in rows)
        if trig_steps <= 0: errs.append("PPO-E dominance mask never triggered in full training (implementation/environment check required)")
    # smoke evidence
    smoke_p = pc.AUDIT / "smoke" / tid / "smoke_result.json"
    smoke = pc.read_json(smoke_p, {}) or {}
    out["smoke"] = smoke
    if not smoke.get("pass"): errs.append("smoke result missing/failed")
    out["pass"] = len(errs) == 0
    if export:
        ldir = pc.ROOT / task["local_dir"]; ldir.mkdir(parents=True, exist_ok=True)
        # compress history
        with open(rd / "history.jsonl", "rb") as fi, gzip.open(ldir / "history.jsonl.gz", "wb") as fo:
            for b in iter(lambda: fi.read(1 << 20), b""): fo.write(b)
        for fn in ("effective_config.json", "run_meta.json", "training_summary.json", "training_state.json",
                   "fresh_origin.json", "final_buffer_audit.json", "training_command.txt", "final_residual_update.json"):
            sp = rd / fn
            if sp.exists(): shutil.copy2(sp, ldir / fn)
        for sp in sorted(rd.glob("stage_stats_ep*.json")):
            shutil.copy2(sp, ldir / sp.name)
        # exports: history csv.gz? save summary + checkpoint manifest
        pc.write_csv(ldir / "checkpoint_manifest.csv", ck_rows)
        pc.write_json_atomic(ldir / "training_audit.json", out)
        # LR audit rows per audit episode + checkpoints
        lr_rows = []
        for ep in (1, 100, 500, 1000, 2000, 3000, 4000, 4500, 5000, 5500, 6000):
            if ep <= len(rows):
                r = rows[ep - 1]
                lr_rows.append({"task_key": tid, "task_name": task["task_name"], "audit_node": f"episode_{ep}",
                                "episode": ep, "expected_lr": pc.lr_for_task(task, ep), "actual_lr": r.get("learning_rate"),
                                "lr_param_groups": json.dumps(r.get("lr_param_groups")), "lr_mode": task["lr_mode"],
                                "pass": abs(float(r.get("learning_rate", -1)) - pc.lr_for_task(task, ep)) <= 1e-12})
        for c in ck_rows:
            if c["role"] in ("stage_500.pt", "stage_1000.pt", "stage_2000.pt", "stage_3000.pt", "stage_4000.pt", "stage_5000.pt", "stage_6000.pt"):
                lr_rows.append({"task_key": tid, "task_name": task["task_name"], "audit_node": f"checkpoint_{c['role']}",
                                "episode": c["episode"], "expected_lr": c["expected_lr"],
                                "actual_lr": json.dumps(c["optimizer_param_group_lrs"]), "lr_param_groups": json.dumps(c["optimizer_param_group_lrs"]),
                                "lr_mode": task["lr_mode"], "pass": all(abs(x - c["expected_lr"]) <= 1e-12 for arr in c["optimizer_param_group_lrs"].values() for x in arr)})
        pc.write_csv(ldir / "lr_audit.csv", lr_rows)
        out["lr_audit_rows"] = len(lr_rows)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=pc.TASK_ID_ORDER, default=None)
    args = ap.parse_args()
    pc.ensure_dirs()
    audits = {}
    for t in pc.TASKS:
        if args.task and t["id"] != args.task:
            continue
        a = audit_task(t, export=True)
        audits[t["id"]] = a
        print(f"[{t['name']}] pass={a['pass']} rows={a['history_rows']} lr_dev={a['lr_deviation_count']} errors={a['errors'][:3]}")
    if args.task:
        pc.write_json_atomic(pc.ROOT / pc.task_by_id(args.task)["local_dir"] / "training_export_audit.json", audits[args.task])
        if not audits[args.task]["pass"]:
            raise SystemExit("PE TASK EXPORT AUDIT FAILED: " + json.dumps(audits[args.task]["errors"][:8], ensure_ascii=False))
        print(json.dumps({"task": args.task, "pass": True, "history_rows": audits[args.task]["history_rows"],
                          "checkpoints": len(audits[args.task]["checkpoints"]),
                          "last_pt_sha256": (audits[args.task].get("last_pt") or {}).get("sha256")}, ensure_ascii=False))
        return
    # combined checkpoint manifest root + audit
    ck_rows = []
    for tid in pc.TASK_ID_ORDER:
        t = pc.task_by_id(tid)
        for c in audits[tid]["checkpoints"]:
            ck_rows.append({"task_key": tid, "label": t["name"], **c})
    fields = ["task_key", "label", "role", "episode_expected", "episode", "path", "size_bytes", "sha256",
              "task_name", "algorithm", "hidden_dims", "action_dim", "dominance_mask", "lr_mode",
              "param_count", "optimizer_param_group_lrs", "expected_lr", "state_dim", "seed", "has_state", "has_rng", "ppo_buf_rows"]
    pc.write_csv(pc.ROOT / "checkpoint_manifest.csv", ck_rows, fieldnames=fields)
    pc.write_csv(pc.AUDIT / "checkpoint_manifest.csv", ck_rows, fieldnames=fields)
    lr_rows = []
    for tid in pc.TASK_ID_ORDER:
        t = pc.task_by_id(tid); ldir = pc.ROOT / t["local_dir"]
        import csv as _csv
        with open(ldir / "lr_audit.csv", newline="", encoding="utf-8") as f:
            for r in _csv.DictReader(f): lr_rows.append(r)
    pc.write_csv(pc.AUDIT / "lr_audit_all.csv", lr_rows)
    all_pass = all(a["pass"] for a in audits.values())
    summary = {"time": pc.now_bjt(), "experiment": pc.EXP, "all_pass": all_pass,
               "tasks": {k: {"pass": v["pass"], "history_rows": v["history_rows"], "lr_deviation_count": v["lr_deviation_count"],
                             "lr_param_group_deviation_count": v["lr_param_group_deviation_count"], "errors": v["errors"],
                             "checkpoints": len(v["checkpoints"]), "last_pt_sha256": (v.get("last_pt") or {}).get("sha256"),
                             "updates_last": v.get("updates_last"), "pe_mask_triggered_steps_total": v.get("pe_mask_triggered_steps_total")} for k, v in audits.items()},
               "checkpoint_manifest_rows": len(ck_rows), "lr_audit_rows": len(lr_rows)}
    pc.write_json_atomic(pc.AUDIT / "training_export_summary.json", summary)
    pc.write_json_atomic(pc.DATA / "training_export_summary.json", summary)
    if not all_pass:
        raise SystemExit("PE TRAINING EXPORT AUDIT FAILED: " + json.dumps({k: v["errors"][:5] for k, v in audits.items()}, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
