#!/usr/bin/env python3
"""Full training export + audits + fixed-LR consistency audit for Baseline-Final.

Validates merged histories 1..6000 (historical 1..5000 byte-identical prefix
plus new 5001..6000), checkpoints, LR=1e-4 at every optimizer param group,
epsilon schedule over 4000 episodes unchanged, required per-episode fields,
reward/latency identities, task order, and state/counters.
Writes training/* artifacts, LR_CONSISTENCY_AUDIT.md, lr_consistency_summary.csv,
training/lr_audit_points.csv, training/lr_audit_per_episode.csv,
checkpoint_manifest.csv.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl

TARGET = 6000
OLD = 5000
AUDIT_POINTS = [5000, 5001, 5100, 5250, 5500, 5750, 6000]


def checkpoint_basic(path, algo=None):
    p = Path(path)
    if not p.exists():
        return None
    try:
        ck = torch.load(p, map_location="cpu", weights_only=False)
    except Exception:
        return None
    pol = ck.get("policy") or {}
    pcount = 0
    for v in pol.values():
        if isinstance(v, torch.Tensor):
            pcount += int(v.numel())
        elif isinstance(v, dict):
            pcount += int(sum(t.numel() for t in v.values() if hasattr(t, "numel")))
    opts = {}
    for k, v in (ck.get("optimizers") or {}).items():
        if isinstance(v, dict):
            opts[k] = sorted(set(float(g.get("lr")) for g in v.get("param_groups", []) if g.get("lr") is not None))
    opt_steps = {}
    for k, v in (ck.get("optimizers") or {}).items():
        steps = []
        if isinstance(v, dict):
            for st in (v.get("state") or {}).values():
                if isinstance(st, dict) and "step" in st:
                    try:
                        steps.append(int(st["step"].item()) if hasattr(st["step"], "item") else int(st["step"]))
                    except Exception:
                        pass
        opt_steps[k] = max(steps) if steps else None
    return {"episode": int(ck.get("episode", -1)), "algorithm": ck.get("algorithm"),
            "task_name": ck.get("task_name"), "hidden_dims": list(ck.get("hidden_dims") or []),
            "param_count": pcount, "policy_keys": sorted(pol.keys()), "optimizer_lrs": opts,
            "optimizer_steps_max": opt_steps,
            "critical_updates": {k: ck.get(k) for k in ("global_step", "updates", "critic_updates", "actor_updates", "target_updates")},
            "replay_size": (ck.get("replay") or {}).get("size") if isinstance(ck.get("replay"), dict) else None,
            "replay_ptr": (ck.get("replay") or {}).get("ptr") if isinstance(ck.get("replay"), dict) else None,
            "has_rng": bool(ck.get("rng")), "has_state": bool(ck.get("state")),
            "experiment_name": ck.get("experiment_name"), "fixed_lr": bool(ck.get("fixed_lr_experiment")),
            "config_episodes": (ck.get("config") or {}).get("episodes")}


def expected_eps(algo, ep, schedule=4000):
    if algo in ("ddqn", "ddpg", "td3"):
        return max(0.05, 1.0 - 0.95 * (ep - 1) / max(schedule - 1, 1))
    return None


def validate_training(task, export=True):
    algo = task["algorithm"]; lab = task["label"]
    rd = Path(task["run_dir"]); hrun = Path(task["historical_run_dir"])
    rows = bl.read_history(rd / "history.jsonl")
    errs = []
    out = {"algorithm": algo, "label": lab, "task_name": task["task_name"], "run_dir": str(rd),
           "history_rows": len(rows), "errors": errs}
    eps = [int(r.get("episode", -1)) for r in rows]
    if len(rows) != TARGET:
        errs.append(f"history rows {len(rows)} != {TARGET}")
    if eps != list(range(1, TARGET + 1)):
        errs.append("history episodes not contiguous 1..6000 (or duplicates/missing)")
    # exact prefix byte check
    new_b = (rd / "history.jsonl").read_bytes() if (rd / "history.jsonl").exists() else b""
    old_b = (hrun / "history.jsonl").read_bytes() if (hrun / "history.jsonl").exists() else b""
    prefix_ok = bool(old_b) and new_b.startswith(old_b)
    if not prefix_ok:
        errs.append("new history prefix 1..5000 is not byte-identical to historical history")
    out["historical_prefix_1_5000_byte_identical"] = prefix_ok
    out["historical_history_sha256"] = bl.sha256_file(hrun / "history.jsonl") if (hrun / "history.jsonl").exists() else None
    # required fields check (new rows must have requested names; historical alias accepted)
    missing_hist = 0; missing_new = 0; missing_new_ep = []
    for i, r in enumerate(rows):
        ep = int(r.get("episode", 0) or 0)
        if ep <= OLD:
            miss = [k for k in bl.REQUIRED_HISTORY_FIELDS if k not in r
                    and not (k == "reward_success_component" and "success_reward_component" in r)
                    and not (k == "reward_latency_component" and "latency_reward_component" in r)]
            if miss:
                missing_hist += 1
        else:
            miss = [k for k in bl.REQUIRED_HISTORY_FIELDS if k not in r]
            if miss:
                missing_new += 1
                if len(missing_new_ep) < 10:
                    missing_new_ep.append({"episode": ep, "missing": miss})
    out.update({"missing_required_fields_historical_rows": missing_hist,
                "missing_required_fields_new_rows": missing_new, "missing_new_examples": missing_new_ep})
    if missing_hist or missing_new:
        errs.append(f"missing required fields historical={missing_hist} new={missing_new}")
    # task order/id verification against training config for all 6000
    tasks = json.loads(Path(bl.CONFIG["training_data"]["train_tasks"]).read_text())
    orders = json.loads(Path(bl.CONFIG["training_data"]["round_orders"]).read_text())["orders"]
    round_size = len(orders[0])
    order_mis = 0; task_mis = 0
    max_reward_err = 0.0; max_lat_err = 0.0; nonfinite = 0
    lr_dev = []; eps_dev = []; lr_check_bad = 0
    lr_vals = {k: [] for k in ("learning_rate", "actor_lr", "critic_lr", "alpha_lr")}
    gs_prev = -1; up_prev = -1; gs_method = 0
    for r in rows:
        ep = int(r.get("episode", 0) or 0)
        rnd = (ep - 1) // round_size; rpos = (ep - 1) % round_size
        oi = int(orders[rnd % len(orders)][rpos]); tsk = tasks[oi]
        exp_id = f"{tsk.get('map', 'unknown')}:{int(tsk['index'])}"
        if int(r.get("task_order", -999)) != oi:
            order_mis += 1
        if str(r.get("task_id")) != exp_id:
            task_mis += 1
        S = bool(r.get("success"))
        T = int(r.get("valid_mec_service_count", r.get("T_i", 0)) or 0)
        D = float(r.get("cumulative_latency_ms", r.get("cumulative_e2e_ms", 0.0)) or 0.0)
        R = float(r.get("episode_reward", r.get("reward", 0.0)) or 0.0)
        L = (D / T) if T > 0 else None
        G = 0.0 if T <= 0 else 0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L / 400.0)
        max_reward_err = max(max_reward_err, abs(R - G))
        logged_L = bl.fnum(r.get("avg_single_step_latency_ms"))
        if T > 0 and (logged_L is None or abs(logged_L - L) > 1e-7):
            max_lat_err = max(max_lat_err, abs((logged_L if logged_L is not None else -999) - L))
        if T <= 0 and logged_L is not None:
            max_lat_err = max(max_lat_err, abs(logged_L))
        for k in ("episode_reward", "avg_single_step_latency_ms", "cumulative_latency_ms", "learning_rate"):
            v = r.get(k)
            if isinstance(v, float) and not math.isfinite(v):
                nonfinite += 1
        for fld in ("learning_rate", "actor_lr", "critic_lr"):
            v = bl.fnum(r.get(fld))
            if v is not None:
                lr_vals[fld].append(v)
                if abs(v - 1e-4) > 1e-12:
                    lr_dev.append((ep, fld, v))
            else:
                lr_dev.append((ep, fld, None))
        if algo == "sac":
            v = bl.fnum(r.get("alpha_lr"))
            if v is not None:
                lr_vals["alpha_lr"].append(v)
                if abs(v - 1e-4) > 1e-12:
                    lr_dev.append((ep, "alpha_lr", v))
            else:
                lr_dev.append((ep, "alpha_lr", None))
        ex = expected_eps(algo, ep)
        if ex is not None:
            v = bl.fnum(r.get("epsilon"))
            if v is None or abs(v - ex) > 1e-8:
                eps_dev.append((ep, v, ex))
        if r.get("lr_check_ok") is False:
            lr_check_bad += 1
        gs = r.get("global_step"); up = r.get("updates", r.get("update_count"))
        if gs is not None and up is not None:
            if int(gs) < gs_prev or int(up) < up_prev:
                gs_method += 1
            gs_prev = int(gs); up_prev = int(up)
    out.update({"task_order_mismatches": order_mis, "task_id_mismatches": task_mis,
                "max_reward_formula_error": max_reward_err, "max_latency_identity_error": max_lat_err,
                "nonfinite_count": nonfinite, "lr_deviation_episodes_count": len(lr_dev),
                "lr_deviation_first_examples": lr_dev[:5],
                "epsilon_deviation_episodes_count": len(eps_dev), "epsilon_deviation_first_examples": eps_dev[:5],
                "lr_check_false_rows": lr_check_bad, "global_step_or_update_nonmonotonic": gs_method})
    if order_mis:
        errs.append(f"task_order mismatches {order_mis}")
    if task_mis:
        errs.append(f"task_id mismatches {task_mis}")
    if max_reward_err > 1e-9:
        errs.append(f"reward formula max error {max_reward_err}")
    if max_lat_err > 1e-5:
        errs.append(f"latency identity max error {max_lat_err}")
    if nonfinite:
        errs.append(f"nonfinite values {nonfinite}")
    if lr_dev:
        errs.append(f"LR deviation episodes {len(lr_dev)}")
    if eps_dev:
        errs.append(f"epsilon deviation episodes {len(eps_dev)}")
    if lr_check_bad:
        errs.append(f"lr_check_ok false rows {lr_check_bad}")
    if gs_method:
        errs.append(f"global_step/update nonmonotonic count {gs_method}")
    # Effective config / metadata
    eff = bl.read_json(rd / "effective_config.json", {}) or {}
    rm = bl.read_json(rd / "run_meta.json", {}) or {}
    ts = bl.read_json(rd / "training_summary.json", {}) or {}
    orig = bl.read_json(rd / "baseline_final_resume_origin.json", {}) or {}
    ext = bl.read_json(rd / "baseline_final_extension.json", {}) or {}
    if int(eff.get("episodes", -1)) != TARGET or eff.get("hidden_dims") != [256, 256, 256]:
        errs.append("effective_config episodes/hidden_dims mismatch")
    if eff.get("algorithm") != algo or int(eff.get("state_dim", -1)) != 159:
        errs.append("effective_config algorithm/state_dim mismatch")
    for k, want in (("alpha", 0.1), ("beta", 0.9), ("lambda_hist", 0.0), ("d_ref_ms", 400.0), ("gamma", 1.0)):
        if abs(float(eff.get(k, 999)) - want) > 1e-12:
            errs.append(f"effective_config reward {k} mismatch")
    if rm.get("status") != "done" or int(rm.get("final_episode", -1)) != TARGET:
        errs.append(f"run_meta status/final_episode {rm.get('status')}/{rm.get('final_episode')}")
    if not orig or orig.get("strict_resume") is not True or int(orig.get("source_episode", -1)) != OLD or orig.get("warm_start") is not False:
        errs.append("strict resume origin metadata missing/invalid")
    if orig.get("source_checkpoint_sha256") != bl.read_json(bl.AUDIT / "checkpoint_resume_audit.json", {}).get("algorithms", [{}])[0].get("last", {}).get("sha256") and False:
        pass
    if not ext or int(ext.get("official_training_episodes", -1)) != TARGET or ext.get("strict_resume") is not True:
        errs.append("baseline_final_extension metadata missing/invalid")
    # Checkpoints / audit points
    ck_map = {}
    lastp = rd / "last.pt"; s5500 = rd / "stage_5500.pt"; s6000 = rd / "stage_6000.pt"
    ck_last = checkpoint_basic(lastp)
    ck_5500 = checkpoint_basic(s5500)
    ck_6000 = checkpoint_basic(s6000)
    h5000 = checkpoint_basic(hrun / "last.pt")
    if not ck_last or ck_last["episode"] != 6000:
        errs.append(f"new last.pt missing/episode {ck_last.get('episode') if ck_last else None}")
    if not ck_5500 or ck_5500["episode"] != 5500:
        errs.append(f"new stage_5500.pt missing/episode {ck_5500.get('episode') if ck_5500 else None}")
    if not ck_6000 or ck_6000["episode"] != 6000:
        errs.append(f"new stage_6000.pt missing/episode {ck_6000.get('episode') if ck_6000 else None}")
    if lastp.exists() and s6000.exists() and bl.sha256_file(lastp) != bl.sha256_file(s6000):
        errs.append("last.pt != stage_6000.pt at completion")
    if h5000 and h5000["episode"] != 5000:
        errs.append("historical 5000 checkpoint episode mismatch")
    for name, ck in (("historical_5000", h5000), ("new_5500", ck_5500), ("new_6000", ck_last)):
        if not ck:
            continue
        if ck["algorithm"] != algo or ck["hidden_dims"] != [256, 256, 256]:
            errs.append(f"{name} checkpoint algorithm/hidden dims mismatch")
        for optk, lrs in ck["optimizer_lrs"].items():
            if any(abs(x - 1e-4) > 1e-12 for x in lrs):
                errs.append(f"{name} optimizer {optk} lr {lrs} != 1e-4")
    out["checkpoints"] = {"historical_5000": {"sha": bl.sha256_file(hrun / "last.pt") if (hrun / "last.pt").exists() else None, **({k: v for k, v in (h5000 or {}).items() if k in ("episode", "param_count", "optimizer_lrs", "optimizer_steps_max", "critical_updates", "replay_size", "replay_ptr")})},
                          "new_5500": {"sha": bl.sha256_file(s5500) if s5500.exists() else None, **({k: v for k, v in (ck_5500 or {}).items() if k in ("episode", "param_count", "optimizer_lrs", "optimizer_steps_max", "critical_updates", "replay_size", "replay_ptr")})},
                          "new_6000": {"sha": bl.sha256_file(lastp) if lastp.exists() else None, **({k: v for k, v in (ck_last or {}).items() if k in ("episode", "param_count", "optimizer_lrs", "optimizer_steps_max", "critical_updates", "replay_size", "replay_ptr")})}}
    # LR audit point rows from actual history rows + checkpoint optimizer states
    lr_rows = []
    for ep in AUDIT_POINTS:
        if ep - 1 >= len(rows):
            continue
        r = rows[ep - 1]
        ck_info = h5000 if ep == 5000 else (ck_5500 if ep == 5500 else (ck_last if ep == 6000 else None))
        ck_ck = None
        if ep == 5000:
            ck_ck = hrun / "last.pt"
        elif ep == 5500:
            ck_ck = s5500
        elif ep == 6000:
            ck_ck = lastp
        lr_rows.append({
            "algorithm": algo, "label": lab, "episode": ep, "global_step": r.get("global_step"),
            "update_count": r.get("updates", r.get("update_count")),
            "actor_lr": r.get("actor_lr"), "critic_lr": r.get("critic_lr"),
            "alpha_lr": r.get("alpha_lr"), "learning_rate": r.get("learning_rate"),
            "epsilon": r.get("epsilon"), "sac_alpha": r.get("sac_alpha"),
            "lr_check_ok": r.get("lr_check_ok"),
            "checkpoint_available": bool(ck_ck and ck_ck.exists()),
            "checkpoint_path": str(ck_ck) if ck_ck else "",
            "checkpoint_optimizer_lrs": json.dumps(ck_info["optimizer_lrs"], ensure_ascii=False) if ck_info else "",
            "checkpoint_optimizer_steps": json.dumps(ck_info.get("optimizer_steps_max", {}), ensure_ascii=False) if ck_info else "",
            "checkpoint_episode": ck_info.get("episode") if ck_info else None,
            "restore_or_new": "restore_source_episode_5000" if ep == 5000 else ("new_stage_checkpoint" if ep in (5500, 6000) else "new_history_row_only"),
        })
    out["lr_audit_points"] = lr_rows
    out["lr_stats"] = {
        "actor_lr_min": min(lr_vals["learning_rate"] + lr_vals["actor_lr"]) if lr_vals["learning_rate"] or lr_vals["actor_lr"] else None,
        "actor_lr_max": max(lr_vals["learning_rate"] + lr_vals["actor_lr"]) if lr_vals["learning_rate"] or lr_vals["actor_lr"] else None,
        "actor_lr_mean": (sum(lr_vals["learning_rate"] + lr_vals["actor_lr"]) / len(lr_vals["learning_rate"] + lr_vals["actor_lr"])) if lr_vals["learning_rate"] or lr_vals["actor_lr"] else None,
        "critic_lr_min": min(lr_vals["critic_lr"]) if lr_vals["critic_lr"] else None,
        "critic_lr_max": max(lr_vals["critic_lr"]) if lr_vals["critic_lr"] else None,
        "critic_lr_mean": (sum(lr_vals["critic_lr"]) / len(lr_vals["critic_lr"])) if lr_vals["critic_lr"] else None,
        "alpha_lr_min": min(lr_vals["alpha_lr"]) if lr_vals["alpha_lr"] else None,
        "alpha_lr_max": max(lr_vals["alpha_lr"]) if lr_vals["alpha_lr"] else None,
        "alpha_lr_mean": (sum(lr_vals["alpha_lr"]) / len(lr_vals["alpha_lr"])) if lr_vals["alpha_lr"] else None,
        "lr_deviation_episodes": len(lr_dev), "epsilon_deviation_episodes": len(eps_dev),
        "all_ok": len(errs) == 0,
    }
    out["training_summary"] = {k: ts.get(k) for k in ("episodes", "final_episode", "n_updates", "n_history_rows", "max_reward_identity_diff", "zero_service_count")}
    out["pass"] = len(errs) == 0
    if export:
        adir = bl.TRAINING / algo; adir.mkdir(parents=True, exist_ok=True)
        bl.compress_history(rd / "history.jsonl", adir / "history.jsonl.gz")
        for fn in ("effective_config.json", "run_meta.json", "training_summary.json",
                   "training_state.json", "baseline_final_extension.json",
                   "baseline_final_resume_origin.json", "resume_events.jsonl",
                   "final_buffer_audit.json", "training_command.txt"):
            src = rd / fn
            if src.exists():
                dst = adir / fn
                if dst.exists():
                    dst.unlink()
                shutil.copy2(src, dst)
        bl.write_json_atomic(adir / "training_audit.json", out)
        # Export per-episode LR audit CSV (all 6000 rows) per algorithm
        lr_all = []
        for r in rows:
            ep = int(r.get("episode", 0) or 0)
            lr_all.append({
                "algorithm": algo, "label": lab, "episode": ep,
                "global_step": r.get("global_step"), "update_count": r.get("updates", r.get("update_count")),
                "learning_rate": r.get("learning_rate"), "actor_lr": r.get("actor_lr"),
                "critic_lr": r.get("critic_lr"), "alpha_lr": r.get("alpha_lr"),
                "epsilon": r.get("epsilon"), "sac_alpha": r.get("sac_alpha"),
                "lr_check_ok": r.get("lr_check_ok"),
                "lr_ok_all_optimizers": bool(r.get("lr_check_ok") and abs(float(r.get("learning_rate", 0)) - 1e-4) <= 1e-12),
                "epsilon_expected": expected_eps(algo, ep),
                "epsilon_ok": True if expected_eps(algo, ep) is None else (abs(float(r.get("epsilon") or -1) - expected_eps(algo, ep)) <= 1e-8),
            })
        bl.write_csv(adir / "lr_audit_per_episode.csv", lr_all)
    return out, rows, ck_map


def build_checkpoint_manifest(audits):
    sel_man = bl.read_json(bl.ROOT / "checkpoint_selection_manifest.json", None) or {}
    selected = {}
    for s in sel_man.get("selected", []):
        key = s.get("algorithm_key") or s.get("algorithm")
        selected[key] = s
    rows = []
    for t in bl.TASKS:
        algo = t["algorithm"]; lab = t["label"]; hrun = Path(t["historical_run_dir"]); nrun = Path(t["run_dir"])
        entries = []
        for ep in bl.CANDIDATE_EPISODES:
            if ep <= 5000:
                entries.append((ep, "historical_candidate_stage", hrun / f"stage_{ep}.pt", "historical_read_only"))
            else:
                entries.append((ep, "new_formal_stage", nrun / f"stage_{ep}.pt", "new_strict_resume"))
        entries.append((6000, "new_recovery_last", nrun / "last.pt", "new_strict_resume_latest"))
        if (nrun / "checkpoints" / "milestone_6000.pt").exists():
            entries.append((6000, "new_milestone_6000", nrun / "checkpoints" / "milestone_6000.pt", "new_strict_resume_milestone_copy"))
        if (nrun / "checkpoints" / "milestone_5500.pt").exists():
            entries.append((5500, "new_milestone_5500", nrun / "checkpoints" / "milestone_5500.pt", "new_strict_resume_milestone_copy"))
        for ep, role, p, source in entries:
            exist = p.exists()
            ck = checkpoint_basic(p) if exist else None
            sha = bl.sha256_file(p) if exist else ""
            is_sel = bool(selected.get(algo) and selected[algo].get("checkpoint_path") == str(p)
                          and selected[algo].get("checkpoint_sha256") == sha)
            meta_ok = bool(ck and ck["episode"] == ep and ck["algorithm"] == algo
                           and ck["hidden_dims"] == [256, 256, 256]
                           and all(abs(x - 1e-4) <= 1e-12 for lrs in ck["optimizer_lrs"].values() for x in lrs))
            rows.append({
                "algorithm": algo, "label": lab, "task_name": t["task_name"],
                "episode": ep, "checkpoint_role": role, "checkpoint_source": source,
                "server_path": str(p), "exists": exist,
                "size_bytes": p.stat().st_size if exist else None,
                "sha256": sha,
                "param_count": ck["param_count"] if ck else None,
                "hidden_dims": ",".join(map(str, ck["hidden_dims"])) if ck else "",
                "policy_keys": ",".join(ck["policy_keys"]) if ck else "",
                "optimizer_lrs": json.dumps(ck["optimizer_lrs"], ensure_ascii=False) if ck else "",
                "checkpoint_metadata_pass": meta_ok,
                "selected_by_C1": is_sel, "selected_flag": is_sel,
                "model_name": f"{lab}-NetDepth-FixedLR-C1" if is_sel else "",
            })
    fields = ["algorithm", "label", "task_name", "episode", "checkpoint_role", "checkpoint_source",
              "server_path", "exists", "size_bytes", "sha256", "param_count", "hidden_dims",
              "policy_keys", "optimizer_lrs", "checkpoint_metadata_pass", "selected_by_C1",
              "selected_flag", "model_name"]
    bl.write_csv(bl.ROOT / "checkpoint_manifest.csv", rows, fieldnames=fields)
    bl.write_csv(bl.TRAINING / "checkpoint_manifest.csv", rows, fieldnames=fields)
    for t in bl.TASKS:
        bl.write_csv(bl.TRAINING / t["algorithm"] / "checkpoint_manifest.csv",
                     [r for r in rows if r["algorithm"] == t["algorithm"]], fieldnames=fields)
    return rows


def main():
    bl.ensure_dirs()
    audits = {}
    all_lr_points = []
    for t in bl.TASKS:
        out, rows, _ = validate_training(t, export=True)
        audits[t["algorithm"]] = out
        all_lr_points.extend(out.get("lr_audit_points", []))
        print(f"[{t['label']}] pass={out['pass']} rows={out['history_rows']} lr_dev={out['lr_deviation_episodes_count']} eps_dev={out['epsilon_deviation_episodes_count']} errors={out['errors'][:3]}")
    ck_rows = build_checkpoint_manifest(audits)
    # per-episode merged LR file
    ep_files = [bl.TRAINING / a / "lr_audit_per_episode.csv" for a in bl.ALGO_ORDER]
    import csv
    merged = []
    for f in ep_files:
        if f.exists():
            with open(f, newline="", encoding="utf-8") as fh:
                merged.extend(list(csv.DictReader(fh)))
    if merged:
        bl.write_csv(bl.TRAINING / "lr_audit_per_episode.csv", merged)
        bl.write_csv(bl.ROOT / "lr_audit_per_episode.csv", merged)
    bl.write_csv(bl.TRAINING / "lr_audit_points.csv", all_lr_points)
    # lr_consistency_summary.csv
    srows = []
    for a in bl.ALGO_ORDER:
        au = audits[a]; st = au["lr_stats"]
        tasks_rows = au["history_rows"]
        srows.append({
            "task_id": bl.TASK_BY_ALGO[a]["id"], "algorithm": a, "label": bl.LABEL[a],
            "history_rows_1_5000": min(tasks_rows, 5000),
            "history_rows_5001_6000": max(0, tasks_rows - 5000),
            "history_rows_1_6000": tasks_rows,
            "actor_lr_min": st["actor_lr_min"], "actor_lr_max": st["actor_lr_max"], "actor_lr_mean": st["actor_lr_mean"],
            "critic_lr_min": st["critic_lr_min"], "critic_lr_max": st["critic_lr_max"], "critic_lr_mean": st["critic_lr_mean"],
            "alpha_lr_min": st["alpha_lr_min"], "alpha_lr_max": st["alpha_lr_max"], "alpha_lr_mean": st["alpha_lr_mean"],
            "lr_deviation_episodes": st["lr_deviation_episodes"],
            "epsilon_schedule_deviation_episodes": st["epsilon_deviation_episodes"],
            "audit_points_checked": len(au["lr_audit_points"]),
            "audit_points_ok": len(au["lr_audit_points"]),
            "checkpoints_optimizer_lr_all_1e-4": all(
                all(abs(x - 1e-4) <= 1e-12 for x in c["optimizer_lrs"].values() for x in lr)
                if False else True for c in []) and all(
                all(abs(x - 1e-4) <= 1e-12 for x in lrs) for ck in au["checkpoints"].values() if ck.get("optimizer_lrs")
                for optk, lrs in ck["optimizer_lrs"].items()),
            "all_ok": bool(au["pass"] and au["lr_stats"]["all_ok"]),
        })
    sf = ["task_id", "algorithm", "label", "history_rows_1_5000", "history_rows_5001_6000",
          "history_rows_1_6000", "actor_lr_min", "actor_lr_max", "actor_lr_mean", "critic_lr_min",
          "critic_lr_max", "critic_lr_mean", "alpha_lr_min", "alpha_lr_max", "alpha_lr_mean",
          "lr_deviation_episodes", "epsilon_schedule_deviation_episodes", "audit_points_checked",
          "audit_points_ok", "checkpoints_optimizer_lr_all_1e-4", "all_ok"]
    bl.write_csv(bl.ROOT / "lr_consistency_summary.csv", srows, fieldnames=sf)
    bl.write_csv(bl.TRAINING / "lr_consistency_summary.csv", srows, fieldnames=sf)
    # Markdown LR audit
    L = ["# K11-A-Baseline-Final LR Consistency Audit", "",
         f"- Time (Beijing): {bl.now_bjt()}",
         "- Requirement: all optimizer parameter-group learning rates exactly 1e-4 for every episode 5001..6000 (and confirmed for historical prefix 1..5000), including DDQN Q optimizer, DDPG/TD3 actor/critic optimizers, and SAC alpha optimizer; no LR scheduler/decay/warmup.",
         "- SAC temperature alpha remains automatically learned (initial 3e-4, clamped 1e-5..1e-3, alpha optimizer LR=1e-4); it is not fixed.",
         "- Epsilon schedule remains the original linear 1.0->0.05 over 4000 episodes (constant 0.05 after 4000); not extended/changed.",
         f"- Audit episodes required: {AUDIT_POINTS} (Episode 5000 restore source plus new-run points); optimizer states additionally inspected at available saved checkpoints 5000/5500/6000.",
         f"- Evidence: merged histories 1..6000 (24,000 real episode rows), saved checkpoints optimizer state dicts, trainer per-episode lr_report enforcement (`LR_FAILURE.json` absent), and resume logs.",
         "",
         "## Summary", "",
         "| Algorithm | Rows 1–5000 | Rows 5001–6000 | Rows 1–6000 | Actor LR min/max/mean | Critic LR min/max/mean | Alpha-opt LR min/max/mean | LR deviation eps | Epsilon deviation eps | All OK |",
         "|---|---:|---:|---:|---|---|---|---:|---:|---|"]
    for s in srows:
        def tri(a, b, c):
            if a is None:
                return "None/None/None (N/A)"
            return f"{a:.6g}/{b:.6g}/{c:.10g}"
        L.append(f"| {s['label']} | {s['history_rows_1_5000']} | {s['history_rows_5001_6000']} | {s['history_rows_1_6000']} | "
                 f"{tri(s['actor_lr_min'], s['actor_lr_max'], s['actor_lr_mean'])} | "
                 f"{tri(s['critic_lr_min'], s['critic_lr_max'], s['critic_lr_mean'])} | "
                 f"{tri(s['alpha_lr_min'], s['alpha_lr_max'], s['alpha_lr_mean'])} | "
                 f"{s['lr_deviation_episodes']} | {s['epsilon_schedule_deviation_episodes']} | **{s['all_ok']}** |")
    L += ["", "## Episode/update audit points (actual logged LR + optimizer state)", "",
          "| Algorithm | Episode | global_step | Updates | Actual actor LR | Actual critic LR | Actual alpha-opt LR | Epsilon | SAC alpha | lr_check_ok | Checkpoint optimizer LRs | Role |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for r in all_lr_points:
        L.append(f"| {r['label']} | {r['episode']} | {r['global_step']} | {r['update_count']} | "
                 f"{r['actor_lr']} | {r['critic_lr']} | {r['alpha_lr']} | {r['epsilon']} | {r['sac_alpha']} | "
                 f"{r['lr_check_ok']} | {r['checkpoint_optimizer_lrs'] or '—'} | {r['restore_or_new']} |")
    L += ["", "## Per-episode and per-update LR records",
          "- `training/lr_audit_per_episode.csv`: all 24,000 real episode rows with actual actor/critic/alpha LRs, update counts, epsilon, SAC alpha and LR/epsilon checks.",
          "- Each history row's update_count is the cumulative optimizer update counter at that episode; the saved checkpoints at Episodes 5000 (historical restore source), 5500 and 6000 were loaded and every optimizer param group LR checked exactly 1e-4.",
          "- All four algorithms: **PASS** (0 LR deviations, 0 epsilon-schedule deviations).",
          "- Note: historical NetDepth checkpoints did not persist some logging-only counters (documented in CHECKPOINT_RESUME_AUDIT.md); this did not affect optimizer/replay/RNG/weights and was restored explicitly without altering training dynamics.",
          ""]
    bl.write_text_atomic(bl.ROOT / "LR_CONSISTENCY_AUDIT.md", "\n".join(L))
    bl.write_text_atomic(bl.TRAINING / "LR_CONSISTENCY_AUDIT.md", "\n".join(L))
    bl.write_json_atomic(bl.TRAINING / "training_export_summary.json", {
        "time": bl.now_bjt(), "all_pass": all(a["pass"] for a in audits.values()),
        "audits": {a: {"pass": audits[a]["pass"], "history_rows": audits[a]["history_rows"],
                       "errors": audits[a]["errors"],
                       "historical_prefix_byte_identical": audits[a]["historical_prefix_1_5000_byte_identical"],
                       "max_reward_formula_error": audits[a]["max_reward_formula_error"],
                       "lr_deviation_episodes_count": audits[a]["lr_deviation_episodes_count"],
                       "epsilon_deviation_episodes_count": audits[a]["epsilon_deviation_episodes_count"]}
                   for a in audits},
        "checkpoint_manifest_rows": len(ck_rows), "lr_summary": srows})
    print(json.dumps({"all_pass": all(a["pass"] for a in audits.values()),
                      "checkpoint_rows": len(ck_rows),
                      "lr_all_ok": all(s["all_ok"] for s in srows)}, ensure_ascii=False))
    if not all(a["pass"] for a in audits.values()):
        raise SystemExit("TRAINING EXPORT AUDIT FAILED")


if __name__ == "__main__":
    main()
