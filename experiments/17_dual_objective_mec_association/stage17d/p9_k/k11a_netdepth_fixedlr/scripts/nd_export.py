#!/usr/bin/env python3
"""Validate completed NetDepth-FixedLR training runs and export lightweight artifacts to repo dirs.

Large checkpoints/replay buffers remain on server; only history gz, config,
summary, manifests, audits and stats are written under experiment repo dirs.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nd_common as nd

ROOT = nd.ROOT
TASKS = nd.TASKS
TASK_BY_ID = nd.TASK_BY_ID
CKPT_EPS = nd.CONFIG["checkpoint_episodes"]
TARGET_EPISODES = int(nd.CONFIG.get("episodes", 5000))
REQUIRED_HISTORY_FIELDS = [
    "experiment_name", "algorithm", "hidden_dims", "episode", "episode_reward", "success",
    "navigation_steps", "valid_service_steps", "avg_single_step_latency_ms", "cumulative_latency_ms",
    "termination_reason", "global_environment_steps", "replay_buffer_size", "learning_rate",
    "actor_lr", "critic_lr", "q_loss", "actor_loss", "critic_loss", "gradient_norm",
    "actor_updates", "critic_updates", "target_updates", "training_time",
    "selected_mec_counts", "selected_expert_counts",
]


def fnum(x, default=None):
    try:
        if x is None or str(x).strip() in ("", "None", "nan"):
            return default
        return float(x)
    except Exception:
        return default


def expected_lr_eps(algo, ep, schedule=4000):
    lr = 1e-4
    eps = max(0.05, 1.0 - 0.95 * (ep - 1) / max(schedule - 1, 1)) if algo in ("ddqn", "ddpg", "td3") else None
    return lr, eps


def validate_task(task, check_checkpoints=True):
    rd = Path(task["run_dir"])
    audit = {"time": nd.now_bjt(), "task_id": task["id"], "task_name": task["task_name"],
             "algorithm": task["algorithm"], "hidden_dims": task["hidden_dims"], "errors": []}
    err = audit["errors"]
    if not (rd / "DONE").exists():
        err.append("DONE missing")
    hist_p = rd / "history.jsonl"
    rows = []
    if hist_p.exists():
        rows = nd.read_jsonl(hist_p)
    audit["n_history_rows"] = len(rows)
    if len(rows) != TARGET_EPISODES:
        err.append(f"history rows {len(rows)} != {TARGET_EPISODES}")
    eps = [int(r.get("episode", -1)) for r in rows]
    if len(set(eps)) != len(eps) or eps != list(range(1, TARGET_EPISODES + 1)):
        err.append(f"history episodes not unique contiguous 1..{TARGET_EPISODES}")
    missing = 0; max_reward_err = 0.0; max_lr_err = 0.0; max_eps_err = 0.0
    max_l_err = 0.0; history_sr_err = 0.0; nonfinite = 0
    bad_hidden = 0; bad_algo = 0; bad_lr_check = 0
    hist_sr_hist = []
    for r in rows:
        for k in REQUIRED_HISTORY_FIELDS:
            if k not in r or r.get(k) is None:
                # actor_loss is legitimately None on some episodes for DDQN/SAC if no update yet; require key presence, not non-null
                if k not in r:
                    missing += 1
        ep = int(r.get("episode", 0))
        if list(r.get("hidden_dims", [])) != list(task["hidden_dims"]):
            bad_hidden += 1
        if r.get("algorithm") != task["algorithm"]:
            bad_algo += 1
        S = bool(r.get("success"))
        T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", r.get("T_i", 0))) or 0)
        D = float(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms", r.get("D_i_ms", 0.0))) or 0.0)
        R = float(r.get("episode_reward", r.get("actual_episode_reward", 0.0)))
        L = (D / T) if T > 0 else None
        if L is not None:
            logged_L = fnum(r.get("avg_single_step_latency_ms"))
            if logged_L is None:
                max_l_err = max(max_l_err, 1.0)
            else:
                max_l_err = max(max_l_err, abs(logged_L - L))
        g = (0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L / 400.0)) if T > 0 else 0.0
        max_reward_err = max(max_reward_err, abs(g - R))
        # history_sr_before/after not necessarily in new history? K11-A includes historical_sr; check available
        exp_lr, exp_eps = expected_lr_eps(task["algorithm"], ep)
        for fld in ("learning_rate", "actor_lr", "critic_lr", "alpha_lr"):
            lr = fnum(r.get(fld))
            if lr is not None:
                max_lr_err = max(max_lr_err, abs(lr - exp_lr))
        if task["algorithm"] == "sac":
            al = fnum(r.get("alpha_lr"))
            if al is None:
                max_lr_err = max(max_lr_err, 1.0)
        if exp_eps is not None and r.get("epsilon") is not None:
            max_eps_err = max(max_eps_err, abs(float(r["epsilon"]) - exp_eps))
        if r.get("lr_check_ok") is False:
            bad_lr_check += 1
        for k in ("episode_reward", "success", "avg_single_step_latency_ms", "cumulative_latency_ms", "learning_rate"):
            val = r.get(k)
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                nonfinite += 1
    audit.update({"missing_required_fields_total": missing, "max_reward_formula_error": max_reward_err,
                  "max_l_single_step_error": max_l_err, "max_lr_schedule_error": max_lr_err,
                  "max_epsilon_schedule_error": max_eps_err, "bad_hidden_dims_rows": bad_hidden,
                  "bad_algorithm_rows": bad_algo, "lr_check_false_rows": bad_lr_check,
                  "nonfinite_count": nonfinite})
    if missing:
        err.append(f"missing required history field keys: {missing}")
    if bad_hidden:
        err.append(f"hidden_dims mismatch rows: {bad_hidden}")
    if bad_algo:
        err.append(f"algorithm mismatch rows: {bad_algo}")
    if bad_lr_check:
        err.append(f"lr_check_ok false rows: {bad_lr_check}")
    if max_reward_err > 1e-6:
        err.append(f"max reward formula error {max_reward_err}")
    if max_l_err > 1e-5:
        err.append(f"max single-step latency identity error {max_l_err}")
    if max_lr_err > 1e-10:
        err.append(f"max LR schedule error {max_lr_err}")
    if max_eps_err > 1e-8:
        err.append(f"max epsilon schedule error {max_eps_err}")
    if nonfinite:
        err.append(f"nonfinite values {nonfinite}")
    # effective config & run meta
    effp = rd / "effective_config.json"; eff = nd.read_json(effp, None) or {}
    if not eff:
        err.append("effective_config missing")
    else:
        if eff.get("hidden_dims") != task["hidden_dims"]:
            err.append(f"effective_config hidden_dims {eff.get('hidden_dims')}")
        if eff.get("algorithm") != task["algorithm"]:
            err.append(f"effective_config algorithm {eff.get('algorithm')}")
        if int(eff.get("episodes", -1)) != TARGET_EPISODES or int(eff.get("schedule", -1)) != 4000:
            err.append(f"effective_config episodes/schedule {eff.get('episodes')}/{eff.get('schedule')} expected={TARGET_EPISODES}/4000 (epsilon schedule unchanged)")
        if eff.get("fixed_lr_experiment") is not True or eff.get("netdepth_experiment") is not True:
            err.append(f"effective_config fixed_lr/netdepth flags {eff.get('fixed_lr_experiment')}/{eff.get('netdepth_experiment')}")
        cfgc = eff.get("config") or {}
        for k, v in (("batch", 128), ("warmup", 2000), ("replay_cap", 50000), ("gamma", 1.0),
                     ("tau", 0.005), ("seed", 42), ("target_sync_steps", 200), ("update_every", 4),
                     ("sac_alpha_init", 3e-4), ("sac_alpha_min", 1e-5), ("sac_alpha_max", 1e-3),
                     ("sac_eta", 0.5), ("lr_actor", 1e-4), ("lr_critic", 1e-4), ("lr_dqn", 1e-4)):
            if cfgc.get(k) != v:
                err.append(f"effective_config config[{k}]={cfgc.get(k)} != {v}")
        if task["algorithm"] == "sac" and cfgc.get("lr_alpha") != 1e-4:
            err.append(f"effective_config config[lr_alpha]={cfgc.get('lr_alpha')} != 1e-4")
        if task["algorithm"] == "td3" and int(cfgc.get("policy_delay", -1)) != 2:
            err.append("td3 policy_delay != 2")
    rm = nd.read_json(rd / "run_meta.json", None) or {}
    if not rm:
        err.append("run_meta missing")
    else:
        if rm.get("status") != "done":
            err.append(f"run_meta status={rm.get('status')}")
        if rm.get("hidden_dims") != task["hidden_dims"]:
            err.append("run_meta hidden_dims mismatch")
        if rm.get("task_name") != task["task_name"]:
            err.append("run_meta task_name mismatch")
    # checkpoints
    ck_rows = []
    if check_checkpoints:
        stages = [rd / f"stage_{ep}.pt" for ep in CKPT_EPS]
        if not (rd / "last.pt").exists():
            err.append("last.pt missing")
        for p in stages:
            if not p.exists():
                err.append(f"checkpoint missing {p.name}")
        for label, ep, p in [("last", int(rm.get("final_episode", 0) or 0) if rm else 0, rd / "last.pt")] + \
                            [(f"stage_{ep}", ep, rd / f"stage_{ep}.pt") for ep in CKPT_EPS]:
            if p.exists():
                ck_rows.append({"checkpoint": label, "episode": ep, "local_path": str(p),
                                "size_bytes": p.stat().st_size, "sha256": nd.sha256_file(p),
                                "role": "recoverable_latest" if label == "last" else "milestone_500" if label == "stage_500" else "stage_500"})
        if len(ck_rows) < 9:
            err.append(f"checkpoint rows {len(ck_rows)} < 9 (last + 8 stages)")
        # verify last.pt metadata and stage_{TARGET} sha equality
        try:
            import torch
            ck = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
            if not (ck.get("k11_netdepth_fixedlr") is True or ck.get("k11_netdepth") is True) or ck.get("experiment_name") != "K11-A-NetDepth-FixedLR" or ck.get("fixed_lr_experiment") is not True:
                err.append("last.pt not K11-A-NetDepth-FixedLR/fixed_lr_experiment")
            if ck.get("hidden_dims") != task["hidden_dims"] or ck.get("algorithm") != task["algorithm"]:
                err.append("last.pt hidden/algo mismatch")
            if int(ck.get("episode", -1)) != TARGET_EPISODES:
                err.append(f"last.pt episode={ck.get('episode')} != {TARGET_EPISODES}")
            if not ck.get("replay") or not ck.get("optimizers") or not ck.get("policy") or not ck.get("rng"):
                err.append("last.pt missing replay/optimizer/policy/rng")
            if (rd / f"stage_{TARGET_EPISODES}.pt").exists() and nd.sha256_file(rd / f"stage_{TARGET_EPISODES}.pt") != nd.sha256_file(rd / "last.pt"):
                err.append(f"stage_{TARGET_EPISODES}.pt != last.pt")
            audit["last_pt_episode"] = int(ck.get("episode", -1))
            audit["last_pt_policy_keys"] = sorted(list((ck.get("policy") or {}).keys()))
        except Exception as e:
            err.append(f"last.pt load failed: {type(e).__name__}: {e}")
    audit["checkpoints"] = ck_rows
    # final buffer audit & summary
    fba = nd.read_json(rd / "final_buffer_audit.json", None) or {}
    if fba and fba.get("pass") is not True:
        err.append("final_buffer_audit pass!=True")
    audit["final_buffer_audit_pass"] = fba.get("pass")
    audit["pass"] = len(err) == 0
    return audit


def export_task(task, force=False):
    audit = validate_task(task)
    rd = Path(task["run_dir"])
    adir = ROOT / task["algorithm"]
    adir.mkdir(parents=True, exist_ok=True)
    if not audit["pass"] and not force:
        nd.write_json_atomic(adir / "training_audit.json", audit)
        raise RuntimeError(f"task {task['id']} validation failed: {audit['errors'][:8]}")
    # history gzip
    with open(rd / "history.jsonl", "rb") as fi, gzip.open(adir / "history.jsonl.gz", "wb", compresslevel=6) as fo:
        shutil.copyfileobj(fi, fo)
    for fn in ("effective_config.json", "run_meta.json", "training_summary.json"):
        if (rd / fn).exists():
            shutil.copy2(rd / fn, adir / fn)
    cmd_txt = rd / "training_command.txt"
    if cmd_txt.exists():
        shutil.copy2(cmd_txt, adir / "training_command.txt")
    # checkpoint manifest csv
    nd.write_csv(adir / "checkpoint_manifest.csv", audit.get("checkpoints", []))
    # network stats from audit table
    np_rows = []
    np_csv = nd.AUDIT / "network_parameter_comparison.csv"
    if np_csv.exists():
        with open(np_csv, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("algorithm") == task["algorithm"]:
                    np_rows.append(r)
    if np_rows:
        nd.write_csv(adir / "network_parameter_stats.csv", np_rows)
    # basic stage stats every 500
    rows = nd.read_jsonl(rd / "history.jsonl")
    stage_rows = []
    for ep_end in CKPT_EPS:
        sub = [r for r in rows[:ep_end] if r["episode"] > ep_end - 500]
        n = len(sub)
        succ = [r for r in sub if r.get("success")]
        lats = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
        stage_rows.append({
            "task_name": task["task_name"], "algorithm": task["algorithm"], "hidden_dims": str(task["hidden_dims"]),
            "window": f"{ep_end-499}-{ep_end}", "episode_end": ep_end, "n": n,
            "avg_reward": sum(float(r.get("episode_reward", 0.0)) for r in sub) / n if n else None,
            "sr": len(succ) / n if n else None,
            "n_success": len(succ), "n_failure": n - len(succ),
            "success_avg_single_step_latency_ms": (sum(lats) / len(lats)) if lats else None,
        })
    nd.write_csv(adir / "stage_stats_500.csv", stage_rows)
    nd.write_json_atomic(adir / "training_audit.json", audit)
    return audit


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", default="")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    nd.ensure_dirs()
    tasks = [TASK_BY_ID[args.task_id]] if args.task_id else TASKS
    results = []
    for t in tasks:
        try:
            a = export_task(t)
            results.append({"task": t["id"], "ok": True, "pass": a["pass"]})
        except Exception as e:
            results.append({"task": t["id"], "ok": False, "error": str(e)})
    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
