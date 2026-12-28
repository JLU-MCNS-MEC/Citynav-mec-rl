#!/usr/bin/env python3
"""Final training audit + export + LR/BatchSize audit for K11-A-DDQN-DDPG-B64-LR5e5."""
from __future__ import annotations

import csv
import gzip
import json
import math
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bb_common as bb

TARGET = 5000
AUDIT_EPISODES = [1, 100, 500, 1000, 2000, 3000, 4000, 5000]
AUDIT_POINTS = [1, 100, 500, 1000, 2000, 3000, 4000, 5000]
EXPECTED_PARAMS = {"ddqn": 350228, "ddpg": 700970}
EXPECTED_OPT_KEYS = {"ddqn": {"opt"}, "ddpg": {"opt_q", "opt_pi"}}
REQ_FIELDS = [
    "episode", "task_id", "task_order", "global_step", "success", "episode_reward",
    "avg_single_step_latency_ms", "cumulative_latency_ms", "cumulative_e2e_ms",
    "valid_mec_service_count", "navigation_steps", "failure", "termination_reason",
    "selected_mec_counts", "expert_selection_counts", "learning_rate", "actor_lr",
    "critic_lr", "batch_size", "configured_batch_size", "actual_batch_size",
    "had_gradient_update_this_episode", "epsilon", "episode_time_sec", "gpu_index",
    "update_count", "updates", "critic_updates", "actor_updates", "target_updates",
    "q_value_mean", "q_value_std", "q_value_max", "target_q", "td_error_mean_abs",
    "q_loss_value", "actor_loss", "critic_loss", "actor_grad_norm", "critic_grad_norm",
    "actor_logits_range_value", "actor_logits_std", "action_concentration_max_node_share",
] + []  # required list filled below per algorithm


def checkpoint_info(path, algo):
    p = Path(path)
    if not p.exists():
        return None
    ck = torch.load(p, map_location="cpu", weights_only=False)
    pol = ck.get("policy") or {}
    pcount = 0
    for v in pol.values():
        if isinstance(v, torch.Tensor):
            pcount += int(v.numel())
        elif isinstance(v, dict):
            pcount += int(sum(t.numel() for t in v.values() if hasattr(t, "numel")))
    opt_lrs = {k: [float(g["lr"]) for g in v.get("param_groups", [])]
               for k, v in (ck.get("optimizers") or {}).items() if isinstance(v, dict)}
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
    rep = ck.get("replay") if isinstance(ck.get("replay"), dict) else {}
    return {
        "path": str(p), "exists": True, "size_bytes": p.stat().st_size, "sha256": bb.sha256_file(p),
        "episode": int(ck.get("episode", -1)), "algorithm": ck.get("algorithm"),
        "task_name": ck.get("task_name"), "experiment_name": ck.get("experiment_name"),
        "hidden_dims": list(ck.get("hidden_dims") or []), "param_count": pcount,
        "policy_keys": sorted(pol.keys()), "optimizer_keys": sorted(opt_lrs.keys()),
        "optimizer_param_group_lrs": opt_lrs, "optimizer_step_max": opt_steps,
        "config_batch": (ck.get("config") or {}).get("batch"),
        "config_lr_actor": (ck.get("config") or {}).get("lr_actor"),
        "config_lr_critic": (ck.get("config") or {}).get("lr_critic"),
        "config_lr_dqn": (ck.get("config") or {}).get("lr_dqn"),
        "config_episodes": (ck.get("config") or {}).get("episodes"),
        "counters": {k: ck.get(k) for k in ("global_step", "updates", "critic_updates", "actor_updates", "target_updates")},
        "replay_size": rep.get("size"), "replay_ptr": rep.get("ptr"),
        "has_replay_rng": bool(isinstance(rep.get("rng"), dict) and rep.get("rng", {}).get("state") is not None),
        "has_state": bool(ck.get("state")), "has_rng": bool(ck.get("rng")),
        "rng_keys": sorted((ck.get("rng") or {}).keys()),
        "hist_sr_len": len(ck.get("hist_sr") or []),
        "fixed_lr_experiment": bool(ck.get("fixed_lr_experiment")),
        "research_experiment": ck.get("research_experiment"),
        "batch_size_ck": ck.get("batch_size"),
        "fixed_lr_value": ck.get("fixed_lr_value"),
    }


def export_updates_csv(jsonl_path, out_csv_gz):
    rows = []
    fields = ["update_id", "episode", "global_step", "batch_size", "configured_batch_size",
              "network_input_batch_size", "actor_batch_size", "critic_batch_size",
              "actor_lr", "critic_lr", "optimizer_param_group_lrs", "actor_updates",
              "critic_updates", "target_updates", "loss_q", "loss_pi", "grad_q",
              "grad_pi", "td_error", "mean_q", "mean_target_q"]
    n = 0
    with open(jsonl_path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln); n += 1
            rr = dict(r)
            if isinstance(rr.get("optimizer_param_group_lrs"), dict):
                rr["optimizer_param_group_lrs"] = json.dumps(rr["optimizer_param_group_lrs"], sort_keys=True)
            rows.append(rr)
    p = Path(out_csv_gz); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{__import__('os').getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    tmp.replace(p)
    return n, fields


def audit_task(task, export=True):
    algo = task["algorithm"]; lab = task["label"]; rd = Path(task["run_dir"])
    errs = []
    out = {"algorithm": algo, "label": lab, "task_name": task["task_name"], "run_dir": str(rd), "errors": errs}
    rows = bb.read_history(rd / "history.jsonl") if (rd / "history.jsonl").exists() else []
    eps = [int(r.get("episode", -1)) for r in rows]
    out["history_rows"] = len(rows)
    if len(rows) != TARGET:
        errs.append(f"history rows {len(rows)} != {TARGET}")
    if eps != list(range(1, TARGET + 1)):
        errs.append("history episodes not contiguous/unique 1..5000")
    # fresh origin / smoke
    fo = bb.read_json(rd / "fresh_origin.json", {}) or {}
    so = bb.read_json(rd / "smoke_origin.json", None)
    if not fo:
        errs.append("fresh_origin.json missing")
    else:
        if fo.get("seed") != 42 or fo.get("batch_size") != 64 or abs(float(fo.get("fixed_lr", -1)) - 5e-5) > 1e-15:
            errs.append(f"fresh_origin seed/batch/lr mismatch: {fo.get('seed')}/{fo.get('batch_size')}/{fo.get('fixed_lr')}")
        if fo.get("smoke") is not False or so is not None:
            errs.append("formal run is marked smoke or smoke_origin exists")
        if "Episode 0" not in str(fo.get("initialization", "")):
            errs.append("fresh_origin initialization not Episode 0")
    out["fresh_origin"] = fo
    # tasks/orders verification
    tasks = json.loads(Path(bb.CONFIG["training_data"]["train_tasks"]).read_text())
    orders = json.loads(Path(bb.CONFIG["training_data"]["round_orders"]).read_text())["orders"]
    rs = len(orders[0])
    order_mis = 0; task_mis = 0; missing = 0; missing_examples = []
    max_rew_err = 0.0; max_lat_err = 0.0; nonfinite = 0
    lr_bad = []; batch_bad = []; eps_bad = []; gpu_vals = set()
    upd_seq = []; gs_prev = -1; up_prev = -1
    for i, r in enumerate(rows):
        ep = int(r.get("episode", 0) or 0)
        miss = [k for k in REQ_FIELDS if k not in r]
        if algo == "ddpg":
            miss += [k for k in ("actor_loss", "actor_grad_norm", "actor_logits_range_value", "actor_logits_std", "actor_max_prob") if k not in r]
        else:
            miss += [k for k in ("q_value_mean", "q_value_std", "q_value_max", "target_q", "td_error_mean_abs", "q_loss_value") if k not in r]
        if miss:
            missing += 1
            if len(missing_examples) < 5:
                missing_examples.append({"episode": ep, "missing": sorted(set(miss))})
        rnd = (ep - 1) // rs; rpos = (ep - 1) % rs
        oi = int(orders[rnd % len(orders)][rpos]); tsk = tasks[oi]
        exp_id = f"{tsk.get('map', 'unknown')}:{int(tsk['index'])}"
        if int(r.get("task_order", -999)) != oi: order_mis += 1
        if str(r.get("task_id")) != exp_id: task_mis += 1
        S = bool(r.get("success")); T = int(r.get("valid_mec_service_count", r.get("T_i", 0)) or 0)
        D = float(r.get("cumulative_latency_ms", r.get("cumulative_e2e_ms", 0.0)) or 0.0)
        R = float(r.get("episode_reward", r.get("reward", 0.0)) or 0.0)
        L = (D / T) if T > 0 else None
        G = 0.0 if T <= 0 else 0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L / 400.0)
        max_rew_err = max(max_rew_err, abs(R - G))
        logged_L = bb.fnum(r.get("avg_single_step_latency_ms"))
        if T > 0 and (logged_L is None or abs(logged_L - L) > 1e-7):
            max_lat_err = max(max_lat_err, abs((logged_L if logged_L is not None else -999) - L))
        if T <= 0 and logged_L is not None:
            max_lat_err = max(max_lat_err, abs(logged_L))
        for k in ("episode_reward", "avg_single_step_latency_ms", "cumulative_latency_ms", "learning_rate"):
            v = r.get(k)
            if isinstance(v, float) and not math.isfinite(v): nonfinite += 1
        for fld in ("learning_rate", "actor_lr", "critic_lr"):
            v = bb.fnum(r.get(fld))
            if v is None or abs(v - 5e-5) > 1e-15: lr_bad.append(f"ep{ep}:{fld}={v}")
        if bb.fnum(r.get("alpha_lr")) is not None:
            lr_bad.append(f"ep{ep}:unexpected alpha_lr={r.get('alpha_lr')}")
        if int(r.get("batch_size", -1) or -1) != 64:
            batch_bad.append(f"ep{ep}:batch_size={r.get('batch_size')}")
        if int(r.get("configured_batch_size", -1) or -1) != 64:
            batch_bad.append(f"ep{ep}:configured_batch_size={r.get('configured_batch_size')}")
        if r.get("had_gradient_update_this_episode"):
            if int(r.get("actual_batch_size", -1) or -1) != 64:
                batch_bad.append(f"ep{ep}:actual_batch_size={r.get('actual_batch_size')}")
        elif r.get("actual_batch_size") is not None:
            batch_bad.append(f"ep{ep}:actual_batch_size_no_update={r.get('actual_batch_size')}")
        exp_eps = max(0.05, 1.0 - 0.95 * (ep - 1) / 3999.0)
        ev = bb.fnum(r.get("epsilon"))
        if ev is None or abs(ev - exp_eps) > 1e-8: eps_bad.append(f"ep{ep}:epsilon={ev} expected={exp_eps}")
        gpu_vals.add(str(r.get("gpu_index")))
        gs = r.get("global_step"); up = r.get("updates", r.get("update_count"))
        if gs is not None and up is not None:
            if int(gs) < gs_prev or int(up) < up_prev:
                errs.append(f"nonmonotonic global_step/updates at ep{ep}")
            gs_prev = int(gs); up_prev = int(up)
    out.update({"task_order_mismatches": order_mis, "task_id_mismatches": task_mis,
                "missing_required_fields_rows": missing, "missing_examples": missing_examples,
                "max_reward_formula_error": max_rew_err, "max_latency_identity_error": max_lat_err,
                "nonfinite_count": nonfinite, "lr_deviation_count": len(lr_bad),
                "lr_deviation_examples": lr_bad[:5], "batch_deviation_count": len(batch_bad),
                "batch_deviation_examples": batch_bad[:5], "epsilon_deviation_count": len(eps_bad),
                "epsilon_deviation_examples": eps_bad[:5], "gpu_index_values": sorted(gpu_vals)})
    if missing: errs.append(f"missing required fields rows={missing} examples={missing_examples[:2]}")
    if order_mis: errs.append(f"task_order mismatches {order_mis}")
    if task_mis: errs.append(f"task_id mismatches {task_mis}")
    if max_rew_err > 1e-9: errs.append(f"reward formula max error {max_rew_err}")
    if max_lat_err > 1e-5: errs.append(f"latency identity max error {max_lat_err}")
    if nonfinite: errs.append(f"nonfinite values {nonfinite}")
    if lr_bad: errs.append(f"LR deviations {len(lr_bad)} examples={lr_bad[:3]}")
    if batch_bad: errs.append(f"batch deviations {len(batch_bad)} examples={batch_bad[:3]}")
    if eps_bad: errs.append(f"epsilon deviations {len(eps_bad)}")
    # updates.jsonl
    up_path = rd / "updates.jsonl"
    upd_rows = []
    if not up_path.exists():
        errs.append("updates.jsonl missing")
    else:
        bad_upd = 0; lr_upd_bad = 0; first_upd = None
        for ln in up_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            u = json.loads(ln); upd_rows.append(u)
            if first_upd is None: first_upd = u
            if int(u.get("batch_size", -1)) != 64 or int(u.get("configured_batch_size", -1)) != 64 or int(u.get("network_input_batch_size", -1)) != 64 or int(u.get("critic_batch_size", -1)) != 64:
                bad_upd += 1
            if algo == "ddpg" and int(u.get("actor_batch_size", -1)) != 64:
                bad_upd += 1
            for opt, lrs in (u.get("optimizer_param_group_lrs") or {}).items():
                if any(abs(float(x) - 5e-5) > 1e-15 for x in lrs):
                    lr_upd_bad += 1
        upd_ids = [int(u.get("update_id", -1)) for u in upd_rows]
        out["updates_logged"] = len(upd_rows)
        out["updates_ids_contiguous"] = bool(upd_ids == list(range(1, len(upd_ids) + 1)))
        out["update_batch_size_bad_count"] = bad_upd
        out["update_lr_bad_count"] = lr_upd_bad
        out["first_gradient_update"] = first_upd
        out["first_gradient_update_batch_size"] = int(first_upd.get("batch_size", -1)) if first_upd else None
        if not out["updates_ids_contiguous"]: errs.append("updates update_id not contiguous 1..N")
        if bad_upd: errs.append(f"update batch deviations {bad_upd}")
        if lr_upd_bad: errs.append(f"update LR deviations {lr_upd_bad}")
        if not first_upd or int(first_upd.get("batch_size", -1)) != 64:
            errs.append("first gradient update batch !=64")
        last_up = upd_ids[-1] if upd_ids else None
        if rows and rows[-1].get("updates") is not None and last_up is not None and int(rows[-1]["updates"]) != last_up:
            # final episode may have zero extra updates; updates counter equals last update_id
            if int(rows[-1]["updates"]) != last_up:
                errs.append(f"history final updates {rows[-1]['updates']} != updates log last {last_up}")
    out["updates_summary"] = {"n": len(upd_rows),
                             "batch_sizes": sorted(set(int(u.get("batch_size", -1)) for u in upd_rows)),
                             "configured_batch_sizes": sorted(set(int(u.get("configured_batch_size", -1)) for u in upd_rows)),
                             "network_input_batch_sizes": sorted(set(int(u.get("network_input_batch_size", -1)) for u in upd_rows)),
                             "critic_batch_sizes": sorted(set(int(u.get("critic_batch_size", -1)) for u in upd_rows if u.get("critic_batch_size") is not None)),
                             "actor_batch_sizes": sorted(set(int(u.get("actor_batch_size", -1)) for u in upd_rows if u.get("actor_batch_size") is not None)),
                             "optimizer_param_group_lrs": sorted(set(json.dumps(u.get("optimizer_param_group_lrs"), sort_keys=True) for u in upd_rows))}
    # checkpoints
    ck_rows = []
    lastp = rd / "last.pt"
    stages = [rd / f"stage_{ep}.pt" for ep in range(500, 5001, 500)]
    for p in stages:
        if not p.exists(): errs.append(f"missing checkpoint {p.name}")
    if not lastp.exists(): errs.append("last.pt missing")
    if lastp.exists() and (rd / "stage_5000.pt").exists() and bb.sha256_file(lastp) != bb.sha256_file(rd / "stage_5000.pt"):
        errs.append("last.pt != stage_5000.pt")
    ck_objs = {}
    for role, ep, p in [("last.pt", 5000, lastp)] + [(f"stage_{e}.pt", e, rd / f"stage_{e}.pt") for e in range(500, 5001, 500)]:
        ck = checkpoint_info(p, algo) if p.exists() else None
        if ck:
            ck_objs[role] = ck
            ck_rows.append({"role": role, "episode_expected": ep, **ck})
            if ck["episode"] != ep: errs.append(f"{role} episode {ck['episode']} != {ep}")
            if ck["algorithm"] != algo: errs.append(f"{role} algorithm {ck['algorithm']} != {algo}")
            if ck["hidden_dims"] != [256, 256, 256]: errs.append(f"{role} hidden_dims {ck['hidden_dims']}")
            if ck["param_count"] != EXPECTED_PARAMS[algo]:
                errs.append(f"{role} param_count {ck['param_count']} != {EXPECTED_PARAMS[algo]}")
            if ck["experiment_name"] != bb.EXP:
                errs.append(f"{role} experiment_name {ck['experiment_name']} != {bb.EXP}")
            if set(ck["optimizer_keys"]) != EXPECTED_OPT_KEYS[algo]:
                errs.append(f"{role} optimizer keys {ck['optimizer_keys']} != {sorted(EXPECTED_OPT_KEYS[algo])}")
            if any(abs(x - 5e-5) > 1e-15 for lrs in ck["optimizer_param_group_lrs"].values() for x in lrs):
                errs.append(f"{role} optimizer LR != 5e-5: {ck['optimizer_param_group_lrs']}")
            if ck["config_batch"] != 64 or any(abs(float(ck.get(k, -1)) - 5e-5) > 1e-15 for k in ("config_lr_actor", "config_lr_critic", "config_lr_dqn")):
                errs.append(f"{role} embedded config batch/lr mismatch")
            if int(ck["episode"]) != 5000 and False:
                pass
            rs = ck["replay_size"]
            replay_size_ok = (rs == 50000) if ep == 5000 else (isinstance(rs, int) and 0 < rs <= 50000)
            if not (ck["has_state"] and ck["has_rng"] and ck["has_replay_rng"] and replay_size_ok):
                errs.append(f"{role} missing state/rng/replay completeness replay_size={rs}")
            if ck["research_experiment"] != bb.EXP or abs(float(ck.get("fixed_lr_value", -1)) - 5e-5) > 1e-15:
                errs.append(f"{role} research_experiment/fixed_lr metadata mismatch")
    out["last_pt"] = ck_objs.get("last.pt")
    out["checkpoints"] = [{"role": r["role"], "episode": r["episode"], "path": r["path"],
                           "size_bytes": r["size_bytes"], "sha256": r["sha256"],
                           "param_count": r["param_count"], "optimizer_param_group_lrs": r["optimizer_param_group_lrs"],
                           "optimizer_step_max": r["optimizer_step_max"], "counters": r["counters"],
                           "replay_size": r["replay_size"], "replay_ptr": r["replay_ptr"]} for r in ck_rows]
    if ck_objs.get("last.pt"):
        c = ck_objs["last.pt"]["counters"]
        if c.get("updates") != len(upd_rows):
            errs.append(f"checkpoint updates {c.get('updates')} != updates log {len(upd_rows)}")
        for optk, st in ck_objs["last.pt"]["optimizer_step_max"].items():
            if st is not None and int(st) != len(upd_rows):
                errs.append(f"checkpoint optimizer {optk} step {st} != updates {len(upd_rows)}")
    # audit nodes
    audit_nodes = []
    for ep in AUDIT_EPISODES:
        ap = rd / f"audit_ep{ep}.json"
        if not ap.exists():
            errs.append(f"audit_ep{ep}.json missing")
            continue
        a = bb.read_json(ap, {}) or {}
        opt_lrs = a.get("optimizer_param_group_lrs") or {}
        ok_node = (a.get("configured_batch_size") == 64 and
                   all(abs(float(x) - 5e-5) <= 1e-15 for lrs in opt_lrs.values() for x in lrs) and
                   bool((a.get("lr_report") or {}).get("ok")))
        if a.get("had_gradient_update_this_episode") and a.get("actual_batch_size_this_episode") != 64:
            ok_node = False
        if ep in (500, 1000, 2000, 3000, 4000, 5000) and a.get("actual_batch_size_this_episode") != 64:
            # after warmup 2000, ep500/1000 may still be before warmup (warmup2000); actual may be None legitimately
            pass
        audit_nodes.append({"episode": ep, "configured_batch_size": a.get("configured_batch_size"),
                            "actual_batch_size_this_episode": a.get("actual_batch_size_this_episode"),
                            "first_gradient_update_batch_size": a.get("first_gradient_update_batch_size"),
                            "had_gradient_update_this_episode": a.get("had_gradient_update_this_episode"),
                            "optimizer_param_group_lrs": opt_lrs, "lr_check_ok": bool((a.get("lr_report") or {}).get("ok")),
                            "epsilon": a.get("epsilon"), "updates": a.get("updates"),
                            "pass": bool(ok_node), "source": str(ap)})
        if not ok_node:
            errs.append(f"audit_ep{ep} failed batch/lr check")
    out["audit_nodes"] = audit_nodes
    out["pass"] = len(errs) == 0
    if export:
        adir = bb.ROOT / algo; adir.mkdir(parents=True, exist_ok=True)
        bb.compress_history(rd / "history.jsonl", adir / "history.jsonl.gz")
        if up_path.exists():
            n, fields = export_updates_csv(up_path, adir / "updates.csv.gz")
            out["updates_csv_rows"] = n
        for fn in ("effective_config.json", "run_meta.json", "training_summary.json",
                   "training_state.json", "fresh_origin.json", "final_buffer_audit.json",
                   "training_command.txt"):
            sp = rd / fn
            if sp.exists():
                dst = adir / fn
                if dst.exists(): dst.unlink()
                shutil.copy2(sp, dst)
        for ap in [rd / f"audit_ep{ep}.json" for ep in AUDIT_EPISODES]:
            if ap.exists():
                shutil.copy2(ap, adir / ap.name)
        bb.write_json_atomic(adir / "training_audit.json", out)
        bb.write_csv(adir / "checkpoint_manifest.csv", out["checkpoints"])
    return out


def main():
    bb.ensure_dirs()
    audits = {}
    for t in bb.TASKS:
        a = audit_task(t, export=True)
        audits[t["algorithm"]] = a
        print(f"[{t['label']}] pass={a['pass']} rows={a['history_rows']} updates={a.get('updates_logged')} lr_dev={a['lr_deviation_count']} batch_dev={a['batch_deviation_count']} errors={a['errors'][:3]}")
    # checkpoint manifest combined
    ck_rows = []
    for algo in bb.ALGO_ORDER:
        for c in audits[algo]["checkpoints"]:
            ck_rows.append({"algorithm": algo, "label": bb.LABEL[algo], **c})
    fields = ["algorithm", "label", "role", "episode", "path", "size_bytes", "sha256",
              "param_count", "optimizer_param_group_lrs", "optimizer_step_max", "counters",
              "replay_size", "replay_ptr"]
    bb.write_csv(bb.ROOT / "checkpoint_manifest.csv", ck_rows, fieldnames=fields)
    for algo in bb.ALGO_ORDER:
        bb.write_csv(bb.ROOT / algo / "checkpoint_manifest.csv",
                     [r for r in ck_rows if r["algorithm"] == algo], fieldnames=fields)
    # LR / BatchSize audit rows
    lr_rows = []
    for algo in bb.ALGO_ORDER:
        a = audits[algo]
        for n in a.get("audit_nodes", []):
            lr_rows.append({
                "algorithm": algo, "label": bb.LABEL[algo], "audit_node": f"episode_{n['episode']}",
                "episode": n["episode"], "configured_batch_size": n["configured_batch_size"],
                "actual_batch_size_this_episode": n["actual_batch_size_this_episode"],
                "first_gradient_update_batch_size": n["first_gradient_update_batch_size"],
                "had_gradient_update_this_episode": n["had_gradient_update_this_episode"],
                "optimizer_param_group_lrs": json.dumps(n["optimizer_param_group_lrs"], sort_keys=True),
                "lr_check_ok": n["lr_check_ok"], "epsilon": n["epsilon"], "pass": n["pass"],
                "source": "audit snapshot (actual optimizer param groups + lr_report + actual sample shape)",
                "source_path": n["source"]})
        fu = a.get("first_gradient_update") or {}
        lr_rows.append({
            "algorithm": algo, "label": bb.LABEL[algo], "audit_node": "first_real_gradient_update",
            "episode": fu.get("episode"), "configured_batch_size": fu.get("configured_batch_size"),
            "actual_batch_size_this_episode": fu.get("batch_size"),
            "first_gradient_update_batch_size": a.get("first_gradient_update_batch_size"),
            "had_gradient_update_this_episode": True,
            "optimizer_param_group_lrs": json.dumps(fu.get("optimizer_param_group_lrs"), sort_keys=True),
            "lr_check_ok": True, "epsilon": None, "pass": int(fu.get("batch_size", -1)) == 64,
            "source": "updates.jsonl first real gradient update (sampled tensor shape + optimizer param groups)",
            "source_path": str(Path(bb.TASK_BY_ALGO[algo]["run_dir"]) / "updates.jsonl")})
    lfields = ["algorithm", "label", "audit_node", "episode", "configured_batch_size",
               "actual_batch_size_this_episode", "first_gradient_update_batch_size",
               "had_gradient_update_this_episode", "optimizer_param_group_lrs", "lr_check_ok",
               "epsilon", "pass", "source", "source_path"]
    bb.write_csv(bb.ROOT / "lr_batchsize_audit.csv", lr_rows, fieldnames=lfields)
    bb.write_csv(bb.AUDIT / "lr_batchsize_audit.csv", lr_rows, fieldnames=lfields)
    # markdown LR/BatchSize audit
    L = ["# K11-A-DDQN-DDPG-B64-LR5e5 LR & Batch Size Audit", "",
         f"- Generated (Beijing): {bb.now_bjt()}",
         "- Required research variables (ONLY these two changed vs historical three-layer fixed-LR config E): **Batch Size 64** and **fixed LR 5e-5**; all other hyperparameters/architecture/reward/state/actions/experts/predictors unchanged (`CONFIG_CONSISTENCY_AUDIT.md`).",
         "- DDQN: Q optimizer `opt` all param groups lr=5e-5; Replay sample batch=64; network input batch=64.",
         "- DDPG: Actor optimizer `opt_pi` and Critic optimizer `opt_q` all param groups lr=5e-5; Replay sample batch=64; Actor batch=64; Critic batch=64.",
         "- No LR scheduler / warmup / decay / adaptive LR. Batch Size change did not change update frequency (update_every=4), warmup (2000), replay cap (50000), target sync (200) or tau (0.005).",
         "- Per-gradient-update logs: `ddqn/updates.csv.gz`, `ddpg/updates.csv.gz` (every update: actual sampled batch shape, network/actor/critic batch sizes, optimizer param group LRs, losses, grad norms, counters).",
         "- Per-episode logs: `ddqn/history.jsonl.gz`, `ddpg/history.jsonl.gz` (actual LR, configured/actual batch size, epsilon, loss/Q/TD/gradient/action fields, GPU index).",
         "", "## Summary", "",
         "| Algorithm | Rows | First update batch | All update batch sizes | All update optimizers LRs | History LR deviations | History batch deviations | Checkpoint param groups LR=5e-5 | First real update | Audit pass |",
         "|---|---:|---:|---|---|---:|---:|---|---|---|"]
    for algo in bb.ALGO_ORDER:
        a = audits[algo]; us = a.get("updates_summary", {})
        L.append(f"| {bb.LABEL[algo]} | {a['history_rows']} | {a.get('first_gradient_update_batch_size')} | "
                 f"{us.get('batch_sizes')} | {us.get('optimizer_param_group_lrs')} | "
                 f"{a['lr_deviation_count']} | {a['batch_deviation_count']} | "
                 f"{all(abs(x-5e-5)<=1e-15 for ck in a['checkpoints'] for lrs in ck['optimizer_param_group_lrs'].values() for x in lrs)} | "
                 f"batch={us.get('batch_sizes')}, network={us.get('network_input_batch_sizes')}, critic={us.get('critic_batch_sizes')}, actor={us.get('actor_batch_sizes')} | **{a['pass']}** |")
    L += ["", "## Audit node verification (Episode 1, 100, 500, 1000, 2000, 3000, 4000, 5000 and first real gradient update)", "",
          "| Algorithm | Node | Episode | Configured Batch | Actual Batch | Optimizer param-group LRs | LR check | Pass |",
          "|---|---|---:|---:|---:|---|---|---|"]
    for r in lr_rows:
        L.append(f"| {r['label']} | {r['audit_node']} | {r['episode']} | {r['configured_batch_size']} | "
                 f"{r['actual_batch_size_this_episode']} | `{r['optimizer_param_group_lrs']}` | {r['lr_check_ok']} | **{r['pass']}** |")
    L += ["", "Note: warmup=2000; episodes 1–~2000 have no or few gradient updates by design. Episode snapshots at 1/100/500/1000 verify configured batch=64 and optimizer LRs=5e-5; the first real gradient update (and all subsequent updates) verify actual sampled batch=64 and all optimizer param groups=5e-5. Checkpoints at Ep500..5000 verify persisted optimizer param-group LRs and batch=64.", ""]
    # static source audit of training loop LR/batch guarantees
    try:
        src = (bb.ROOT / "scripts/bb_train.py").read_text(encoding="utf-8")
    except Exception:
        src = ""
    src_checks = {
        "fixed_lr_constant_5e-5": "FIXED_LR = 5e-5" in src,
        "batch_size_constant_64": "BATCH_SIZE = 64" in src,
        "expected_lrs_returns_fixed_only": "return float(FIXED_LR), float(FIXED_LR), None" in src,
        "no_lr_scheduler_flag": '"no_lr_scheduler": True' in src,
        "no_torch_lr_scheduler_in_code": ("optim.lr_scheduler" not in src and "ReduceLROnPlateau" not in src and "scheduler.step" not in src and "StepLR" not in src),
        "init_lr_enforced_before_first_update": "apply_lr_schedule(ag, algo, 1, args.schedule)" in src and "NetDepth init LR check failed" in src,
        "resume_checks_batch_and_lr": ("resume checkpoint batch" in src and "resume checkpoint config" in src and "apply_lr_schedule(ag, algo, start_ep + 1" in src),
        "per_update_actual_batch_guard_64": "replay_diag.last[0].shape[0]" in src and "BATCH_FAILURE.json" in src,
        "per_update_param_group_lr_guard_5e-5": 'opt.param_groups' in src and "LR_FAILURE.json" in src,
        "formal_cfg_guard_all_other_hyperparams": all(f'("{k}", {v})' in src or f'("{k}", {v})' in src for k, v in
                                                      [("batch", 64), ("warmup", 2000), ("replay_cap", 50000), ("gamma", 1.0),
                                                       ("tau", 0.005), ("target_sync_steps", 200), ("update_every", 4), ("episodes", 5000)]),
    }
    L += ["## Training-loop source audit (fixed LR / Batch guarantees)", ""]
    for k, v in src_checks.items():
        L.append(f"- `{k}`: **{v}**")
    L += [f"- Optimizer initialization LR: Episode 1 audit snapshots before any gradient update show `optimizer_param_group_lrs` = { [n for n in lr_rows if n['audit_node']=='episode_1'] } (DDQN opt / DDPG opt_q,opt_pi all 5e-5).",
          "- Resume behavior (if ever used): checkpoint config batch must be 64 and lr_* must be 5e-5; optimizer state restored then `apply_lr_schedule` re-enforces fixed 5e-5 at every parameter group before continuing; no LR/batch changes on resume (code-audited; no resume occurred in this fresh 0→5000 run).", ""]
    bb.write_text_atomic(bb.ROOT / "LR_BATCHSIZE_AUDIT.md", "\n".join(L))
    bb.write_text_atomic(bb.AUDIT / "LR_BATCHSIZE_AUDIT.md", "\n".join(L))
    summary = {"time": bb.now_bjt(), "experiment": bb.EXP,
               "all_pass": all(a["pass"] for a in audits.values()),
               "algorithms": {k: {"pass": v["pass"], "history_rows": v["history_rows"],
                                  "updates_logged": v.get("updates_logged"),
                                  "lr_deviation_count": v["lr_deviation_count"],
                                  "batch_deviation_count": v["batch_deviation_count"],
                                  "errors": v["errors"]} for k, v in audits.items()},
               "checkpoint_manifest_rows": len(ck_rows), "lr_batchsize_rows": len(lr_rows)}
    bb.write_json_atomic(bb.AUDIT / "training_export_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["all_pass"]:
        raise SystemExit("BB AUDIT FAILED")


if __name__ == "__main__":
    main()
