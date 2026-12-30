#!/usr/bin/env python3
"""K12-Joint-B basic training/resource analysis, comparison and integrity audits (training-only; no closed-loop tests,
no full counterfactual/deterministic diagnostic). Modes: routeA, routeB, all."""
from __future__ import annotations
import argparse, hashlib, json, math, sys
from pathlib import Path
from collections import Counter
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_export as je
import k10_common as k10c

ROUTE_A = ["sac", "ddqn", "dqn"]; ROUTE_B = ["ppo", "ddpg", "td3"]
OLD_DIRS = {"ppo": "K12-Joint-A-PPO-LR5-Decay", "sac": "K12-Joint-A-SAC-S3", "ddqn": "K12-Joint-A-DDQN-D3-B128",
            "ddpg": "K12-Joint-A-DDPG-D2-B64", "dqn": "K12-Joint-A-DQN-Standard-B128", "td3": "K12-Joint-A-TD3-T0"}
LR405 = [1, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
LRB = [1, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4001, 4500, 5000, 5500, 6000]
METRICS = ["reward_mean", "reward_std", "sr_pct", "L_success_ms", "L_success_cum_ms", "SLE_train",
           "mean_power_w", "mean_bandwidth_mhz", "power_sat95", "bandwidth_sat95", "joint_sat95",
           "mean_max_node_share", "mean_action_entropy", "mean_steps", "zero_service_tasks", "no_feasible_events"]


def run_dir(aid): return Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])
def rows_new(aid): return je.load_rows(run_dir(aid))
def old_dir(aid):
    t = jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]
    sd = t.get("source_tasks_dir")
    if sd: return Path(sd)
    return Path(jc.SERVER_ROOT).parent / "k12_joint_a" / "runs" / OLD_DIRS[aid]
def rows_old(aid): return je.load_rows(old_dir(aid))
def frac(ep): return min(max((float(ep) - 1.0) / 3999.0, 0.0), 1.0)

def expected_lr(aid, ep):
    if aid == "ppo": return {"lr_actor": 5e-4 + (1e-4 - 5e-4) * frac(ep), "lr_critic": 5e-4 + (1e-4 - 5e-4) * frac(ep), "lr_alpha": None}
    if aid == "sac": return {"lr_actor": 3e-4 + (1e-4 - 3e-4) * frac(ep), "lr_critic": 3e-4 + (1e-4 - 3e-4) * frac(ep), "lr_alpha": 3e-4}
    if aid in ("ddqn", "dqn"): return {"lr_actor": 1e-4 + (3e-5 - 1e-4) * frac(ep), "lr_critic": 1e-4 + (3e-5 - 1e-4) * frac(ep), "lr_alpha": None}
    if aid == "ddpg": return {"lr_actor": 5e-5, "lr_critic": 5e-5, "lr_alpha": None}
    if aid == "td3": return {"lr_actor": 1e-4, "lr_critic": 1e-4, "lr_alpha": None}
    raise KeyError(aid)

def rget(r, k):
    v = r.get(k)
    try:
        if v is None or isinstance(v, bool): return v
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception: return None

def metric_pack(rows, start, end):
    s = je.summarize_window(rows, start, end)
    sub = [r for r in rows if start <= int(r.get("episode", 0)) <= end]
    cum = [float(r["D_i_ms"]) for r in sub if r.get("success") and r.get("D_i_ms") is not None and math.isfinite(float(r["D_i_ms"]))]
    term = Counter(str(r.get("termination_reason", "")) for r in sub)
    last = sub[-1] if sub else {}
    out = {"n": s.get("n", 0), "window_start": start, "window_end": end,
           "reward_mean": s.get("reward_mean"), "reward_std": s.get("reward_std"),
           "sr_pct": s.get("sr_pct"), "sr": s.get("sr"), "L_success_ms": s.get("L_success_ms"),
           "L_success_cum_ms": float(np.mean(cum)) if cum else None,
           "SLE_train": s.get("training_sle"),
           "mean_power_w": s.get("mean_power_w"), "mean_bandwidth_mhz": s.get("mean_bandwidth_mhz"),
           "power_sat95": s.get("power_sat95"), "bandwidth_sat95": s.get("bandwidth_sat95"),
           "joint_sat95": s.get("joint_sat95"), "power_sat90": s.get("power_sat90"),
           "bandwidth_sat90": s.get("bandwidth_sat90"), "joint_sat90": s.get("joint_sat90"),
           "power_sat99": s.get("power_sat99"), "bandwidth_sat99": s.get("bandwidth_sat99"),
           "joint_sat99": s.get("joint_sat99"),
           "mean_max_node_share": s.get("mean_max_node_share"), "mean_action_entropy": s.get("mean_action_entropy"),
           "node_entropy_norm": s.get("node_entropy_norm"), "max_expert_share": s.get("max_expert_share"),
           "expert_entropy_norm": s.get("expert_entropy_norm"),
           "mean_steps": s.get("mean_steps"), "zero_service_tasks": s.get("zero_service_tasks"),
           "no_feasible_events": s.get("no_feasible_events"),
           "termination_reasons": json.dumps(dict(term), ensure_ascii=False),
           "last_episode": int(last.get("episode", 0)) if last else None,
           "last_learning_rate": rget(last, "learning_rate"), "last_lr_actor": rget(last, "lr_actor"),
           "last_lr_critic": rget(last, "lr_critic"), "last_lr_alpha": rget(last, "lr_alpha"),
           "last_epsilon": rget(last, "epsilon"), "last_sac_alpha": rget(last, "sac_alpha"),
           "last_global_step": last.get("global_step"), "last_updates": last.get("updates")}
    # M200 trend inside window
    try:
        eps, c = je.rolling_series([r for r in sub if start <= int(r.get("episode", 0)) <= end], windows=(200,))
        rv = [v for v in c[200]["reward"] if v is not None]
        out["M200_reward_first"] = rv[0] if rv else None
        out["M200_reward_last"] = rv[-1] if rv else None
        out["M200_reward_change"] = (rv[-1] - rv[0]) if len(rv) >= 2 else None
    except Exception:
        out["M200_reward_first"] = out["M200_reward_last"] = out["M200_reward_change"] = None
    return out

def fmt_table(rows, cols, headers=None):
    headers = headers or cols
    L = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            if v is None: vals.append("—")
            elif isinstance(v, float): vals.append(f"{v:.4f}")
            else: vals.append(str(v))
        L.append("| " + " | ".join(vals) + " |")
    return L

def load_ckpt_meta(aid):
    p = run_dir(aid) / "last.pt"
    if not p.exists(): return {"exists": False, "path": str(p)}
    try:
        import torch
        ck = torch.load(p, map_location="cpu", weights_only=False)
        opt_lrs = {}
        for k, sd in (ck.get("optimizers") or {}).items():
            try: opt_lrs[k] = float(sd["param_groups"][0]["lr"])
            except Exception: pass
        out = {"exists": True, "path": str(p), "size_bytes": p.stat().st_size, "sha256": jc.sha256_file(p),
               "episode": ck.get("episode"), "route": ck.get("route"), "schema": ck.get("schema"),
               "task_id": ck.get("task_id"), "task_name": ck.get("task_name"), "algorithm": ck.get("algorithm"),
               "hidden_dims": ck.get("hidden_dims"), "global_step": ck.get("global_step"), "updates": ck.get("updates"),
               "fresh_episode0_seed42_top_level": ck.get("fresh_episode0_seed42"),
               "resumed_from_k12a_ep4000_top_level": ck.get("resumed_from_k12a_ep4000"),
               "config_route": (ck.get("config") or {}).get("route"),
               "optimizer_param_group_lrs": opt_lrs,
               "checkpoint_fresh_flag_note": ("For Route B processes launched before the route-aware top-level flag patch, the legacy top-level fresh_episode0_seed42 field may read true; authoritative continuation evidence is effective_config.route=B, fresh_episode0_seed42=false, resume_origin.json, byte-identical 4000-row source prefix, and continuous LR/epsilon/counters." if ck.get("route") == "B" else "")}
        del ck
        return out
    except Exception as e:
        return {"exists": True, "path": str(p), "error": f"{type(e).__name__}: {e}"}

def lr_audit_for(aid, rows, epochs, route):
    """Audit actual per-episode optimizer LR. Route B prefix rows inherited from K12-A carry only the historical
    actual learning_rate field (lr_actor/lr_critic=None); new continuation rows carry lr_actor/lr_critic.
    For actor/critic checks fall back to learning_rate when role-specific fields are absent (never for alpha)."""
    def _act(r, key):
        v = rget(r, key)
        if v is None and key in ("lr_actor", "lr_critic"):
            v = rget(r, "learning_rate")
            if v is not None: return v, "learning_rate_fallback"
        return v, ("role_specific" if v is not None else "missing")
    exp_all_bad = 0; max_err = 0.0; max_alpha_err = 0.0; n_checked = 0
    n_fallback_rows = 0; n_role_rows = 0; n_missing_rows = 0
    byep = {int(r["episode"]): r for r in rows if r.get("episode") is not None}
    sel = []
    for ep in epochs:
        r = byep.get(ep)
        if r is None:
            sel.append({"route": route, "algorithm": aid, "episode": ep, "missing": True}); continue
        e = expected_lr(aid, ep)
        la, sa = _act(r, "lr_actor"); lc, sc = _act(r, "lr_critic"); lal, sal = _act(r, "lr_alpha")
        da = abs(la - e["lr_actor"]) if la is not None and e["lr_actor"] is not None else (None if e["lr_actor"] is None else 999.0)
        dc = abs(lc - e["lr_critic"]) if lc is not None and e["lr_critic"] is not None else (None if e["lr_critic"] is None else 999.0)
        dal = abs(lal - e["lr_alpha"]) if lal is not None and e["lr_alpha"] is not None else (None if e["lr_alpha"] is None else 999.0)
        sel.append({"route": route, "algorithm": aid, "episode": ep,
                    "expected_lr_actor": e["lr_actor"], "actual_lr_actor": la, "abs_err_actor": da, "lr_actor_source": sa,
                    "expected_lr_critic": e["lr_critic"], "actual_lr_critic": lc, "abs_err_critic": dc, "lr_critic_source": sc,
                    "expected_lr_alpha": e["lr_alpha"], "actual_lr_alpha": lal, "abs_err_alpha": dal, "lr_alpha_source": sal,
                    "actual_learning_rate": rget(r, "learning_rate"),
                    "epsilon": rget(r, "epsilon"), "sac_alpha": rget(r, "sac_alpha")})
    for r in rows:
        ep = int(r.get("episode", 0)); e = expected_lr(aid, ep); n_checked += 1
        row_srcs = []
        for key, hk in (("lr_actor", "lr_actor"), ("lr_critic", "lr_critic"), ("lr_alpha", "lr_alpha")):
            if e[key] is None: continue
            act, src = _act(r, hk); row_srcs.append(src)
            if act is None: exp_all_bad += 1; continue
            err = abs(act - e[key]); max_err = max(max_err, err)
            if key == "lr_alpha": max_alpha_err = max(max_alpha_err, err)
            if err > 1e-12: exp_all_bad += 1
        if "missing" in row_srcs: n_missing_rows += 1
        elif "learning_rate_fallback" in row_srcs: n_fallback_rows += 1
        else: n_role_rows += 1
    ck = load_ckpt_meta(aid)
    return {"algorithm": aid, "route": route, "selected_epochs": sel, "n_rows_checked": n_checked,
            "n_rows_role_specific": n_role_rows, "n_rows_learning_rate_fallback": n_fallback_rows, "n_rows_missing": n_missing_rows,
            "audit_note": "For Route B prefix Ep1-4000 copied byte-identically from K12-A, historical rows have learning_rate only; actor/critic checks use learning_rate fallback for those rows; continuation Ep4001-6000 uses role-specific lr_actor/lr_critic sampled from live optimizer param_groups. max_abs_error_all_rows... is max over checked available values; bad rows counts required-missing or mismatched checks.",
            "max_abs_error_all_rows_all_non_alpha_and_alpha": max_err, "max_abs_error_alpha": max_alpha_err,
            "bad_rows": exp_all_bad, "all_rows_exact_within_1e-12": exp_all_bad == 0,
            "checkpoint_optimizer_lrs": ck.get("optimizer_param_group_lrs"),
            "checkpoint_episode": ck.get("episode"), "checkpoint_sha256": ck.get("sha256")}

def reward_identity_for(aid, rows, route):
    max_err = 0.0; bad = 0; n = 0; missing = 0
    for r in rows:
        n += 1
        try:
            direct = k10c.ref_k10a(bool(r["success"]), float(r["D_i_ms"]), int(r["T_i"]))
            err = abs(float(r["episode_reward"]) - float(direct))
            max_err = max(max_err, err); bad += int(err > 1e-8)
        except Exception:
            missing += 1
    return {"algorithm": aid, "route": route, "n_rows": n, "max_abs_error": max_err, "abnormal_rows": bad,
            "missing_rows": missing, "pass": (bad == 0 and missing == 0 and n > 0)}

def audit_completeness(aid, route, require_done=True):
    rd = run_dir(aid); end = jc.ENDPOINTS[aid]; start = jc.STARTS[aid]
    rows = rows_new(aid); eps = [int(r.get("episode", -1)) for r in rows]
    expected = list(range(1, end + 1)); duplicated = len(eps) - len(set(eps))
    contiguous = (eps == expected)
    mapping = jc.mapping_for_episode(jc.load_mapping())
    task_bad = []
    for r in rows:
        ep = int(r.get("episode", 0)); mp = mapping.get(ep)
        if mp is None or str(r.get("task_id")) != str(mp.get("task_id")):
            task_bad.append(ep)
    done = jc.read_json(rd / "DONE", None) or {}
    done_ok = bool(done) and int(done.get("episode", -1)) == end
    out = {"algorithm": aid, "route": route, "expected_end": end, "start_episode": start,
           "rows": len(rows), "unique_episodes": len(set(eps)), "duplicates": duplicated,
           "contiguous_1_to_end": contiguous, "first_episode": eps[0] if eps else None, "last_episode": eps[-1] if eps else None,
           "task_sequence_matches_mapping": len(task_bad) == 0, "task_mismatch_episodes": task_bad[:20],
           "task_mismatch_count": len(task_bad), "done_exists": (rd / "DONE").exists(), "done_ok": done_ok,
           "done_json": done if done else None,
           "history_sha256": jc.sha256_file(rd / "history.jsonl"), "history_bytes": (rd / "history.jsonl").stat().st_size if (rd / "history.jsonl").exists() else 0,
           "fresh_origin_exists": (rd / "fresh_origin.json").exists(),
           "resume_origin_exists": (rd / "resume_origin.json").exists()}
    ec = jc.read_json(rd / "effective_config.json", {}) or {}
    out["effective_config"] = {"route": ec.get("route"), "start_episode": ec.get("start_episode"), "end_episode": ec.get("end_episode"),
                               "fresh_episode0_seed42": ec.get("fresh_episode0_seed42"), "resumed_from_k12a_ep4000": ec.get("resumed_from_k12a_ep4000"),
                               "hidden_dims": ec.get("hidden_dims"), "has_resume_origin": bool(ec.get("resume_origin")),
                               "reward_family": ec.get("reward_family"), "P_MAX_W": ec.get("P_MAX_W"), "B_MAX_HZ": ec.get("B_MAX_HZ"),
                               "P_SET_W": ec.get("P_SET_W"), "B_SET_MHZ": ec.get("B_SET_MHZ")}
    if route == "B":
        ro = jc.read_json(rd / "resume_origin.json", {}) or {}
        src_hist = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["source_history"])
        src_ck = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["source_checkpoint"])
        prefix_ok = False; prefix_detail = {}
        try:
            with open(src_hist, "rb") as f: src_lines = f.read().splitlines(keepends=True)
            with open(rd / "history.jsonl", "rb") as f: new_lines = f.read().splitlines(keepends=True)
            npre = 4000
            src_pref = b"".join(src_lines[:npre]); new_pref = b"".join(new_lines[:npre])
            new_pref_eps = [json.loads(x)["episode"] for x in new_lines[:npre]]
            prefix_ok = (len(src_lines) >= npre and len(new_lines) >= npre and hashlib.sha256(src_pref).hexdigest() == hashlib.sha256(new_pref).hexdigest()
                         and new_pref_eps == list(range(1, npre + 1)))
            prefix_detail = {"source_lines": len(src_lines), "new_lines": len(new_lines),
                             "prefix_rows": npre, "source_prefix_sha256": hashlib.sha256(src_pref).hexdigest(),
                             "new_prefix_sha256": hashlib.sha256(new_pref).hexdigest(),
                             "byte_identical_prefix": prefix_ok, "first_continuation_episode": new_pref_eps[-1] + 1 if new_pref_eps else None}
        except Exception as e:
            prefix_detail = {"error": f"{type(e).__name__}: {e}"}
        src_ck_sha_now = jc.sha256_file(src_ck)
        src_hist_sha_now = jc.sha256_file(src_hist)
        byep = {int(r.get("episode", 0)): r for r in rows}
        r4000 = byep.get(4000, {}); r4001 = byep.get(4001, {})
        ctr_ok = (r4000.get("global_step") is not None and r4001.get("global_step") is not None and int(r4001["global_step"]) >= int(r4000["global_step"])
                  and r4000.get("updates") is not None and r4001.get("updates") is not None and int(r4001["updates"]) >= int(r4000["updates"]))
        out["route_b_continuation"] = {"resume_origin": ro, "prefix": prefix_detail,
            "source_checkpoint_now_sha256": src_ck_sha_now, "source_checkpoint_sha_recorded": ro.get("source_checkpoint_sha256"),
            "source_checkpoint_unchanged": (src_ck_sha_now == ro.get("source_checkpoint_sha256")),
            "source_history_now_sha256": src_hist_sha_now, "source_history_sha_recorded": ro.get("source_history_sha256"),
            "source_history_unchanged": (src_hist_sha_now == ro.get("source_history_sha256")),
            "counter_continuity": {"ep4000_global_step": r4000.get("global_step"), "ep4001_global_step": r4001.get("global_step"),
                                   "ep4000_updates": r4000.get("updates"), "ep4001_updates": r4001.get("updates"),
                                   "ep4000_epsilon": r4000.get("epsilon"), "ep4001_epsilon": r4001.get("epsilon"),
                                   "non_reset_ok": bool(ctr_ok)},
            "new_episodes_4001_to_end": max(0, len(rows) - 4000), "new_target": end - 4000}
        out["route_b_ok"] = bool(contiguous and duplicated == 0 and len(task_bad) == 0 and done_ok and prefix_ok
                                 and ec.get("route") == "B" and ec.get("fresh_episode0_seed42") is False
                                 and ec.get("resumed_from_k12a_ep4000") is True and ro.get("route") == "B"
                                 and out["route_b_continuation"]["source_checkpoint_unchanged"]
                                 and out["route_b_continuation"]["source_history_unchanged"]
                                 and bool(ctr_ok))
    else:
        out["route_a_ok"] = bool(contiguous and duplicated == 0 and len(task_bad) == 0 and done_ok
                                 and ec.get("route") == "A" and ec.get("fresh_episode0_seed42") is True
                                 and out["fresh_origin_exists"])
    out["checkpoint_last"] = load_ckpt_meta(aid)
    out["all_checks_pass"] = bool(out.get("route_b_ok") if route == "B" else out.get("route_a_ok"))
    return out

def old_vs_new_routeA():
    out_rows = []; detail = {"old_source": str(jc.SOURCE_K12A_ROOT), "new_source": str(jc.RUNS_ROOT), "last500": {}}
    for aid in ROUTE_A:
        oldr = rows_old(aid); newr = rows_new(aid)
        om = metric_pack(oldr, 3501, 4000); nm = metric_pack(newr, 3501, 4000)
        row = {"algorithm": aid, "Algorithm": jc.ALGO_LABEL[aid], "window": "3501-4000"}
        for k in METRICS:
            row[f"old_k12a_{k}"] = om.get(k); row[f"new_k12b_{k}"] = nm.get(k)
            try: row[f"delta_new_minus_old_{k}"] = float(nm[k]) - float(om[k]) if nm.get(k) is not None and om.get(k) is not None else None
            except Exception: row[f"delta_new_minus_old_{k}"] = None
        out_rows.append(row); detail["last500"][aid] = {"old": om, "new": nm}
    jc.write_csv(jc.DATA / "routeA_old_vs_new_last500.csv", out_rows, fieldnames=list(out_rows[0].keys()))
    lr = []; lr_detail = {}
    for aid in ROUTE_A:
        a = lr_audit_for(aid, rows_new(aid), LR405, "A"); lr_detail[aid] = a; lr.extend(a["selected_epochs"])
    jc.write_csv(jc.DATA / "lr_audit_routeA.csv", lr, fieldnames=list(lr[0].keys()))
    jc.write_json_atomic(jc.AUDIT / "LR_SCHEDULE_ROUTE_A_AUDIT.json", {"time": jc.now_bjt(), "result": lr_detail})
    rew = {aid: reward_identity_for(aid, rows_new(aid), "A") for aid in ROUTE_A}
    jc.write_json_atomic(jc.AUDIT / "REWARD_IDENTITY_ROUTE_A_AUDIT.json", {"time": jc.now_bjt(), "result": rew, "all_pass": all(v["pass"] for v in rew.values())})
    comp = {aid: audit_completeness(aid, "A") for aid in ROUTE_A}
    jc.write_json_atomic(jc.AUDIT / "ROUTE_A_POST_TRAIN_AUDIT.json", {"time": jc.now_bjt(), "result": comp, "all_pass": all(v["all_checks_pass"] for v in comp.values())})
    detail["lr_audit"] = lr_detail; detail["reward_identity"] = rew; detail["completeness"] = comp
    L = ["# K12-Joint-B Route A — Restored Original Hyperparameters: Basic Training Comparison", "", f"- Time: {jc.now_bjt()} (Beijing)",
         "- Scope: training-only basic statistics; no closed-loop evaluation, no full counterfactual/deterministic offline diagnostic.",
         "- Comparison window: Ep3501–4000 (last 500 of 4000; 1000 tasks × 4 complete rounds). Old = K12-Joint-A historical Ep4000 (different K12-A hyperparams); New = K12-Joint-B restored original hyperparameters.", "",
         "| Algorithm | Reward old | Reward new | Δ | SR% old | SR% new | Δ | L_succ(ms) old | L_succ(ms) new | Δ | SLE old | SLE new | Δ | JointSat95 old | JointSat95 new |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in out_rows:
        def fx(k):
            v = r.get(k); return "—" if v is None else f"{v:.4f}"
        L.append(f"| {r['Algorithm']} | {fx('old_k12a_reward_mean')} | {fx('new_k12b_reward_mean')} | {fx('delta_new_minus_old_reward_mean')} | {fx('old_k12a_sr_pct')} | {fx('new_k12b_sr_pct')} | {fx('delta_new_minus_old_sr_pct')} | {fx('old_k12a_L_success_ms')} | {fx('new_k12b_L_success_ms')} | {fx('delta_new_minus_old_L_success_ms')} | {fx('old_k12a_SLE_train')} | {fx('new_k12b_SLE_train')} | {fx('delta_new_minus_old_SLE_train')} | {fx('old_k12a_joint_sat95')} | {fx('new_k12b_joint_sat95')} |")
    L += ["", "## LR schedule audit (Route A)", ""]
    for aid in ROUTE_A:
        a = lr_detail[aid]
        L.append(f"- {jc.ALGO_LABEL[aid]}: all rows exact within 1e-12 = **{a['all_rows_exact_within_1e-12']}**; max abs error = {a['max_abs_error_all_rows_all_non_alpha_and_alpha']:.3e}; bad rows = {a['bad_rows']}; checkpoint optimizer LRs = {a['checkpoint_optimizer_lrs']}")
    L += ["", "## Completeness / task sequence / integrity", ""]
    for aid in ROUTE_A:
        c = comp[aid]
        L.append(f"- {jc.ALGO_LABEL[aid]}: rows={c['rows']}, contiguous={c['contiguous_1_to_end']}, duplicates={c['duplicates']}, task mapping match={c['task_sequence_matches_mapping']}, DONE ok={c['done_ok']}, routeA ok={c.get('route_a_ok')}")
    jc.write_text_atomic(jc.REPORTS / "ROUTE_A_BASIC_COMPARISON.md", "\n".join(L) + "\n")
    return {"ok": True, "mode": "routeA", "comparison_rows": len(out_rows), "lr_pass": all(a["all_rows_exact_within_1e-12"] for a in lr_detail.values()),
            "reward_identity_pass": all(v["pass"] for v in rew.values()), "completeness_pass": all(v["all_checks_pass"] for v in comp.values())}

def routeB_windows():
    windows = [(3501, 4000), (4001, 4500), (4501, 5000), (5001, 5500), (5501, 6000)]
    long_rows = []; detail = {"windows": {}, "delta_focus_5501_6000_minus_3501_4000": {}}
    for aid in ROUTE_B:
        rows = rows_new(aid); wm = {}
        for s, e in windows:
            m = metric_pack(rows, s, e); key = f"{s}-{e}"; wm[key] = m
            long_rows.append({"algorithm": aid, "Algorithm": jc.ALGO_LABEL[aid], "window_start": s, "window_end": e,
                              **{k: m.get(k) for k in (["n"] + METRICS + ["termination_reasons", "last_learning_rate", "last_lr_actor", "last_lr_critic", "last_lr_alpha", "last_epsilon", "last_sac_alpha", "last_global_step", "last_updates"])}})
        b = wm["3501-4000"]; a = wm["5501-6000"]
        delta = {k: (float(a[k]) - float(b[k]) if a.get(k) is not None and b.get(k) is not None else None) for k in METRICS}
        detail["windows"][aid] = wm; detail["delta_focus_5501_6000_minus_3501_4000"][aid] = delta
    jc.write_csv(jc.DATA / "routeB_continuation_windows.csv", long_rows, fieldnames=list(long_rows[0].keys()))
    lr = []; lr_detail = {}
    for aid in ROUTE_B:
        a = lr_audit_for(aid, rows_new(aid), LRB, "B"); lr_detail[aid] = a; lr.extend(a["selected_epochs"])
    jc.write_csv(jc.DATA / "lr_audit_routeB.csv", lr, fieldnames=list(lr[0].keys()))
    jc.write_json_atomic(jc.AUDIT / "LR_SCHEDULE_ROUTE_B_AUDIT.json", {"time": jc.now_bjt(), "result": lr_detail})
    rew = {aid: reward_identity_for(aid, rows_new(aid), "B") for aid in ROUTE_B}
    comp = {aid: audit_completeness(aid, "B") for aid in ROUTE_B}
    integ = {"time": jc.now_bjt(), "result": comp, "all_pass": all(v["all_checks_pass"] for v in comp.values()),
             "reward_identity": rew, "reward_identity_all_pass": all(v["pass"] for v in rew.values())}
    jc.write_json_atomic(jc.AUDIT / "ROUTE_B_POST_TRAIN_INTEGRITY_AUDIT.json", integ)
    iL = ["# K12-Joint-B Route B — Full-State Continuation Ep4000→6000 Integrity Audit", "", f"- Time: {jc.now_bjt()} (Beijing)",
          "- Continuation from K12-Joint-A Ep4000 full checkpoints; source Ep1–4000 history copied byte-identically and preserved; new rows Ep4001–6000.", ""]
    for aid in ROUTE_B:
        c = comp[aid]; rb = c.get("route_b_continuation", {}); pr = rb.get("prefix", {})
        iL += [f"## {jc.ALGO_LABEL[aid]}", f"- rows={c['rows']} (unique={c['unique_episodes']}, duplicates={c['duplicates']}), contiguous 1..6000={c['contiguous_1_to_end']}, task mapping match={c['task_sequence_matches_mapping']}, DONE ok={c['done_ok']}",
               f"- prefix byte-identical to K12-A source: **{pr.get('byte_identical_prefix')}**; source prefix SHA={pr.get('source_prefix_sha256')}; new prefix SHA={pr.get('new_prefix_sha256')}",
               f"- source checkpoint unchanged: {rb.get('source_checkpoint_unchanged')}; source history unchanged: {rb.get('source_history_unchanged')}",
               f"- effective_config: route={c['effective_config']['route']}, fresh_episode0_seed42={c['effective_config']['fresh_episode0_seed42']}, resumed_from_k12a_ep4000={c['effective_config']['resumed_from_k12a_ep4000']}, resume_origin present={c['effective_config']['has_resume_origin']}",
               f"- LR all rows exact within 1e-12: **{lr_detail[aid]['all_rows_exact_within_1e-12']}** (max err {lr_detail[aid]['max_abs_error_all_rows_all_non_alpha_and_alpha']:.3e}); checkpoint optimizer LRs={lr_detail[aid]['checkpoint_optimizer_lrs']}",
               f"- Reward identity max abs error={rew[aid]['max_abs_error']:.3e}, abnormal={rew[aid]['abnormal_rows']}, pass={rew[aid]['pass']}", ""]
    jc.write_text_atomic(jc.AUDIT / "ROUTE_B_POST_TRAIN_INTEGRITY_AUDIT.md", "\n".join(iL))
    L = ["# K12-Joint-B Route B — Continuation Window Comparison (Ep3501–4000 vs 4001–4500, 4501–5000, 5001–5500, 5501–6000)", "",
         f"- Time: {jc.now_bjt()} (Beijing); training-only basic stats; no closed-loop; no reset at Ep4001; windows use raw histories; M200 curves not reset at4000 in figures.",
         "- Focus: Ep3501–4000 (pre-continuation last500 of K12-A) vs Ep5501–6000 (continuation last500).", "",
         "| Algorithm | Window | Reward mean | Reward std | SR% | L_succ(ms) | SLE | MeanP(W) | MeanBw(MHz) | JointSat95 | MaxNodeShare | Entropy |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in long_rows:
        L.append(f"| {r['Algorithm']} | {r['window_start']}-{r['window_end']} | {r['reward_mean']:.4f} | {r['reward_std']:.4f} | {r['sr_pct']:.2f} | {r['L_success_ms']:.2f} | {r['SLE_train']:.4f} | {r['mean_power_w']:.4f} | {r['mean_bandwidth_mhz']:.3f} | {float(r['joint_sat95'])*100:.2f}% | {r['mean_max_node_share']:.3f} | {r['mean_action_entropy']:.3f} |")
    L += ["", "## Focus delta (Ep5501–6000 minus Ep3501–4000)", ""]
    for aid in ROUTE_B:
        d = detail["delta_focus_5501_6000_minus_3501_4000"][aid]
        L.append(f"- {jc.ALGO_LABEL[aid]}: Reward Δ={d['reward_mean']:.4f}, SR Δ={d['sr_pct']:.2f} pp, L_succ Δ={d['L_success_ms']:.2f} ms, SLE Δ={d['SLE_train']:.4f}, MeanP Δ={d['mean_power_w']:.4f} W, MeanBw Δ={d['mean_bandwidth_mhz']:.3f} MHz, JointSat95 Δ={d['joint_sat95']*100:.2f} pp, MaxNodeShare Δ={d['mean_max_node_share']:.3f}")
    jc.write_text_atomic(jc.REPORTS / "ROUTE_B_CONTINUATION_COMPARISON.md", "\n".join(L) + "\n")
    return {"ok": True, "mode": "routeB", "integrity_pass": integ["all_pass"], "reward_identity_pass": integ["reward_identity_all_pass"],
            "lr_pass": all(a["all_rows_exact_within_1e-12"] for a in lr_detail.values())}

def unified_and_final():
    all_algos = ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]
    rows_u = []
    for aid in all_algos:
        newr = rows_new(aid); oldr = rows_old(aid)
        nm = metric_pack(newr, 3501, 4000); om = metric_pack(oldr, 3501, 4000)
        row = {"algorithm": aid, "Algorithm": jc.ALGO_LABEL[aid], "route": jc.ROUTE[aid], "window": "3501-4000",
               "route_a_or_b": "A_restored_original_hyperparams_4000_ep" if jc.ROUTE[aid] == "A" else "B_continuation_prefix_from_K12A_Ep1-4000",
               "new_k12b_prefix_or_fresh_metrics": {k: nm.get(k) for k in METRICS},
               "old_k12a_metrics": {k: om.get(k) for k in METRICS}}
        for k in METRICS:
            row[f"new_{k}"] = nm.get(k); row[f"old_{k}"] = om.get(k)
            try: row[f"delta_new_minus_old_{k}"] = float(nm[k]) - float(om[k]) if nm.get(k) is not None and om.get(k) is not None else None
            except Exception: row[f"delta_new_minus_old_{k}"] = None
        rows_u.append(row)
    jc.write_csv(jc.DATA / "unified4000_all_six.csv", rows_u, fieldnames=list(rows_u[0].keys()))
    # final actual endpoints
    rows_f = []
    for aid in all_algos:
        rows = rows_new(aid); ep = jc.ENDPOINTS[aid]
        start_w = 5501 if jc.ROUTE[aid] == "B" else 3501
        m = metric_pack(rows, start_w, ep)
        row = {"algorithm": aid, "Algorithm": jc.ALGO_LABEL[aid], "route": jc.ROUTE[aid], "endpoint_episode": ep,
               "new_episodes_budget": jc.NEW_TARGET[aid], "window": f"{start_w}-{ep}",
               "budget_caveat": ("Route B full-state continuation 4000→6000: 2000 new episodes (merged 6000 rows incl. K12-A prefix); not fresh 6000-from-zero" if jc.ROUTE[aid] == "B" else "Route A fresh Ep0→4000: 4000 new episodes"),
               **{k: m.get(k) for k in (["n"] + METRICS + ["termination_reasons", "last_learning_rate", "last_lr_actor", "last_lr_critic", "last_lr_alpha", "last_epsilon", "last_sac_alpha", "last_global_step", "last_updates"])}}
        rows_f.append(row)
    jc.write_csv(jc.DATA / "final_actual_endpoint_metrics.csv", rows_f, fieldnames=list(rows_f[0].keys()))
    jc.write_csv(jc.DATA / "resource_saturation_and_stability.csv", rows_f,
                 fieldnames=["algorithm", "Algorithm", "route", "endpoint_episode", "window", "reward_mean", "reward_std", "sr_pct", "L_success_ms", "L_success_cum_ms", "SLE_train", "mean_power_w", "mean_bandwidth_mhz", "power_sat95", "bandwidth_sat95", "joint_sat95", "mean_max_node_share", "mean_action_entropy"])
    # audits all
    lr_all = {}; lr_rows = []; rew_all = {}; comp_all = {}
    for aid in all_algos:
        route = jc.ROUTE[aid]; epochs = LRB if route == "B" else LR405
        a = lr_audit_for(aid, rows_new(aid), epochs, route); lr_all[aid] = a; lr_rows.extend(a["selected_epochs"])
        rew_all[aid] = reward_identity_for(aid, rows_new(aid), route)
        comp_all[aid] = audit_completeness(aid, route)
    jc.write_csv(jc.DATA / "lr_audit_all_six.csv", lr_rows, fieldnames=list(lr_rows[0].keys()))
    jc.write_json_atomic(jc.AUDIT / "FINAL_LR_SCHEDULE_AUDIT.json", {"time": jc.now_bjt(), "result": lr_all,
        "all_rows_exact": all(a["all_rows_exact_within_1e-12"] for a in lr_all.values())})
    jc.write_json_atomic(jc.AUDIT / "FINAL_REWARD_IDENTITY_AUDIT.json", {"time": jc.now_bjt(), "result": rew_all,
        "all_pass": all(v["pass"] for v in rew_all.values())})
    jc.write_json_atomic(jc.AUDIT / "COMPLETENESS_AND_TASK_SEQUENCE_AUDIT.json", {"time": jc.now_bjt(), "result": comp_all,
        "all_pass": all(v["all_checks_pass"] for v in comp_all.values()),
        "total_merged_rows": sum(v["rows"] for v in comp_all.values()),
        "total_new_episodes": sum(v["rows"] - (4000 if jc.ROUTE[a] == "B" else 0) for a, v in comp_all.items())})
    # summary md
    L = ["# K12-Joint-B — Basic Analysis Summary (All Six Algorithms, Actual Endpoints)", "", f"- Time: {jc.now_bjt()} (Beijing)",
         "- Scope: training-only basic stats; no Dev-300/C1/Val-Seen/Val-Unseen or any closed-loop; no full counterfactual/deterministic diagnostic; no average resource budgets/penalties/heuristics.",
         "- Route A = restored original hyperparameters, fresh Ep0→4000 (4000 new). Route B = full-state continuation K12-A Ep4000→6000 (2000 new; merged 6000 rows incl. preserved prefix).", "",
         "## Unified 4000-episode fair comparison (Ep3501–4000, all six K12-B)", "",
         "| Algorithm | Route | Reward mean | Reward std | SR% | L_succ(ms) | Cum latency succ(ms) | SLE | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows_u:
        L.append(f"| {r['Algorithm']} | {r['route']} | {r['new_reward_mean']:.4f} | {r['new_reward_std']:.4f} | {r['new_sr_pct']:.2f} | {r['new_L_success_ms']:.2f} | {r['new_L_success_cum_ms']:.2f} | {r['new_SLE_train']:.4f} | {r['new_mean_power_w']:.4f} | {r['new_mean_bandwidth_mhz']:.3f} | {r['new_power_sat95']*100:.2f}% | {r['new_bandwidth_sat95']*100:.2f}% | {r['new_joint_sat95']*100:.2f}% | {r['new_mean_max_node_share']:.3f} | {r['new_mean_action_entropy']:.3f} |")
    L += ["", "## Actual endpoints (Route B Ep5501–6000, Route A Ep3501–4000; budget caveat: Route B has 2000 new episodes vs Route A 4000)", "",
          "| Algorithm | Route | Endpoint | Window | Reward mean | Reward std | SR% | L_succ(ms) | SLE | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy |", "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows_f:
        L.append(f"| {r['Algorithm']} | {r['route']} | {r['endpoint_episode']} | {r['window']} | {r['reward_mean']:.4f} | {r['reward_std']:.4f} | {r['sr_pct']:.2f} | {r['L_success_ms']:.2f} | {r['SLE_train']:.4f} | {r['mean_power_w']:.4f} | {r['mean_bandwidth_mhz']:.3f} | {r['power_sat95']*100:.2f}% | {r['bandwidth_sat95']*100:.2f}% | {r['joint_sat95']*100:.2f}% | {r['mean_max_node_share']:.3f} | {r['mean_action_entropy']:.3f} |")
    L += ["", "## Audits", "",
          f"- LR schedule all rows exact within 1e-12: **{all(a['all_rows_exact_within_1e-12'] for a in lr_all.values())}**",
          f"- Reward identity (K10-A) all rows pass: **{all(v['pass'] for v in rew_all.values())}**",
          f"- Completeness/task sequence/prefix/origin all pass: **{all(v['all_checks_pass'] for v in comp_all.values())}**",
          f"- Merged history rows total: {sum(v['rows'] for v in comp_all.values())}; new episodes total: {sum(v['rows'] - (4000 if jc.ROUTE[a] == 'B' else 0) for a, v in comp_all.items())}"]
    jc.write_text_atomic(jc.REPORTS / "ANALYSIS_BASIC_SUMMARY.md", "\n".join(L) + "\n")
    return {"ok": True, "mode": "all", "lr_pass": all(a["all_rows_exact_within_1e-12"] for a in lr_all.values()),
            "reward_identity_pass": all(v["pass"] for v in rew_all.values()),
            "completeness_pass": all(v["all_checks_pass"] for v in comp_all.values()),
            "total_merged_rows": sum(v["rows"] for v in comp_all.values()),
            "total_new_episodes": sum(v["rows"] - (4000 if jc.ROUTE[a] == "B" else 0) for a, v in comp_all.items())}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["routeA", "routeB", "all"], required=True)
    args = ap.parse_args(); jc.ensure_dirs(); jc.DATA.mkdir(exist_ok=True)
    if args.mode == "routeA": res = old_vs_new_routeA()
    elif args.mode == "routeB": res = routeB_windows()
    else: res = unified_and_final()
    print(json.dumps(res, ensure_ascii=False)); return 0
if __name__ == "__main__":
    sys.exit(main())
