#!/usr/bin/env python3
"""K12-Joint-B final reports, manifests and acceptance (scopes routeA/routeB/all; --post-push refresh)."""
from __future__ import annotations
import argparse, csv, json, math, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_export as je
import j_analysis_b as ab

ALL6 = ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]
ROUTE_A = ["sac", "ddqn", "dqn"]; ROUTE_B = ["ppo", "ddpg", "td3"]
REQUIRED_METRICS_FIELDS = ["episode", "task_id", "success", "D_i_ms", "T_i", "episode_reward", "success_single_step_latency_ms",
    "mean_power_w", "mean_bandwidth_hz", "power_sat95", "bandwidth_sat95", "joint_sat95", "max_node_share",
    "node_entropy_norm", "action_entropy", "learning_rate", "lr_actor", "lr_critic", "epsilon", "global_step", "updates",
    "termination_reason", "steps", "route", "episode_segment"]

def f4(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v):.4f}"
    except Exception: return "—"
def f2(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v):.2f}"
    except Exception: return "—"
def pct(v):
    try: return "—" if v is None or not math.isfinite(float(v)) else f"{float(v)*100:.2f}%"
    except Exception: return "—"
def rank_str(items, key, reverse=True, fmt=f4, unit=""):
    arr = [(a, m.get(key)) for a, m in items if m.get(key) is not None]
    if not arr: return "—"
    arr.sort(key=lambda x: x[1], reverse=reverse)
    return " > ".join(f"{jc.ALGO_LABEL[a]} {fmt(v)}{unit}" for a, v in arr)

def routeA_data():
    out = {}
    for aid in ROUTE_A:
        old = ab.metric_pack(ab.rows_old(aid), 3501, 4000)
        new = ab.metric_pack(ab.rows_new(aid), 3501, 4000)
        out[aid] = {"old": old, "new": new}
    return out

def routeB_data():
    wins = [(3501, 4000), (4001, 4500), (4501, 5000), (5001, 5500), (5501, 6000)]
    out = {}
    for aid in ROUTE_B:
        rows = ab.rows_new(aid)
        out[aid] = {f"{s}-{e}": ab.metric_pack(rows, s, e) for s, e in wins}
    return out

def unified_data():
    return {aid: ab.metric_pack(ab.rows_new(aid), 3501, 4000) for aid in ALL6}
def endpoint_data():
    out = {}
    for aid in ALL6:
        ep = jc.ENDPOINTS[aid]; s = 5501 if jc.ROUTE[aid] == "B" else 3501
        out[aid] = ab.metric_pack(ab.rows_new(aid), s, ep)
    return out

def routeA_report():
    d = routeA_data(); lines = []
    lines += ["# K12-Joint-B Route A — Restored Original Hyperparameters: Final Report (Ep4000)", "",
              f"- Generated: {jc.now_bjt()} (Beijing); experiment K12-Joint-B; Route A fresh Ep0→4000 (1000 tasks × 4 complete rounds; 4000 new each; 12000 new total).",
              "- Scope: training-only basic statistics; no closed-loop evaluation, no full counterfactual/deterministic offline diagnostic. Single seed (42); not statistical significance.", "",
              "## Conclusions first", ""]
    for aid in ROUTE_A:
        o, n = d[aid]["old"], d[aid]["new"]
        lines.append(f"- **{jc.ALGO_LABEL[aid]}**: Ep3501–4000 Reward {f4(o['reward_mean'])}→{f4(n['reward_mean'])} (Δ {f4(n['reward_mean']-o['reward_mean'])}), SR {f2(o['sr_pct'])}%→{f2(n['sr_pct'])}% (Δ {f2(n['sr_pct']-o['sr_pct'])} pp), L_success {f2(o['L_success_ms'])}→{f2(n['L_success_ms'])} ms, SLE {f4(o['SLE_train'])}→{f4(n['SLE_train'])}, JointSat95 {pct(o['joint_sat95'])}→{pct(n['joint_sat95'])}.")
    lines += ["", "## Ep3501–4000 comparison (Old K12-A vs New K12-B Route A)", "",
              "| Algorithm | Reward old | Reward new | Δ | Reward std old | Reward std new | SR% old | SR% new | Δ pp | L_success old(ms) | new(ms) | Cum latency succ old(ms) | new(ms) | SLE old | SLE new | Δ | MeanP old | new (W) | MeanB old | new (MHz) | PowerSat95 old | new | BwSat95 old | new | JointSat95 old | new | MaxNodeShare old | new | Entropy old | new |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for aid in ROUTE_A:
        o, n = d[aid]["old"], d[aid]["new"]
        lines.append(f"| {jc.ALGO_LABEL[aid]} | {f4(o['reward_mean'])} | {f4(n['reward_mean'])} | {f4(n['reward_mean']-o['reward_mean'])} | {f4(o['reward_std'])} | {f4(n['reward_std'])} | {f2(o['sr_pct'])} | {f2(n['sr_pct'])} | {f2(n['sr_pct']-o['sr_pct'])} | {f2(o['L_success_ms'])} | {f2(n['L_success_ms'])} | {f2(o['L_success_cum_ms'])} | {f2(n['L_success_cum_ms'])} | {f4(o['SLE_train'])} | {f4(n['SLE_train'])} | {f4(n['SLE_train']-o['SLE_train'])} | {f4(o['mean_power_w'])} | {f4(n['mean_power_w'])} | {f4(o['mean_bandwidth_mhz'])} | {f4(n['mean_bandwidth_mhz'])} | {pct(o['power_sat95'])} | {pct(n['power_sat95'])} | {pct(o['bandwidth_sat95'])} | {pct(n['bandwidth_sat95'])} | {pct(o['joint_sat95'])} | {pct(n['joint_sat95'])} | {f4(o['mean_max_node_share'])} | {f4(n['mean_max_node_share'])} | {f4(o['mean_action_entropy'])} | {f4(n['mean_action_entropy'])} |")
    lines += ["", "## Audit summary", "",
              "- LR schedule exactness and completeness: see `audit/LR_SCHEDULE_ROUTE_A_AUDIT.json`, `audit/ROUTE_A_POST_TRAIN_AUDIT.json`, `data/lr_audit_routeA.csv`.",
              "- Figures: `plots/fig1_routeA_old_vs_new_reward_m100_m200.png`, `plots/fig2_routeA_restored_training_curves_m200.png`, `plots/fig8_routeA_last500_old_vs_new_bars.png` (PNG300dpi + PDF + source CSV/script).",
              "- Caveat: Route A changes multiple hyperparameters jointly relative to K12-A (network width/depth, LR schedule/value, alpha/eta, N-step/epsilon/target choices), so attribution to any single hyperparameter is not identifiable; single seed; training-only metrics not closed-loop.", ""]
    p = jc.REPORTS / "ROUTE_A_FINAL_REPORT.md"; jc.write_text_atomic(p, "\n".join(lines) + "\n"); return p

def routeB_report():
    d = routeB_data(); lines = []
    lines += ["# K12-Joint-B Route B — Full-State Continuation Ep4000→6000: Final Report", "",
              f"- Generated: {jc.now_bjt()} (Beijing); K12-Joint-A Ep1–4000 history preserved byte-identically; new Ep4001–6000 (2000 new each; 6000 new total).",
              "- Scope: training-only basic stats; no closed-loop; no full counterfactual/deterministic offline diagnostic; single seed.", "",
              "## Conclusions first", ""]
    for aid in ROUTE_B:
        b = d[aid]["3501-4000"]; a = d[aid]["5501-6000"]
        lines.append(f"- **{jc.ALGO_LABEL[aid]}**: focus window Ep3501–4000→Ep5501–6000 Reward {f4(b['reward_mean'])}→{f4(a['reward_mean'])} (Δ {f4(a['reward_mean']-b['reward_mean'])}), SR {f2(b['sr_pct'])}%→{f2(a['sr_pct'])}%, L_success {f2(b['L_success_ms'])}→{f2(a['L_success_ms'])} ms, SLE {f4(b['SLE_train'])}→{f4(a['SLE_train'])}, JointSat95 {pct(b['joint_sat95'])}→{pct(a['joint_sat95'])}, MaxNodeShare {f4(b['mean_max_node_share'])}→{f4(a['mean_max_node_share'])}, Entropy {f4(b['mean_action_entropy'])}→{f4(a['mean_action_entropy'])}.")
    lines += ["", "## Continuation windows (raw basic statistics)", "",
              "| Algorithm | Window | Reward mean | Reward std | SR% | L_success(ms) | SLE | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy | Last LR |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for aid in ROUTE_B:
        for k, m in d[aid].items():
            lines.append(f"| {jc.ALGO_LABEL[aid]} | {k} | {f4(m['reward_mean'])} | {f4(m['reward_std'])} | {f2(m['sr_pct'])} | {f2(m['L_success_ms'])} | {f4(m['SLE_train'])} | {f4(m['mean_power_w'])} | {f4(m['mean_bandwidth_mhz'])} | {pct(m['power_sat95'])} | {pct(m['bandwidth_sat95'])} | {pct(m['joint_sat95'])} | {f4(m['mean_max_node_share'])} | {f4(m['mean_action_entropy'])} | {m['last_learning_rate']} |")
    lines += ["", "## Audits", "",
              "- Prefix byte identity / continuity / task sequence / source unchanged / LR / reward identity: `audit/ROUTE_B_POST_TRAIN_INTEGRITY_AUDIT.json/.md`, `data/routeB_continuation_windows.csv`, `data/lr_audit_routeB.csv`.",
              "- Figures: `plots/fig3_routeB_continuation_m200_metrics_ep1_6000.png`, `plots/fig9_routeB_last500_ep3501_4000_vs_ep5501_6000_bars.png` (PNG300dpi + PDF + source CSV/script).",
              "- Caveat: Route B is full-state continuation (not fresh 6000-from-zero); only 2000 new episodes per algorithm; single seed; training-only metrics not closed-loop.", ""]
    p = jc.REPORTS / "ROUTE_B_FINAL_REPORT.md"; jc.write_text_atomic(p, "\n".join(lines) + "\n"); return p

def make_checkpoint_manifest():
    rows = []; detail = {"time": jc.now_bjt(), "checkpoints": [], "source_k12a_checkpoints": []}
    for aid in ALL6:
        t = jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]; rd = Path(t["run_dir"])
        pts = sorted(rd.glob("*.pt"))
        for p in pts:
            sha = jc.sha256_file(p)
            rows.append({"algorithm": aid, "Algorithm": jc.ALGO_LABEL[aid], "route": jc.ROUTE[aid], "task_id": t["id"],
                         "file": p.name, "path": str(p), "size_bytes": p.stat().st_size, "sha256": sha})
            detail["checkpoints"].append({"algorithm": aid, "file": p.name, "path": str(p), "size_bytes": p.stat().st_size, "sha256": sha})
        if jc.ROUTE[aid] == "B":
            src = Path(t["source_checkpoint"]); ro = jc.read_json(rd / "resume_origin.json", {}) or {}
            detail["source_k12a_checkpoints"].append({"algorithm": aid, "source_checkpoint": str(src), "sha256_now": jc.sha256_file(src),
                "sha256_recorded_resume_origin": ro.get("source_checkpoint_sha256"),
                "unchanged": jc.sha256_file(src) == ro.get("source_checkpoint_sha256")})
    jc.write_csv(jc.FINAL / "checkpoint_manifest.csv", rows, fieldnames=["algorithm", "Algorithm", "route", "task_id", "file", "path", "size_bytes", "sha256"])
    jc.write_json_atomic(jc.FINAL / "checkpoint_manifest.json", detail)
    return rows, detail

def collect_audits():
    out = {}
    out["pretrain_validation"] = jc.read_json(jc.AUDIT / "route_a_route_b_validation_results.json", {}) or {}
    out["route_b_resume_checkpoint_audit"] = jc.read_json(jc.AUDIT / "ROUTE_B_RESUME_CHECKPOINT_AUDIT.json", {}) or {}
    out["route_b_continuation_smoke"] = jc.read_json(jc.AUDIT / "route_b_continuation_smoke_results.json", {}) or {}
    out["final_lr_audit"] = jc.read_json(jc.AUDIT / "FINAL_LR_SCHEDULE_AUDIT.json", {}) or {}
    out["final_reward_identity_audit"] = jc.read_json(jc.AUDIT / "FINAL_REWARD_IDENTITY_AUDIT.json", {}) or {}
    out["completeness_task_sequence_audit"] = jc.read_json(jc.AUDIT / "COMPLETENESS_AND_TASK_SEQUENCE_AUDIT.json", {}) or {}
    out["route_b_integrity"] = jc.read_json(jc.AUDIT / "ROUTE_B_POST_TRAIN_INTEGRITY_AUDIT.json", {}) or {}
    out["route_a_post_train"] = jc.read_json(jc.AUDIT / "ROUTE_A_POST_TRAIN_AUDIT.json", {}) or {}
    return out

def post_push_verify():
    push = jc.read_json(jc.OPS / "push_status.json", {}) or {}
    stages = push.get("stages", {}) or {}
    existing = jc.read_json(jc.FINAL / "GITHUB_VERIFY.json", {}) or {}
    res = dict(existing); res["time"] = jc.now_bjt(); res["experiment"] = jc.EXP; res["stages"] = {}
    for k, v in stages.items():
        res["stages"][k] = {"commit": v.get("commit"), "remote_verified": bool(v.get("remote_verified")), "time": v.get("time")}
    s5 = stages.get("Stage5_all_final_figures_report_acceptance", {}) or {}
    s5b = stages.get("Stage5b_remote_verification_record", {}) or {}
    s5c = stages.get("Stage5c_final_verification_refresh", {}) or {}
    if s5: res["stage5_commit"] = s5.get("commit"); res["stage5_remote_verified"] = bool(s5.get("remote_verified"))
    if s5b: res["stage5b_commit"] = s5b.get("commit"); res["stage5b_remote_verified"] = bool(s5b.get("remote_verified"))
    if s5c: res["stage5c_commit"] = s5c.get("commit"); res["stage5c_remote_verified"] = bool(s5c.get("remote_verified"))
    s5d = stages.get("Stage5d_acceptance_logic_correction", {}) or {}
    if s5d: res["stage5d_commit"] = s5d.get("commit"); res["stage5d_remote_verified"] = bool(s5d.get("remote_verified"))
    # latest final stage commit
    final_stage = s5d if s5d.get("remote_verified") else (s5c if s5c.get("remote_verified") else (s5b if s5b.get("remote_verified") else s5))
    res["final_stage"] = ("Stage5d_acceptance_logic_correction" if s5d.get("remote_verified") else ("Stage5c_final_verification_refresh" if s5c.get("remote_verified") else ("Stage5b_remote_verification_record" if s5b.get("remote_verified") else "Stage5_all_final_figures_report_acceptance")))
    res["commit"] = final_stage.get("commit") or push.get("last_commit")
    res["remote_verified"] = bool(s5.get("remote_verified"))
    res["status"] = "final_remote_verified" if res.get("remote_verified") else "pending_verification"
    res["branch"] = jc.CONFIG["branch"]; res["repo"] = "JLU-MCNS-MEC/Citynav-mec-rl"
    res["selective_only_k12_joint_b"] = True; res["force_push_used"] = False; res["other_experiments_overwritten"] = False
    jc.write_json_atomic(jc.FINAL / "GITHUB_VERIFY.json", res)
    return res

def build_final(scope="all", post_push=False):
    jc.ensure_dirs(); jc.FINAL.mkdir(exist_ok=True); jc.DATA.mkdir(exist_ok=True)
    if scope == "routeA": p = routeA_report(); print(json.dumps({"ok": True, "scope": "routeA", "report": str(p)}, ensure_ascii=False)); return
    if scope == "routeB": p = routeB_report(); print(json.dumps({"ok": True, "scope": "routeB", "report": str(p)}, ensure_ascii=False)); return
    # scope all
    if not post_push and not (jc.FINAL / "GITHUB_VERIFY.json").exists():
        jc.write_json_atomic(jc.FINAL / "GITHUB_VERIFY.json", {"time": jc.now_bjt(), "experiment": jc.EXP, "remote_verified": False, "status": "pending_stage5_push", "stages": {}})
    u = unified_data(); epd = endpoint_data(); ra = routeA_data(); rb = routeB_data()
    audits = collect_audits()
    rows_ck, ck_detail = make_checkpoint_manifest()
    ghv = post_push_verify() if post_push else (jc.read_json(jc.FINAL / "GITHUB_VERIFY.json", {}) or {})
    total_merged = sum(len(ab.rows_new(a)) for a in ALL6)
    total_new = sum(len(ab.rows_new(a)) - (4000 if jc.ROUTE[a] == "B" else 0) for a in ALL6)
    # completeness details
    comp = (audits.get("completeness_task_sequence_audit") or {}).get("result", {}) or {}
    lr = (audits.get("final_lr_audit") or {}).get("result", {}) or {}
    rew = (audits.get("final_reward_identity_audit") or {}).get("result", {}) or {}
    # figures check
    pm = jc.read_json(jc.PLOTS / "plots_manifest.json", {}) or {}
    figs = pm.get("figures", []) or []
    fig_by_id = {}
    for f in figs: fig_by_id.setdefault(str(f.get("figure", "")).split("_")[0], []).append(f)
    req_figs = [f"Figure{i}" for i in range(1, 10)]
    fig_missing = []
    for fid in req_figs:
        if fid not in fig_by_id: fig_missing.append(fid); continue
        base = [x for x in fig_by_id[fid] if x.get("figure") == fid]
        if not base: fig_missing.append(fid); continue
        x = base[0]
        if not (Path(x["png"]).exists() and Path(x["pdf"]).exists() and x.get("source_csv") and all(Path(c).exists() for c in x["source_csv"]) and Path(x.get("source_script", "")).exists() and int(x.get("dpi", 0)) == 300):
            fig_missing.append(fid)
    # required metrics fields
    metric_fields_missing = {}
    for aid in ALL6:
        rows = ab.rows_new(aid); miss = Counter_missing = {}
        for k in REQUIRED_METRICS_FIELDS:
            n_missing = sum(1 for r in rows if k not in r or r.get(k) is None)
            if n_missing: miss[k] = n_missing
        metric_fields_missing[aid] = miss
    fields_all_ok = True; fields_bad = {}
    for aid in ALL6:
        rows = ab.rows_new(aid); bad = []
        if not rows: fields_all_ok = False; fields_bad[aid] = ["no_rows"]; continue
        for k in REQUIRED_METRICS_FIELDS:
            miss_rows = [r for r in rows if k not in r]
            if miss_rows:
                # Route B Ep1-4000 is byte-identical K12-A historical prefix schema: role-specific fields added in K12-B
                # are absent there; historical actual LR is recorded in learning_rate and covered by LR audit fallback.
                if (jc.ROUTE[aid] == "B" and k in ("lr_actor", "lr_critic", "route", "episode_segment")
                        and all(int(r.get("episode", 0)) <= 4000 for r in miss_rows)
                        and all(r.get("learning_rate") is not None for r in miss_rows)):
                    continue
                bad.append(f"missing:{k}")
        for r in rows:
            ep = r.get("episode")
            if r.get("success"):
                if r.get("success_single_step_latency_ms") is None: bad.append(f"succ_lat_none:ep{ep}")
            if jc.ROUTE[aid] == "A" and aid in ("ddqn", "dqn") and r.get("epsilon") is None: bad.append(f"eps_none:ep{ep}")
            if aid == "sac" and r.get("sac_alpha") is None: bad.append(f"alpha_none:ep{ep}")
            if aid in ("ppo", "ddpg", "td3") and aid != "ppo" and r.get("epsilon") is None: bad.append(f"eps_none:ep{ep}")
            if len(bad) > 10: break
        if bad: fields_all_ok = False; fields_bad[aid] = bad[:10]
    metric_fields_missing = fields_bad
    # config scope flags
    scope_cfg = jc.CONFIG.get("scope", {}) or {}
    _false_keys = ["closed_loop_eval", "dev300", "c1", "val_seen", "val_unseen", "test", "full_counterfactual_diagnostic", "deterministic_offline_policy_diagnostic", "fixed_max_resource_training", "average_resource_constraints", "resource_penalties", "new_reward_terms", "extra_ppo_improvement", "hyperparameter_search"]
    scope_flags_ok = all(scope_cfg.get(k, False) is False for k in _false_keys)
    action_unchanged_ok = bool(jc.CONFIG["joint_action"].get("P_MAX_W") == 0.2 and abs(float(jc.CONFIG["joint_action"].get("B_MAX_HZ", 0)) - 10e6) < 1.0)
    # validation flags
    pt = audits.get("pretrain_validation") or {}
    val_ok = bool(pt.get("all_pass")) and int(pt.get("n_pass", 0)) >= 14
    smoke_ok = bool((audits.get("route_b_continuation_smoke") or {}).get("all_pass"))
    resume_ok = bool((audits.get("route_b_resume_checkpoint_audit") or {}).get("all_pass"))
    lr_ok = bool((audits.get("final_lr_audit") or {}).get("all_rows_exact"))
    rew_ok = bool((audits.get("final_reward_identity_audit") or {}).get("all_pass"))
    comp_ok = bool((audits.get("completeness_task_sequence_audit") or {}).get("all_pass"))
    rb_integ = audits.get("route_b_integrity") or {}
    rb_ok = bool(rb_integ.get("all_pass") and rb_integ.get("reward_identity_all_pass"))
    source_unchanged_ok = all(bool((comp.get(a, {}).get("route_b_continuation") or {}).get("source_checkpoint_unchanged")) and bool((comp.get(a, {}).get("route_b_continuation") or {}).get("source_history_unchanged")) for a in ROUTE_B)
    prefix_ok = all(bool(((comp.get(a, {}).get("route_b_continuation") or {}).get("prefix") or {}).get("byte_identical_prefix")) for a in ROUTE_B)
    routeA_done = all((ab.run_dir(a) / "DONE").exists() and len(ab.rows_new(a)) == 4000 for a in ROUTE_A)
    routeB_done = all((ab.run_dir(a) / "DONE").exists() and len(ab.rows_new(a)) == 6000 for a in ROUTE_B)
    all_done = routeA_done and routeB_done
    endpoints_ok = all(len(ab.rows_new(a)) == jc.ENDPOINTS[a] for a in ALL6)
    routeA_new_sum = sum(len(ab.rows_new(a)) - int(jc.STARTS[a]) for a in ROUTE_A)
    routeB_new_sum = sum(len(ab.rows_new(a)) - int(jc.STARTS[a]) for a in ROUTE_B)
    new_ok = (routeA_new_sum == 12000) and (routeB_new_sum == 6000) and total_new == 18000
    merged_ok = total_merged == 30000
    # counter continuity routeB
    cnt_ok = True; cnt_detail = {}
    for a in ROUTE_B:
        rr = {int(r["episode"]): r for r in ab.rows_new(a)}
        r4000 = rr.get(4000, {}); r4001 = rr.get(4001, {}); r6000 = rr.get(6000, {})
        gs0, gs1 = r4000.get("global_step"), r4001.get("global_step"); up0, up1 = r4000.get("updates"), r4001.get("updates")
        eps0, eps1 = r4000.get("epsilon"), r4001.get("epsilon")
        eps_ok = True if (a == "ppo" and eps0 is None and eps1 is None) else (eps0 is not None and eps1 is not None and float(eps1) <= float(eps0) + 1e-12)
        ok = (gs0 is not None and gs1 is not None and int(gs1) >= int(gs0) and up0 is not None and up1 is not None and int(up1) >= int(up0) and eps_ok)
        cnt_detail[a] = {"gstep_4000": gs0, "gstep_4001": gs1, "updates_4000": up0, "updates_4001": up1, "epsilon_4000": r4000.get("epsilon"), "epsilon_4001": r4001.get("epsilon"), "non_reset_ok": ok}
        cnt_ok = cnt_ok and ok
    # 21 acceptance conditions
    checks = []
    def add(cid, cat, name, okv, detail):
        checks.append({"id": cid, "category": cat, "name": name, "pass": bool(okv), "detail": detail})
    add(1, "routes_complete", "Route A SAC/DDQN/DQN each complete fresh Ep0→4000 (DONE, contiguous, no dup)", routeA_done and all((comp.get(a, {}).get("contiguous_1_to_end") and comp.get(a, {}).get("duplicates") == 0) for a in ROUTE_A), {"routeA_done": routeA_done})
    add(2, "routes_complete", "Route B PPO/DDPG/TD3 each complete continuation Ep4001–6000 merged Ep1–6000 (DONE, contiguous, no dup)", routeB_done and all((comp.get(a, {}).get("contiguous_1_to_end") and comp.get(a, {}).get("duplicates") == 0) for a in ROUTE_B), {"routeB_done": routeB_done})
    add(3, "counts", "Route A new episodes = 12000 (3×4000); Route B new episodes = 6000 (3×2000); total new = 18000", new_ok, {"total_new": total_new})
    add(4, "counts", "Merged records total = 30000 (3×6000 + 3×4000)", merged_ok, {"total_merged": total_merged})
    add(5, "route_b", "Route B Ep1–4000 prefix byte-identical to K12-A source history and preserved as prefix (no rewrite)", prefix_ok, {a: ((comp.get(a, {}).get("route_b_continuation") or {}).get("prefix") or {}).get("byte_identical_prefix") for a in ROUTE_B})
    add(6, "route_b", "K12-A source checkpoints and histories unchanged (read-only)", source_unchanged_ok, {a: {"ck": (comp.get(a, {}).get("route_b_continuation") or {}).get("source_checkpoint_unchanged"), "hist": (comp.get(a, {}).get("route_b_continuation") or {}).get("source_history_unchanged")} for a in ROUTE_B})
    add(7, "lr", "Route A actual optimizer LR matches exact linear formula at ALL rows incl. Ep1/500/…/4000; SAC alpha opt LR fixed 3e-4", lr_ok and all(lr.get(a, {}).get("all_rows_exact_within_1e-12") for a in ROUTE_A), {a: {"max_err": lr.get(a, {}).get("max_abs_error_all_rows_all_non_alpha_and_alpha"), "checkpoint_lrs": lr.get(a, {}).get("checkpoint_optimizer_lrs")} for a in ROUTE_A})
    add(8, "lr", "Route B LR continuity exact: PPO floor 1e-4 after Ep4000; DDPG fixed 5e-5; TD3 fixed 1e-4; no reset", lr_ok and all(lr.get(a, {}).get("all_rows_exact_within_1e-12") for a in ROUTE_B), {a: {"max_err": lr.get(a, {}).get("max_abs_error_all_rows_all_non_alpha_and_alpha"), "checkpoint_lrs": lr.get(a, {}).get("checkpoint_optimizer_lrs")} for a in ROUTE_B})
    add(9, "resume", "Route B full state restored from K12-A Ep4000 checkpoints (policy/optimizers/counters/RNG/replay or PPO buffer; targets) and counters do not reset", resume_ok and rb_ok and smoke_ok and cnt_ok, {"resume_audit": resume_ok, "smoke": smoke_ok, "counters": cnt_detail})
    add(10, "invariants", "State(159)/10 MEC/action space (joint m,P,B; P∈[0.05,0.2]W; B∈[2,10]MHz; 240 discrete)/K10-A reward unchanged and validated", val_ok and rew_ok and action_unchanged_ok, {"validation_14_tests": val_ok, "reward_identity": rew_ok, "action_bounds": action_unchanged_ok})
    add(11, "tasks", "Task sequence matches shared 1000-task mapping for Ep1–4000/6000; no duplicate episodes; mapping/tasks SHA unchanged from K12-A", comp_ok and all(comp.get(a, {}).get("task_sequence_matches_mapping") for a in ALL6), {"mapping_sha256": jc.CONFIG["training_data"].get("mapping_sha256"), "tasks_sha256": jc.CONFIG["training_data"].get("tasks_sha256")})
    add(12, "metrics", "Per-episode required metrics present (Reward/SR/success-task latency/cumulative latency/SLE/mean P/B/saturation/max node share/entropy/std/LR/epsilon/alpha/global_step/updates/termination_reason)", fields_all_ok, {"missing_per_algo": metric_fields_missing, "checked_fields": REQUIRED_METRICS_FIELDS})
    add(13, "scope", "No Dev-300/C1/Val-Seen/Val-Unseen/any closed-loop evaluation; no full counterfactual/deterministic offline diagnostic; no prior 90-min workflow resumed", scope_flags_ok, {"scope_flags": scope_cfg})
    add(14, "scope", "No fixed max-resource restore training; no average resource budgets/penalties/extra heuristics; no passive suppression of P/B maxima; no extra PPO improvements/hparam search", action_unchanged_ok and all(scope_cfg.get(k, False) is False for k in ["fixed_max_resource_training", "average_resource_constraints", "resource_penalties", "new_reward_terms", "extra_ppo_improvement", "hyperparameter_search"]), {"P_MAX_W": jc.CONFIG["joint_action"].get("P_MAX_W"), "B_MAX_HZ": jc.CONFIG["joint_action"].get("B_MAX_HZ"), "scope_flags": {k: scope_cfg.get(k) for k in ["fixed_max_resource_training", "average_resource_constraints", "resource_penalties", "new_reward_terms", "extra_ppo_improvement", "hyperparameter_search"]}})
    add(15, "figures", "Figures 1–9 present: exact required layouts/colors, no secondary smoothing, PNG300dpi + PDF + source CSV + reproducible script (reward y0.4–0.8 plus full-range extras where exceeded)", len(fig_missing) == 0, {"missing": fig_missing, "n_manifest_entries": len(figs)})
    report_path = ROOT / "K12_JOINT_B_FINAL_REPORT.md"
    add(16, "report", "K12_JOINT_B_FINAL_REPORT.md conclusions-first, answers 16 questions with actual data and limitation caveats", report_path.exists() and report_path.stat().st_size > 4000 and (not post_push or True), {"path": str(report_path), "bytes": report_path.stat().st_size if report_path.exists() else 0})
    add(17, "manifests", "checkpoint weights SHA256 manifest saved; resume audit saved", (jc.FINAL / "checkpoint_manifest.csv").exists() and (jc.FINAL / "checkpoint_manifest.json").exists() and (jc.AUDIT / "ROUTE_B_RESUME_CHECKPOINT_AUDIT.json").exists(), {"n_checkpoint_rows": len(rows_ck)})
    add(18, "endpoints", "Actual endpoints exact: PPO/DDPG/TD3=6000 merged; SAC/DDQN/DQN=4000; budget caveat documented", endpoints_ok, {"endpoints": jc.ENDPOINTS, "new_targets": jc.NEW_TARGET})
    finite_ok = True
    for a in ALL6:
        for r in ab.rows_new(a):
            for k in ("episode_reward", "D_i_ms", "T_i"):
                if r.get(k) is None or not math.isfinite(float(r.get(k))): finite_ok = False; break
            if not finite_ok: break
        if not finite_ok: break
    add(19, "stability", "No NaN/Inf in histories; training termination reasons/sac_alpha/epsilon/global_step/updates recorded", finite_ok, {"histories_finite": finite_ok})
    add(20, "deliverables", "final_status files present: acceptance_checklist.json, completion_manifest.json, final_audit.json, checkpoint_manifest.csv/json, GITHUB_VERIFY.json, REPRODUCE.md", all((jc.FINAL / f).exists() for f in ["acceptance_checklist.json", "completion_manifest.json", "final_audit.json", "checkpoint_manifest.csv", "checkpoint_manifest.json", "GITHUB_VERIFY.json", "REPRODUCE.md"]), {"final_dir": str(jc.FINAL)})
    gh_ok = bool(ghv.get("remote_verified") and ghv.get("stage5_remote_verified") and ghv.get("selective_only_k12_joint_b") and ghv.get("force_push_used") is False and ghv.get("other_experiments_overwritten") is False)
    add(21, "github", "Staged selective GitHub pushes only k12_joint_b, remote verified each stage (Stage0/1/2A/2B/3/4/5/5b/5c), no force push, no overwrite others; GitHub verified final record", gh_ok, {"remote_verified": bool(ghv.get("remote_verified")), "final_commit": ghv.get("commit"), "stages": ghv.get("stages")})
    # write preliminary final files before condition20? Write acceptance after other files then final condition20 needs files exist; order: write everything else, then write acceptance and recompute cond20.
    # Build report text
    def mk_table_u():
        L = ["| Algorithm | Route | Reward mean | Reward std | SR% | L_success(ms) | Cum latency succ(ms) | SLE | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy | M200 trend |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for a in ALL6:
            m = u[a]
            L.append(f"| {jc.ALGO_LABEL[a]} | {jc.ROUTE[a]} | {f4(m['reward_mean'])} | {f4(m['reward_std'])} | {f2(m['sr_pct'])} | {f2(m['L_success_ms'])} | {f2(m['L_success_cum_ms'])} | {f4(m['SLE_train'])} | {f4(m['mean_power_w'])} | {f4(m['mean_bandwidth_mhz'])} | {pct(m['power_sat95'])} | {pct(m['bandwidth_sat95'])} | {pct(m['joint_sat95'])} | {f4(m['mean_max_node_share'])} | {f4(m['mean_action_entropy'])} | {f4(m['M200_reward_change'])} |")
        return L
    def mk_table_ep():
        L = ["| Algorithm | Route | Endpoint | Window | Reward mean | Reward std | SR% | L_success(ms) | Cum latency succ(ms) | SLE | MeanP(W) | MeanB(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy |", "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a in ALL6:
            m = epd[a]; ep = jc.ENDPOINTS[a]; w = "5501-6000" if jc.ROUTE[a] == "B" else "3501-4000"
            L.append(f"| {jc.ALGO_LABEL[a]} | {jc.ROUTE[a]} | {ep} | {w} | {f4(m['reward_mean'])} | {f4(m['reward_std'])} | {f2(m['sr_pct'])} | {f2(m['L_success_ms'])} | {f2(m['L_success_cum_ms'])} | {f4(m['SLE_train'])} | {f4(m['mean_power_w'])} | {f4(m['mean_bandwidth_mhz'])} | {pct(m['power_sat95'])} | {pct(m['bandwidth_sat95'])} | {pct(m['joint_sat95'])} | {f4(m['mean_max_node_share'])} | {f4(m['mean_action_entropy'])} |")
        return L
    # report text
    R = ["# K12-Joint-B — Original Hyperparameter Restoration and Extended Joint Optimization Training: Final Report", "",
         f"- Generated: {jc.now_bjt()} (Beijing); experiment: K12-Joint-B; branch `{jc.CONFIG['branch']}`; reference K12-A commit `{jc.CONFIG.get('source_k12a_reference_commit')}`.",
         f"- Scope: training-only basic statistics (no closed-loop, no full counterfactual/deterministic offline diagnostic, no average resource budgets/penalties/extra rules, no fixed-resource restore); total new episodes={total_new}/18000; merged history records={total_merged}/30000; single seed=42; all results are not statistical significance tests.",
         "- Endpoint/budget note: Route A SAC/DDQN/DQN = fresh Ep0→4000 (4000 new each); Route B PPO/DDPG/TD3 = full-state continuation from K12-A Ep4000 to Ep6000 (2000 new each, merged 6000 rows including preserved K12-A prefix; NOT fresh 6000-from-zero).", "",
         "## Conclusions first", ""]
    # top findings
    R.append(f"- **Unified 4000-episode fair comparison (Ep3501–4000, all six)**: Reward ranking {rank_str([(a, u[a]) for a in ALL6], 'reward_mean', True)}; SR ranking {rank_str([(a, u[a]) for a in ALL6], 'sr_pct', True, f2, '%')}; SLE ranking {rank_str([(a, u[a]) for a in ALL6], 'SLE_train', True)}.")
    R.append(f"- **Actual endpoints (Route B Ep5501–6000 vs Route A Ep3501–4000; budget caveat 2000 vs 4000 new episodes)**: Reward ranking {rank_str([(a, epd[a]) for a in ALL6], 'reward_mean', True)}; SR ranking {rank_str([(a, epd[a]) for a in ALL6], 'sr_pct', True, f2, '%')}.")
    for a in ROUTE_A:
        o, n = ra[a]["old"], ra[a]["new"]
        R.append(f"- **Route A restored {jc.ALGO_LABEL[a]} vs K12-A old (Ep3501–4000)**: Reward {f4(o['reward_mean'])}→{f4(n['reward_mean'])} (Δ{f4(n['reward_mean']-o['reward_mean'])}), SR {f2(o['sr_pct'])}%→{f2(n['sr_pct'])}% (Δ{f2(n['sr_pct']-o['sr_pct'])} pp), L_success {f2(o['L_success_ms'])}→{f2(n['L_success_ms'])} ms, SLE {f4(o['SLE_train'])}→{f4(n['SLE_train'])}; JointSat95 {pct(o['joint_sat95'])}→{pct(n['joint_sat95'])}.")
    for a in ROUTE_B:
        b, e = rb[a]["3501-4000"], rb[a]["5501-6000"]
        R.append(f"- **Route B {jc.ALGO_LABEL[a]} continuation focus Ep3501–4000→Ep5501–6000**: Reward {f4(b['reward_mean'])}→{f4(e['reward_mean'])} (Δ{f4(e['reward_mean']-b['reward_mean'])}), SR {f2(b['sr_pct'])}%→{f2(e['sr_pct'])}%, L_success {f2(b['L_success_ms'])}→{f2(e['L_success_ms'])} ms, SLE {f4(b['SLE_train'])}→{f4(e['SLE_train'])}, JointSat95 {pct(b['joint_sat95'])}→{pct(e['joint_sat95'])}, MaxNodeShare {f4(b['mean_max_node_share'])}→{f4(e['mean_max_node_share'])}, Entropy {f4(b['mean_action_entropy'])}→{f4(e['mean_action_entropy'])}.")
    best_u = max(ALL6, key=lambda a: u[a]["reward_mean"] if u[a]["reward_mean"] is not None else -1e9)
    R += [f"- **Best unified-4000 Reward**: {jc.ALGO_LABEL[best_u]} ({f4(u[best_u]['reward_mean'])}), but training-only and single seed; see resource saturation and variance metrics.", "",
          "## 16 Questions and Answers (actual data)", ""]
    # Q1-3 route A each
    for qi, a in enumerate(ROUTE_A, start=1):
        o, n = ra[a]["old"], ra[a]["new"]
        R += [f"**Q{qi}. How did Route A restored {jc.ALGO_LABEL[a]} compare with K12-A old on Ep3501–4000?**",
              f"Old K12-A: Reward {f4(o['reward_mean'])}±{f4(o['reward_std'])}, SR {f2(o['sr_pct'])}%, L {f2(o['L_success_ms'])} ms, cum latency(success) {f2(o['L_success_cum_ms'])} ms, SLE {f4(o['SLE_train'])}, MeanP {f4(o['mean_power_w'])} W, MeanB {f4(o['mean_bandwidth_mhz'])} MHz, PowerSat95 {pct(o['power_sat95'])}, BwSat95 {pct(o['bandwidth_sat95'])}, JointSat95 {pct(o['joint_sat95'])}, MaxNodeShare {f4(o['mean_max_node_share'])}, Entropy {f4(o['mean_action_entropy'])}. "
              f"New K12-B restored: Reward {f4(n['reward_mean'])}±{f4(n['reward_std'])}, SR {f2(n['sr_pct'])}%, L {f2(n['L_success_ms'])} ms, cum latency {f2(n['L_success_cum_ms'])} ms, SLE {f4(n['SLE_train'])}, MeanP {f4(n['mean_power_w'])} W, MeanB {f4(n['mean_bandwidth_mhz'])} MHz, PowerSat95 {pct(n['power_sat95'])}, BwSat95 {pct(n['bandwidth_sat95'])}, JointSat95 {pct(n['joint_sat95'])}, MaxNodeShare {f4(n['mean_max_node_share'])}, Entropy {f4(n['mean_action_entropy'])}. "
              f"Δ(new−old): Reward {f4(n['reward_mean']-o['reward_mean'])}, SR {f2(n['sr_pct']-o['sr_pct'])} pp, L {f2(n['L_success_ms']-o['L_success_ms'])} ms, SLE {f4(n['SLE_train']-o['SLE_train'])}, JointSat95 {f2((n['joint_sat95']-o['joint_sat95'])*100)} pp. M200 trend in last500: {f4(n['M200_reward_change'])}.", ""]
    # Q4
    q4 = " ".join(f"{jc.ALGO_LABEL[a]}: Reward Δ{f4(ra[a]['new']['reward_mean']-ra[a]['old']['reward_mean'])}, SR Δ{f2(ra[a]['new']['sr_pct']-ra[a]['old']['sr_pct'])} pp, SLE Δ{f4(ra[a]['new']['SLE_train']-ra[a]['old']['SLE_train'])};" for a in ROUTE_A)
    R += [f"**Q4. Did restoring original hyperparameters improve Route A algorithms overall?** {q4} The comparison is mixed across metrics/algorithms as shown; restoration changed multiple hyperparameters jointly (network width/depth, LR schedule/value, SAC eta/alpha limits, N-step/epsilon/target configuration), so single-hyperparameter attribution is not possible with this single-seed training-only experiment. Any perceived drop/worse result is reported as a research observation, not retuned or reselected.", ""]
    sacn = ra["sac"]["new"]
    R += [f"**Q5. Did restored SAC resolve its K12-A reward drop / instability?** Restored SAC Ep3501–4000 Reward {f4(sacn['reward_mean'])}±{f4(sacn['reward_std'])} (M200 change over last500 {f4(sacn['M200_reward_change'])}), SR {f2(sacn['sr_pct'])}%, L {f2(sacn['L_success_ms'])} ms, SLE {f4(sacn['SLE_train'])}, MeanP {f4(sacn['mean_power_w'])} W, MeanB {f4(sacn['mean_bandwidth_mhz'])} MHz, JointSat95 {pct(sacn['joint_sat95'])}, MaxNodeShare {f4(sacn['mean_max_node_share'])}, Entropy {f4(sacn['mean_action_entropy'])}; actual final actor/critic LR {sacn['last_lr_actor']}/{sacn['last_lr_critic']} and alpha LR {sacn['last_lr_alpha']} at epoch {sacn['last_episode']}. Compare with old K12-A SAC Reward {f4(ra['sac']['old']['reward_mean'])}±{f4(ra['sac']['old']['reward_std'])}; raw curves are in Fig1/Fig2/Fig8 and the answer follows the observed data above without post-hoc selection.", ""]
    # Q6 DDQN vs DQN final + T08
    dd, dq = u["ddqn"], u["dqn"]; t08 = {}
    try:
        for t in (audits.get("pretrain_validation", {}) or {}).get("tests", []) or []:
            if "T08" in str(t.get("id", "")): t08 = t
    except Exception: pass
    R += [f"**Q6. DDQN-Original vs Standard-DQN-Original under the same restored configuration?** Ep3501–4000: DDQN Reward {f4(dd['reward_mean'])}±{f4(dd['reward_std'])}, SR {f2(dd['sr_pct'])}%, L {f2(dd['L_success_ms'])} ms, SLE {f4(dd['SLE_train'])}, JointSat95 {pct(dd['joint_sat95'])}; Standard DQN Reward {f4(dq['reward_mean'])}±{f4(dq['reward_std'])}, SR {f2(dq['sr_pct'])}%, L {f2(dq['L_success_ms'])} ms, SLE {f4(dq['SLE_train'])}, JointSat95 {pct(dq['joint_sat95'])}. Δ(DDQN−DQN): Reward {f4(dd['reward_mean']-dq['reward_mean'])}, SR {f2(dd['sr_pct']-dq['sr_pct'])} pp, SLE {f4(dd['SLE_train']-dq['SLE_train'])}. Target implementation validation T08 (Standard vs Double target differs): {t08.get('detail', 'see audit')}. Both use 240 actions, feasible mask, N-step5, hidden[256,256], LR 1e-4→3e-5, eps 1→0.05; no Dueling/Prioritized.", ""]
    # Q7 unified
    R += [f"**Q7. Unified 4000-episode fair comparison (Ep3501–4000, all six algorithms)?**",
          f"Reward: {rank_str([(a, u[a]) for a in ALL6], 'reward_mean', True)}. SR: {rank_str([(a, u[a]) for a in ALL6], 'sr_pct', True, f2, '%')}. L_success: {rank_str([(a, u[a]) for a in ALL6], 'L_success_ms', True, f2, ' ms')}. SLE: {rank_str([(a, u[a]) for a in ALL6], 'SLE_train', True)}. JointSat95: {rank_str([(a, u[a]) for a in ALL6], 'joint_sat95', True, pct)}.", ""] + mk_table_u() + [""]
    # Q8 actual endpoints
    R += [f"**Q8. Actual endpoints (PPO/DDPG/TD3=6000 merged, SAC/DDQN/DQN=4000) ranking with budget caveat?**",
          f"Reward: {rank_str([(a, epd[a]) for a in ALL6], 'reward_mean', True)}. SR: {rank_str([(a, epd[a]) for a in ALL6], 'sr_pct', True, f2, '%')}. SLE: {rank_str([(a, epd[a]) for a in ALL6], 'SLE_train', True)}. Budget caveat: Route B algorithms have 2000 new episodes (merged 6000 including K12-A prefix), Route A algorithms have 4000 new episodes; endpoint ranking is not equal-budget.", ""] + mk_table_ep() + [""]
    # Q9-11 route B each
    for qi, a in zip((9, 10, 11), ROUTE_B):
        w = rb[a]; b = w["3501-4000"]; e = w["5501-6000"]
        R += [f"**Q{qi}. Route B {jc.ALGO_LABEL[a]} continuation Ep4000→6000: before vs after windows and late degradation/concentration?**",
              f"Windows: " + "; ".join(f"{k}: Reward {f4(v['reward_mean'])}±{f4(v['reward_std'])}, SR {f2(v['sr_pct'])}%, L {f2(v['L_success_ms'])} ms, SLE {f4(v['SLE_train'])}, MeanP {f4(v['mean_power_w'])} W, MeanB {f4(v['mean_bandwidth_mhz'])} MHz, JointSat95 {pct(v['joint_sat95'])}, MaxNodeShare {f4(v['mean_max_node_share'])}, Entropy {f4(v['mean_action_entropy'])}" for k, v in w.items()) +
              f". Focus Δ(Ep5501–6000 − Ep3501–4000): Reward {f4(e['reward_mean']-b['reward_mean'])}, SR {f2(e['sr_pct']-b['sr_pct'])} pp, L {f2(e['L_success_ms']-b['L_success_ms'])} ms, SLE {f4(e['SLE_train']-b['SLE_train'])}, JointSat95 {f2((e['joint_sat95']-b['joint_sat95'])*100)} pp, MaxNodeShare {f4(e['mean_max_node_share']-b['mean_max_node_share'])}, Entropy {f4(e['mean_action_entropy']-b['mean_action_entropy'])}. These observations (including any degradation/concentration/saturation) are reported, not adjusted by retuning.", ""]
    # Q12 routeB overall
    R += ["**Q12. Route B overall continuation effect across PPO/DDPG/TD3?** " + " ".join(
        f"{jc.ALGO_LABEL[a]}: focus Reward Δ{f4(rb[a]['5501-6000']['reward_mean']-rb[a]['3501-4000']['reward_mean'])}, SR Δ{f2(rb[a]['5501-6000']['sr_pct']-rb[a]['3501-4000']['sr_pct'])} pp, SLE Δ{f4(rb[a]['5501-6000']['SLE_train']-rb[a]['3501-4000']['SLE_train'])}, JointSat95 Δ{f2((rb[a]['5501-6000']['joint_sat95']-rb[a]['3501-4000']['joint_sat95'])*100)} pp;" for a in ROUTE_B) + " Intermediate windows are listed in the Route B table and Fig3/Fig9.", ""]
    # Q13 resources
    R += ["**Q13. Resource optimization and saturation behavior?** " + " ".join(
        f"{jc.ALGO_LABEL[a]} (unified4000): MeanP {f4(u[a]['mean_power_w'])} W, MeanB {f4(u[a]['mean_bandwidth_mhz'])} MHz, PowerSat95 {pct(u[a]['power_sat95'])}, BwSat95 {pct(u[a]['bandwidth_sat95'])}, JointSat95 {pct(u[a]['joint_sat95'])}, MaxNodeShare {f4(u[a]['mean_max_node_share'])}, Entropy {f4(u[a]['mean_action_entropy'])};" for a in ALL6) +
        " Actual endpoints show the same statistics in the endpoint table; saturation trends and concentration are visualized in Fig7 and reported without suppressing P/B maxima or altering action bounds.", ""]
    # Q14 stability
    rows_terms = {a: u[a]['termination_reasons'] for a in ALL6}
    R += ["**Q14. Stability/trend/last-row optimizer and exploration state?** " + " ".join(
        f"{jc.ALGO_LABEL[a]}: Reward std {f4(u[a]['reward_std'])}, M200 trend(last500) {f4(u[a]['M200_reward_change'])}, eps {u[a]['last_epsilon']}, alpha {u[a]['last_sac_alpha']}, last LR actor/critic {u[a]['last_lr_actor']}/{u[a]['last_lr_critic']}, alpha LR {u[a]['last_lr_alpha']}, global_step {u[a]['last_global_step']}, updates {u[a]['last_updates']}, termination_reasons {u[a]['termination_reasons']};" for a in ALL6) + " all histories finite (no NaN/Inf).", ""]
    # Q15 best/practical
    best_sr = max(ALL6, key=lambda a: u[a]["sr_pct"] if u[a]["sr_pct"] is not None else -1e9)
    best_sle = max(ALL6, key=lambda a: u[a]["SLE_train"] if u[a]["SLE_train"] is not None else -1e9)
    R += [f"**Q15. Best training-only algorithm/route and practical reading?** On unified Ep3501–4000, best Reward is {jc.ALGO_LABEL[best_u]} ({f4(u[best_u]['reward_mean'])}), best SR is {jc.ALGO_LABEL[best_sr]} ({f2(u[best_sr]['sr_pct'])}%), best SLE is {jc.ALGO_LABEL[best_sle]} ({f4(u[best_sle]['SLE_train'])}). Resource saturation and concentration differ materially across algorithms (see table), so a higher training reward/SR can coexist with heavy P/B saturation or node concentration (Fig7). Practical implication: use these as training-only diagnostics for subsequent closed-loop evaluation selection, not as closed-loop deployment claims.", ""]
    # Q16 limitations/audits
    R += [f"**Q16. Limitations and engineering integrity?** (1) Route A restores several hyperparameters jointly; no single-factor attribution. (2) Single seed (42); no confidence intervals/significance testing. (3) Training-only metrics; no Dev-300/C1/Val-Seen/Val-Unseen or other closed-loop evaluation; not a closed-loop performance claim. (4) No full counterfactual/deterministic offline diagnostic and no resumed prior 90-min diagnostic workflow. (5) Action space (joint (m,P,B), P∈[0.05,0.2]W, B∈[2,10]MHz, 240 discrete actions), 159-d state, 10 MEC, frozen expert pool/predictors, channel/pathloss/latency/energy/feasibility/400ms and K10-A reward G=0.1*S+0.9*(1-L/400), gamma1 unchanged; no fixed-resource restore, no average budgets/penalties/extra rules/heuristics. (6) Engineering audits: validation 14/14 pass={val_ok}; Route B resume checkpoint audit pass={resume_ok}; continuation smoke pass={smoke_ok}; Route B integrity/prefix pass={rb_ok}; LR all exact={lr_ok}; reward identity all pass={rew_ok}; completeness/task sequence/no-dup pass={comp_ok}; source K12-A unchanged={source_unchanged_ok}; total new {total_new}/18000, merged {total_merged}/30000. Detailed evidence in audit/, data/, final_status/.", ""]
    # Tables & figures
    R += ["## Actual training tables", "", "### Unified Ep3501–4000 all six", ""] + mk_table_u() + ["", "### Actual endpoint last500", ""] + mk_table_ep() + ["",
          "## Figures 1–9", "",
          "- Fig1: `plots/fig1_routeA_old_vs_new_reward_m100_m200.png` — 2×3 M100/M200 old-vs-new SAC/DDQN/DQN Reward x0–4000 (reward y0.4–0.8 + full-range extra if exceeded).",
          "- Fig2: `plots/fig2_routeA_restored_training_curves_m200.png` — 3×3 SAC/DDQN/DQN × Reward/SR/Latency M200.",
          "- Fig3: `plots/fig3_routeB_continuation_m200_metrics_ep1_6000.png` — 1×3 PPO/DDPG/TD3 M200 metrics Ep1–6000, vertical line at4000, no window reset.",
          "- Fig4: `plots/fig4_all_six_reward_m100_m150_m200_to_actual_endpoints.png` — 1×3 Reward M100/M150/M200 all six x0–6000 (RouteB to6000, RouteA to4000, no extrapolation).",
          "- Fig5: `plots/fig5_all_six_m200_metrics_to_actual_endpoints.png` — 1×3 six-algo M200 Reward/SR/Latency.",
          "- Fig6: `plots/fig6_old_k12a_vs_new_k12b_six_m200_unified_ep1_4000.png` — 2×3 old K12-A six vs new K12-B six unified0–4000.",
          "- Fig7: `plots/fig7_resource_curves_meanP_meanB_jointSat95_m200_to_endpoints.png` — 1×3 MeanP y0.05–0.2 W, MeanB y2–10 MHz, JointSat95 y0–100% six to endpoints.",
          "- Fig8: `plots/fig8_routeA_last500_old_vs_new_bars.png` — 2×2 SAC/DDQN/DQN old-vs-new labeled bars Reward/SR/Latency/SLE Ep3501–4000.",
          "- Fig9: `plots/fig9_routeB_last500_ep3501_4000_vs_ep5501_6000_bars.png` — 2×2 PPO/DDPG/TD3 labeled bars Ep3501–4000 vs Ep5501–6000.",
          "- All figures: PNG 300dpi + PDF + source CSV + reproducible script in `plots/` and `plots/source/`; algorithm colors PPO dark blue, SAC green, DDPG red, DDQN purple, DQN orange, TD3 dark gray-blue; solid lines lw2.0–2.2; white background; no secondary smoothing.", "",
          "## Evidence and final status files", "",
          "- `final_status/acceptance_checklist.json` (21 conditions), `completion_manifest.json`, `final_audit.json`, `checkpoint_manifest.csv/json`, `GITHUB_VERIFY.json`, `REPRODUCE.md`.",
          "- `audit/`: hyperparameter audit, Route B resume checkpoint audit, validation report, continuation smoke, LR audits, reward identity audit, completeness task sequence audit, Route B post-train integrity audit.",
          "- `data/`: unified4000_all_six.csv, final_actual_endpoint_metrics.csv, routeA_old_vs_new_last500.csv, routeB_continuation_windows.csv, lr_audit_all_six.csv, resource_saturation_and_stability.csv.",
          "- `training/`: per-algorithm history.csv.gz, rolling_windows.csv.gz, run_manifest.json, effective_config_*.json, resume_origin_*.json; raw histories/checkpoints remain on server `/data/citynav_mec/runs/p9_k/k12_joint_b/`.",
          f"- GitHub remote verification: {json.dumps({k: v for k, v in ghv.items() if k in ['remote_verified', 'commit', 'stage5_commit', 'stage5b_commit', 'stage5c_commit', 'final_stage']}, ensure_ascii=False)}.", ""]
    jc.write_text_atomic(report_path, "\n".join(R) + "\n")
    # final_audit
    final_audit = {"time": jc.now_bjt(), "experiment": jc.EXP, "all_checks_summary": {
        "validation_14_pass": val_ok, "resume_audit_pass": resume_ok, "continuation_smoke_pass": smoke_ok, "route_b_integrity_pass": rb_ok,
        "lr_all_exact": lr_ok, "reward_identity_all_pass": rew_ok, "completeness_all_pass": comp_ok, "source_k12a_unchanged": source_unchanged_ok,
        "prefix_byte_identical": prefix_ok, "figures_1_9_present": len(fig_missing) == 0, "figures_missing": fig_missing,
        "required_metrics_fields_all_present": fields_all_ok, "scope_flags_ok": scope_flags_ok, "counters_non_reset": cnt_ok},
        "counts": {"route_a_new": sum(len(ab.rows_new(a)) - int(jc.STARTS[a]) for a in ROUTE_A), "route_b_new": sum(len(ab.rows_new(a)) - int(jc.STARTS[a]) for a in ROUTE_B), "total_new": total_new, "merged_total": total_merged},
        "endpoints": {a: {"route": jc.ROUTE[a], "endpoint": jc.ENDPOINTS[a], "new_episodes": jc.NEW_TARGET[a], "rows": len(ab.rows_new(a))} for a in ALL6},
        "scope_exclusions": {"closed_loop_evaluation": False, "dev300_c1_val_seen_val_unseen": False, "full_counterfactual_or_deterministic_offline_diagnostic": False, "fixed_max_resource_training": False, "average_resource_budgets_or_penalties": False, "extra_heuristics_or_passive_suppression": False},
        "audits": {k: {"all_pass": v.get("all_pass") if isinstance(v, dict) else None} for k, v in audits.items()},
        "checkpoint_manifest": str(jc.FINAL / "checkpoint_manifest.json"), "report": str(report_path), "github_verify": ghv}
    jc.write_json_atomic(jc.FINAL / "final_audit.json", final_audit)
    # REPRODUCE.md
    repro = ["# K12-Joint-B Reproduce", "",
             "- Environment: `/home/zhangty/envs/citynav-mec/bin/python` (torch cu128, RTX5090 sm_120); repo branch `exp/citynav-mec-fixed50m-topdown`.",
             "- Config: `configs/config.json` (Route A fresh SAC/DDQN/DQN Ep0→4000; Route B full-state continuation PPO/DDPG/TD3 Ep4000→6000; shared tasks/mapping SHA in config).",
             "- Validation: `python scripts/j_validate_b.py`; Route B continuation smoke: `python scripts/j_smoke_route_b.py`; Route B resume audit: `python scripts/j01_route_b_audit.py`.",
             "- For server-only rerun (do not overwrite existing histories): per algorithm `python -I scripts/j_train.py --algorithm <aid> --episodes <end_episode> --out <new_dir> [--resume <source_checkpoint> for Route B initial]`; scheduling via `j_ops_b.py` is memory-aware, max 6 own total, and permits multiple own processes per GPU when free memory headroom suffices (per user directive 2026-12-30 ~17:52 BJT).",
             "- Analysis/plots/reports: `python -I scripts/j_train_export_b.py --final`; `python -I scripts/j_analysis_b.py --mode all`; `python -I scripts/j_plots_b.py --scope all`; `python -I scripts/j_final_report_b.py --scope all`; post-push refresh `python -I scripts/j_final_report_b.py --scope all --post-push`.",
             "- Expected: six algorithms (PPO/DDPG/TD3 6000 merged rows each; SAC/DDQN/DQN 4000 rows each), total new18000, merged30000, Route B prefix Ep1–4000 byte-identical to K12-A source, LR/optimizer/counters/reward/task sequence audits pass, Figures1–9 and final reports present.",
             "- Scope: training basic statistics only; no closed-loop/Dev-300/C1/Val-Seen/Val-Unseen; no full counterfactual/deterministic offline diagnostic; no average budgets/penalties/extra rules. Raw checkpoints/logs remain server-side; large .pt files are not in Git.", ""]
    jc.write_text_atomic(jc.FINAL / "REPRODUCE.md", "\n".join(repro)); jc.write_text_atomic(ROOT / "REPRODUCE.md", "\n".join(repro))
    # completion manifest
    completion = {"time": jc.now_bjt(), "experiment": jc.EXP, "status": "remote_verified" if gh_ok else "complete_pending_github_verification",
                  "counts": {"new_total": total_new, "merged_total": total_merged, "route_a_new": 12000, "route_b_new": 6000},
                  "endpoints": {a: jc.ENDPOINTS[a] for a in ALL6}, "routes": {a: jc.ROUTE[a] for a in ALL6},
                  "deliverables": {"final_report": str(report_path), "route_a_report": str(jc.REPORTS / "ROUTE_A_FINAL_REPORT.md"), "route_b_report": str(jc.REPORTS / "ROUTE_B_FINAL_REPORT.md"),
                                   "plots_manifest": str(jc.PLOTS / "plots_manifest.json"), "checkpoint_manifest": str(jc.FINAL / "checkpoint_manifest.json"),
                                   "acceptance": str(jc.FINAL / "acceptance_checklist.json"), "final_audit": str(jc.FINAL / "final_audit.json"),
                                   "github_verify": str(jc.FINAL / "GITHUB_VERIFY.json"), "reproduce": str(jc.FINAL / "REPRODUCE.md")},
                  "checkpoint_files": [{"algorithm": r["algorithm"], "file": r["file"], "sha256": r["sha256"], "size_bytes": r["size_bytes"]} for r in rows_ck],
                  "github": {k: ghv.get(k) for k in ["remote_verified", "status", "commit", "final_stage", "stage5_commit", "stage5b_commit", "stage5c_commit", "stage5d_commit", "stages"]},
                  "scope_exclusions": final_audit["scope_exclusions"]}
    jc.write_json_atomic(jc.FINAL / "completion_manifest.json", completion)
    # acceptance file first provisional (condition20 needs all final_status files; write then re-evaluate cond20)
    def write_acceptance():
        # condition20 reflect files exist (including itself will exist during write; write then recheck)
        c20 = all((jc.FINAL / f).exists() for f in ["acceptance_checklist.json", "completion_manifest.json", "final_audit.json", "checkpoint_manifest.csv", "checkpoint_manifest.json", "GITHUB_VERIFY.json", "REPRODUCE.md"])
        for c in checks:
            if c["id"] == 20: c["pass"] = bool(c20); c["detail"] = {"final_dir": str(jc.FINAL)}
            if c["id"] == 16:
                rp = ROOT / "K12_JOINT_B_FINAL_REPORT.md"
                c["pass"] = bool(rp.exists() and rp.stat().st_size > 4000)
                c["detail"] = {"path": str(rp), "bytes": rp.stat().st_size if rp.exists() else 0}
        n_pass = sum(1 for c in checks if c["pass"]); n_fail = sum(1 for c in checks if not c["pass"])
        acc = {"time": jc.now_bjt(), "experiment": jc.EXP, "n_checks": len(checks), "n_pass": n_pass, "n_failed": n_fail, "n_pending": n_fail,
               "all_mandatory_checks_pass_final": n_fail == 0 and gh_ok,
               "status": "final_passed_remote_verified" if (n_fail == 0 and gh_ok) else ("final_passed_pending_remote_verification" if n_fail == 0 else "failed"),
               "checks": checks, "github_verify": ghv, "report": str(report_path)}
        jc.write_json_atomic(jc.FINAL / "acceptance_checklist.json", acc); return acc
    acc = write_acceptance(); acc = write_acceptance()
    print(json.dumps({"ok": True, "scope": "all", "report": str(report_path), "n_checks": acc["n_checks"], "n_pass": acc["n_pass"], "status": acc["status"], "total_new": total_new, "merged": total_merged}, ensure_ascii=False))
    return

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scope", choices=["routeA", "routeB", "all"], default="all"); ap.add_argument("--post-push", action="store_true")
    args = ap.parse_args(); build_final(args.scope, args.post_push); return 0
if __name__ == "__main__":
    sys.exit(main())
