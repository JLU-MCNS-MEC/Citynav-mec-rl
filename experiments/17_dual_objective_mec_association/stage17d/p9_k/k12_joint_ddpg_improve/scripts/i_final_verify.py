#!/usr/bin/env python3
"""Final acceptance checklist for K12-Joint-DDPG-Improve (completion conditions + 17 report items + remote verify + cleanup)."""
from __future__ import annotations
import csv, gzip, json, math, struct, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import j_common as jc


def R(p, d=None): return jc.read_json(p, d) or d


def f(v, n=6, dash="—"):
    try: return dash if v is None else f"{float(v):.{n}f}"
    except Exception: return dash


def png_dpi(path):
    try:
        with open(path, "rb") as fh:
            sig = fh.read(8)
            if sig != b"\x89PNG\r\n\x1a\n": return None
            while True:
                hdr = fh.read(8)
                if len(hdr) < 8: return None
                ln, typ = struct.unpack(">I4s", hdr)
                data = fh.read(ln); fh.read(4)
                if typ == b"pHYs":
                    x, y, unit = struct.unpack(">IIB", data)
                    if unit == 1: return x * 0.0254, y * 0.0254
                    return None
                if typ == b"IEND": return None
    except Exception: return None


def main():
    jc.ensure_dirs(); checks = []
    def add(name, ok, detail): checks.append({"item": name, "pass": bool(ok), "detail": detail})
    U = R(jc.TRAINING / "unified_summary.json", {}) or {}
    audit = R(jc.AUDIT / "audit_summary.json", {}) or {}
    src = R(jc.AUDIT / "source_equivalence.json", {}) or {}
    smoke = R(jc.AUDIT / "smoke_test.json", {}) or {}
    h2ref = R(jc.AUDIT / "h2_reference_check.json", {}) or {}
    impl = R(jc.AUDIT / "implementation_audit.json", {}) or {}
    expmap = R(jc.AUDIT / "expert_mapping.json", {}) or {}
    plots = R(jc.PLOTS / "figures_manifest.json", {}) or {}
    ghv = R(jc.FINAL / "GITHUB_VERIFY.json", {}) or {}
    push = R(jc.OPS / "push_status.json", {}) or R(jc.ROOT / "logs/git_push_status.json", {}) or {}
    cleanup = R(jc.FINAL / "SERVICE_CLEANUP_RECORD.json", {}) or {}
    ops = R(jc.OPS / "ops_state.json", {}) or {}
    l5 = U.get("last500", {}); l10 = U.get("last1000", {})
    stab = {r["group"]: r for r in jc.load_csv(jc.TRAINING / "stability_all_groups.csv")} if (jc.TRAINING / "stability_all_groups.csv").exists() else {}
    conv_rows = jc.load_csv(jc.TRAINING / "convergence_all_groups.csv") if (jc.TRAINING / "convergence_all_groups.csv").exists() else []
    eff = {r["group"]: r for r in jc.load_csv(jc.TRAINING / "efficiency_cost_all_groups.csv")} if (jc.TRAINING / "efficiency_cost_all_groups.csv").exists() else {}
    re_all = jc.load_csv(jc.TRAINING / "resource_energy_all_groups.csv") if (jc.TRAINING / "resource_energy_all_groups.csv").exists() else []
    cw = R(jc.TRAINING / "c_diagnostics_windows.json", {}).get("windows", []) if isinstance(R(jc.TRAINING / "c_diagnostics_windows.json", {}), dict) else []
    dwj = R(jc.TRAINING / "d_gradient_diagnostics_windows.json", {}) or {}
    dw = dwj.get("windows", []) if isinstance(dwj, dict) else []
    infer = U.get("inference", {}) or {}

    # 1 config & source audit
    add("Stage0配置审计、源码等价性与18项冒烟全部通过", bool(audit.get("ok") and audit.get("config_equal_except_intended") and src.get("j_action_j_env_byte_identical_to_H2", {}).get("j_action.py", {}).get("byte_identical") and src.get("j_action_j_env_byte_identical_to_H2", {}).get("j_env.py", {}).get("byte_identical") and src.get("decompose_k10a_step_ast_identical_to_K12E_DDPG_B") and src.get("dual_critic_ast_identical_to_K12E_DDPG_B") and src.get("joint_actor_critic_ast_identical_to_H2") and src.get("expert_shared_critic_defined") and smoke.get("n_pass") == 18 and smoke.get("n_total") == 18 and smoke.get("all_passed") and (jc.AUDIT / "AUDIT_AND_DESIGN.md").exists()),
        {"audit_ok": audit.get("ok"), "config_equal": audit.get("config_equal_except_intended"), "source": {k: src.get(k) for k in ("decompose_k10a_step_ast_identical_to_K12E_DDPG_B", "dual_critic_ast_identical_to_K12E_DDPG_B", "joint_actor_critic_ast_identical_to_H2", "expert_shared_critic_defined")}, "smoke": f"{smoke.get('n_pass')}/{smoke.get('n_total')}"})
    # 2 task mapping
    add("训练任务/episode映射与H2一致（1000任务×6，SHA校验）", bool(expmap.get("all_maps_match") and expmap.get("n_maps") == 24 and jc.CONFIG.get("training_data", {}).get("tasks_sha256") == "651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af" and jc.CONFIG.get("training_data", {}).get("mapping_sha256") == "b514e4ed7f2a091d524e1fef008b789e7c50f68aff73d81147e77f5cddabd642"),
        {"node_expert_indices": expmap.get("node_expert_indices"), "n_maps": expmap.get("n_maps"), "tasks_sha": jc.CONFIG.get("training_data", {}).get("tasks_sha256"), "mapping_sha": jc.CONFIG.get("training_data", {}).get("mapping_sha256")})
    # 3 H2 reference read-only unchanged
    h2hist = Path(jc.CONFIG["h2_reference"]["history"]); h2sha = jc.sha256_file(h2hist) if h2hist.exists() else None
    add("H2只读复用且未被重训/修改（SHA与Stage0审计一致，6000行）", bool(h2ref.get("all_passed") and h2sha == h2ref.get("history_sha256") and h2hist.exists() and len(jc.load_history(h2hist)) == 6000 and "h2" not in (jc.CONFIG.get("algorithms", {}) or {}) and "h2" not in (ops.get("jobs", {}) or {}) and sorted((ops.get("jobs") or {}).keys()) == ["ddpg_c", "ddpg_d"]),
        {"history": str(h2hist), "sha256_now": h2sha, "matches_audit": h2sha == h2ref.get("history_sha256"), "rows": 6000, "ops_jobs": sorted((ops.get("jobs") or {}).keys())})
    # 4 C/D 6000 each fresh, contiguous, no duplicates
    group_ok = {}; total = 0
    for g in jc.GROUPS:
        hp = jc.history_path(g); rd = jc.run_dir(g); rows = jc.load_history(hp) if hp.exists() else []
        eps = [int(r.get("episode", 0)) for r in rows]
        fo = R(rd / "fresh_origin.json", {}) or {}
        effc = R(rd / "effective_config.json", {}) or {}
        ok = bool(len(rows) == 6000 and eps == list(range(1, 6001)) and (rd / "DONE").exists() and fo.get("algorithm") == g and not fo.get("smoke", False) and str(effc.get("task_name")) == jc.CONFIG["algorithms"][g]["task_name"])
        group_ok[g] = {"rows": len(rows), "contiguous_1_6000": eps == list(range(1, 6001)), "unique": len(set(eps)) == len(eps), "DONE": (rd / "DONE").exists(), "fresh_origin_algorithm": fo.get("algorithm"), "task_name": effc.get("task_name")}
        total += len(rows)
    add("DDPG-C与DDPG-D各完成6000轮独立fresh训练（共12000轮，无重复episode）", bool(all(v["rows"] == 6000 and v["contiguous_1_6000"] and v["unique"] and v["DONE"] for v in group_ok.values()) and total == 12000), {"total_rows": total, "groups": group_ok})
    # 5 hashes of run dirs? histories sha recorded
    hist_sha = {g: jc.sha256_file(jc.history_path(g)) for g in jc.GROUPS}
    add("正式历史文件SHA记录完整", bool(all(hist_sha.values())), {"history_sha256": hist_sha})
    # 6 checkpoint manifests complete state & files exist + sha match
    ck_detail = {}; ck_ok = True
    for g in jc.ALL_GROUPS:
        man = R(jc.TRAINING / f"checkpoint_manifest_{g}.json", {}) or {}
        items = man.get("checkpoints", []) or []
        def _ck_ep(x):
            if x.get("episode") is not None: return int(x.get("episode"))
            fn = str(x.get("file", ""))
            if fn.startswith("stage_"):
                try: return int(fn.split("_")[1].split(".")[0])
                except Exception: return None
            return None
        stages = {_ck_ep(x): x for x in items if str(x.get("file", "")).startswith("stage_") and _ck_ep(x) is not None}
        has_all = all(ep in stages and stages[ep].get("exists") for ep in range(500, 6001, 500))
        has_last = any(str(x.get("file")) == "last.pt" and x.get("exists") for x in items)
        files_ok = True; sha_ok = True; missing = []
        for x in items:
            p = Path(x.get("path", ""))
            if not p.exists(): files_ok = False; missing.append(str(p))
            else:
                if x.get("size_bytes") is not None and p.stat().st_size != int(x["size_bytes"]): sha_ok = False
                if x.get("sha256"):
                    if jc.sha256_file(p) != x["sha256"]: sha_ok = False
        complete = True if g == "h2" else bool(man.get("all_state_complete") and all(x.get("state_complete") for x in items if x.get("exists")))
        ck_detail[g] = {"n_items": len(items), "has_500_to_6000": has_all, "has_last": has_last, "files_exist": files_ok, "size_sha_match": sha_ok, "state_complete": complete, "missing": missing[:3]}
        ck_ok = ck_ok and has_all and has_last and files_ok and sha_ok and complete
    add("全部checkpoint（500..6000+last）齐全、路径/大小/SHA匹配且恢复状态完整", ck_ok, ck_detail)
    # 7 exports complete 6000 each + fields
    exp_ok = True; exp_detail = {}
    for g in jc.ALL_GROUPS:
        p = jc.TRAINING / f"per_episode_{g}.csv.gz"; rows = []
        if p.exists():
            try:
                with gzip.open(p, "rt", encoding="utf-8", newline="") as fh: rows = list(csv.DictReader(fh))
            except Exception: rows = []
        cols = list(rows[0].keys()) if rows else []
        req_groups = {"episode": "episode", "reward": "episode_reward", "success": "success", "single_step_latency": "success_single_step_latency_ms", "sle": "sle_train", "power": "mean_power_w", "bandwidth": "mean_bandwidth_mhz", "energy": "total_energy_j", "reward_nav": "reward_nav", "reward_lat": "reward_lat"}
        okf = bool(p.exists() and len(rows) == 6000 and all(k in cols for k in req_groups.values()) and [int(float(r["episode"])) for r in rows] == list(range(1, 6001)))
        exp_detail[g] = {"rows": len(rows), "n_cols": len(cols), "ok": okf}
        exp_ok = exp_ok and okf
    add("逐Episode完整导出（含reward_nav/reward_lat/latency/energy等，6000行连续）", exp_ok, exp_detail)
    # 8 reward decomposition & metric recompute
    dec_ok = True; dec_detail = {}
    for g in jc.GROUPS:
        rows = jc.load_history(jc.history_path(g)); last5 = rows[-500:]
        exp_err = max(abs(float(r.get("reward_decomposition_expected_identity_error", 0.0) or 0.0)) for r in rows)
        max_err = max(abs(float(r.get("reward_decomposition_error_max", 0.0) or 0.0)) for r in rows)
        rew = sum(float(r.get("actual_episode_reward", r.get("episode_reward", 0.0))) for r in last5) / len(last5)
        succ = [r for r in last5 if bool(r.get("success"))]
        sr = len(succ) / len(last5) * 100.0
        lats = [float(r["success_single_step_latency_ms"]) for r in succ]
        L = sum(lats) / len(lats); sle = (sr / 100.0) * (1 - 0.9 * L / 400.0)
        u5 = l5.get(g, {})
        match = abs(rew - float(u5.get("avg_reward", -9))) < 1e-9 and abs(sr - float(u5.get("sr_pct", -9))) < 1e-6 and abs(L - float(u5.get("success_avg_single_step_latency_ms", -9))) < 1e-6 and abs(sle - float(u5.get("sle_train", -9))) < 1e-9
        finite_ok = True
        for r in last5:
            for k in ("success_single_step_latency_ms", "sle_train", "episode_reward"):
                v = r.get(k)
                if v is not None and not math.isfinite(float(v)): finite_ok = False
            if bool(r.get("success")) and r.get("success_single_step_latency_ms") is None: finite_ok = False
        ok = bool(exp_err <= 1e-9 and max_err <= 1e-6 and match and finite_ok)
        dec_detail[g] = {"max_expected_identity_error": exp_err, "max_decomposition_error": max_err, "last500_recompute_match": match, "recomputed_reward": rew, "unified_reward": u5.get("avg_reward")}
        dec_ok = dec_ok and ok
    add("奖励逐步分解恒等式与最后500轮核心指标重算一致（无失败零填/无累积替代）", dec_ok, dec_detail)
    # 9 per-episode required logging fields present raw history
    req_fields = ["episode", "task_id", "success", "actual_episode_reward", "reward_nav", "reward_lat", "success_single_step_latency_ms", "sle_train", "SLE_train", "mean_power_w", "mean_bandwidth_hz", "joint_sat95", "total_energy_j", "battery_usage_ratio", "mec_selection_counts", "expert_selection_counts", "mec_selection_fractions", "expert_selection_fractions", "action_entropy", "joint_sat95", "actor_policy_entropy", "resource_constraint_active_ratio", "projection_flag_ratio", "global_step", "update_count", "gpu_memory_allocated_mb", "episode_time_sec", "cumulative_elapsed_sec", "throughput_ep_per_min", "loss_nav", "loss_lat", "mean_q_nav", "mean_q_lat", "mean_q_joint", "td_error_nav", "td_error_lat", "td_error_joint", "reward_decomposition_error_max"]
    fld_detail = {}; fld_ok = True
    for g in jc.GROUPS:
        rows = jc.load_history(jc.history_path(g)); present = set(rows[0].keys()) if rows else set(); missing = [k for k in req_fields if k not in present]
        # latency components may be absent in old-process C early rows; check at least last row has all base + C/D specialized
        note = {"missing_raw_fields": missing, "n_present": len(req_fields) - len(missing)}
        if g == "ddpg_c":
            c_req = ["c_same_expert_selected_is_min_latency_rate_all", "c_same_expert_latency_regret_ms_mean_all", "c_same_expert_qnav_absdiff_mean_update", "c_same_expert_qlat_absdiff_mean_update"]
            note["missing_c_fields"] = [k for k in c_req if k not in present]
        else:
            d_req = ["d_ep_conflict_rate_shared", "d_ep_projection_rate_shared", "d_roll_projection_rate_shared"]
            note["missing_d_fields"] = [k for k in d_req if k not in present]
        # allow missing optional latency component fields in raw history if export supplies them
        optional = {"mean_uplink_latency_ms", "mean_mec_inference_latency_ms", "mean_uav_encoding_latency_ms", "mean_service_latency_ms"}
        hard_missing = [k for k in missing if k not in optional]
        ok = len(hard_missing) == 0 and not note.get("missing_c_fields") and not note.get("missing_d_fields")
        note["ok"] = ok; fld_detail[g] = note; fld_ok = fld_ok and ok
    add("原始逐Episode必需日志字段完整（含reward分解/SLE/资源/约束/C或D专项诊断）", fld_ok, fld_detail)
    # 10 C diagnostics complete & same-expert metrics present; mechanism diag log nonempty
    c_l5 = next((x for x in cw if x.get("window") == "last500"), {}) or {}
    mechp = jc.run_dir("ddpg_c") / "mechanism_diagnostics.jsonl.gz"; mech_n = 0
    if mechp.exists():
        with gzip.open(mechp, "rt", encoding="utf-8") as fh:
            for _ in fh: mech_n += 1
    c_ok = bool(cw and c_l5.get("c_same_expert_selected_is_min_latency_rate_all") is not None and c_l5.get("c_same_expert_selected_is_min_latency_rate_ge2") is not None and c_l5.get("c_same_expert_latency_regret_ms_mean_all") is not None and c_l5.get("c_same_expert_qnav_absdiff_mean_update") is not None and c_l5.get("c_same_expert_qlat_absdiff_mean_update") is not None and mechp.exists() and mech_n > 0 and (jc.TRAINING / "behavior_concentration_comparison.json").exists())
    add("DDPG-C专项诊断完整（同专家最低时延选择率/遗憾/Q差异/专家分布/节点集中度）", c_ok, {"last500": {k: c_l5.get(k) for k in ("c_same_expert_selected_is_min_latency_rate_all", "c_same_expert_selected_is_min_latency_rate_ge2", "c_same_expert_latency_regret_ms_mean_all", "c_same_expert_latency_regret_ms_mean_ge2", "c_same_expert_qnav_absdiff_mean_update", "c_same_expert_qlat_absdiff_mean_update", "c_joint_q_latency_spearman_sampled")}, "windows": len(cw), "mechanism_log_lines": mech_n})
    # 11 D gradient diagnostics complete
    gdp = jc.run_dir("ddpg_d") / "gradient_diagnostics.jsonl.gz"; gd_n = 0; last_gd = None
    if gdp.exists():
        with gzip.open(gdp, "rt", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln: continue
                gd_n += 1
                try: last_gd = json.loads(ln)
                except Exception: pass
    dwf = next((x for x in dw if x.get("window") == "full_available"), {}) or {}
    dwl = next((x for x in dw if x.get("window") == "last500"), {}) or {}
    d_ok = bool(gdp.exists() and gd_n > 1000 and last_gd and "grad_shared_conflict_flag_nav_lat" in last_gd and "grad_shared_projection_applied" in last_gd and last_gd.get("adam_descent_cos_nav_whole") is not None and dw and dwf.get("actor_conflict_rate") is not None and dwf.get("actor_projection_any_rate") is not None and dwf.get("adam_descent_cos_nav_whole") is not None and dwl.get("actor_conflict_rate") is not None and dwl.get("actor_projection_any_rate") is not None and (jc.TRAINING / "d_gradient_diagnostics_windows.csv").exists())
    add("DDPG-D真实双目标梯度冲突/投影/修正/Adam方向诊断完整（逐update日志+分窗口）", d_ok, {"update_log_lines": gd_n, "windows": len(dw), "full_actor_conflict": dwf.get("actor_conflict_rate"), "full_actor_projection_any": dwf.get("actor_projection_any_rate"), "full_adam_cos_nav_whole": dwf.get("adam_descent_cos_nav_whole"), "last500_projection_any": dwl.get("actor_projection_any_rate")})
    # 12 unified exports/tables complete
    req_tabs = ["comparison_last500_all_groups.csv", "comparison_last500_deltas.csv", "comparison_last1000_all_groups.csv", "per1000_metrics_all_groups.csv", "convergence_all_groups.csv", "stability_all_groups.csv", "resource_energy_all_groups.csv", "efficiency_cost_all_groups.csv", "inference_timing.json", "ablation_analysis.json", "c_diagnostics_windows.csv", "d_gradient_diagnostics_windows.csv", "behavior_concentration_comparison.json", "unified_summary.json"]
    u_ok = bool(U and all((jc.TRAINING / x).exists() for x in req_tabs) and len(l5) == 3 and len(l10) == 3 and len(stab) == 3 and len(re_all) >= 3 * 14 and len(conv_rows) == 15 and len(eff) == 3 and set(infer.keys()) >= set(jc.ALL_GROUPS))
    add("统一对比/稳定性/收敛/资源能耗/推理成本/机制分析表格完整", u_ok, {"tables_present": {x: (jc.TRAINING / x).exists() for x in req_tabs}, "last500_groups": sorted(l5.keys()), "conv_rows": len(conv_rows), "eff_groups": sorted(eff.keys()), "re_rows": len(re_all)})
    # 13 stability/convergence metrics fields
    stab_req = ["M200_std_last1000", "M200_slope_last1000_per_ep", "M200_max_drawdown_full", "best500_minus_last500", "persistent_late_degradation_flag", "hard_collapse_flag", "numeric_divergence_flag", "auc_reward_raw", "auc_reward_normalized"]
    stab_ok = bool(len(stab) == 3 and all(all(stab[g].get(k) not in (None, "") for k in stab_req) for g in jc.ALL_GROUPS) and len(conv_rows) == 15 and len(set(r.get("threshold") for r in conv_rows)) == 5 and all(any(r.get("group") == g for r in conv_rows) for g in jc.ALL_GROUPS))
    add("稳定性与收敛效率指标完整（3组×5阈值，M200 std/slope/maxDD/best500/AUC）", stab_ok, {g: {k: stab.get(g, {}).get(k) for k in stab_req} for g in jc.ALL_GROUPS})
    # 14 C/D parameter counts & inference timing
    p = U.get("params", {}) or {}
    p_ok = bool(p.get("h2", {}).get("actor_params") == 109836 and p.get("ddpg_c", {}).get("actor_params") == 109836 and p.get("ddpg_d", {}).get("actor_params") == 109836 and p.get("h2", {}).get("critic_params") == 110081 and p.get("ddpg_c", {}).get("critic_params") == 177410 and p.get("ddpg_d", {}).get("critic_params") == 110338 and all(isinstance(infer.get(g), dict) and infer.get(g, {}).get("pure_actor_forward", {}).get("mean_ms") is not None and infer.get(g, {}).get("full_decision_including_mapping", {}).get("mean_ms") is not None for g in jc.ALL_GROUPS))
    add("计算复杂度指标正确（Actor 109,836；Critic H2 110,081 / C 177,410 / D 110,338；推理计时齐全）", p_ok, {"params": {g: {"actor": p.get(g, {}).get("actor_params"), "critic": p.get(g, {}).get("critic_params")} for g in jc.ALL_GROUPS}, "inference": {g: {"pure_ms": (infer.get(g, {}) or {}).get("pure_actor_forward", {}).get("mean_ms"), "full_ms": (infer.get(g, {}) or {}).get("full_decision_including_mapping", {}).get("mean_ms")} for g in jc.ALL_GROUPS}})
    # 15 figures 1-8 + source + code + dpi>=300
    figs = plots.get("figures", []) or []
    fids = set(str(x.get("figure")) for x in figs)
    core = [f"Figure {i}" for i in range(1, 9)]
    fig_ok = True; fig_prob = {}
    for x in figs:
        for k in ("png", "pdf"):
            pp = Path(x.get(k, ""))
            if not pp.exists() or pp.stat().st_size == 0: fig_ok = False; fig_prob[pp.name] = "missing"
        if x.get("png"):
            dpi = png_dpi(x["png"])
            if dpi is None or min(dpi) < 299.0: fig_ok = False; fig_prob[Path(x["png"]).name] = f"dpi={dpi}"
        for sc in x.get("source_csv", []) or []:
            pp = Path(sc)
            if not pp.exists() or pp.stat().st_size == 0: fig_ok = False; fig_prob[pp.name] = "missing_csv"
        ss = x.get("source_script")
        if ss and not Path(ss).exists(): fig_ok = False; fig_prob[str(ss)] = "missing_script"
    add("Figure 1–8全部生成（PNG≥300dpi+PDF+源CSV+绘图代码+manifest）", bool(figs and fig_ok and all(c in fids for c in core) and (jc.SRC / "i_plots.py").exists()), {"figures": sorted(fids), "has_1_to_8": all(c in fids for c in core), "problems": fig_prob, "manifest": str(jc.PLOTS / "figures_manifest.json")})
    # 16 stage snapshots and reports
    stage_ok = True; st_detail = {}
    for st in (1, 2, 3):
        for g in jc.GROUPS:
            ep = {1: 2000, 2: 4000, 3: 6000}[st]; ddir = jc.STAGES / f"stage{st}_ep{ep}_{g}"
            ok = bool((ddir / "STAGE_REPORT.md").exists() and (ddir / "stage_summary.json").exists() and (ddir / f"per_episode_{g}.csv.gz").exists() and (ddir / "STAGE_DONE.json").exists() and (ddir / "stage_figures").exists())
            st_detail[f"stage{st}_{g}"] = ok; stage_ok = stage_ok and ok
    add("Stage1/2/3每组分阶段快照（数据/图/诊断/报告/完成标记）齐全", bool(stage_ok and (jc.STAGES / "STAGE_INDEX.json").exists()), st_detail)
    # 17 final report content 17 items + caveats
    rep = jc.ROOT / "K12_JOINT_DDPG_IMPROVE_FINAL_REPORT.md"; rtxt = rep.read_text(encoding="utf-8") if rep.exists() else ""
    rep17 = jc.FINAL / "FINAL_REPORT_17_ITEMS.md"
    need_terms = ["结论先行", "单seed", "5e-5", "双目标Critic", "额外", "未启动第三组", "严格Bellman", "不声称", "DDPG-A", "图1", "Figure 1", "奖励分解", "C1", "Val-Seen", "组合"]
    missing_terms = [x for x in need_terms if x not in rtxt]
    has_secs = all(f"## {i}." in rtxt for i in range(1, 18))
    # verify reported numbers match unified
    num_ok = bool(rtxt and all(f"{float(l5[g]['avg_reward']):.6f}" in rtxt for g in jc.ALL_GROUPS) and f"{float(l5['ddpg_c']['sr_pct']):.2f}" in rtxt and f"{float(l5['ddpg_d']['sr_pct']):.2f}" in rtxt)
    add("最终报告完整（结论先行+17章/17项内容+归因限制+DDPG-B LR差异+单seed+数值一致）", bool(rep.exists() and "结论先行" in rtxt and has_secs and not missing_terms and rep17.exists() and num_ok),
        {"exists": rep.exists(), "bytes": len(rtxt.encode("utf-8")) if rtxt else 0, "has_ch1_17": has_secs, "missing_terms": missing_terms, "reported_last500_numbers_match": num_ok, "summary_17_exists": rep17.exists()})
    # 18 recovery log + numeric guard + D history integrity
    rtxt2 = (jc.ROOT / "RECOVERY_LOG.md").read_text(encoding="utf-8") if (jc.ROOT / "RECOVERY_LOG.md").exists() else ""
    jt = (jc.ROOT / "scripts/j_train.py").read_text(encoding="utf-8") if (jc.ROOT / "scripts/j_train.py").exists() else ""
    rec_ok = bool(rtxt2 and "numeric" in rtxt2.lower() and ("Ep299" in rtxt2 or "episode 299" in rtxt2.lower()) and "numeric_bound_fallback" in jt and "node_bounds" in jt and len([l for l in rtxt2.splitlines() if l.startswith("## ")]) >= 3)
    add("恢复与数值边界修复已记录（RECOVERY_LOG + j_train float64 guard + D历史无重复）", rec_ok, {"recovery_entries": len([l for l in rtxt2.splitlines() if l.startswith("## ")]), "guard_in_train": "numeric_bound_fallback" in jt and "node_bounds" in jt, "d_history_rows": group_ok.get("ddpg_d", {}).get("rows"), "d_contiguous": group_ok.get("ddpg_d", {}).get("contiguous_1_6000")})
    # 19 GitHub pushes stages presence & remote verified
    stages = push.get("stages", {}) or {}
    prefixes = ["Stage0", "Stage1_ddpg_c", "Stage1_ddpg_d", "Stage2_ddpg_c", "Stage2_ddpg_d", "Stage3_ddpg_c", "Stage3_ddpg_d", "Stage4"]
    req_ok = {x: any(str(k).startswith(x) for k in stages) for x in prefixes}
    push_ok = bool(stages and all(v.get("remote_verified") for v in stages.values()) and all(req_ok.values()))
    add("GitHub分阶段推送成功（Stage0/1/2/3各组/Stage4均远端验证）", push_ok, {"stages": {k: {"commit": v.get("commit"), "remote_verified": v.get("remote_verified"), "files_count": v.get("files_count")} for k, v in stages.items()}, "required_prefixes": req_ok})
    # 20 remote verify record
    gh_ok = bool(ghv.get("remote_verified") and ghv.get("remote_commit") == ghv.get("local_commit") and ghv.get("tree_match") and len(ghv.get("checked_files", []) or []) >= 80 and not ghv.get("missing_expected_files") and ghv.get("all_stages_remote_verified") and all((ghv.get("required_stage_prefixes_present") or {}).values()))
    add("GitHub远端commit/tree/全部关键文件SHA验证通过", gh_ok, {"remote_commit": ghv.get("remote_commit"), "local_commit": ghv.get("local_commit"), "tree_match": ghv.get("tree_match"), "n_checked": len(ghv.get("checked_files", []) or []), "missing": ghv.get("missing_expected_files"), "all_stages_remote_verified": ghv.get("all_stages_remote_verified")})
    # 21 scope restriction
    scope_ok = True; scope_ev = {"forbidden_outputs_absent_in_repo": [], "forbidden_outputs_absent_on_server": [], "jobs": sorted((ops.get("jobs") or {}).keys())}
    for name in ("dev300", "val_seen", "c1_ranking_ddpg_a.csv", "c1_selected_checkpoint.json"):
        if (jc.ROOT / name).exists(): scope_ok = False; scope_ev["forbidden_outputs_absent_in_repo"].append(name)
    for name in ("dev300", "val_seen"):
        if (jc.SERVER_ROOT / name).exists(): scope_ok = False; scope_ev["forbidden_outputs_absent_on_server"].append(name)
    scope_ok = scope_ok and set((ops.get("jobs") or {}).keys()) == {"ddpg_c", "ddpg_d"} and len(jc.CONFIG.get("algorithms", {}) or {}) == 2
    other_roots = ["/data/citynav_mec/runs/p9_k/k12_joint_ddpg_hyperparam", "/data/citynav_mec/runs/p9_k/k12_joint_e_ddpg_a_eval", "/data/citynav_mec/runs/p9_k/k12_joint_c"]
    scope_ev["other_experiment_roots_exist"] = {x: Path(x).exists() for x in other_roots}
    scope_ok = scope_ok and all(scope_ev["other_experiment_roots_exist"].values())
    add("范围遵守：未做Dev-300 C1/Val-Seen、未启动第三组、未重训H2、未触碰其他实验", scope_ok, scope_ev)
    # 22 cleanup & retention
    cleanup_done = bool(cleanup.get("time") and cleanup.get("remaining_own_processes") == [] and cleanup.get("remaining_own_gpu_processes") == [])
    retained_ok = bool(jc.SERVER_ROOT.exists() and jc.SERVER_LOG.exists() and all((jc.run_dir(g) / "DONE").exists() and (jc.run_dir(g) / "history.jsonl").exists() for g in jc.GROUPS) and h2hist.exists())
    cleanup_flags_ok = cleanup_done and cleanup.get("other_users_or_experiments_touched") is False and cleanup.get("logs_and_checkpoints_retained") is True
    pending_cleanup = (not cleanup)  # pre-cleanup acceptance: i_cleanup.py precheck requires this acceptance pass first
    ok22 = bool(retained_ok and (cleanup_flags_ok or pending_cleanup))
    add("服务器结果/日志/checkpoint保留且自有服务已清理（验收+远端验证后）", ok22, {"cleanup_done": cleanup_done, "pending_cleanup_before_cleanup_script": pending_cleanup, "retained_ok": retained_ok, "cleanup": {k: cleanup.get(k) for k in ("time", "tmux_killed", "remaining_own_processes", "remaining_own_gpu_processes", "other_users_or_experiments_touched", "logs_and_checkpoints_retained")} if cleanup else {}, "note": "cleanup execution occurs only after acceptance + GitHub remote verification"})
    n_pass = sum(1 for c in checks if c["pass"]); n_fail = len(checks) - n_pass
    status = "final_passed_remote_verified" if (n_fail == 0 and cleanup_done) else ("final_passed_waiting_cleanup" if n_fail == 0 else "final_pending")
    acc = {"time": jc.now_bjt(), "experiment": jc.EXP, "status": status, "n_pass": n_pass, "n_failed": n_fail, "n_total": len(checks), "checks": checks,
           "github_verify": {k: ghv.get(k) for k in ("remote_verified", "remote_commit", "local_commit", "tree_match", "all_stages_remote_verified")}}
    jc.write_json_atomic(jc.FINAL / "acceptance_checklist.json", acc)
    print(json.dumps({"ok": n_fail == 0, "status": status, "n_pass": n_pass, "n_total": len(checks), "n_failed": n_fail,
                      "failed_items": [c["item"] for c in checks if not c["pass"]],
                      "cleanup_done": cleanup_done}, ensure_ascii=False, indent=1))
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
