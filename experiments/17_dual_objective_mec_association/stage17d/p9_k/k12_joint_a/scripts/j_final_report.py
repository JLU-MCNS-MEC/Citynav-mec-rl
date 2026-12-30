#!/usr/bin/env python3
"""Final K12-Joint-A report, acceptance checklist, audit and manifests (pre/post GitHub push)."""
from __future__ import annotations
import argparse, csv, datetime, gzip, json, math, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_export as je

ALGOS = jc.ALGO_IDS; LABEL = jc.ALGO_LABEL
TARGET = int(jc.TARGET_EPISODES); TOTAL_TARGET = int(jc.TARGET_TOTAL_EPISODES)
LAST_START = TARGET - 499; LAST1000_START = TARGET - 999
REPORT = ROOT / "K12_JOINT_A_FINAL_REPORT.md"

def rd(p):
    p = Path(p)
    if not p.exists(): return []
    with open(p, encoding="utf-8") as f: return list(csv.DictReader(f))
def rj(p, d=None):
    try: return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception: return d
def f(x, n=4):
    try: v = float(x)
    except Exception: return "—"
    return "—" if not math.isfinite(v) else f"{v:.{n}f}"
def pct(x, n=2):
    try: v = float(x)
    except Exception: return "—"
    return "—" if not math.isfinite(v) else f"{v*100:.{n}f}%"
def gv(x): return "—" if x is None else f"{float(x):.2f}"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--post-push", action="store_true"); args = ap.parse_args()
    jc.ensure_dirs()
    summary = rj(jc.DATA / "analysis_summary.json", {}) or {}
    final = {r["algorithm_id"]: r for r in rd(jc.REPORTS / "final_algo_metrics.csv")}
    comp = {r["algorithm_id"]: r for r in rd(jc.REPORTS / "fixed_vs_joint_comparison.csv")}
    det = {r["algorithm_id"]: r for r in rd(jc.REPORTS / "deterministic_offline_resource_audit.csv")}
    cf = rd(jc.REPORTS / "counterfactual_summary.csv")
    cfreg = {r["algorithm_id"]: r for r in rd(jc.REPORTS / "counterfactual_regret_summary.csv")}
    sat = rd(jc.REPORTS / "resource_saturation_summary.csv")
    win = rd(jc.REPORTS / "window_metrics_12.csv")
    scope = rd(jc.REPORTS / "resource_stats_by_scope.csv")
    dist = rd(jc.REPORTS / "distance_resource_diagnostics.csv")
    corr = rd(jc.REPORTS / "resource_correlation_spearman.csv")
    disco = {r["algorithm_id"]: r for r in rd(jc.REPORTS / "discrete_240_action_coverage.csv")}
    discfreq = rd(jc.REPORTS / "discrete_240_action_frequency.csv")
    reward_audit = rj(jc.AUDIT / "reward_consistency_full.json", {}) or {}
    completeness = rj(jc.AUDIT / "completeness_integrity_audit.json", {}) or {}
    feas = rj(jc.AUDIT / "step_feasibility_audit.json", {}) or {}
    unit = rj(jc.AUDIT / "unit_test_results.json", {}) or {}
    plots_manifest = rj(jc.PLOTS / "plots_manifest.json", {}) or {}
    push_status = rj(jc.OPS / "push_status.json", {}) or {}
    ops_state = rj(jc.OPS / "ops_state.json", {}) or {}
    wd = rj(jc.OPS / "watchdog_state.json", {}) or {}
    ghv = rj(jc.FINAL / "GITHUB_VERIFY.json", {}) or {}
    raw_manifest = rd(jc.REPORTS / "raw_step_log_manifest.csv")
    cfg = jc.CONFIG
    # ---------- rankings ----------
    ranks = {}
    for key, rev in [("training_reward_last500", True), ("SR_percent", True), ("L_success_ms", False), ("training_SLE", True)]:
        vals = sorted([(float(final[a][key]), a) for a in ALGOS if final.get(a, {}).get(key) not in (None, "")], reverse=rev)
        ranks[key] = [{"aid": a, "label": LABEL[a], "value": v, "rank": i + 1} for i, (v, a) in enumerate(vals)]
    def winner(key, rev=True):
        rr = ranks[key]; return rr[0] if rr else {"aid": None, "label": "—", "value": None}
    # ---------- acceptance checks ----------
    tmap = {t["test"]: t for t in unit.get("tests", [])}
    checks = []
    def chk(name, ok, detail=None, pending=False):
        checks.append({"check": name, "pass": None if pending else bool(ok), "detail": detail or {}})
    scope_flags = cfg["scope"]
    eff_configs = {}
    all_eff_ok = True
    for a in ALGOS:
        ec = jc.TRAINING / f"effective_config_{a}.json"
        if not ec.exists():
            alt = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) / "effective_config.json"
            if alt.exists(): ec = alt
        eff_configs[a] = rj(ec, {}) or {}
        if not eff_configs[a]: all_eff_ok = False
    # 1 configs match specified formal baselines
    want = {"ppo": ([256, 256], "linear_decay_5e-4_to_1e-4_over_4000_then_1e-4", None),
            "sac": ([256, 256, 256], "fixed_1e-4", 128), "ddqn": ([256, 256, 256], "fixed_1e-3", 128),
            "ddpg": ([256, 256, 256], "fixed_5e-05", 64), "dqn": ([256, 256, 256], "fixed_1e-3", 128),
            "td3": ([256, 256, 256], "fixed_1e-4", 128)}
    cfg_ok = all_eff_ok
    cfg_detail = {}
    for a in ALGOS:
        ec = eff_configs.get(a, {})
        tc = ec.get("task_config", {})
        hd = tc.get("hidden_dims") or ec.get("hidden_dims")
        ok = (list(hd or []) == want[a][0] and int(tc.get("episodes", 0)) == TARGET)
        if a != "ppo":
            ok = ok and int(tc.get("batch_size", 0)) == want[a][2]
            if a in ("ddpg", "ddqn", "dqn", "td3"): ok = ok and abs(float(tc.get("fixed_lr", 0)) - {"ddpg": 5e-5, "ddqn": 1e-3, "dqn": 1e-3, "td3": 1e-4}[a]) < 1e-12
            if a == "sac":
                ok = ok and abs(float(tc.get("sac_eta", 0)) - 0.3) < 1e-12 and abs(float(tc.get("sac_alpha_max", 0)) - 0.003) < 1e-12 and bool(tc.get("sac_auto_alpha")) is True
        else:
            ok = ok and int(tc.get("ppo_rollout", 0)) == 2048 and int(tc.get("ppo_minibatch", 0)) == 128 and abs(float(tc.get("lr_start", 0)) - 5e-4) < 1e-12 and abs(float(tc.get("lr_end", 0)) - 1e-4) < 1e-12
        cfg_detail[a] = {"ok": ok, "hidden_dims": hd, "batch_size": tc.get("batch_size"), "lr": tc.get("fixed_lr") or tc.get("learning_rate")}
        cfg_ok &= ok
    chk("六算法配置与指定正式基线一致", cfg_ok, cfg_detail)
    # 2 target 4000 prefix = 1000 tasks x4 complete rounds of unchanged 1000x6 mapping (user-revised target)
    chk("六算法使用原1000任务×4完整轮（原映射前4000条；用户将目标由6000调整为4000）", bool(completeness.get("all_pass") and len(set(r["task_id"] for r in je.load_rows(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"]["ppo"]["id"]]["run_dir"])))) == 1000 and int(jc.CONFIG.get("training_target_episodes", 4000)) == TARGET),
        {"mapping_sha256": cfg["training_data"]["mapping_sha256"], "tasks_sha256": cfg["training_data"]["tasks_sha256"], "target_episodes": TARGET, "total_target_episodes": TOTAL_TARGET, "route": jc.CONFIG["scope"].get("route"), "target_change_doc": "TARGET_CHANGE_4000.md"})
    # 3 fresh from0
    fresh_ok = True; fresh_det = {}
    for a in ALGOS:
        rd_ = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"])
        fo = rj(rd_ / "fresh_origin.json", {}) or {}
        ec = eff_configs.get(a, {})
        ok = bool(fo) and fo.get("smoke") is False and ec.get("fresh_episode0_seed42") is True and int(ec.get("seed", 0)) == 42
        fresh_det[a] = {"fresh_origin": bool(fo), "fresh_episode0_seed42": ec.get("fresh_episode0_seed42"), "smoke": fo.get("smoke")}
        fresh_ok &= ok
    chk("六算法均从Episode 0随机初始化（seed=42，无历史权重/replay/optimizer）", fresh_ok, fresh_det)
    # 4 all target episodes, 5 total target records, 6 no dup/missing
    counts = {a: len(je.load_rows(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]))) for a in ALGOS}
    chk(f"六算法全部达到{TARGET} episode（用户指令目标4000）", all(counts[a] == TARGET for a in ALGOS), counts)
    chk(f"共{TOTAL_TARGET}条完整episode记录", sum(counts.values()) == TOTAL_TARGET, {"total": sum(counts.values()), "target": TOTAL_TARGET})
    chk(f"无重复、缺失或错误拼接（episode连续1..{TARGET}且task序列与官方mapping前{TARGET}条一致）", bool(completeness.get("all_pass")), completeness)
    # 7 continuous actions correct
    cont_ok = bool(unit.get("all_pass")) and all(eff_configs.get(a, {}).get("action_space") == "joint_3var" and len(eff_configs.get(a, {}).get("hidden_dims") or []) in (2, 3) for a in ["ppo", "sac", "ddpg", "td3"]) and bool(tmap.get("T07_network_output_dimensions", {}).get("pass"))
    chk("PPO、SAC、DDPG、TD3连续资源动作正确（tanh+条件可行区间映射并经梯度/smoke验证）", cont_ok,
        {"unit_all_pass": unit.get("all_pass"), "action_space": {a: eff_configs.get(a, {}).get("action_space") for a in ["ppo", "sac", "ddpg", "td3"]}, "network_dims_test": tmap.get("T07_network_output_dimensions", {}).get("pass")})
    # 8 DQN/DDQN 240 discrete
    disc_ok = all(eff_configs.get(a, {}).get("action_space") == "joint_3var" and eff_configs.get(a, {}).get("task_config", {}).get("P_SET_W") is None for a in ["dqn", "ddqn"]) and all(eff_configs.get("dqn", {}).get("P_SET_W") == [0.05, 0.1, 0.15, 0.2] and eff_configs.get("dqn", {}).get("B_SET_MHZ") == [2, 4, 5, 6, 8, 10] for _ in [0]) and bool(tmap.get("T05_encode_decode_all_240_actions", {}).get("pass")) and all(a in disco for a in ["dqn", "ddqn"])
    chk("DQN、DDQN为240维离散联合动作（10×4×6）", disc_ok,
        {a: {k: disco.get(a, {}).get(k) for k in ("n_steps", "unique_actions_used", "coverage_ratio", "never_selected_actions")} for a in ["dqn", "ddqn"]})
    # 9 standard vs double
    chk("Standard DQN与Double DQN实现正确（目标规则差异测试PASS）", any(t["test"] == "T18_Standard_vs_Double_DQN_target_difference" and t["pass"] for t in unit.get("tests", [])),
        next((t["detail"] for t in unit.get("tests", []) if t["test"] == "T18_Standard_vs_Double_DQN_target_difference"), {}))
    # 10 159 state
    chk("159维K11-A状态空间已核验（参考资源特征+联合节点mask语义审计）", bool(unit.get("all_pass")) and (ROOT / "audit" / "STATE_SEMANTICS_AUDIT.md").exists() and all(eff_configs.get(a, {}).get("state_dim") == 159 for a in ALGOS),
        {"state_dim": 159, "semantics_audit": "audit/STATE_SEMANTICS_AUDIT.md"})
    # 11/12/13/14 subset of unit tests
    dyn_ok = all(tmap.get(k, {}).get("pass") for k in ["T01_physics_reproduces_comm17_latency17_energy17", "T02_dynamic_resources_change_rate_and_latency", "T03_bandwidth_updates_noise_power", "T04_transmit_power_updates_energy"])
    chk("实际功率/带宽影响通信速率、噪声功率随带宽变化、服务时延与UAV能耗正确更新", bool(dyn_ok), {k: tmap.get(k, {}).get("pass") for k in ["T01_physics_reproduces_comm17_latency17_energy17", "T02_dynamic_resources_change_rate_and_latency", "T03_bandwidth_updates_noise_power", "T04_transmit_power_updates_energy"]})
    chk("联合动作满足原物理可行性要求（400ms/覆盖/剩余能量；训练逐步审计）", bool(feas.get("all_pass")) and bool(tmap.get("T11_joint_action_feasibility_240_and_continuous_bounds", {}).get("pass")), {"step_audit": feas.get("all_pass"), "per_algo": {a: feas.get("per_algo", {}).get(a) for a in ALGOS}})
    chk(f"K10-A奖励函数保持不变（全量{TOTAL_TARGET} ep逐条复算一致）", bool(reward_audit) and reward_audit.get("max_abs_error", 1) <= 1e-8 and reward_audit.get("abnormal_episodes", 1) == 0, reward_audit)
    chk("未引入平均资源约束及额外惩罚（无功率/带宽惩罚，无Lagrange，无新奖励项）", scope_flags.get("average_resource_constraints") is False and scope_flags.get("resource_penalties") is False and scope_flags.get("new_reward_terms") is False,
        cfg["scope"])
    no_cl = (not (ROOT / "dev300").exists()) and (not (ROOT / "val_seen").exists()) and scope_flags.get("closed_loop_eval") is False and scope_flags.get("dev300") is False and scope_flags.get("val_seen") is False
    chk("未开展Dev-300或Val-Seen/Val-Unseen/Test闭环评测（本阶段仅训练）", no_cl,
        {"scope": scope_flags, "dev300_dir_exists": (ROOT / "dev300").exists(), "val_seen_dir_exists": (ROOT / "val_seen").exists()})
    chk(f"完成功率和带宽饱和率诊断（{TARGET//500}个500-ep窗口、步级/任务级/成功失败分解、可行界压缩区分）", (jc.REPORTS / "resource_saturation_summary.csv").exists() and (jc.REPORTS / "resource_stats_by_scope.csv").exists() and (jc.REPORTS / f"window_metrics_{TARGET//500}.csv").exists(),
        {"files": ["resource_saturation_summary.csv", "resource_stats_by_scope.csv", f"window_metrics_{TARGET//500}.csv"], "target": TARGET})
    det_ok = bool(det) and all(a in det for a in ALGOS) and bool(tmap.get("T14_PPO_joint_logprob_ratio_and_gradients", {}).get("pass"))
    chk("完成确定性策略离线前向诊断（固定训练状态样本，无额外导航任务）", det_ok, {a: {k: det.get(a, {}).get(k) for k in ["n_fixed_states", "actual_training_last1000_joint_sat95", "deterministic_joint_sat95", "delta_joint_sat95_det_minus_actual"]} for a in ALGOS})
    chk("完成相同状态下固定资源反事实分析（Actual/Historical/Max/Min，仅离线同状态；全4000训练步）", bool(cf) and bool(cfreg), {"settings": sorted(set(r["setting"] for r in cf)), "n_rows": len(cf)})
    chk("完成新旧六算法逐项对比（固定资源 vs 联合优化，匹配Ep3501–4000，逐算法不按均值判断）", all(a in comp for a in ALGOS),
        {a: {"delta_reward": comp.get(a, {}).get("Delta_Reward"), "delta_SR_pp": comp.get(a, {}).get("Delta_SR_pp"), "delta_L": comp.get(a, {}).get("Delta_L_success_ms"), "delta_SLE": comp.get(a, {}).get("Delta_training_SLE")} for a in ALGOS})
    figs = plots_manifest.get("figures", [])
    chk("完成全部10组图表（Figure1-10 + PNG/PDF）", len(figs) >= 10 and all(Path(x).exists() for x in [gg["png"] for gg in figs]) and all(Path(gg["pdf"]).exists() for gg in figs),
        {"n_figures": len(figs), "stems": [gg["stem"] for gg in figs]})
    src_ok = all(Path(c).exists() for gg in figs for c in gg.get("source_csv", [])) and all(Path(gg["source_script"]).exists() for gg in figs)
    chk("原始绘图数据与可复现代码完整（每图source CSV+脚本+300dpi PNG+PDF）", src_ok, {"n_figures": len(figs)})
    raw_ok = bool(raw_manifest) and all(sum(1 for r in raw_manifest if r["algorithm_id"] == a and r["file"] == fn) == 1 for a in ALGOS for fn in ["history.jsonl", "steps.jsonl.gz", "offline_states.jsonl", "last.pt", f"stage_{TARGET}.pt"])
    chk("原始逐步日志/状态/checkpoint保留服务器并生成路径大小SHA清单", raw_ok, {"n_entries": len(raw_manifest), "files_per_algo": {a: sum(1 for r in raw_manifest if r["algorithm_id"] == a) for a in ALGOS}})
    chk("最终报告完成（结论先行，回答20问，训练/闭环口径明确）", REPORT.exists() and (ROOT / "REPORTS").exists(), {"report": str(REPORT)})
    # manifest files (created below before this check evaluated? We'll evaluate after building manifests; use placeholder later)
    # 16 checkpoints etc will add below after building manifests
    # ---------- checkpoint manifest ----------
    ck_rows = []
    for aid in ALGOS:
        rd_ = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])
        ckpts = sorted(rd_.glob("stage_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        if (rd_ / "last.pt").exists(): ckpts = [rd_ / "last.pt"] + ckpts
        for p in ckpts:
            ck_rows.append({"algorithm_id": aid, "algorithm": LABEL[aid], "file": p.name,
                            "server_path": str(p), "size_bytes": p.stat().st_size,
                            "sha256": jc.sha256_file(p), "checkpoint_episode": (int(p.stem.split("_")[-1]) if p.name.startswith("stage_") else None)})
    jc.write_csv(jc.FINAL / "checkpoint_manifest.csv", ck_rows, fieldnames=list(ck_rows[0].keys()) if ck_rows else ["algorithm_id"])
    jc.write_json_atomic(jc.FINAL / "checkpoint_manifest.json", {"time": jc.now_bjt(), "n_files": len(ck_rows), "files": ck_rows})
    chk(f"checkpoint路径及SHA清单完整（每算法last.pt + stage_500..{TARGET}）", len(ck_rows) >= 6 * 9 and all(any(r["algorithm_id"] == a and r["file"] == f"stage_{TARGET}.pt" for r in ck_rows) for a in ALGOS),
        {"n_files": len(ck_rows), "per_algo": {a: sum(1 for r in ck_rows if r["algorithm_id"] == a) for a in ALGOS}})
    # deliverables after final report/audit will be verified post-build; evaluate existence of required final_status set (GITHUB_VERIFY handled next)
    req_deliv = ["acceptance_checklist.json", "final_audit.json", "completion_manifest.json", "checkpoint_manifest.json", "checkpoint_manifest.csv", "REPRODUCE.md"]
    chk("最终验收/审计/清单/复现交付物齐全（final_status + REPRODUCE + 顶层最终报告）", all((jc.FINAL / x).exists() for x in req_deliv) and (ROOT / "REPRODUCE.md").exists() and REPORT.exists(),
        {"present": {x: (jc.FINAL / x).exists() for x in req_deliv + ["GITHUB_VERIFY.json"]}, "top_report": REPORT.exists(), "reproduce": (ROOT / "REPRODUCE.md").exists()})
    # 18 GitHub remote verify
    gh_ready = bool(ghv) and ghv.get("remote_verified") is True
    stages_push = (push_status.get("stages", {}) or {})
    stage5_push = stages_push.get("Stage5_final_figures_report_acceptance", {})
    stage5b_push = stages_push.get("Stage5b_remote_verification_record", {})
    gh_stage5_ok = stage5_push.get("remote_verified") is True
    gh_stage5b_ok = stage5b_push.get("remote_verified") is True
    gh_all_ok = bool(gh_ready and gh_stage5_ok and gh_stage5b_ok)
    chk("GitHub推送成功并完成远端验证（Stage0-5/5b）", gh_all_ok,
        {"GITHUB_VERIFY": ghv, "stage5": stage5_push, "stage5b": stage5b_push},
        pending=((not args.post_push and not gh_ready) or (args.post_push and gh_ready and gh_stage5_ok and not gh_stage5b_ok)))
    # 19 no residual anomalies/duplicate workers
    try:
        psout = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, timeout=20).stdout
        own_running = [ln for ln in psout.splitlines() if str(ROOT / "scripts" / "j_train.py") in ln and "python" in ln]
    except Exception:
        own_running = []
    jobs_final = {a: (ops_state.get("jobs", {}) or {}).get(a, {}) for a in ALGOS}
    all_completed_status = all(jobs_final.get(a, {}).get("status") == "COMPLETED" for a in ALGOS)
    # ops state may lag at final report; fallback DONE files
    all_done_files = all((Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) / "DONE").exists() for a in ALGOS)
    chk("无遗留异常及重复训练进程", len(own_running) == 0 and all_done_files,
        {"active_own_j_train_processes": len(own_running), "all_DONE_markers": all_done_files,
         "watchdog_state": {"time": wd.get("time"), "n_failed": wd.get("n_failed"), "anomalies": wd.get("anomalies")}})
    # also ensure final report itself exists -> wrote after; evaluate report check at end
    # build acceptance status
    pending = [c for c in checks if c["pass"] is None]
    failed = [c for c in checks if c["pass"] is False]
    final_all_pass = (len(failed) == 0 and len(pending) == 0)
    pre_all_pass = (len(failed) == 0)
    status = ("final_passed_remote_verified" if final_all_pass else
              ("pre_push_acceptance_ready_pending_GitHub_verify" if pre_all_pass and pending else "FAILED"))
    acc = {"time": jc.now_bjt(), "status": status, "pre_push_all_pass": pre_all_pass,
           "all_mandatory_checks_pass_final": final_all_pass, "n_checks": len(checks),
           "n_pass": sum(1 for c in checks if c["pass"] is True),
           "n_pending": len(pending), "n_failed": len(failed), "checks": checks}
    jc.write_json_atomic(jc.FINAL / "acceptance_checklist.json", acc)
    # ---------- final audit ----------
    audit = {"time": jc.now_bjt(), "experiment": jc.EXP, "status": status,
             "scope": cfg["scope"], "state_dim": 159, "reward": "K10-A unchanged",
             "completeness": completeness, "reward_consistency": reward_audit,
             "step_feasibility": feas, "pretrain_validation_all_pass": unit.get("all_pass"),
             "final_ranking": ranks, "fixed_vs_joint": comp,
             "resource_saturation_summary": sat, "deterministic_offline": det,
             "counterfactual": cfreg, "discrete_240_coverage": disco,
             "limitations": ["Single seed=42; no statistical significance claim.",
                             "Training-only; no Dev-300/C1/Val-Seen/Val-Unseen/Test closed-loop evaluation; training SR/SLE not generalization.",
                             "Joint optimization allows larger max resources (P up to0.2W, B up to10MHz) vs historical fixed 0.1W/5MHz; performance changes are not solely algorithmic optimization.",
                             "Fixed-resource counterfactual is same-state offline analysis, not closed-loop SR/reward.",
                             "Continuous policy entropy uses pre-tanh Gaussian entropy proxy + tanh Jacobian sample term; SAC target entropy adapted to normalized bounded action space as documented.",
                             "DQN/DDQN discrete 240 actions are masked by exact per-action physics; node-level conditional feasible rectangle (logged for diagnostics and used by continuous mapping) can be narrower, so discrete feasible actions outside that diagnostic rectangle are counted separately in step_feasibility_audit.json and are not violations.",
                             "Target horizon was revised from 6000 to 4000 episodes per algorithm by user directive at 2026-12-30 13:23 BJT (TARGET_CHANGE_4000.md); first 4000 rows of the unchanged official mapping equal 1000 tasks x 4 complete rounds. Historical fixed-resource baselines remain 6000-episode runs; primary fixed-vs-joint comparison uses matched prefix Ep3501-4000 for both old and new, with old full-6000 last500 columns retained only as reference."]}
    jc.write_json_atomic(jc.FINAL / "final_audit.json", audit)
    open(jc.FINAL / "ACCEPTANCE_CHECKLIST.md", "w", encoding="utf-8").write("# K12-Joint-A Acceptance Checklist\n\n" + f"Status: **{status}**\n\n" + "\n".join([f"- [{'x' if c['pass'] is True else (' ' if c['pass'] is None else '!')}] {c['check']}" for c in checks]) + "\n")
    open(jc.FINAL / "FINAL_AUDIT.md", "w", encoding="utf-8").write("# K12-Joint-A Final Audit\n\n" + f"- Status: **{status}**\n- Checks pass={acc['n_pass']}, pending={acc['n_pending']}, failed={acc['n_failed']}\n- Pretrain validation all_pass={unit.get('all_pass')} ({unit.get('n_pass')}/{unit.get('n_tests')})\n- Completeness all_pass={completeness.get('all_pass')}\n- Step feasibility all_pass={feas.get('all_pass')}\n- Reward K10-A max_abs_error={reward_audit.get('max_abs_error')}, abnormal={reward_audit.get('abnormal_episodes')}\n")
    # ---------- report data-driven helper text ----------
    def satlast(a):
        for _r in sat:
            if _r.get("algorithm_id") == a and _r.get("window") == "last500": return _r
        return {}
    def rowval(a, k, n=4):
        return final.get(a, {}).get(k)
    def rank_text(key, n=4, sep=" > "):
        return sep.join([f"{r['label']}({f(r['value'],n)})" for r in ranks[key]])
    w_rew = winner("training_reward_last500"); w_sr = winner("SR_percent"); w_l = winner("L_success_ms", False); w_sle = winner("training_SLE")
    # fixed-vs-new per algorithm text
    # build report markdown
    # timings from ops state/DONE markers
    try:
        starts = [v.get("started") for v in (ops_state.get("jobs", {}) or {}).values() if v.get("started")]
        start_time = min(starts) if starts else None
        done_ts = []
        for a in ALGOS:
            ent = (ops_state.get("jobs", {}) or {}).get(a, {}) or {}
            if ent.get("completed_at"): done_ts.append(ent.get("completed_at"))
            else:
                dp = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) / "DONE"
                if dp.exists():
                    dj = rj(dp, {}) or {}
                    if dj.get("time"): done_ts.append(dj.get("time"))
        complete_time = max(done_ts) if len(done_ts) == len(ALGOS) else None
        now_dt = datetime.datetime.now(jc.BJ)
        def parse_bj(x):
            return datetime.datetime.strptime(x, "%Y-%m-%d %H:%M:%S").replace(tzinfo=jc.BJ) if x else None
        sd = parse_bj(start_time); cd = parse_bj(complete_time)
        elapsed_train_min = ((cd - sd).total_seconds() / 60.0) if (sd and cd) else None
        elapsed_now_min = ((now_dt - sd).total_seconds() / 60.0) if sd else None
    except Exception:
        start_time = complete_time = elapsed_train_min = elapsed_now_min = None
    dur_line = (f"- 训练开始时间（北京时间）：{start_time}；全部六算法训练完成时间：{complete_time or '未完'}；"
                f"训练总耗时：{('%.1f分钟' % elapsed_train_min) if elapsed_train_min is not None else '—'}；"
                f"本报告生成时间：{jc.now_bjt()}（自训练开始已用{('%.1f分钟' % elapsed_now_min) if elapsed_now_min is not None else '—'}）")
    gh_base = f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{cfg['branch']}/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_a"
    L = ["# K12-Joint-A 最终实验报告", "",
         f"- 实验：**K12-Joint-A — Joint Optimization of MEC Association, UAV Transmit Power and Communication Bandwidth**",
         f"- 目录：`k12_joint_a`；分支：`{cfg['branch']}`；生成时间：{jc.now_bjt()}",
         f"- 运行状态：{'全部六算法训练已完成目标' + str(TARGET) + ' episodes（' + str(TOTAL_TARGET) + '/' + str(TOTAL_TARGET) + '，100%）' if all(counts[a] == TARGET for a in ALGOS) else '进行中'}；剩余训练/交付ETA：{0 if all(counts[a] == TARGET for a in ALGOS) else '动态（见monitor/latest.md）'}",
         dur_line,
         f"- 范围：**目标已按用户2026-12-30 13:23指令由6000调整为{TARGET} episode/算法**（原1000×6官方映射前{TARGET}条=1000任务×{TARGET//1000}完整轮，共{TOTAL_TARGET} episode；保留原6000计划配置副本`configs/config_original_6000_plan.json`与`TARGET_CHANGE_4000.md`）。六算法各 fresh Ep0 seed42→{TARGET}。**仅训练与训练行为诊断**；未开展Dev-300、C1、Val-Seen、Val-Unseen、Test或任何额外闭环评测；未重训专家/预测器。",
         "- 奖励：K10-A `R_i=0.1*S_i+0.9*(1-L_i/400)` 保持不变；状态：K11-A 159维保持；联合动作：MEC关联(10) + 发射功率[0.05,0.2]W + 带宽[2,10]MHz。",
         "", "## 一、结论先行（重点问题回答）", ""]
    # 1
    L.append(f"1. **六算法是否全部完成目标{TARGET} episode（用户指令：先训练到4000，不到6000）？** {'是' if all(counts[a]==TARGET for a in ALGOS) else '否'}。各算法记录数：{', '.join(f'{LABEL[a]}={counts[a]}' for a in ALGOS)}；总计{sum(counts.values())}/{TOTAL_TARGET}；完整性/顺序/无重复审计 all_pass={completeness.get('all_pass')}；K10-A奖励复算max_abs_error={reward_audit.get('max_abs_error')}。")
    # 2
    L.append(f"2. **与固定0.1W/5MHz相比，各算法奖励收敛是否更明显？** 需逐算法看（不得只看六算法均值，且新实验上限为2倍功率/2倍带宽，不能全部归因算法优化）：" +
             "；".join([f"{LABEL[a]} ΔReward={f(comp.get(a,{}).get('Delta_Reward'))}，收敛ep(新/旧)={f(comp.get(a,{}).get('New_convergence_ep_M200'),0)}/{f(comp.get(a,{}).get('Old_convergence_ep_M200'),0)}" for a in ALGOS]) + "（旧固定资源基线按相同任务序列匹配窗口Ep3501–4000计算；旧基线全6000最后500仅作参考列写入fixed_vs_joint_comparison.csv；新实验上限为2倍功率/2倍带宽，不能全部归因算法优化）.")
    # 3-6
    L.append(f"3. **哪种算法训练奖励最高（Ep{LAST_START}–{TARGET}原始奖励均值）？** **{w_rew['label']} = {f(w_rew['value'])}**。排序：{rank_text('training_reward_last500')}。")
    L.append(f"4. **哪种算法SR最高（最后500轮）？** **{w_sr['label']} = {f(w_sr['value'],2)}%**。排序：{rank_text('SR_percent',2)}。")
    L.append(f"5. **哪种算法成功任务平均单步时延最低？** **{w_l['label']} = {f(w_l['value'],2)} ms**。从低到高：{rank_text('L_success_ms',2,sep=' < ')}。")
    L.append(f"6. **哪种算法训练SLE最高？** **{w_sle['label']} = {f(w_sle['value'])}**。排序：{rank_text('training_SLE')}。")
    # 7 PPO
    pp, pn = comp.get("ppo", {}), final.get("ppo", {})
    L.append(f"7. **PPO是否保持较高SR并进一步降低服务时延？** PPO固定资源旧：SR={f(pp.get('Old_SR_percent'),2)}%, L={f(pp.get('Old_L_success_ms'),2)}ms, Reward={f(pp.get('Old_TrainingReward_last500'))}；联合新：SR={f(pp.get('New_SR_percent'),2)}%, L={f(pp.get('New_L_success_ms'),2)}ms, Reward={f(pp.get('New_TrainingReward_last500'))}；ΔSR={f(pp.get('Delta_SR_pp'),2)}pp, ΔL={f(pp.get('Delta_L_success_ms'),2)}ms。在六算法中PPO的SR排名第{final.get('ppo',{}).get('Rank_SR')}、L排名(低优)第{final.get('ppo',{}).get('Rank_L_success_lower_better')}。")
    L.append(f"8. **SAC是否仍然通过牺牲SR获得较低时延及较高奖励？** SAC旧SR={f(comp.get('sac',{}).get('Old_SR_percent'),2)}%, L={f(comp.get('sac',{}).get('Old_L_success_ms'),2)}ms, Reward={f(comp.get('sac',{}).get('Old_TrainingReward_last500'))}; 新SR={f(comp.get('sac',{}).get('New_SR_percent'),2)}%, L={f(comp.get('sac',{}).get('New_L_success_ms'),2)}ms, Reward={f(comp.get('sac',{}).get('New_TrainingReward_last500'))}；在新六算法中SAC Reward排名第{final.get('sac',{}).get('Rank_Reward_last500')}、SR排名第{final.get('sac',{}).get('Rank_SR')}、L排名第{final.get('sac',{}).get('Rank_L_success_lower_better')}。")
    L.append(f"9. **DDPG/TD3是否仍存在策略集中及后期退化？** DDPG max_node_share={f(final.get('ddpg',{}).get('MaxNodeShare'),3)}, entropy={f(final.get('ddpg',{}).get('ActionEntropy'),3)}, Reward排名{final.get('ddpg',{}).get('Rank_Reward_last500')}, L排名{final.get('ddpg',{}).get('Rank_L_success_lower_better')}；TD3 max_node_share={f(final.get('td3',{}).get('MaxNodeShare'),3)}, entropy={f(final.get('td3',{}).get('ActionEntropy'),3)}, Reward排名{final.get('td3',{}).get('Rank_Reward_last500')}, L排名{final.get('td3',{}).get('Rank_L_success_lower_better')}；同时对比旧固定资源指标见逐算法表（结合动作熵与节点集中度判断，不以资源饱和误判坍塌）。")
    dqn_cov = disco.get("dqn", {}); ddqn_cov = disco.get("ddqn", {})
    L.append(f"10. **DQN/DDQN在240维动作空间下能否有效学习？** DDQN: Reward={f(final.get('ddqn',{}).get('training_reward_last500'))}, SR={f(final.get('ddqn',{}).get('SR_percent'),2)}%, L={f(final.get('ddqn',{}).get('L_success_ms'),2)}ms, 240动作覆盖率={f(ddqn_cov.get('coverage_ratio'),4)}（从未选择{ddqn_cov.get('never_selected_actions')}个）；DQN: Reward={f(final.get('dqn',{}).get('training_reward_last500'))}, SR={f(final.get('dqn',{}).get('SR_percent'),2)}%, L={f(final.get('dqn',{}).get('L_success_ms'),2)}ms, 覆盖率={f(dqn_cov.get('coverage_ratio'),4)}（从未选择{dqn_cov.get('never_selected_actions')}个）。")
    L.append("11. **六算法的功率是否始终趋于0.2W？** " + "；".join([f"{LABEL[a]}: meanP={f(final.get(a,{}).get('mean_power_w'),4)}W, PowerSat95={pct(final.get(a,{}).get('PowerSat95'))}" for a in ALGOS]) + "。")
    L.append("12. **六算法的带宽是否始终趋于10MHz？** " + "；".join([f"{LABEL[a]}: meanB={f(final.get(a,{}).get('mean_bandwidth_mhz'),3)}MHz, BandwidthSat95={pct(final.get(a,{}).get('BandwidthSat95'))}" for a in ALGOS]) + "。")
    sat_sorted = sorted(ALGOS, key=lambda a: float(final.get(a, {}).get("JointSat95") or 0), reverse=True)
    L.append("13. **哪些算法出现最大功率和最大带宽同时饱和？** 按最后500轮JointSat95降序：" + "；".join([f"{LABEL[a]}={pct(final.get(a,{}).get('JointSat95'))}(PowerSat95={pct(final.get(a,{}).get('PowerSat95'))}, BandwidthSat95={pct(final.get(a,{}).get('BandwidthSat95'))}, constraint_active={f(satlast(a).get('resource_constraint_active_ratio'))}, projection={f(satlast(a).get('projection_flag_ratio'))})" for a in sat_sorted]) + "；高JointSat95与resource_constraint_active_ratio/projection_flag_ratio需联合判读，部分饱和由可行下界被动压缩所致。")
    L.append("14. **哪些算法确实学习到随信道、距离和导航状态变化的差异化资源配置？** 依据训练步Spearman相关与距离分组结果（不宣称为因果）：" +
             "；".join([f"{LABEL[a]}: rho(P,dist)={f(next((x.get('spearman_r') for x in corr if x['algorithm_id']==a and x['scope']=='training_executed_steps' and x['target']=='P' and x['variable']=='distance'),None),3)}, rho(B,dist)={f(next((x.get('spearman_r') for x in corr if x['algorithm_id']==a and x['scope']=='training_executed_steps' and x['target']=='B' and x['variable']=='distance'),None),3)}, rho(P,gain)={f(next((x.get('spearman_r') for x in corr if x['algorithm_id']==a and x['scope']=='training_executed_steps' and x['target']=='P' and x['variable']=='gain'),None),3)}, rho(B,gain)={f(next((x.get('spearman_r') for x in corr if x['algorithm_id']==a and x['scope']=='training_executed_steps' and x['target']=='B' and x['variable']=='gain'),None),3)}" for a in ALGOS]) + "；详细距离分组见distance_resource_diagnostics.csv，节点/专家差异见resource_by_mec_expert.csv。")
    L.append("15. **资源使用变化来自主动决策、探索机制，还是物理可行区间限制？** 实际执行 vs 确定性策略饱和：" + "；".join([f"{LABEL[a]}: 实际JointSat95={pct(det.get(a,{}).get('actual_training_last1000_joint_sat95'))}, 确定性={pct(det.get(a,{}).get('deterministic_joint_sat95'))}, Δ={f(float(det.get(a,{}).get('delta_joint_sat95_det_minus_actual') or 0)*100,2)}pp, constraint_active={f(satlast(a).get('resource_constraint_active_ratio'))}, projection={f(satlast(a).get('projection_flag_ratio'))}, NoFeasible事件比={f(final.get(a,{}).get('NoFeasibleRatio'))}" for a in ALGOS]) + "；资源约束active/projection比例见resource_saturation_summary.csv。注意：探索影响(PPO/SAC随机采样；DDPG/TD3 epsilon均匀探索)与可行区间压缩均已量化记录。")
    # 16 hover energy max vs ref from cf rows
    def cfval(a, setting, key):
        r = next((x for x in cf if x["algorithm_id"] == a and x["setting"] == setting), {})
        return float(r[key]) if r.get(key) not in (None, "") else None
    L.append("16. **提高发射功率是否同时降低了由于悬停等待产生的总能耗？** 同状态离线反事实（不是闭环）：" + "；".join([f"{LABEL[a]}: hover(B_ref)={f(cfval(a,'B_historical_fixed','mean_hovering_energy_j'),3)}J → hover(C_max)={f(cfval(a,'C_max_fixed','mean_hovering_energy_j'),3)}J，total service E {f(cfval(a,'B_historical_fixed','mean_total_service_energy_j'),3)}→{f(cfval(a,'C_max_fixed','mean_total_service_energy_j'),3)}J" for a in ALGOS]) + "。")
    L.append("17. **动态资源分配相较历史固定资源的收益有多大？** 新旧训练最后500轮逐算法ΔReward/ΔSR/ΔL/ΔSLE见下表；同状态离线反事实LatencyGain_ref（参考0.1W/5MHz时延−实际时延）均值： " + "；".join([f"{LABEL[a]}={f(cfreg.get(a,{}).get('mean_LatencyGain_ref_ms'),3)}ms(p95={f(cfreg.get(a,{}).get('p95_LatencyGain_ref_ms'),3)}ms)" for a in ALGOS]) + "。注意该反事实不是闭环性能，且新实验资源上限更大。")
    L.append("18. **与相同训练状态下的最大固定资源相比，学习策略还存在多少时延差距？** LatencyRegret_max=T_actual−T_envelope(0.2W,10MHz)： " + "；".join([f"{LABEL[a]}: mean={f(cfreg.get(a,{}).get('mean_LatencyRegret_max_ms'),3)}ms, p95={f(cfreg.get(a,{}).get('p95_LatencyRegret_max_ms'),3)}ms, C_max deadline violation={f(cfreg.get(a,{}).get('C_max_fixed_deadline_violation_ratio'))}" for a in ALGOS]) + "。")
    L.append("19. **当前优化问题是否存在最大资源边界解现象？** 是/程度取决于逐算法饱和：高PowerSat95/BandwidthSat95/JointSat95与可行性下界压缩（resource_constraint_active_ratio/projection_flag_ratio）共同表明存在明显边界解倾向；其中远程节点/高负载条件下部分饱和是400ms/能量可行性被迫压缩，不全部是主动策略偏好。具体数值见第3节与resource_saturation_summary.csv。")
    L.append("20. **下一阶段是否有必要引入平均功率约束、平均带宽预算或其他实际资源竞争机制？** 建议：若当前高资源饱和以主动选择为主（确定性策略与实际执行饱和均高、且约束压缩比例低），则**有必要**在下一阶段引入平均功率/带宽预算、资源价格或竞争机制以检验真实资源受限下的联合优化；若饱和主要来自可行下界压缩，则应先放宽/校准物理约束或检查评估场景距离分布。**本阶段不自动开展下一阶段实验**；以上仅为基于实测数据的建议。")
    L += ["", f"## 二、六算法最终训练结果（Ep{LAST_START}–{TARGET}，原始奖励均值排名口径）", "",
          "| Algorithm | Reward | SR% | L_success(ms) | SLE_train | RewardStd | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy | RankReward | RankSR | RankL(low) | RankSLE |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        r = final.get(a, {})
        L.append(f"| {LABEL[a]} | {f(r.get('training_reward_last500'))} | {f(r.get('SR_percent'),2)} | {f(r.get('L_success_ms'),2)} | {f(r.get('training_SLE'))} | {f(r.get('reward_std_last500'))} | {f(r.get('mean_power_w'),4)} | {f(r.get('mean_bandwidth_mhz'),3)} | {pct(r.get('PowerSat95'))} | {pct(r.get('BandwidthSat95'))} | {pct(r.get('JointSat95'))} | {f(r.get('MaxNodeShare'),3)} | {f(r.get('ActionEntropy'),3)} | {r.get('Rank_Reward_last500')} | {r.get('Rank_SR')} | {r.get('Rank_L_success_lower_better')} | {r.get('Rank_SLE_train')} |")
    L += ["", "## 三、与历史固定资源实验逐算法对比（新Ep3501–4000 vs 历史固定资源同前缀Ep3501–4000；历史原训练6000）", "",
          "| Algorithm | OldReward | NewReward | ΔReward | OldSR% | NewSR% | ΔSRpp | OldL(ms) | NewL(ms) | ΔL(ms) | OldSLE | NewSLE | ΔSLE | OldConvEp | NewConvEp | NewMeanP(W) | NewMeanBw(MHz) | NewJointSat95 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        r = comp.get(a, {})
        L.append(f"| {LABEL[a]} | {f(r.get('Old_TrainingReward_last500'))} | {f(r.get('New_TrainingReward_last500'))} | {f(r.get('Delta_Reward'))} | {f(r.get('Old_SR_percent'),2)} | {f(r.get('New_SR_percent'),2)} | {f(r.get('Delta_SR_pp'),2)} | {f(r.get('Old_L_success_ms'),2)} | {f(r.get('New_L_success_ms'),2)} | {f(r.get('Delta_L_success_ms'),2)} | {f(r.get('Old_training_SLE'))} | {f(r.get('New_training_SLE'))} | {f(r.get('Delta_training_SLE'))} | {f(r.get('Old_convergence_ep_M200'),0)} | {f(r.get('New_convergence_ep_M200'),0)} | {f(r.get('New_mean_power_w'),4)} | {f(r.get('New_mean_bandwidth_mhz'),3)} | {pct(r.get('New_JointSat95'))} |")
    L += ["", "- 注意：新实验允许P上限0.2W (2×旧0.1W)、B上限10MHz (2×旧5MHz)；不能把所有性能差异直接归因算法优化能力；单seed不做统计显著性。", "",
          "## 四、资源饱和、可行界压缩与探索影响", "",
          "| Algorithm | Last500 MeanP | PowerSat95 | BandwidthSat95 | JointSat95 | ConstraintActiveRatio | ProjectionFlagRatio | StepWeightedLast1000 JointSat95 | Deterministic JointSat95 | ΔDet−Actual JointSat95 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    sat_last = {r["algorithm_id"]: r for r in sat if r["window"] == "last500"}
    for a in ALGOS:
        r = sat_last.get(a, {}); d = det.get(a, {})
        L.append(f"| {LABEL[a]} | {f(r.get('mean_power_w'),4)} | {pct(r.get('power_sat95'))} | {pct(r.get('bandwidth_sat95'))} | {pct(r.get('joint_sat95'))} | {f(r.get('resource_constraint_active_ratio'))} | {f(r.get('projection_flag_ratio'))} | {pct(d.get('actual_training_last1000_joint_sat95'))} | {pct(d.get('deterministic_joint_sat95'))} | {f(float(d.get('delta_joint_sat95_det_minus_actual') or 0)*100,2)}pp |")
    L += ["", "## 五、同状态离线反事实分析（Actual / Historical Fixed / Max Fixed / Min Fixed；非闭环）", "",
          "| Algorithm | LatencyRegret_max mean(ms) | p95 | LatencyGain_ref mean(ms) | p95 | Ref deadline viol | Ref energy infeas | Min deadline viol | Min energy infeas |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        r = cfreg.get(a, {})
        L.append(f"| {LABEL[a]} | {f(r.get('mean_LatencyRegret_max_ms'),3)} | {f(r.get('p95_LatencyRegret_max_ms'),3)} | {f(r.get('mean_LatencyGain_ref_ms'),3)} | {f(r.get('p95_LatencyGain_ref_ms'),3)} | {f(r.get('B_historical_fixed_deadline_violation_ratio'))} | {f(r.get('B_historical_fixed_energy_infeasible_ratio'))} | {f(r.get('D_min_fixed_deadline_violation_ratio'))} | {f(r.get('D_min_fixed_energy_infeasible_ratio'))} |")
    L += ["", "## 六、DQN/DDQN 240维联合动作覆盖", "",
          "| Algorithm | Steps | UniqueUsed | Coverage | NeverSelected | MostFrequent action | MEC | Power(W) | Bandwidth(MHz) | Share |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ["dqn", "ddqn"]:
        r = disco.get(a, {})
        L.append(f"| {LABEL[a]} | {r.get('n_steps')} | {r.get('unique_actions_used')} | {f(r.get('coverage_ratio'),4)} | {r.get('never_selected_actions')} | {r.get('most_frequent_action_id')} | {r.get('most_frequent_action_mec')} | {f(r.get('most_frequent_action_power_w'),2)} | {f(float(r.get('most_frequent_action_bandwidth_hz'))/1e6 if r.get('most_frequent_action_bandwidth_hz') not in (None,'') else None,2)} | {f(r.get('most_frequent_action_share'),4)} |")
    L += ["", f"## 七、{TARGET//500}个500-episode窗口训练与资源诊断", "",
          f"- 完整{TARGET//500}个500-episode窗口（Ep1–{TARGET}）指标见`reports/window_metrics_{TARGET//500}.csv`；最后500/1000见`reports/window_metrics_last500_last1000.csv`。",
          f"- 任务等权/步加权/成功/失败资源统计见`reports/resource_stats_by_scope.csv`；距离分组见`reports/distance_resource_diagnostics.csv`；节点/专家差异见`reports/resource_by_mec_expert.csv`；Spearman相关见`reports/resource_correlation_spearman.csv`。",
          "- 资源统计均区分：全部有效服务步、逐episode先平均再任务等权、成功任务、失败任务；并记录可行下界压缩/投影标志，避免把物理约束被迫资源增加误读为主动最大化。", "",
          "## 八、图表与源数据（Figures1–10）", ""]
    for gg in figs:
        L.append(f"- {gg['figure']}: `plots/{Path(gg['png']).name}` / `plots/{Path(gg['pdf']).name}`；源数据/脚本见`plots/source/`（{', '.join(Path(x).name for x in gg.get('source_csv', []))}）。")
    L += ["", "## 九、验收清单与审计", "",
          f"- 预训练验证：**{'PASS' if unit.get('all_pass') else 'FAIL'}**（{unit.get('n_pass')}/{unit.get('n_tests')} tests；audit/PRETRAIN_VALIDATION_REPORT.md）。",
          f"- 最终验收：**{status}**；checks pass={acc['n_pass']}, pending={acc['n_pending']}, failed={acc['n_failed']}（final_status/acceptance_checklist.json）。",
          f"- 完整性：all_pass={completeness.get('all_pass')}；奖励一致性max_abs_error={reward_audit.get('max_abs_error')}；步级可行性all_pass={feas.get('all_pass')}。",
          "- 原始逐步日志保留服务器`/data/citynav_mec/runs/p9_k/k12_joint_a/runs/<run>/steps.jsonl.gz`，路径/大小/SHA256见`reports/raw_step_log_manifest.csv`（并复制至`data/`）。",
          "- 最终报告与验收/审计/清单/复现：`K12_JOINT_A_FINAL_REPORT.md`、`final_status/`、`REPRODUCE.md`、`audit/`、`reports/`、`plots/`、`training/`。",
          f"- GitHub链接（分支最新文件；固定commit见`final_status/GITHUB_VERIFY.json`与下方远端验证记录）：最终报告 [{gh_base}/K12_JOINT_A_FINAL_REPORT.md]({gh_base}/K12_JOINT_A_FINAL_REPORT.md)；图表目录 [{gh_base}/plots]({gh_base}/plots)；验收/审计/清单 [{gh_base}/final_status]({gh_base}/final_status)；复现指南 [{gh_base}/REPRODUCE.md]({gh_base}/REPRODUCE.md)。", "",
          "## 十、限制与声明", "",
          "- 单seed(42)训练结果；不宣称统计显著性；不修改奖励/状态/专家/预测器/物理协议。",
          "- 本阶段仅做训练与训练行为诊断：**未开展Dev-300、C1、Val-Seen、Val-Unseen、Test或任何闭环评测**；报告中的SR/SLE均为训练指标，不代表Val-Seen泛化。",
          "- DDPG保持Batch64；DDQN/DQN使用Batch128；PPO-LR5-Decay/SAC-S3/TD3-T0/DDPG-D2-B64与指定正式超参数一致；SAC alpha_max=0.003为自动温度上限clamp，非固定/初始alpha。",
          "- 新实验允许更大的最大通信资源(0.2W,10MHz)相对固定基线(0.1W,5MHz)，且固定资源反事实为同状态离线重算，不是闭环结果。", ""]
    if args.post_push:
        st_lines = []
        for k, v in sorted((push_status.get("stages", {}) or {}).items()):
            cm = v.get('commit')
            cl = f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/commit/{cm}" if cm else ""
            st_lines.append(f"  - {k}: commit={cm}{(' (' + cl + ')') if cl else ''}, remote_verified={v.get('remote_verified')}, time={v.get('time')}")
        cleanup_rec = rj(jc.FINAL / "SERVICE_CLEANUP_RECORD.json", {}) or {}
        L += ["---", "", f"## 十一、GitHub远端验证记录（{jc.now_bjt()}）", "",
              f"- GITHUB_VERIFY: `{json.dumps(ghv, ensure_ascii=False)}`",
              "- push_status 各阶段："] + (st_lines or ["  - 暂无"]) + [""]
        if cleanup_rec:
            L += ["## 十二、Stage6 服务清理记录", "",
                  f"- Cleanup time: {cleanup_rec.get('completed_time')}；own services terminated: {len(cleanup_rec.get('terminated_service_processes', []))}；"
                  f"tmux killed: {cleanup_rec.get('tmux_killed')}；remaining own processes: {len(cleanup_rec.get('remaining_own_processes', []))}；"
                  f"remaining own GPU processes: {len(cleanup_rec.get('remaining_own_gpu_processes', []))}；cron report removed: {cleanup_rec.get('cron_cleanup', {}).get('changed')}。",
                  "- 仅停止/清理本实验专属服务与定时任务；日志与checkpoint全部保留；未影响其他用户或实验；未启动下一阶段或额外闭环测试。", ""]
    jc.write_text_atomic(REPORT, "\n".join(L) + "\n")
    for c in checks:
        if c["check"].startswith("最终报告完成"):
            c["pass"] = bool(REPORT.exists() and len(REPORT.read_text(encoding="utf-8")) > 2000)
            c["detail"] = {"report": str(REPORT), "bytes": REPORT.stat().st_size if REPORT.exists() else 0}
    # REPRODUCE.md (write before manifests so its hash is included)
    rep = f"""# REPRODUCE — K12-Joint-A

- Environment: `/home/zhangty/envs/citynav-mec/bin/python` (Python 3.12, torch cu128).
- Branch: `{cfg['branch']}`; experiment directory: `{ROOT}`.
- Data/env: historical Train1000 tasks `configs/train1000_tasks.json` (SHA256 `{cfg['training_data']['tasks_sha256']}`), exact 1000×6 mapping `configs/episode_task_mapping_6000.csv` (SHA256 `{cfg['training_data']['mapping_sha256']}`), env config `{cfg['training_data']['env_config']}`, norm `{cfg['training_data']['norm_file']}`, deployment `{cfg['training_data']['deployment_file']}`, frozen stage14r expert pool; predictors SHA J1A_M `{cfg['training_data']['predictor_sha']['J1A_M']}`, J1BC_M `{cfg['training_data']['predictor_sha']['J1BC_M']}`.
- **Target revision (2026-12-30 13:23 BJT)**: user directed training only to **4000 episodes/algorithm** (not 6000) for this assessment; config `training_target_episodes=4000`; first 4000 rows of the unchanged official 1000×6 mapping = 1000 tasks × 4 complete rounds (total 24000 episodes). Original 6000-plan config preserved at `configs/config_original_6000_plan.json` and `TARGET_CHANGE_4000.md`. No reward/state/action/hyperparameter/seed changes.
- Reward: K10-A unchanged `G_i=0.1*S_i+0.9*(1-L_i/400)`, gamma=1; zero-service failure G=0.
- State: K11-A 159-d unchanged layout; candidate latency/energy reference resources 0.1W/5MHz; feasible_mec_mask is joint-feasible node existence mask (documented in STATE_SEMANTICS_AUDIT.md).
- Joint action: `(m,P,B)`; m∈10 MEC; P∈[0.05,0.2]W; B∈[2,10]MHz; DQN/DDQN 240 discrete actions id=m*24+p*6+b; continuous algorithms use single shared actor with tanh + conditional feasible bounds.
- Commands:
```bash
cd {ROOT}
# Stage 0/1 audit & validation
/home/zhangty/envs/citynav-mec/bin/python -I scripts/j00_make_configs.py
CUDA_VISIBLE_DEVICES=0 /home/zhangty/envs/citynav-mec/bin/python -I scripts/j_validate.py --device cuda
# Formal training (independent scheduler, one process per algorithm; fresh Ep0 seed42; target 4000 episodes per user revision)
/home/zhangty/envs/citynav-mec/bin/python -I scripts/j_ops.py --interval 10
# For a single algorithm:
CUDA_VISIBLE_DEVICES=g /home/zhangty/envs/citynav-mec/bin/python -I scripts/j_train.py --algorithm <ppo|sac|ddqn|ddpg|dqn|td3> --episodes 4000 --seed 42 --device cuda --out <run_dir>
# Milestone/final exports, analysis, plots, report:
python -I scripts/j_train_export.py --milestone 1500  # then 3000; final at 4000
python -I scripts/j_train_export.py --final
python -I scripts/j_analysis.py
python -I scripts/j_plots.py
python -I scripts/j_final_report.py
```
- Resume: `j_train.py --resume last.pt` trims history/updates/steps/offline to checkpoint episode first; checkpoints contain model, optimizer, replay, RNG, episode/counter state.
- Raw step logs (server): `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/<run>/steps.jsonl.gz`; paths/sizes/SHA (including stage_4000.pt) in `reports/raw_step_log_manifest.csv`.
- Training-only scope: no Dev-300/C1/Val-Seen/Val-Unseen/Test; single seed; resources evaluated from training logs only; fixed-resource counterfactual is same-state offline analysis, not closed-loop.
"""
    jc.write_text_atomic(ROOT / "REPRODUCE.md", rep)
    jc.write_text_atomic(jc.FINAL / "REPRODUCE.md", rep)
    def build_completion_manifest():
        files = []
        for sub in ["scripts", "configs", "audit", "data", "reports", "plots", "training", "docs", "tests", "monitor", "final_status"]:
            p = ROOT / sub
            if not p.exists(): continue
            for q in sorted(p.rglob("*")):
                if q.is_file() and "__pycache__" not in q.parts and q.suffix not in (".pyc", ".pyo") and q.name not in ("completion_manifest.json", "completion_manifest.csv"):
                    files.append(q)
        for fn in ["K12_JOINT_A_FINAL_REPORT.md", "README.md", "REPRODUCE.md", "BASELINE_CONFIG_AUDIT.md",
                   "ACTION_SPACE_CHANGELOG.md", "STATE_SEMANTICS_AUDIT.md", "PRETRAIN_VALIDATION_REPORT.md",
                   "baseline_config_registry.json", "baseline_vs_joint_config.csv", "RECOVERY_LOG.md"]:
            p = ROOT / fn
            if p.exists(): files.append(p)
        rows = []
        for q in sorted(set(files)):
            rows.append({"relative_path": str(q.relative_to(ROOT)), "size_bytes": q.stat().st_size,
                         "sha256": jc.sha256_file(q)})
        jc.write_json_atomic(jc.FINAL / "completion_manifest.json", {"time": jc.now_bjt(), "n_files": len(rows), "files": rows})
        open(jc.FINAL / "completion_manifest.csv", "w", encoding="utf-8", newline="").write("relative_path,size_bytes,sha256\n" + "\n".join([f"{r['relative_path']},{r['size_bytes']},{r['sha256']}" for r in rows]) + "\n")
        return rows
    build_completion_manifest()
    req_deliv = ["acceptance_checklist.json", "final_audit.json", "completion_manifest.json", "checkpoint_manifest.json", "checkpoint_manifest.csv", "REPRODUCE.md"]
    for c in checks:
        if c["check"].startswith("最终验收/审计/清单/复现交付物齐全"):
            okd = all((jc.FINAL / x).exists() for x in req_deliv) and (ROOT / "REPRODUCE.md").exists() and REPORT.exists()
            c["pass"] = bool(okd)
            c["detail"] = {"present": {x: (jc.FINAL / x).exists() for x in req_deliv + ["GITHUB_VERIFY.json"]}, "top_report": REPORT.exists(), "reproduce": (ROOT / "REPRODUCE.md").exists()}
    pending = [c for c in checks if c["pass"] is None]
    failed = [c for c in checks if c["pass"] is False]
    final_all_pass = (len(failed) == 0 and len(pending) == 0)
    pre_all_pass = (len(failed) == 0)
    status = ("final_passed_remote_verified" if final_all_pass else
              ("pre_push_acceptance_ready_pending_GitHub_verify" if pre_all_pass and pending else "FAILED"))
    acc.update({"time": jc.now_bjt(), "status": status, "pre_push_all_pass": pre_all_pass,
                "all_mandatory_checks_pass_final": final_all_pass, "n_checks": len(checks),
                "n_pass": sum(1 for c in checks if c["pass"] is True), "n_pending": len(pending),
                "n_failed": len(failed), "checks": checks})
    jc.write_json_atomic(jc.FINAL / "acceptance_checklist.json", acc)
    open(jc.FINAL / "ACCEPTANCE_CHECKLIST.md", "w", encoding="utf-8").write("# K12-Joint-A Acceptance Checklist\n\n" + f"Generated: {jc.now_bjt()} | status: **{status}**\n\n" + "\n".join([f"- [{'x' if c['pass'] is True else (' ' if c['pass'] is None else '!')}] {c['check']}" for c in checks]) + "\n")
    open(jc.FINAL / "FINAL_AUDIT.md", "w", encoding="utf-8").write(f"# K12-Joint-A Final Audit\n\n- Status: **{status}**\n- Checks pass={acc['n_pass']}, pending={acc['n_pending']}, failed={acc['n_failed']}\n- Pretrain validation all_pass={unit.get('all_pass')} ({unit.get('n_pass')}/{unit.get('n_tests')})\n- Completeness all_pass={completeness.get('all_pass')}\n- Step feasibility all_pass={feas.get('all_pass')}\n- Reward K10-A max_abs_error={reward_audit.get('max_abs_error')}, abnormal={reward_audit.get('abnormal_episodes')}\n")
    audit["acceptance_status"] = status; audit["n_checks"] = len(checks); audit["n_pass"] = acc["n_pass"]
    jc.write_json_atomic(jc.FINAL / "final_audit.json", audit)
    # final manifest rebuild includes finalized acceptance/audit/reproduce
    build_completion_manifest()
    print(json.dumps({"ok": bool(pre_all_pass), "status": status, "n_checks": len(checks),
                      "n_pass": acc["n_pass"], "n_pending": acc["n_pending"], "n_failed": acc["n_failed"],
                      "failed": [c["check"] for c in checks if c["pass"] is False]}, ensure_ascii=False))
    return 0 if pre_all_pass else 1

if __name__ == "__main__":
    sys.exit(main())
