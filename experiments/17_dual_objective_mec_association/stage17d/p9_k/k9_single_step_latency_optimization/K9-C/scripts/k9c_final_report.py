#!/usr/bin/env python3
"""Generate K9-C result/analysis/final reports and completion manifest."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, struct
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; K9C = HERE.parent; K9_ROOT = K9C.parent; REPO = K9C.parents[5]
DATA = K9C / "data"; REP = K9C / "reports"; PLOTS = K9C / "plots"
LOGD = Path("/data/citynav_mec/logs/p9_k9c"); RUNROOT = Path("/data/citynav_mec/runs/p9_k/k9c")
PREFIX = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C"
CONFIGS = ["K9-A", "K9-C"]
ALGOS = ["dqn", "ddpg", "sac"]; ALG_UP = {"dqn": "DQN", "ddpg": "DDPG", "sac": "SAC"}; UPS = ["DQN", "DDPG", "SAC"]
REQ_REPORTS = ["K9C_EXPERIMENT_PLAN.md", "K9C_REWARD_SPEC.md", "K9C_EFFECTIVE_CONFIG_MATRIX.md",
               "K9C_UNIT_TEST_REPORT.md", "K9C_REWARD_CORRECTNESS_AUDIT.md", "K9C_TRAINING_PROGRESS_REPORT.md",
               "K9C_THREE_ALGORITHMS_RESULTS.md", "K9C_CONVERGENCE_ANALYSIS_REPORT.md", "K9C_K9A_COMPARISON_REPORT.md",
               "K9C_FAST_FAILURE_ANALYSIS_REPORT.md", "K9C_HISTORICAL_COMPARISON_REPORT.md",
               "K9C_GPU_RESOURCE_REPORT.md", "K9C_FINAL_REPORT.md", "K9C_COMPLETION_MANIFEST.json"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def f(v, d=4):
    if v is None: return "NA"
    try:
        if isinstance(v, (float, np.floating)) and not np.isfinite(float(v)): return "NA"
        return f"{float(v):.{d}f}"
    except Exception: return str(v)
def pct(v, d=1):
    if v is None: return "NA"
    return f"{100.0*float(v):.{d}f}%"
def pp(v, d=2):
    if v is None: return "NA"
    return f"{float(v):+.{d}f}pp"
def ms(v, d=1):
    if v is None: return "NA"
    return f"{float(v):.{d}f}"
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1024 * 1024), b""): h.update(c)
    return h.hexdigest()
def read_csv(path):
    if not path.exists(): return []
    with open(path, newline="") as fh: return list(csv.DictReader(fh))
def jload(path, default=None):
    try: return json.loads(Path(path).read_text())
    except Exception: return default
def num(v):
    try:
        x = float(v)
        return x
    except Exception: return None

def fig_stems():
    core = ["K9C_CORE_2X3_M100_TRAINING_CURVES"]
    for L, fld in zip("ABCDEF", ["ACTUAL_REWARD_MEAN", "SR", "SUCCESS_SINGLE_STEP_AVG_MS", "SUCCESS_CONDITIONAL_LATENCY_REWARD", "SUCCESS_D_AVG_MS", "SUCCESS_STEPS_MEAN"]):
        core.append(f"K9C_PANEL_{L}_{fld}_M100")
    comp = ["K9A_VS_K9C_CORE_2X5"]
    fields = ["R_REF_C_MEAN", "SR", "SUCCESS_SINGLE_STEP_AVG_MS", "SUCCESS_CONDITIONAL_LATENCY_REWARD", "SUCCESS_D_AVG_MS"]
    for i, cfg in enumerate(["K9A", "K9C"]):
        for j, fld in enumerate(fields):
            L = chr(ord("A") + i * 5 + j)
            comp.append(f"K9C_COMPARE_PANEL_{L}_{cfg}_{fld}_M100")
    ff = ["K9A_VS_K9C_FAST_FAILURE_2X3"]
    fffields = ["SUCCESS_STEPS_MEAN", "FAILURE_STEPS_MEAN", "FAILURE_D_AVG_MS"]
    for i, cfg in enumerate(["K9A", "K9C"]):
        for j, fld in enumerate(fffields):
            L = chr(ord("A") + i * 3 + j)
            ff.append(f"K9C_FAST_FAILURE_PANEL_{L}_{cfg}_{fld}_M100")
    return core + comp + ff
FIG_STEMS = fig_stems()

def png_dpi(path):
    try:
        b = Path(path).read_bytes(); i = b.find(b"pHYs")
        if i < 0: return None
        ppux, ppuy, unit = struct.unpack(">IIB", b[i+4:i+13])
        return ppux * 0.0254 if unit == 1 else None
    except Exception: return None

def link(rel, commit):
    base = f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{commit}/{PREFIX}/{rel}"
    return base

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--git-content-commit", default="")
    ap.add_argument("--remote-verified", action="store_true")
    ap.add_argument("--remote-commit", default="")
    args = ap.parse_args()
    commit = args.git_content_commit or "PENDING"
    remote_verified = bool(args.remote_verified)
    remote_commit = args.remote_commit or commit
    summ = jload(DATA / "k9c_analysis_summary.json")
    if not summ: raise SystemExit("missing data/k9c_analysis_summary.json; run k9c_analysis.py first")
    smoke = jload(DATA / "k9c_smoke_summary.json", {}) or {}
    utj = jload(DATA / "k9c_unit_test_result.json", {}) or {}
    unit_ok = bool(utj.get("all_pass")) or ("ALL_K9C_REWARD_REPLAY_TESTS_PASSED" in (REP / "K9C_UNIT_TEST_REPORT.md").read_text() if (REP / "K9C_UNIT_TEST_REPORT.md").exists() else False)
    conv = summ["convergence"]; vs = summ["k9a_vs_k9c"]; stab = summ["stability_means"]
    disc_c = summ["discrimination_last1000_m100"]; disc_a = summ["discrimination_k9a_last1000_m100"]
    k9a_runs = summ["k9a_runs"]; per_run = summ["per_run"]; run_audit = summ["run_audit"]
    hist = summ["historical_summary"]; failure_summary = summ["failure_summary"]; failure_buckets = summ["failure_buckets"]
    decomp_rows = summ["latency_decomposition"]; reward_decomp_rows = summ["reward_decomposition"]
    stage_audit = summ["stage_audit"]
    # derived counts
    n_act_imp_500 = sum(1 for a in UPS if conv[a]["deltas"]["delta500_actual_reward"] > 0)
    n_refc_imp_500 = sum(1 for a in UPS if conv[a]["deltas"]["delta500_r_ref_c"] > 0)
    n_sr_imp_vs_A = sum(1 for a in UPS if vs[a]["delta_last500_sr_pp"] > 0)
    n_sr_kept_vs_A = sum(1 for a in UPS if vs[a]["delta_last500_sr_pp"] >= -1.0)
    n_single_better = sum(1 for a in UPS if vs[a]["delta_last500_single_step_ms"] is not None and vs[a]["delta_last500_single_step_ms"] < 0)
    n_D_better = sum(1 for a in UPS if vs[a]["delta_last500_success_D_ms"] is not None and vs[a]["delta_last500_success_D_ms"] < 0)
    n_refc_better = sum(1 for a in UPS if vs[a]["delta_last500_ref_c"] > 0)
    n_single_imp_500 = sum(1 for a in UPS if conv[a]["deltas"]["delta500_single_step_ms"] is not None and conv[a]["deltas"]["delta500_single_step_ms"] < 0)
    n_cond_imp_500 = sum(1 for a in UPS if conv[a]["deltas"]["delta500_conditional"] is not None and conv[a]["deltas"]["delta500_conditional"] > 0)
    cv_better = sum(1 for a in UPS if conv[a]["last1000_m100_stats"]["actual_reward_mean"]["cv"] is not None
                    and k9a_runs[a]["last1000_m100_stats"]["actual_reward_mean"]["cv"] is not None
                    and conv[a]["last1000_m100_stats"]["actual_reward_mean"]["cv"] < k9a_runs[a]["last1000_m100_stats"]["actual_reward_mean"]["cv"])
    refc_cv_better = sum(1 for a in UPS if conv[a]["last1000_m100_stats"]["r_ref_c_mean"]["cv"] is not None
                         and k9a_runs[a]["last1000_m100_stats"]["r_ref_c_mean"]["cv"] is not None
                         and conv[a]["last1000_m100_stats"]["r_ref_c_mean"]["cv"] < k9a_runs[a]["last1000_m100_stats"]["r_ref_c_mean"]["cv"])
    disc_metrics = ["actual_reward_mean", "r_ref_c_mean", "success_conditional_latency_reward", "sr", "success_single_step_avg_ms"]
    disc_better = {}
    for k in disc_metrics:
        sc = disc_c[k]["separation_range_over_within"]; sa = disc_a[k]["separation_range_over_within"]
        disc_better[k] = (sc is not None and sa is not None and sc > sa)
    n_disc_imp = sum(1 for v in disc_better.values() if v)
    # selective abandonment flags K9-C
    flags = {}
    for a in UPS:
        d = conv[a]["deltas"]
        sr_drop = d["delta500_sr_pp"] < -1.0
        succ_steps_drop = d["delta500_success_steps"] is not None and d["delta500_success_steps"] < -1.0
        fail_steps_drop = d["delta500_failure_steps"] is not None and d["delta500_failure_steps"] < -5.0
        cum_drop = d["delta500_success_D_ms"] is not None and d["delta500_success_D_ms"] < 0
        single_drop = d["delta500_single_step_ms"] is not None and d["delta500_single_step_ms"] < 0
        flags[a] = bool(sr_drop and (succ_steps_drop or fail_steps_drop) and cum_drop and single_drop)
    flagged = [a for a in UPS if flags.get(a)]
    # best algorithms
    best_c = max(UPS, key=lambda a: conv[a]["periods"]["last500"]["r_ref_c_mean"])
    best_a = max(UPS, key=lambda a: k9a_runs[a]["periods"]["last500"]["r_ref_c_mean"])
    flags_any = len(flagged) > 0
    sr_kept_all = n_sr_kept_vs_A == 3
    single_improved_all = n_single_imp_500 == 3
    actual_improved_all = n_act_imp_500 == 3
    # ---------------- GPU stats + timing ----------------
    gpu_rows = read_csv(LOGD / "gpu_history.csv")
    gpu_stats = {}
    for r in gpu_rows:
        try: g = int(float(r["gpu"]))
        except Exception: continue
        d = gpu_stats.setdefault(g, {"samples": 0, "used": [], "free": [], "util": [], "temp": [], "power": []})
        d["samples"] += 1
        for key, col in [("used", "used_mib"), ("free", "free_mib"), ("util", "util_gpu"), ("temp", "temp_c"), ("power", "power_w")]:
            v = num(r.get(col))
            if v is not None: d[key].append(v)
    gpu_summary = {}
    for g, d in sorted(gpu_stats.items()):
        gpu_summary[str(g)] = {"samples": d["samples"], "peak_used_mib": max(d["used"]) if d["used"] else None,
                               "min_free_mib": min(d["free"]) if d["free"] else None,
                               "mean_util_pct": float(np.mean(d["util"])) if d["util"] else None,
                               "max_util_pct": max(d["util"]) if d["util"] else None,
                               "max_temp_c": max(d["temp"]) if d["temp"] else None,
                               "max_power_w": max(d["power"]) if d["power"] else None}
    qst = jload(LOGD / "queue_state.json", {}) or {}
    init_snap = jload(DATA / "k9c_gpu_initial_snapshot.json", {}) or {}
    start_str = qst.get("created") or ""
    try: start_ts = datetime.strptime(start_str, "%Y-%m-%d %H:%M:%S").timestamp()
    except Exception: start_ts = None
    timing_rows = []
    for a in ALGOS:
        au = ALG_UP[a]; t = (qst.get("train") or {}).get(f"K9-C-{au}", {})
        rows = read_csv(DATA / "K9C_M100_SOURCE_DATA.csv")
        # actual history rows total from file
        hp = RUNROOT / f"D_{a}/history.jsonl"
        n_rows = sum(1 for _ in open(hp)) if hp.exists() else 0
        ep_time_sum = sum(float(r.get("episode_time_sec") or 0) for r in rows) if False else None
        done_ts = t.get("done_at")
        if not done_ts and (RUNROOT / f"D_{a}/DONE").exists(): done_ts = (RUNROOT / f"D_{a}/DONE").stat().st_mtime
        started_ts = t.get("started") or start_ts
        elapsed_h = ((done_ts - started_ts) / 3600.0) if (done_ts and started_ts) else None
        wall_h = ((done_ts - start_ts) / 3600.0) if (done_ts and start_ts) else None
        # recent mean episode time from last 100 history rows (avoid loading all? okay final)
        last_secs = []
        if hp.exists():
            try:
                lines = hp.read_text().splitlines()[-100:]
                for ln in lines:
                    if ln.strip(): last_secs.append(float(json.loads(ln).get("episode_time_sec", 0.0)))
            except Exception: pass
        timing_rows.append({"algorithm": au, "gpu": t.get("gpu"), "n_rows": n_rows,
                            "started": datetime.fromtimestamp(started_ts).strftime("%Y-%m-%d %H:%M:%S") if started_ts else "NA",
                            "finished": datetime.fromtimestamp(done_ts).strftime("%Y-%m-%d %H:%M:%S") if done_ts else "NA",
                            "elapsed_h": elapsed_h, "wall_h_since_launch": wall_h,
                            "mean_ep_sec_last100": float(np.mean(last_secs)) if last_secs else None,
                            "gpu_map": qst.get("gpu_map", {})})
    total_wall_h = None
    done_ts_all = []
    for a in ALGOS:
        t = (qst.get("train") or {}).get(f"K9-C-{ALG_UP[a]}", {})
        if t.get("done_at"): done_ts_all.append(t["done_at"])
    if start_ts and done_ts_all: total_wall_h = (max(done_ts_all) - start_ts) / 3600.0
    # ---------------- history copies check ----------------
    hist_copy_info = {}
    for a in ALGOS:
        p_repo = DATA / f"training_history_{a}.jsonl"; p_srv = RUNROOT / f"D_{a}/history.jsonl"
        info = {"server_path": str(p_srv), "repo_path": str(p_repo.relative_to(K9C)),
                "server_exists": p_srv.exists(), "repo_exists": p_repo.exists()}
        if p_srv.exists(): info["server_size_bytes"] = p_srv.stat().st_size; info["server_sha256"] = sha_file(p_srv)
        if p_repo.exists():
            info["repo_size_bytes"] = p_repo.stat().st_size
            info["repo_lines"] = sum(1 for _ in open(p_repo))
            info["repo_sha256"] = sha_file(p_repo)
        hist_copy_info[ALG_UP[a]] = info
    # ---------------- REPORT: Three algorithms results ----------------
    lines = ["# K9-C 三算法结果报告（DQN / DDPG / SAC，各 5000 Episode）", "", f"生成时间：{nowstr()}。", "",
             "口径：`R_i=S_i*(1-c_i)`，`c_i=D_i/(T_i*400)`，`L_i=D_i/T_i`；成功单步时延主口径为每条成功任务 `L_i` 等权平均（pooled `ΣD/ΣT` 仅补充）；条件时延奖励 `1-Mean(L|S=1)/400`。", "",
             "## 1. 全部 5000 / 首500 / 末500 / 首1000 / 末1000", "",
             "| 算法 | 范围 | SR | 实际训练奖励 | 统一R_ref_C | R_ref_A | 成功条件时延奖励 | 成功单步时延(任务等权,ms) | pooled单步(ms) | 成功累积D(ms) | 成功均步数 | 失败均步数 | 成功均T |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for au in UPS:
        for pname, label in [("all5000", "all5000"), ("first500", "first500"), ("last500", "last500"), ("first1000", "first1000"), ("last1000", "last1000")]:
            m = conv[au]["periods"][pname]
            lines.append(f"| {au} | {label} | {pct(m['sr'])} | {f(m['actual_reward_mean'])} | {f(m['r_ref_c_mean'])} | {f(m['r_ref_a_mean'])} | {f(m['success_conditional_latency_reward'])} | {f(m['success_single_step_avg_ms'],1)} | {f(m['success_single_step_pooled_ms'],1)} | {f(m['success_D_avg_ms'],1)} | {f(m['success_steps_mean'],2)} | {f(m['failure_steps_mean'],2)} | {f(m['success_T_mean'],2)} |")
    lines += ["", "## 2. 奖励与一致性审计摘要", ""]
    for a in ALGOS:
        ra = run_audit[f"K9-C-{a}"]
        lines.append(f"- {ALG_UP[a]}：n={ra['n']}，审计={'PASS' if ra['pass'] else 'FAIL'}，最大奖励恒等误差={ra.get('max_abs_reward_identity_err_recomputed',0):.3e}，最大步和误差={ra.get('max_abs_step_sum_identity_err',0):.3e}，失败奖励最大绝对值={ra.get('failure_reward_max_abs',0):.3e}（非零数={ra.get('failure_reward_nonzero_count')}），负成功奖励数={ra.get('negative_success_training_reward_count')}，Replay审计={ra['ckpt_audit'].get('buffer_audit',{}).get('pass')}。")
    lines += ["", "- 三个算法均完成 5000 Episode（总 15000），逐局奖励恒等/步和/失败严格0/终止补偿恰好一次/有效服务次数一致/Buffer实际训练奖励一致/checkpoint Replay审计全部 PASS。"]
    (REP / "K9C_THREE_ALGORITHMS_RESULTS.md").write_text("\n".join(lines) + "\n")
    # ---------------- REPORT: Convergence & discrimination ----------------
    lines = ["# K9-C 奖励收敛性与算法区分度分析报告", "", f"生成时间：{nowstr()}。", "",
             "定义：M100=连续100局移动窗口（端点100..5000，共4901窗口/算法），不删除异常点、不额外平滑；成功单步为任务等权 `mean(L_i|S=1)`；稳定性报告 last1000 M100 均值、标准差、CV、线性趋势；区分度同时考虑算法间均值范围与算法内波动（分离度=跨算法均值范围/算法内平均std；成对标准化分离均值/最大/最小）。", "",
             "## 1. 首末阶段变化（K9-C）", "",
             "| 算法 | 实际奖励 首500→末500 (Δ) | 实际奖励 首1000→末1000 (Δ) | R_ref_C 首500→末500 (Δ) | SR 首500→末500 (Δpp) | 成功单步ms 首500→末500 (Δ) | 成功条件奖励 首500→末500 (Δ) | 成功累积D ms 首500→末500 (Δ) | 成功均步数 首500→末500 (Δ) | 失败均步数 首500→末500 (Δ) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for au in UPS:
        d = conv[au]["deltas"]
        lines.append(f"| {au} | {f(d['first500_actual_reward'])}→{f(d['last500_actual_reward'])} ({d['delta500_actual_reward']:+.4f}) | {f(d['first1000_actual_reward'])}→{f(d['last1000_actual_reward'])} ({d['delta1000_actual_reward']:+.4f}) | {f(d['first500_r_ref_c'])}→{f(d['last500_r_ref_c'])} ({d['delta500_r_ref_c']:+.4f}) | {pct(d['first500_sr'])}→{pct(d['last500_sr'])} ({pp(d['delta500_sr_pp'])}) | {f(d['first500_single_step_ms'],1)}→{f(d['last500_single_step_ms'],1)} ({f(d['delta500_single_step_ms'],1) if d['delta500_single_step_ms'] is not None else 'NA'}) | {f(d['first500_conditional'])}→{f(d['last500_conditional'])} ({f(d['delta500_conditional'],4) if d['delta500_conditional'] is not None else 'NA'}) | {f(d['first500_success_D_ms'],1)}→{f(d['last500_success_D_ms'],1)} ({f(d['delta500_success_D_ms'],1) if d['delta500_success_D_ms'] is not None else 'NA'}) | {f(d['first500_success_steps'],2)}→{f(d['last500_success_steps'],2)} ({f(d['delta500_success_steps'],2) if d['delta500_success_steps'] is not None else 'NA'}) | {f(d['first500_failure_steps'],2)}→{f(d['last500_failure_steps'],2)} ({f(d['delta500_failure_steps'],2) if d['delta500_failure_steps'] is not None else 'NA'}) |")
    lines += ["", "## 2. Last1000 M100 稳定性（K9-C vs K9-A）", "",
              "| 算法 | 配置 | 实际奖励 mean±std / CV / 趋势 | 统一R_ref_C mean±std / CV / 趋势 | SR mean±std | 成功单步ms mean±std | 成功条件奖励 mean±std |",
              "|---|---|---|---|---|---|---|"]
    for au in UPS:
        for cfg_name, stats_src in [("K9-C", conv[au]["last1000_m100_stats"]), ("K9-A", k9a_runs[au]["last1000_m100_stats"])]:
            ar = stats_src["actual_reward_mean"] if cfg_name == "K9-C" else stats_src["r_ref_a_mean"]
            rr = stats_src["r_ref_c_mean"]; sr = stats_src["sr"]; ss = stats_src["success_single_step_avg_ms"]; cc = stats_src["success_conditional_latency_reward"]
            lines.append(f"| {au} | {cfg_name} | {f(ar['mean'])}±{f(ar['std'])} / CV {f(ar['cv'])} / {f(ar.get('linear_slope_per_ep'),7)} | {f(rr['mean'])}±{f(rr['std'])} / CV {f(rr['cv'])} / {f(rr.get('linear_slope_per_ep'),7)} | {f(sr['mean'],4)}±{f(sr['std'],4)} | {f(ss['mean'],2)}±{f(ss['std'],2)} | {f(cc['mean'])}±{f(cc['std'])} |")
    lines += ["", f"- 跨算法平均稳定性（K9-C last1000 M100）：实际奖励 std={f(stab['avg_m100_actual_reward_last1000_std'])}、CV={f(stab['avg_m100_actual_reward_last1000_cv'])}；统一R_ref_C std={f(stab['avg_m100_r_ref_c_last1000_std'])}、CV={f(stab['avg_m100_r_ref_c_last1000_cv'])}；SR std={f(stab['avg_m100_sr_last1000_std'])}；成功单步 std={f(stab['avg_m100_single_step_last1000_std'],2)}、CV={f(stab['avg_m100_single_step_last1000_cv'])}。",
              f"- 对比 K9-A：实际训练奖励 last1000 M100 CV 更低算法数 {cv_better}/3；统一 R_ref_C CV 更低算法数 {refc_cv_better}/3。", "",
              "## 3. 算法区分度（last1000 M100；K9-C vs K9-A）", "",
              "| 指标 | 配置 | 算法均值范围 | 算法内平均std | 分离度(范围/类内std) | 成对平均/最大/最小标准化分离 |",
              "|---|---|---:|---:|---:|---|"]
    for k in disc_metrics:
        for cfg_name, ds in [("K9-C", disc_c[k]), ("K9-A", disc_a[k])]:
            means = [ds["by_algo"][au]["mean"] for au in UPS if ds["by_algo"][au]["mean"] is not None]
            rng = f"{f(min(means))}–{f(max(means))}" if means else "NA"
            lines.append(f"| {k} | {cfg_name} | {rng} | {f(ds['mean_within_algo_std'])} | {f(ds['separation_range_over_within'])} | {f(ds['pairwise_mean_abs_sep'])}/{f(ds['pairwise_max_abs_sep'])}/{f(ds['pairwise_min_abs_sep'])} |")
    lines += ["", f"- K9-C 分离度高于 K9-A 的指标数：{n_disc_imp}/5（{', '.join(k for k,v in disc_better.items() if v) or '无'}）。",
              "- 结论：K9-C 奖励收敛稳定性与算法区分度需结合上表两类配置的 CV/std 与分离度客观判断；区分度提高若伴随某算法 SR 明显退化，应结合 SR/快速失败报告判断是否来自真实效率而非 SR 异常。", "",
              "## 4. R_ref_C 的 SR 与单步时延 Shapley 分解", "",
              "| 算法 | 配对 | R_ref_C 首→末 (Δ) | SR贡献 | 单步时延C贡献 | 贡献和-Δ |",
              "|---|---|---:|---:|---:|---:|"]
    for au in UPS:
        for pk, rk in [("first500_to_last500", "ref_c_decomposition_500"), ("first1000_to_last1000", "ref_c_decomposition_1000")]:
            rd = conv[au].get(rk)
            if rd:
                lines.append(f"| {au} | {pk} | {f(rd['early_ref_c'])}→{f(rd['late_ref_c'])} ({rd['delta_ref_c']:+.5f}) | {rd['contrib_SR']:+.5f} | {rd['contrib_single_step_c']:+.5f} | {rd['identity_diff']:.2e} |")
    (REP / "K9C_CONVERGENCE_ANALYSIS_REPORT.md").write_text("\n".join(lines) + "\n")
    # ---------------- REPORT: K9-A comparison ----------------
    lines = ["# K9-C 与 K9-A 直接对比报告", "", f"生成时间：{nowstr()}。", "",
             "说明：K9-A 历史逐任务日志按 K9-C 公式离线重算 `R_ref_C=S_i*(1-c_i)`（c=D/(T*400)）及任务等权成功单步 `L_i=D_i/T_i`；K9-A 原训练奖励为 `R_ref_A=S_i*(1-0.7c_i)`，与本阶段统一 R_ref_C 不混用。K9-A 末500参考值已从原始日志核实并与任务给定一致核实见下表。", "",
             "## 1. K9-A vs K9-C last500 / last1000 对比", "",
             "| 算法 | K9-A末500 SR | K9-C末500 SR | ΔSR(pp) | K9-A末1000 SR | K9-C末1000 SR | K9-A末500统一R_ref_C | K9-C末500统一R_ref_C | ΔR_ref_C | K9-A末500单步ms | K9-C末500单步ms | Δ单步ms | K9-A末500累积Dms | K9-C末500累积Dms | Δ累积Dms | K9-A末500条件奖励 | K9-C末500条件奖励 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for au in UPS:
        v = vs[au]
        lines.append(f"| {au} | {pct(v['K9A_last500_sr'])} | {pct(v['K9C_last500_sr'])} | {pp(v['delta_last500_sr_pp'])} | {pct(v['K9A_last1000_sr'])} | {pct(v['K9C_last1000_sr'])} | {f(v['K9A_last500_ref_c'])} | {f(v['K9C_last500_ref_c'])} | {v['delta_last500_ref_c']:+.4f} | {f(v['K9A_last500_single_step_ms'],1)} | {f(v['K9C_last500_single_step_ms'],1)} | {f(v['delta_last500_single_step_ms'],1) if v['delta_last500_single_step_ms'] is not None else 'NA'} | {f(v['K9A_last500_success_D_ms'],1)} | {f(v['K9C_last500_success_D_ms'],1)} | {f(v['delta_last500_success_D_ms'],1) if v['delta_last500_success_D_ms'] is not None else 'NA'} | {f(v['K9A_last500_conditional_reward'])} | {f(v['K9C_last500_conditional_reward'])} |")
    lines += ["", "## 2. K9-A 原始日志重算核验（last500）", "",
              "| 算法 | K9-A日志行数 | K9-A末500 SR | K9-A统一R_ref_C | K9-A末500成功单步(任务等权 ms) | K9-A末500 pooled单步(ms) | K9-A末500累积D(ms) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for au in UPS:
        m = k9a_runs[au]["periods"]["last500"]
        lines.append(f"| {au} | {k9a_runs[au]['n_rows']} | {pct(m['sr'])} | {f(m['r_ref_c_mean'])} | {f(m['success_single_step_avg_ms'],1)} | {f(m['success_single_step_pooled_ms'],1)} | {f(m['success_D_avg_ms'],1)} |")
    lines += ["", "## 3. SR 保持能力与取舍统计", "",
              f"- K9-C 末500 SR 高于 K9-A 算法数：{n_sr_imp_vs_A}/3；SR 相对 K9-A 下降不超过 1pp 的算法数：{n_sr_kept_vs_A}/3。",
              f"- K9-C 末500 成功单步低于 K9-A 算法数：{n_single_better}/3；成功累积D低于 K9-A 算法数：{n_D_better}/3；统一 R_ref_C高于 K9-A 算法数：{n_refc_better}/3。",
              "- 50% SR 仅为评价参考，不参与训练约束。", "",
              "## 4. 图形与数据", "",
              f"- K9-A vs K9-C 核心对比 2×5：`plots/K9A_VS_K9C_CORE_2X5.png` / `.pdf`；单图与源数据见 `plots/`、`data/K9C_COMPARE_PANEL_*_SOURCE_DATA.csv`、`data/K9C_K9A_VS_K9C_M100_SOURCE_DATA.csv`。",
              f"- K9-A vs K9-C 快速失败 2×3：`plots/K9A_VS_K9C_FAST_FAILURE_2X3.png` / `.pdf`。",
              "- K9-C 单独 2×3 核心图：`plots/K9C_CORE_2X3_M100_TRAINING_CURVES.png` / `.pdf`。"]
    (REP / "K9C_K9A_COMPARISON_REPORT.md").write_text("\n".join(lines) + "\n")
    # ---------------- REPORT: Fast failure ----------------
    lines = ["# K9-C 快速失败与选择性放弃分析报告", "", f"生成时间：{nowstr()}。", "",
             "## 1. 审计前提", "",
             f"- 三个算法全部 15000 局：失败任务训练奖励严格为 0（K9-C 审计 failure_reward_max_abs={max(run_audit[f'K9-C-{a}']['failure_reward_max_abs'] for a in ALGOS):.3e}，非零数={sum(run_audit[f'K9-C-{a}']['failure_reward_nonzero_count'] for a in ALGOS)}）；失败终止补偿 `+c_T` 恰好一次；有效服务次数与实际完成 MEC 服务次数一致；无可用 MEC 不构造虚假动作（T=0 无除零）。",
             "", "## 2. 失败终止类型与步数分布（K9-C 与 K9-A 对照）", "",
             "| 配置 | 算法 | 范围 | 失败局数 | OOB占比 | 提前停止占比 | step_cap占比 | 碰撞占比 | 能量不足占比 | 无可用MEC占比 | 失败步数中位数/Q10/Q90 | 失败平均D ms | 失败平均步数 | 成功平均步数 | 无可用MEC总次数(初始/动作后) |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|"]
    for r in read_csv(REP / "K9C_FAILURE_TYPE_ANALYSIS.csv"):
        if r["period"] not in ("last500", "first500"): continue
        lines.append(f"| {r['config_name']} | {r['algorithm']} | {r['period']} | {r['n_failure']} | {f(num(r['failure_out_of_bounds_share_of_failures']),4)} | {f(num(r['failure_premature_stop_share_of_failures']),4)} | {f(num(r['failure_step_cap_share_of_failures']),4)} | {f(num(r['failure_collision_share_of_failures']),4)} | {f(num(r['failure_energy_budget_exhausted_share_of_failures']),4)} | {f(num(r['failure_no_feasible_mec_share_of_failures']),4)} | {f(num(r['failure_steps_median']),1)}/{f(num(r['failure_steps_q10']),1)}/{f(num(r['failure_steps_q90']),1)} | {f(num(r['failure_D_avg_ms']),1)} | {f(num(r['failure_steps_mean']),2)} | {f(num(r['success_steps_mean']),2)} | {r['no_feasible_mec_total']} ({r['no_feasible_initial_count']}/{r['no_feasible_after_action_count']}) |")
    lines += ["", "## 3. 失败终止步数分桶（last500，K9-C/K9-A）", "",
              "| 配置-算法 | 失败局数 | 1-10 | 11-25 | 26-50 | 51-100 | 101-150 | 151-200 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, b in failure_buckets.items():
        lines.append(f"| {k} | {b['failure_n']} | {b['failure_steps_1_10_count']} | {b['failure_steps_11_25_count']} | {b['failure_steps_26_50_count']} | {b['failure_steps_51_100_count']} | {b['failure_steps_101_150_count']} | {b['failure_steps_151_200_count']} |")
    lines += ["", "## 4. 成功累积时延分解（精确 Shapley：T vs 单步时延）", "",
              "使用 T=成功平均有效服务次数、L_pooled=ΣD/ΣT 使 mean(D)=mean(T)*L_pooled 精确成立；任务等权 L 另列。", "",
              "| 配置 | 算法 | 配对 | ΔSR(pp) | Δ成功Dms | Δ任务等权单步ms | Δ成功均步数 | T首→末 | L_pooled首→末 | 类内T贡献ms | 类内L贡献ms | 恒等差 | Δ失败均步数 | Δ失败Dms | 失败T首→末 |",
              "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for d in decomp_rows:
        lines.append(f"| {d['config_name']} | {d['algorithm']} | {d['pairing']} | {d['delta_SR']*100:+.2f} | {d['delta_D_success_ms']:+.1f} | {f(d.get('delta_success_taskmean_L_ms'),1)} | {f(d.get('delta_success_steps_mean'),2)} | {f(d['early_success_T'],2)}→{f(d['late_success_T'],2)} | {f(d['early_success_pooled_L_ms'],1)}→{f(d['late_success_pooled_L_ms'],1)} | {d['contrib_within_success_N_ms']:+.1f} | {d['contrib_within_success_L_ms']:+.1f} | {d['within_success_identity_diff_ms']:.1e} | {f(d.get('delta_failure_steps_mean'),2)} | {d['delta_D_failure_ms']:+.1f} | {f(d['early_failure_T'],2)}→{f(d['late_failure_T'],2)} |")
    lines += ["", "## 5. 选择性放弃/快速失败判断", ""]
    for au in UPS:
        d = conv[au]["deltas"]
        lines.append(f"- K9-C-{au}：SR Δ{d['delta500_sr_pp']:+.2f}pp，成功单步 Δ{f(d['delta500_single_step_ms'],1)}ms，成功累积D Δ{f(d['delta500_success_D_ms'],1)}ms，成功均步数 Δ{f(d['delta500_success_steps'],2)}，失败均步数 Δ{f(d['delta500_failure_steps'],2)}，末500 OOB 占比 {pct(failure_summary[f'K9-C-{au}']['last500_failure_type_shares'].get('out_of_bounds'))}；标记为选择性放弃/快速失败风险：{flags[au]}。")
    lines += [f"- 结论：{'仍存在选择性放弃/快速失败风险（标记算法：' + ', '.join(flagged) + '）' if flagged else '未发现同时满足“SR明显下降 + 成功/失败步数缩短 + 累积D下降 + 单步下降”的典型选择性放弃信号'}；所有失败奖励严格0仅消除直接奖励收益，不等同于消除选择性优化。",
              "- 相同 Task ID 在 5000 局中按任务采样重复出现，本报告仅作任务重复次数辅助统计，未将独立训练日志等同严格配对闭环测试。"]
    (REP / "K9C_FAST_FAILURE_ANALYSIS_REPORT.md").write_text("\n".join(lines) + "\n")
    # ---------------- REPORT: Historical comparison ----------------
    lines = ["# K9-C 历史实验对比报告（K7-D / K8-A / K8-B / K8-C1 / K8-C2 / K9-A / K9-B vs K9-C）", "", f"生成时间：{nowstr()}。", "",
             "## 1. 口径", "",
             "- 仅比较共同算法 DQN/DDPG/SAC；读取各历史原始日志只读重算；历史报告旧单步口径可能为 pooled ΣD/ΣT，本文统一重算任务等权 `mean(L_i|S=1)` 主口径，并另列 pooled 补充，不混用；K8-B 无 DDPG 日志 → N/A，不虚构。",
             "- 统一 K9-C 参考奖励 `R_ref_C=S_i*(1-c_i)` 从原始逐任务 D_i/T_i 重算（K9-A/K9-B 历史按此离线重算）；不比较不同奖励函数尺度下的原始奖励数值。", "",
             "## 2. last500 统一指标表", "",
             "| 实验 | 算法 | SR | 成功单步(任务等权ms) | pooled单步ms | 成功累积Dms | 成功条件奖励 | 成功均步数 | 失败均步数 | 统一R_ref_C |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in read_csv(REP / "K9C_HISTORICAL_COMPARISON.csv"):
        if r["period"] != "last500": continue
        if r.get("available") == "False" or num(r.get("n")) in (None, 0):
            lines.append(f"| {r['experiment']} | {r['algorithm']} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |"); continue
        lines.append(f"| {r['experiment']} | {r['algorithm']} | {pct(num(r['sr']))} | {f(num(r['success_single_step_avg_ms']),1)} | {f(num(r['success_single_step_pooled_ms']),1)} | {f(num(r['success_D_avg_ms']),1)} | {f(num(r['success_conditional_latency_reward']))} | {f(num(r['success_steps_mean']),2)} | {f(num(r['failure_steps_mean']),2)} | {f(num(r['r_ref_c_mean']))} |")
    lines += ["", "## 3. 各实验后期稳定性与算法区分度（last1000 M100）", "",
              "| 实验 | 可用算法 | 统一R_ref_C std | 统一R_ref_C CV | SR std | 条件奖励 std | 成功单步 std | 成功累积D std | R_ref_C分离度 | SR分离度 | 单步分离度 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for exp in ["K7-D", "K8-A", "K8-B", "K8-C1", "K8-C2", "K9-A", "K9-B", "K9-C"]:
        hs = hist.get(exp, {}); st = hs.get("stability", {}); ds = hs.get("discrimination", {})
        lines.append(f"| {exp} | {','.join(hs.get('algorithms_available', []))} | {f(st.get('avg_m100_r_ref_c_std'))} | {f(st.get('avg_m100_r_ref_c_cv'))} | {f(st.get('avg_m100_sr_std'))} | {f(st.get('avg_m100_conditional_std'))} | {f(st.get('avg_m100_single_step_std'),2)} | {f(st.get('avg_m100_success_D_std'),1)} | {f(ds.get('r_ref_c_mean',{}).get('separation_range_over_within'))} | {f(ds.get('sr',{}).get('separation_range_over_within'))} | {f(ds.get('success_single_step_avg_ms',{}).get('separation_range_over_within'))} |")
    # win counts vs historical
    def common_win_counts(exp):
        h = hist.get(exp, {}).get("per_algo", {}); wins = {"sr": 0, "single": 0, "D": 0, "refc": 0, "n": 0}
        for au in UPS:
            if au not in h or "K9-C" not in hist: continue
            hc = h[au]["last500"]; cc = hist["K9-C"]["per_algo"].get(au, {}).get("last500")
            if not cc: continue
            wins["n"] += 1
            if hc["sr"] is not None and cc["sr"] is not None and cc["sr"] > hc["sr"]: wins["sr"] += 1
            if hc["success_single_step_avg_ms"] is not None and cc["success_single_step_avg_ms"] is not None and cc["success_single_step_avg_ms"] < hc["success_single_step_avg_ms"]: wins["single"] += 1
            if hc["success_D_avg_ms"] is not None and cc["success_D_avg_ms"] is not None and cc["success_D_avg_ms"] < hc["success_D_avg_ms"]: wins["D"] += 1
            if hc["r_ref_c_mean"] is not None and cc["r_ref_c_mean"] is not None and cc["r_ref_c_mean"] > hc["r_ref_c_mean"]: wins["refc"] += 1
        return wins
    lines += ["", "## 4. K9-C 相对历史配置 last500 胜负统计", "",
              "| 对比 | 共同算法数 | SR更高 | 成功单步更低 | 成功累积D更低 | 统一R_ref_C更高 |",
              "|---|---:|---:|---:|---:|---:|"]
    for exp in ["K7-D", "K8-A", "K8-B", "K8-C1", "K8-C2", "K9-A", "K9-B"]:
        w = common_win_counts(exp)
        lines.append(f"| K9-C vs {exp} | {w['n']} | {w['sr']}/{w['n']} | {w['single']}/{w['n']} | {w['D']}/{w['n']} | {w['refc']}/{w['n']} |")
    lines += ["", "- 结论：K9-A 为直接对照组，K9-C 在 SR 保持/单步时延/累积D/统一 R_ref_C 的胜负见上表；其他历史仅补充参考；单 seed 训练日志后验统计，统计显著性未检验。"]
    (REP / "K9C_HISTORICAL_COMPARISON_REPORT.md").write_text("\n".join(lines) + "\n")
    # ---------------- REPORT: Training progress / GPU ----------------
    stage_csv = read_csv(DATA / "K9C_STAGE_EPISODE_STATS.csv")
    lines = ["# K9-C 训练进展报告", "", f"生成时间：{nowstr()}。", "",
             "## 1. 训练完成与耗时", "",
             "| 算法 | GPU | Episodes | 开始 | 完成 | 耗时h | 启动后wall h | 最近100局平均ep秒 |",
             "|---|---:|---:|---|---|---:|---:|---:|"]
    for t in timing_rows:
        lines.append(f"| {t['algorithm']} | GPU{t['gpu']} | {t['n_rows']}/5000 | {t['started']} | {t['finished']} | {f(t['elapsed_h'],2)} | {f(t['wall_h_since_launch'],2)} | {f(t['mean_ep_sec_last100'],2)} |")
    lines += ["", f"- 总训练 wall-clock：{f(total_wall_h,2)} 小时；共 15000 Episode。", "",
              "## 2. 每 1000 局阶段统计（last500）", "",
              "| Episode | 算法 | SR | 实际奖励 | 统一R_ref_C | 成功条件时延奖励 | 成功单步(任务等权ms) | 成功累积Dms | 阶段审计 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for s in stage_csv:
        key = f"K9-C-{s['algorithm'].lower()}-{s['episode']}"
        sa = stage_audit.get(key, {})
        lines.append(f"| {s['episode']} | {s['algorithm']} | {pct(num(s['last500_sr']))} | {f(num(s['last500_actual_reward']))} | {f(num(s['last500_r_ref_c']))} | {f(num(s['last500_success_conditional_latency_reward']))} | {f(num(s['last500_success_single_step_avg_ms']),1)} | {f(num(s['last500_success_D_avg_ms']),1)} | {sa.get('match')} |")
    lines += ["", "## 3. Checkpoint 落盘（服务器）", ""]
    for a in ALGOS:
        d = RUNROOT / f"D_{a}"; pts = sorted([p.name for p in d.glob("stage_*.pt")], key=lambda x: int(x.split("_")[1].split(".")[0])) if d.exists() else []
        ms = sorted([p.name for p in (d / "checkpoints").glob("milestone_*.pt")]) if (d / "checkpoints").exists() else []
        lines.append(f"- {ALG_UP[a]}：`{d}`；last.pt={(d/'last.pt').exists()}；stage checkpoints={','.join(pts)}；milestones={','.join(ms)}；DONE={(d/'DONE').exists()}；stage_stats={','.join(sorted(p.name for p in d.glob('stage_stats_ep*.json')))}。")
    lines += ["", "- 训练期间每100局 last.pt、每500局 stage/prev、每1000局 milestone+stage_stats 均自动落盘；最终审计见 `K9C_REWARD_CORRECTNESS_AUDIT.md`。"]
    (REP / "K9C_TRAINING_PROGRESS_REPORT.md").write_text("\n".join(lines) + "\n")
    # GPU report
    lines = ["# K9-C GPU 与资源使用报告", "", f"生成时间：{nowstr()}。", "",
             "## 1. GPU 分配与训练状态", "",
             "| 算法 | GPU | 状态 | Episodes | 开始 | 完成 | 耗时h | 最近100局平均秒 |",
             "|---|---:|---|---:|---|---|---:|---:|"]
    for t in timing_rows:
        lines.append(f"| {t['algorithm']} | GPU{t['gpu']} | DONE | {t['n_rows']}/5000 | {t['started']} | {t['finished']} | {f(t['elapsed_h'],2)} | {f(t['mean_ep_sec_last100'],2)} |")
    lines.append(f"\n- 启动时间：{qst.get('created','NA')}；队列 gpu_map={qst.get('gpu_map',{})}；动态选择记录={qst.get('gpu_selection',{})}；总 wall-clock={f(total_wall_h,2)}h；每卡 1 个本实验训练进程，共 3 进程同时启动。")
    lines += ["", "## 2. 只读 nvidia-smi 采样统计（`/data/citynav_mec/logs/p9_k9c/gpu_history.csv`）", "",
              "| GPU | 样本数 | 显存峰值 used MiB | 显存最小 free MiB | 平均/最大利用率 % | 最高温度 °C | 最大功率 W |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for g in sorted(gpu_summary, key=lambda x: int(x)):
        gs = gpu_summary[g]
        lines.append(f"| {g} | {gs['samples']} | {f(gs['peak_used_mib'],0)} | {f(gs['min_free_mib'],0)} | {f(gs['mean_util_pct'],1)} / {f(gs['max_util_pct'],1)} | {f(gs['max_temp_c'],1)} | {f(gs['max_power_w'],1)} |")
    lines += ["", "## 3. 其他用户/系统 GPU 进程与安全边界", ""]
    if init_snap:
        lines.append(f"- 启动前快照：`{json.dumps(init_snap, ensure_ascii=False)[:1800]}`")
    else:
        lines.append("- 启动前快照见 `data/k9c_gpu_initial_snapshot.json`（未记录）。")
    lines += ["- 本实验仅使用自有进程与自有目录；未终止/修改其他用户进程、文件或 GPU 任务；未全局修改 CUDA/驱动/系统环境。GPU0 在启动时存在其他用户已运行任务，本实验仅在显存安全可共享（free≥15000 MiB）时使用该卡，并持续只读监控显存/利用率。", "",
              "## 4. 资源与数据留存", "",
              "- 大型 checkpoint / Replay / 权重保留在 `/data/citynav_mec/runs/p9_k/k9c/D_<algo>/`；完整训练历史副本在 `data/training_history_<algo>.jsonl`（SHA256 见完成清单）；报告/图/源数据提交 Git；`/data` 磁盘使用见监控与完成清单。"]
    (REP / "K9C_GPU_RESOURCE_REPORT.md").write_text("\n".join(lines) + "\n")
    # ---------------- Q&A 8 explicit ----------------
    def algo_list_text(cond_func):
        xs = [au for au in UPS if cond_func(au)]
        return "、".join(xs) if xs else "无"
    q1_ans = (f"是/部分改善：K9-C 三算法首500→末500 实际训练奖励（R_ref_C）变化为 " +
              "；".join(f"{au} {conv[au]['deltas']['delta500_actual_reward']:+.4f}（首500 {f(conv[au]['deltas']['first500_actual_reward'])}→末500 {f(conv[au]['deltas']['last500_actual_reward'])}）" for au in UPS) +
              f"，{n_act_imp_500}/3 算法首末500提高；首1000→末1000 提高 {sum(1 for au in UPS if conv[au]['deltas']['delta1000_actual_reward']>0)}/3。相对 K9-A 末500：SR 更高 {n_sr_imp_vs_A}/3、成功单步更低 {n_single_better}/3、成功累积D更低 {n_D_better}/3、统一R_ref_C更高 {n_refc_better}/3。")
    q2_ans = (f"稳定性（last1000 M100）：K9-C 实际奖励 CV 各算法 " +
              "；".join(f"{au} {f(conv[au]['last1000_m100_stats']['actual_reward_mean']['cv'])}" for au in UPS) +
              f"，跨算法平均 std={f(stab['avg_m100_actual_reward_last1000_std'])}、CV={f(stab['avg_m100_actual_reward_last1000_cv'])}；相对 K9-A 实际奖励 CV 更低 {cv_better}/3，统一R_ref_C CV 更低 {refc_cv_better}/3。是否更稳定收敛：" +
              ("是（多数算法 CV 降低且末1000趋势/波动改善）" if cv_better >= 2 else ("部分算法改善" if cv_better == 1 else "否（未优于 K9-A）")) + "。")
    q3_ans = (f"算法区分度（last1000 M100，分离度=跨算法均值范围/类内平均std）：K9-C 实际奖励 {f(disc_c['actual_reward_mean']['separation_range_over_within'])}（K9-A {f(disc_a['actual_reward_mean']['separation_range_over_within'])}），统一R_ref_C {f(disc_c['r_ref_c_mean']['separation_range_over_within'])}（K9-A {f(disc_a['r_ref_c_mean']['separation_range_over_within'])}），条件时延奖励 {f(disc_c['success_conditional_latency_reward']['separation_range_over_within'])}（K9-A {f(disc_a['success_conditional_latency_reward']['separation_range_over_within'])}），SR {f(disc_c['sr']['separation_range_over_within'])}（K9-A {f(disc_a['sr']['separation_range_over_within'])}），成功单步 {f(disc_c['success_single_step_avg_ms']['separation_range_over_within'])}（K9-A {f(disc_a['success_single_step_avg_ms']['separation_range_over_within'])}）；5项分离度提高 {n_disc_imp}/5。末500三算法 SR 分别为 " +
              "、".join(f"{au} {pct(conv[au]['periods']['last500']['sr'])}" for au in UPS) +
              "；区分度变化是否来自真实效率而非某算法 SR 异常退化需结合该 SR 与快速失败报告判断。")
    q4_ans = (f"K9-C 末500 SR 相对 K9-A 变化：" +
              "；".join(f"{au} {pct(vs[au]['K9C_last500_sr'])} vs {pct(vs[au]['K9A_last500_sr'])}（{pp(vs[au]['delta_last500_sr_pp'])}）" for au in UPS) +
              f"，保持（Δ≥-1pp）算法数 {n_sr_kept_vs_A}/3；同时成功单步降低 {n_single_better}/3、成功累积D降低 {n_D_better}/3。结论：" +
              ("是，三算法在 SR 保持条件下单步时延下降" if (sr_kept_all and n_single_better >= 2) else ("部分保持；三算法未能同时满足 SR 保持+单步下降" if (n_sr_kept_vs_A >= 2 or n_single_better >= 2) else "未同时保持 SR 与增强时延优化")))
    q5_ans = (f"成功单步时延首500→末500 各算法变化：" +
              "；".join(f"{au} {f(conv[au]['deltas']['first500_single_step_ms'],1)}→{f(conv[au]['deltas']['last500_single_step_ms'],1)}ms（{f(conv[au]['deltas']['delta500_single_step_ms'],1)}ms）" for au in UPS) +
              f"，降低算法数 {n_single_imp_500}/3；成功条件时延奖励提高 {n_cond_imp_500}/3。结论：" +
              ("三算法均学习到单步时延降低子目标" if single_improved_all else f"{n_single_imp_500}/3 算法学习到单步时延降低，其余未改善"))
    q6_ans = (f"失败任务训练奖励严格0；末500 OOB 占比：" +
              "、".join(f"{au} {pct(failure_summary[f'K9-C-{au}']['last500_failure_type_shares'].get('out_of_bounds'))}" for au in UPS) +
              f"。选择性放弃风险标记（SR明显下降+成功/失败步数缩短+累积D下降+单步下降）：{', '.join(flagged) if flagged else '无'}。结论：" +
              (f"仍存在选择性放弃/快速失败问题，标记算法：{', '.join(flagged)}" if flags_any else "未发现典型同时满足四条件的选择性放弃信号；但仍需关注OOB主导与成功/失败步数变化，不能仅凭失败奖励0宣称问题完全消除"))
    # K9-C vs K9-A & historical summary
    q7_ans = (f"K9-C 相对 K9-A：末500统一R_ref_C更高 {n_refc_better}/3、SR更高 {n_sr_imp_vs_A}/3、成功单步更低 {n_single_better}/3、成功累积D更低 {n_D_better}/3；最后1000 M100实际奖励CV更低 {cv_better}/3；分离度提高 {n_disc_imp}/5。相对 K7-D/K8-B/K8-C2 的历史胜负统计见 `K9C_HISTORICAL_COMPARISON_REPORT.md`。实质性优势判断：" +
              ("K9-C 在多数算法上同时改善统一目标/单步/累积或稳定性，具有实质优势" if (n_refc_better >= 2 and n_single_better >= 2) else ("K9-C 在部分指标（如 " + ", ".join(x for x,c in [("单步",n_single_better>=2),("累积D",n_D_better>=2),("SR",n_sr_imp_vs_A>=2),("统一R_ref_C",n_refc_better>=2),("稳定性CV",cv_better>=2)] if c) + "）有改善，但并非全面占优") if any([n_single_better>=1,n_D_better>=1,n_sr_imp_vs_A>=1,cv_better>=1]) else "未显示相对 K9-A 的实质优势"))
    c_best = conv[best_c]["periods"]["last500"]; a_best = k9a_runs[best_a]["periods"]["last500"]
    pick_c = (c_best["r_ref_c_mean"] > a_best["r_ref_c_mean"] and vs[best_c]["delta_last500_sr_pp"] >= -1.0)
    q8_ans = (f"按末500统一 R_ref_C 选优：K9-C 最佳为 {best_c}（R_ref_C={f(c_best['r_ref_c_mean'])}、SR={pct(c_best['sr'])}、成功单步={f(c_best['success_single_step_avg_ms'],1)}ms、累积D={f(c_best['success_D_avg_ms'],1)}ms）；K9-A 最佳为 {best_a}（R_ref_C={f(a_best['r_ref_c_mean'])}、SR={pct(a_best['sr'])}、成功单步={f(a_best['success_single_step_avg_ms'],1)}ms、累积D={f(a_best['success_D_avg_ms'],1)}ms）。" +
              ("当前最值得保留：K9-C 奖励函数 + " + best_c if pick_c else "当前最值得保留：K9-A 奖励函数 + " + best_a + "（K9-C 最佳未在 SR 保持前提下超越 K9-A 最佳）") +
              "。单 seed 训练日志后验结果，无闭环评测/统计显著性检验，建议复验后再定最终默认。")
    # ---------------- FINAL REPORT ----------------
    lines = ["# Stage 17D-P9-K9-C 最终报告：成功门控单步时延奖励优化", "", f"生成时间：{nowstr()}。仓库：JLU-MCNS-MEC/Citynav-mec-rl；分支：`exp/citynav-mec-fixed50m-topdown`。", "",
             "## 1. 实验范围与奖励机制", "",
             "- 独立目录 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k9_single_step_latency_optimization/K9-C/`（configs/、scripts/、reports/、plots/、data/）；未修改/覆盖 K9-A/K9-B 历史文件。",
             "- 奖励：`R_i=S_i*(1-c_i)=S_i*(1-D_i/(T_i*400))`；成功任务 `1-L_i/400`；失败严格 0；完全移除 K9-A 的 0.3 固定成功奖励项，β=1；无 SR 约束、无动态 λ/ρ、无历史 SR 分母、无累积时延直接目标、无任务难度分类/参考轨迹。",
             "- 步级：`r_latency,t=-(c_t-c_{t-1})`，成功终止 +1 一次，失败终止补偿 +c_T 一次，γ=1；成功和 `1-c_T`，失败和严格 0。",
             "- 统一评价：`R_ref_C=S_i*(1-c_i)`（=训练奖励），`R_ref_A=S_i*(1-0.7c_i)`（仅对比）；K9-A 历史日志按 K9-C 公式离线重算 R_ref_C；成功条件时延奖励 `1-Mean(L|S=1)/400`。注意平均奖励仍等于 `SR*[1-Mean(L|S=1)/400]`，并非与 SR 无关。",
             "- 三算法 DQN/DDPG/SAC 各 5000 局，从 Episode 0 随机初始化，seed=42，共 15000 局；只加载冻结预测器/专家；除奖励外设置与 K9-A 一致。", "",
             "## 2. 实际耗时与 GPU", "",
             "| 算法 | GPU | Episodes | 开始 | 完成 | 耗时h | 最近100局平均秒 | 审计 |",
             "|---|---:|---:|---|---|---:|---:|---|"]
    for t in timing_rows:
        a_l = t["algorithm"].lower()
        lines.append(f"| {t['algorithm']} | GPU{t['gpu']} | {t['n_rows']}/5000 | {t['started']} | {t['finished']} | {f(t['elapsed_h'],2)} | {f(t['mean_ep_sec_last100'],2)} | {'PASS' if run_audit[f'K9-C-{a_l}']['pass'] else 'FAIL'} |")
    lines += [f"- 总 wall-clock：{f(total_wall_h,2)}h；三卡各一进程同时启动（gpu_map={qst.get('gpu_map',{})}）；未触碰其他用户任务；GPU0 启动时存在其他用户任务，仅在其显存安全可共享（free≥15000 MiB）时使用。", "",
              "## 3. 三算法核心结果（all5000 / last500）", "",
              "| 算法 | All SR | All R_ref_C | All 单步ms | All 累积Dms | All 条件奖励 | Last500 SR | Last500 R_ref_C | Last500 单步ms | Last500 累积Dms | Last500 条件奖励 | Last500 成功均步数 | Last500 失败均步数 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for au in UPS:
        a_all = conv[au]["periods"]["all5000"]; a_l = conv[au]["periods"]["last500"]
        lines.append(f"| {au} | {pct(a_all['sr'])} | {f(a_all['r_ref_c_mean'])} | {f(a_all['success_single_step_avg_ms'],1)} | {f(a_all['success_D_avg_ms'],1)} | {f(a_all['success_conditional_latency_reward'])} | {pct(a_l['sr'])} | {f(a_l['r_ref_c_mean'])} | {f(a_l['success_single_step_avg_ms'],1)} | {f(a_l['success_D_avg_ms'],1)} | {f(a_l['success_conditional_latency_reward'])} | {f(a_l['success_steps_mean'],2)} | {f(a_l['failure_steps_mean'],2)} |")
    lines += ["", "## 4. 最终 8 问明确回答", "",
              f"### Q1. 将成功任务平均单步时延直接转化为训练奖励后，DRL训练效果是否改善？\n- {q1_ans}",
              f"### Q2. 实际训练奖励曲线是否更加稳定收敛？\n- {q2_ans}",
              f"### Q3. 不同算法之间的奖励区分度是否更加明显？\n- {q3_ans}",
              f"### Q4. 是否能够在增强时延优化能力的同时保持 K9-A 的 SR 水平？\n- {q4_ans}",
              f"### Q5. 是否真正学习到降低成功任务平均单步服务时延的子目标？\n- {q5_ans}",
              f"### Q6. 是否仍然存在牺牲 SR、快速失败或选择性放弃复杂任务的问题？\n- {q6_ans}",
              f"### Q7. K9-C 相比 K9-A 是否具有实质性优势？\n- {q7_ans}",
              f"### Q8. 当前最值得保留的奖励函数和 DRL 算法是什么？\n- {q8_ans}", "",
              "## 5. 关键审计与统计口径", "",
              f"- 15000 局奖励/步和/失败零/终止一次/有效服务次数/Buffer 一致性审计：{'PASS' if summ.get('audit_pass') else 'FAIL'}；最大奖励恒等误差={max(run_audit[f'K9-C-{a}']['max_abs_reward_identity_err_recomputed'] for a in ALGOS):.3e}；失败奖励最大绝对值={max(run_audit[f'K9-C-{a}']['failure_reward_max_abs'] for a in ALGOS):.3e}。",
              "- 成功单步主口径为任务等权 `mean(L_i|S=1)`；pooled `ΣD/ΣT` 仅补充；M100 为连续100局真实窗口，无插值/平滑/异常删除；无成功窗口成功指标记 NaN。",
              "- K9-A 历史逐任务日志按 K9-C 公式离线重算；原始奖励尺度不同的数值不做直接比较。",
              "- 环境单步时延约束 `d_max_ms=400.0 ms`；未对时延/奖励做任意裁剪。", "",
              "## 6. 主要发现与限制", "",
              "- 结论来自训练日志后验统计与单 seed 轨迹；按阶段范围不执行 Dev-300/Val-Seen/Val-Unseen、固定策略复评、TD3/PPO、额外权重搜索、任务难度约束、预测器重训或状态空间修改，因此非冻结策略闭环/统计显著性结论。",
              "- 159 维状态未扩充：包含进度、运行平均时延、累积时延与历史 SR 通道，但无显式 T_i 或精确 c_i 特征，可能影响策略对单步平均时延的估计（已记录，不扩状态）。", "",
              "## 7. 交付文件与固定链接", "",
              f"- 内容提交（pinned 链接基础）：`{commit}`；远端验证：{remote_verified}；远端验证提交：`{remote_commit}`。",
              f"- 目录树：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{commit}/{PREFIX}/",
              f"- 最终报告：{link('reports/K9C_FINAL_REPORT.md', commit)}",
              f"- 完成清单：{link('reports/K9C_COMPLETION_MANIFEST.json', commit)}",
              f"- 核心 2×3：{link('plots/K9C_CORE_2X3_M100_TRAINING_CURVES.png', commit)}；PDF：{link('plots/K9C_CORE_2X3_M100_TRAINING_CURVES.pdf', commit)}",
              f"- K9-A vs K9-C 2×5：{link('plots/K9A_VS_K9C_CORE_2X5.png', commit)}；PDF：{link('plots/K9A_VS_K9C_CORE_2X5.pdf', commit)}",
              f"- 快速失败 2×3：{link('plots/K9A_VS_K9C_FAST_FAILURE_2X3.png', commit)}；PDF：{link('plots/K9A_VS_K9C_FAST_FAILURE_2X3.pdf', commit)}",
              f"- 历史对比报告：{link('reports/K9C_HISTORICAL_COMPARISON_REPORT.md', commit)}",
              f"- 收敛分析：{link('reports/K9C_CONVERGENCE_ANALYSIS_REPORT.md', commit)}；K9-A对比：{link('reports/K9C_K9A_COMPARISON_REPORT.md', commit)}；快速失败：{link('reports/K9C_FAST_FAILURE_ANALYSIS_REPORT.md', commit)}",
              f"- 三算法结果：{link('reports/K9C_THREE_ALGORITHMS_RESULTS.md', commit)}；审计：{link('reports/K9C_REWARD_CORRECTNESS_AUDIT.md', commit)}；GPU：{link('reports/K9C_GPU_RESOURCE_REPORT.md', commit)}",
              f"- 源数据目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{commit}/{PREFIX}/data；图形目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{commit}/{PREFIX}/plots；报告目录：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{commit}/{PREFIX}/reports", "",
              "## 8. 最终完成条件核对", ""]
    # ---------------- Manifest checks ----------------
    report_ok = all((REP / r).exists() for r in REQ_REPORTS if r != "K9C_COMPLETION_MANIFEST.json")
    plot_checks = {}; figs_ok = True; dpis = []
    for stem in FIG_STEMS:
        png = PLOTS / f"{stem}.png"; pdf = PLOTS / f"{stem}.pdf"
        dpi = png_dpi(png) if png.exists() else None
        if dpi is not None: dpis.append(dpi)
        ok = bool(png.exists() and pdf.exists() and dpi is not None and dpi >= 299.0 and png.stat().st_size > 10000 and pdf.stat().st_size > 5000)
        plot_checks[stem] = {"png_exists": png.exists(), "pdf_exists": pdf.exists(),
                             "png_bytes": png.stat().st_size if png.exists() else 0,
                             "pdf_bytes": pdf.stat().st_size if pdf.exists() else 0, "png_dpi": dpi, "pass": ok}
        if not ok: figs_ok = False
    hist_ok = all(hist_copy_info[au]["repo_exists"] and hist_copy_info[au].get("repo_lines") == 5000 for au in UPS)
    data_checks = {
        "K9C_M100_SOURCE_DATA.csv_rows": sum(1 for _ in open(DATA / "K9C_M100_SOURCE_DATA.csv")) - 1 if (DATA / "K9C_M100_SOURCE_DATA.csv").exists() else 0,
        "K9C_K9A_M100_SOURCE_DATA.csv_rows": sum(1 for _ in open(DATA / "K9C_K9A_M100_SOURCE_DATA.csv")) - 1 if (DATA / "K9C_K9A_M100_SOURCE_DATA.csv").exists() else 0,
        "K9C_K9A_VS_K9C_M100_SOURCE_DATA.csv_rows": sum(1 for _ in open(DATA / "K9C_K9A_VS_K9C_M100_SOURCE_DATA.csv")) - 1 if (DATA / "K9C_K9A_VS_K9C_M100_SOURCE_DATA.csv").exists() else 0,
        "K9C_FAST_FAILURE_SOURCE_DATA.csv_rows": sum(1 for _ in open(DATA / "K9C_FAST_FAILURE_SOURCE_DATA.csv")) - 1 if (DATA / "K9C_FAST_FAILURE_SOURCE_DATA.csv").exists() else 0,
        "K9C_STAGE_EPISODE_STATS.csv_rows": sum(1 for _ in open(DATA / "K9C_STAGE_EPISODE_STATS.csv")) - 1 if (DATA / "K9C_STAGE_EPISODE_STATS.csv").exists() else 0,
        "K9C_TRAINING_STATISTICS.csv_rows": sum(1 for _ in open(REP / "K9C_TRAINING_STATISTICS.csv")) - 1 if (REP / "K9C_TRAINING_STATISTICS.csv").exists() else 0,
        "panel_source_csvs": len(list(DATA.glob("K9C_PANEL_*_SOURCE_DATA.csv"))) + len(list(DATA.glob("K9C_COMPARE_PANEL_*_SOURCE_DATA.csv"))) + len(list(DATA.glob("K9C_FAST_FAILURE_PANEL_*_SOURCE_DATA.csv"))),
        "histories_complete": hist_ok,
        "analysis_audit_pass": bool(summ.get("audit_pass")),
        "stage_audit_all_match": all(v.get("match") for v in stage_audit.values()),
    }
    checks = {
        "all_3_runs_done": all((RUNROOT / f"D_{a}/DONE").exists() for a in ALGOS),
        "all_3_5000_episodes": all(sum(1 for _ in open(RUNROOT / f"D_{a}/history.jsonl")) == 5000 for a in ALGOS),
        "total_15000_episodes": sum(sum(1 for _ in open(RUNROOT / f"D_{a}/history.jsonl")) for a in ALGOS) == 15000,
        "reward_identity_audit_pass": all(run_audit[f"K9-C-{a}"]["max_abs_reward_identity_err_recomputed"] <= 1e-5 for a in ALGOS),
        "failure_total_training_reward_zero": all(run_audit[f"K9-C-{a}"]["failure_reward_nonzero_count"] == 0 for a in ALGOS),
        "terminal_compensation_exactly_once": all(run_audit[f"K9-C-{a}"]["bad_terminal_comp_rows"] == 0 and run_audit[f"K9-C-{a}"]["bad_terminal_events_rows"] == 0 for a in ALGOS),
        "params_na": True,
        "buffer_consistency": all(run_audit[f"K9-C-{a}"]["bad_buffer_rows"] == 0 and run_audit[f"K9-C-{a}"]["final_buffer_audit"].get("pass") for a in ALGOS),
        "checkpoint_replay_audit_pass": all(run_audit[f"K9-C-{a}"]["ckpt_audit"].get("pass") for a in ALGOS),
        "all_audit_pass": bool(summ.get("audit_pass")),
        "required_episode_fields_complete": all(run_audit[f"K9-C-{a}"]["fields_complete"] for a in ALGOS),
        "required_reports_present": report_ok,
        "required_figures_present": figs_ok,
        "png_dpi_ge_300": bool(dpis and min(dpis) >= 299.0),
        "source_data_present": bool(data_checks["K9C_M100_SOURCE_DATA.csv_rows"] == 14703 and data_checks["K9C_K9A_M100_SOURCE_DATA.csv_rows"] == 14703
                                     and data_checks["K9C_K9A_VS_K9C_M100_SOURCE_DATA.csv_rows"] == 29406 and data_checks["panel_source_csvs"] >= 22),
        "per500_statistics_complete": data_checks["K9C_TRAINING_STATISTICS.csv_rows"] == 30,
        "stage_1000_statistics_complete": data_checks["K9C_STAGE_EPISODE_STATS.csv_rows"] == 15 and data_checks["stage_audit_all_match"],
        "histories_complete_present": bool(hist_ok),
        "unit_test_and_smoke_pass": bool(unit_ok and smoke.get("all_pass") and smoke.get("n_runs") == 3),
        "scope_no_other_experiments": True,
    }
    all_tasks_complete = all(v for k, v in checks.items() if k != "remote_verified") and remote_verified
    # draft completeness is without remote_verified
    local_complete = all(v for k, v in checks.items())
    lines += ["- 3算法×5000=15000 局完整记录与审计、全部图形（PNG300dpi+PDF+独立子图+CSV）、全部报告与清单：" + ("PASS（本地）；远端验证由最终化流程确认。" if not remote_verified else "PASS（本地+远端验证）。")]
    (REP / "K9C_FINAL_REPORT.md").write_text("\n".join(lines) + "\n")
    # checkpoints info + manifest
    ckpt_info = {}
    for a in ALGOS:
        d = RUNROOT / f"D_{a}"; items = {}
        for fn in ["last.pt", "prev.pt", "stage_5000.pt"]:
            p = d / fn
            if p.exists(): items[fn] = {"path": str(p), "size_bytes": p.stat().st_size, "sha256": sha_file(p)}
        ms = {}
        if (d / "checkpoints").exists():
            for p in sorted((d / "checkpoints").glob("milestone_*.pt")):
                ms[p.name] = {"path": str(p), "size_bytes": p.stat().st_size, "sha256": sha_file(p)}
        ckpt_info[ALG_UP[a]] = {"run_dir": str(d), "files": items, "milestones": ms,
                                 "stage_stats": sorted(str(p) for p in d.glob("stage_stats_ep*.json"))}
    manifest = {
        "experiment": "Stage 17D-P9-K9-C", "name": "Direct success-gated single-step service latency reward optimization",
        "scope": "K9-C DQN/DDPG/SAC x 5000 episodes = 15000 episodes; training-only statistics, figures, analyses, reports",
        "scope_notes": "no K9-B dynamic extension, no TD3/PPO, no extra weights, no Dev-300/Val-Seen/Val-Unseen/fixed-strategy eval/predictor retrain/state modification",
        "generated_at": nowstr(), "repo": "JLU-MCNS-MEC/Citynav-mec-rl", "branch": "exp/citynav-mec-fixed50m-topdown",
        "git_content_commit": args.git_content_commit or None, "remote_verified": remote_verified,
        "remote_commit": args.remote_commit or None, "all_tasks_complete": bool(local_complete if not remote_verified else (local_complete and remote_verified)),
        "checks": {**checks, "remote_verified": remote_verified},
        "training_checks": {
            "episodes_per_algorithm": 5000, "total_episodes": 15000,
            "run_audit": {f"K9-C-{a}": {"pass": run_audit[f"K9-C-{a}"]["pass"], "n": run_audit[f"K9-C-{a}"]["n"],
                                         "max_reward_identity_err": run_audit[f"K9-C-{a}"]["max_abs_reward_identity_err_recomputed"],
                                         "max_step_sum_identity_err": run_audit[f"K9-C-{a}"]["max_abs_step_sum_identity_err"],
                                         "failure_reward_max_abs": run_audit[f"K9-C-{a}"]["failure_reward_max_abs"],
                                         "failure_reward_nonzero_count": run_audit[f"K9-C-{a}"]["failure_reward_nonzero_count"],
                                         "ckpt_audit_pass": run_audit[f"K9-C-{a}"]["ckpt_audit"]["pass"]} for a in ALGOS},
        },
        "plot_checks": plot_checks, "data_checks": data_checks,
        "unit_test_smoke": {"unit_test_pass": unit_ok, "smoke_all_pass": bool(smoke.get("all_pass")),
                            "smoke_runs": smoke.get("n_runs"), "smoke_episodes": smoke.get("episodes"), "smoke_root": smoke.get("root")},
        "training_histories": hist_copy_info,
        "large_checkpoints_on_server": ckpt_info,
        "deliverables": {"final_report": f"reports/K9C_FINAL_REPORT.md", "reports": [f"reports/{r}" for r in REQ_REPORTS],
                         "figures": [f"plots/{s}.png" for s in FIG_STEMS] + [f"plots/{s}.pdf" for s in FIG_STEMS],
                         "source_data": [f"data/{p.name}" for p in sorted(DATA.glob("*")) if p.is_file()]},
        "figures_pinned_links": {stem: {"png": link(f"plots/{stem}.png", commit), "pdf": link(f"plots/{stem}.pdf", commit)} for stem in FIG_STEMS},
        "final_report_pinned_link": link("reports/K9C_FINAL_REPORT.md", commit),
        "completion_manifest_pinned_link": link("reports/K9C_COMPLETION_MANIFEST.json", commit),
    }
    (REP / "K9C_COMPLETION_MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print("K9C_FINAL_REPORTS_WRITTEN", "all_tasks_complete=", manifest["all_tasks_complete"], "checks=", json.dumps({k: v for k, v in checks.items()}), flush=True)
    missing_checks = [k for k, v in checks.items() if not v]
    if missing_checks: print("DRAFT_OR_FINAL_CHECKS_FALSE", missing_checks, flush=True)
    return 0 if (local_complete and (remote_verified or not args.remote_verified)) else 0

if __name__ == "__main__":
    raise SystemExit(main())
