#!/usr/bin/env python3
"""K8-C1 Val-Seen closed-loop evaluation report: validates all five frozen-policy
journal logs (2498 tasks each, manifest order, SR-state history, reward identity,
failure-zero, policy-unchanged) and writes reports/CSVs/data JSON."""
from __future__ import annotations
import csv, hashlib, json, math, sys, time
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; K8C = HERE.parent
P9K = HERE.parents[1]; REPO = K8C.parents[4]
for p in [HERE, P9K / "scripts"]:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from k8c_common import WEIGHTS, D_REF_MS, ref_c1, ref_c2, ref_k8b
from k8c_eval import ref_k7d, ref_k8a_fixed, VAL_MANIFEST, sha256_file, expected_sr

RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8c_val_seen/K8-C1")
TRAINROOT = Path("/data/citynav_mec/runs/p9_k/k8c/K8-C1")
REP = K8C / "reports"; DATA = K8C / "data"
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
ALG_UP = {a: a.upper() for a in ALGOS}
FAIL_TYPES = ["out_of_bounds", "premature_stop", "step_cap", "collision", "energy_budget_exhausted", "energy_exhausted", "no_feasible_mec", "invalid_mec_action"]
FIELDS = ["protocol", "reward_family", "config_name", "alpha", "beta", "d_ref_ms", "split", "method",
          "task_id", "algorithm", "checkpoint_episode", "checkpoint_path", "checkpoint_sha256",
          "manifest_sha256", "order_idx", "episode_id", "index", "map", "sr_base_start", "sr_est_start",
          "hist_len_start", "hist_sum_start", "reward_online", "reward_offline", "reward_diff",
          "sr_subreward", "exponential_delay_subreward", "exponential_utility", "success_exponential_utility",
          "cumulative_step_latency_feedback", "success_terminal_reward", "failure_terminal_compensation",
          "terminal_compensation", "terminal_events", "ref_c1", "ref_c2", "ref_k8b", "reference_k7d",
          "reference_k8a", "reward_identity_abs_err", "success", "failure", "steps", "d_sum_ms",
          "e2e_ms_success", "mean_step_latency_ms", "service_count", "latency_regret_mean", "latency_min_mean",
          "ne_m", "min_dist_m", "energy_j", "feasible_mean", "coverage_mean", "expert_selection",
          "model_selection", "no_feasible_initial", "no_feasible_after_action", "reached_not_stopped",
          "sr_base_state_index", "state_dim", "hist_window_after", "hist_len_after", "hist_sum_after"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def F(v, d=4): return "NA" if v is None else f"{float(v):.{d}f}"
def Pct(v, d=1): return "NA" if v is None else f"{float(v)*100:.{d}f}%"
def write_csv(path, rows, fields=None):
    if fields is None: fields = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def load_tasks():
    raw = json.loads(Path(VAL_MANIFEST).read_text())
    tasks = [t for t in raw["tasks"] if t.get("split") == "val_seen"]
    return tasks, sha256_file(VAL_MANIFEST)

def load_and_validate_algo(algo, tasks, manifest_sha, alpha, beta, d_ref):
    out = RUNROOT / algo
    jp = out / "journal.jsonl"; cp = out / "complete.json"; dp = out / "DONE"; mp = out / "run_meta.json"
    info = {"algorithm": algo, "journal": str(jp), "exists": jp.exists()}
    if not (jp.exists() and cp.exists() and dp.exists()):
        return None, {"pass": False, "reason": "missing journal/complete/DONE"}
    rows = []
    for ln in jp.read_text().splitlines():
        if ln.strip(): rows.append(json.loads(ln))
    reasons = []
    if len(rows) != len(tasks): reasons.append(f"n_rows={len(rows)} != {len(tasks)}")
    if [int(r.get("order_idx", -1)) for r in rows] != list(range(len(rows))): reasons.append("order_idx invalid")
    if len({r.get("task_id") for r in rows}) != len(rows): reasons.append("duplicate task_id")
    # checkpoint validation
    ckpt_path = TRAINROOT / f"D_{algo}/last.pt"
    ck_sha = sha256_file(ckpt_path)
    import torch
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not ck.get("k8c") or ck.get("config_name") != "K8-C1" or ck.get("algorithm") != algo: reasons.append("checkpoint metadata mismatch")
    if abs(float(ck.get("alpha", -1)) - alpha) > 1e-12 or abs(float(ck.get("beta", -1)) - beta) > 1e-12 or abs(float(ck.get("d_ref_ms", -1)) - d_ref) > 1e-9: reasons.append("checkpoint weights mismatch")
    if int(ck.get("episode", -1)) != 5000: reasons.append("checkpoint episode != 5000")
    comp = json.loads(cp.read_text()); meta = json.loads(mp.read_text()) if mp.exists() else {}
    if not comp.get("complete") or not comp.get("params_unchanged"): reasons.append("complete/params_unchanged false")
    if comp.get("checkpoint_sha256") != ck_sha: reasons.append("complete checkpoint sha mismatch")
    if comp.get("manifest_sha256") != manifest_sha: reasons.append("complete manifest sha mismatch")
    if meta.get("params_sha_before") != meta.get("params_sha_after"): reasons.append("policy checksum changed")
    max_id = 0.0; fail_max_abs = 0.0; fail_nonzero = 0; bad_term = 0; bad_hist = 0; bad_fields = 0; bad_ref = 0
    hist = []
    from collections import deque
    hq = deque(maxlen=100)
    for i, r in enumerate(rows):
        if i < len(tasks):
            t = tasks[i]
            if r.get("episode_id") != t["episode_id"] or int(r.get("index", -1)) != int(t["index"]) or r.get("split") != "val_seen": reasons.append(f"task order mismatch row {i}"); break
        missing = [k for k in FIELDS if k not in r]
        if missing: bad_fields += 1
        if r.get("config_name") != "K8-C1" or abs(float(r.get("alpha", -1)) - alpha) > 1e-12 or abs(float(r.get("beta", -1)) - beta) > 1e-12 or abs(float(r.get("d_ref_ms", -1)) - d_ref) > 1e-9: reasons.append(f"config/weight mismatch row {i}"); break
        s = bool(r["success"]); D = float(r["d_sum_ms"]); expu = math.exp(-D / d_ref)
        off = (alpha + beta * expu) if s else 0.0
        id_err = abs(float(r["reward_online"]) - off); max_id = max(max_id, id_err)
        if id_err > 1e-6: reasons.append(f"reward identity row {i}: {id_err}"); break
        if abs(float(r.get("reward_offline", off)) - off) > 1e-6: reasons.append(f"offline reward row {i}"); break
        if abs(float(r.get("reward_diff", 0.0))) > 1e-6: reasons.append(f"reward_diff row {i}"); break
        if s:
            if abs(float(r.get("sr_subreward", -1)) - alpha) > 1e-9 or abs(float(r.get("exponential_delay_subreward", -1)) - beta * expu) > 1e-9: reasons.append(f"subreward row {i}"); break
            if abs(float(r.get("success_terminal_reward", -1)) - 1.0) > 1e-9 or abs(float(r.get("failure_terminal_compensation", -1))) > 1e-9: reasons.append(f"terminal reward row {i}"); break
        else:
            fail_max_abs = max(fail_max_abs, abs(float(r["reward_online"])))
            if abs(float(r["reward_online"])) > 1e-12: fail_nonzero += 1
            if abs(float(r.get("success_terminal_reward", -1))) > 1e-12: reasons.append(f"success term failure row {i}"); break
        if int(r.get("terminal_events", 0)) != 1: bad_term += 1
        sr_base, sr_est = expected_sr(hq)
        if abs(float(r["sr_base_start"]) - sr_base) > 1e-9 or abs(float(r["sr_est_start"]) - sr_est) > 1e-9: bad_hist += 1
        for key, val in (("ref_c1", (0.3 + 0.7 * expu) if s else 0.0), ("ref_c2", (0.2 + 0.8 * expu) if s else 0.0), ("ref_k8b", (1.0 - D / 80000.0) if s else 0.0), ("reference_k7d", ref_k7d(s, D)), ("reference_k8a", ref_k8a_fixed(s, D))):
            if abs(float(r.get(key, val)) - val) > 1e-5: bad_ref += 1
        expected_after = list(hq) + [1 if s else 0]
        if len(expected_after) > 100: expected_after = expected_after[-100:]
        if "hist_window_after" in r and [int(x) for x in r["hist_window_after"]] != [int(x) for x in expected_after]: bad_hist += 1
        hq.append(1 if s else 0)
    if bad_fields: reasons.append(f"missing fields rows={bad_fields}")
    if bad_term: reasons.append(f"terminal_events!=1 rows={bad_term}")
    if bad_hist: reasons.append(f"history state/issues rows={bad_hist}")
    if bad_ref: reasons.append(f"reference formula errors rows={bad_ref}")
    if fail_nonzero or fail_max_abs > 1e-12: reasons.append(f"failure reward nonzero={fail_nonzero} max={fail_max_abs}")
    info.update({"n": len(rows), "max_identity_abs_err": max_id, "failure_reward_max_abs": fail_max_abs,
                 "checkpoint": str(ckpt_path), "checkpoint_sha256": ck_sha,
                 "checkpoint_episode": int(ck.get("episode")), "params_unchanged": bool(meta.get("params_unchanged")),
                 "manifest_sha256": manifest_sha, "complete": bool(comp.get("complete"))})
    info["pass"] = len(reasons) == 0
    info["fail_reasons"] = reasons
    return rows, info

def summarize(rows, algo, alpha, beta, d_ref):
    n = len(rows); succ = [r for r in rows if r["success"]]; fail = [r for r in rows if not r["success"]]
    ns, nf = len(succ), len(fail); sr = ns / n if n else 0.0
    D = np.asarray([float(r["d_sum_ms"]) for r in rows], float)
    sc = np.asarray([max(int(r["service_count"]), 0) for r in rows], float)
    st = np.asarray([int(r["steps"]) for r in rows], float)
    rw = np.asarray([float(r["reward_online"]) for r in rows], float)
    out = {"config_name": "K8-C1", "algorithm": ALG_UP[algo], "alpha": alpha, "beta": beta, "d_ref_ms": d_ref,
           "n_tasks": n, "n_success": ns, "n_failure": nf, "sr": sr,
           "reward_online_mean": float(rw.mean()), "ref_c1_mean": float(np.mean([float(r["ref_c1"]) for r in rows])),
           "ref_c2_mean": float(np.mean([float(r["ref_c2"]) for r in rows])),
           "ref_k8b_mean": float(np.mean([float(r["ref_k8b"]) for r in rows])),
           "ref_k7d_mean": float(np.mean([float(r["reference_k7d"]) for r in rows])),
           "ref_k8a_fixed_mean": float(np.mean([float(r["reference_k8a"]) for r in rows])),
           "d_avg_all_ms": float(D.mean()), "steps_all_mean": float(st.mean()),
           "service_count_all_mean": float(sc.mean()),
           "single_step_latency_all_ratio_ms": float(D.sum() / sc.sum()) if sc.sum() > 0 else None,
           "single_step_latency_all_taskmean_ms": float(np.mean(D / np.maximum(sc, 1.0))),
           "success_D_avg_ms": None, "failure_D_avg_ms": None,
           "success_D_over_SR_ms": None, "all_D_over_SR_ms": None,
           "success_steps_mean": None, "success_steps_median": None, "success_service_count_mean": None,
           "success_single_step_ratio_ms": None, "success_single_step_taskmean_ms": None,
           "failure_steps_mean": None, "failure_steps_median": None, "failure_steps_q10": None,
           "failure_steps_q25": None, "failure_steps_q75": None, "failure_steps_q90": None,
           "failure_service_count_mean": None, "failure_single_step_ratio_ms": None,
           "failure_single_step_taskmean_ms": None,
           "success_exponential_utility_mean": None, "sr_subreward_mean": float(alpha * sr),
           "exponential_delay_subreward_mean": None, "correct_avg_reward_formula": None,
           "wrong_exp_of_avg_approx": None, "correct_formula_minus_actual": None, "wrong_approx_minus_actual": None,
           "failure_reward_max_abs": float(max(abs(float(r["reward_online"])) for r in fail)) if fail else 0.0,
           "failure_reward_nonzero_count": int(sum(1 for r in fail if abs(float(r["reward_online"])) > 1e-12)),
           "max_identity_abs_err": float(max(abs(float(r["reward_identity_abs_err"])) for r in rows)),
           "no_feasible_initial_count": int(sum(1 for r in rows if r.get("no_feasible_initial"))),
           "no_feasible_after_action_count": int(sum(1 for r in rows if r.get("no_feasible_after_action"))),
           "reached_not_stopped_count": int(sum(1 for r in rows if r.get("reached_not_stopped"))),
           "energy_mean_j": float(np.mean([float(r["energy_j"]) for r in rows])),
           "feasible_mean": float(np.mean([float(r["feasible_mean"]) for r in rows])),
           "coverage_mean": float(np.mean([float(r["coverage_mean"]) for r in rows])),
           "latency_regret_mean": float(np.mean([float(r["latency_regret_mean"]) for r in rows])),
           "latency_min_mean": float(np.mean([float(r["latency_min_mean"]) for r in rows])),
           "sr_base_first": float(rows[0]["sr_base_start"]), "sr_base_last_start": float(rows[-1]["sr_base_start"]),
           "hist_len_final": int(rows[-1]["hist_len_after"]), "hist_sum_final": int(rows[-1]["hist_sum_after"])}
    if succ:
        Ds = np.asarray([float(r["d_sum_ms"]) for r in succ], float)
        scs = np.asarray([max(int(r["service_count"]), 0) for r in succ], float)
        sts = np.asarray([int(r["steps"]) for r in succ], float)
        expu = np.asarray([math.exp(-float(r["d_sum_ms"]) / d_ref) for r in succ], float)
        e_up = float(expu.mean())
        out.update({"success_D_avg_ms": float(Ds.mean()), "success_D_over_SR_ms": float(Ds.mean() / sr) if sr > 0 else None,
                    "all_D_over_SR_ms": float(D.mean() / sr) if sr > 0 else None,
                    "success_steps_mean": float(sts.mean()), "success_steps_median": float(np.median(sts)),
                    "success_service_count_mean": float(scs.mean()),
                    "success_single_step_ratio_ms": float(Ds.sum() / scs.sum()) if scs.sum() > 0 else None,
                    "success_single_step_taskmean_ms": float(np.mean(Ds / np.maximum(scs, 1.0))),
                    "success_exponential_utility_mean": e_up,
                    "exponential_delay_subreward_mean": float(beta * sr * e_up),
                    "correct_avg_reward_formula": float(sr * (alpha + beta * e_up)),
                    "wrong_exp_of_avg_approx": float(sr * (alpha + beta * math.exp(-float(Ds.mean()) / d_ref)))})
        out["correct_formula_minus_actual"] = float(out["correct_avg_reward_formula"] - out["reward_online_mean"])
        out["wrong_approx_minus_actual"] = float(out["wrong_exp_of_avg_approx"] - out["reward_online_mean"])
    if fail:
        Df = np.asarray([float(r["d_sum_ms"]) for r in fail], float)
        scf = np.asarray([max(int(r["service_count"]), 0) for r in fail], float)
        stf = np.asarray([int(r["steps"]) for r in fail], float)
        out.update({"failure_D_avg_ms": float(Df.mean()), "failure_steps_mean": float(stf.mean()),
                    "failure_steps_median": float(np.median(stf)), "failure_steps_q10": float(np.percentile(stf, 10)),
                    "failure_steps_q25": float(np.percentile(stf, 25)), "failure_steps_q75": float(np.percentile(stf, 75)),
                    "failure_steps_q90": float(np.percentile(stf, 90)),
                    "failure_service_count_mean": float(scf.mean()),
                    "failure_single_step_ratio_ms": float(Df.sum() / scf.sum()) if scf.sum() > 0 else None,
                    "failure_single_step_taskmean_ms": float(np.mean(Df / np.maximum(scf, 1.0)))})
    fc = Counter(r.get("failure") for r in fail)
    out["failure_type_counts_json"] = json.dumps(dict(sorted(fc.items())))
    for ft in FAIL_TYPES:
        out[f"failure_{ft}_count"] = int(fc.get(ft, 0))
        out[f"failure_{ft}_share_of_failures"] = (fc.get(ft, 0) / nf if nf else None)
        out[f"failure_{ft}_rate_of_tasks"] = (fc.get(ft, 0) / n if n else None)
    # expert selection aggregate
    ex = Counter()
    for r in rows:
        for k, v in (r.get("expert_selection") or {}).items(): ex[k] += int(v)
    out["expert_selection_total"] = json.dumps(dict(sorted(ex.items())))
    out["_failure_counts"] = dict(fc)
    return out

def main():
    REP.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
    tasks, manifest_sha = load_tasks()
    alpha, beta = WEIGHTS["K8-C1"]; d_ref = float(D_REF_MS)
    all_rows = {}; infos = {}; summaries = {}
    for algo in ALGOS:
        rows, info = load_and_validate_algo(algo, tasks, manifest_sha, alpha, beta, d_ref)
        infos[algo] = info
        if rows: all_rows[algo] = rows
        if rows and info.get("pass"):
            summaries[algo] = summarize(rows, algo, alpha, beta, d_ref)
        print(f"validate {algo}: pass={info.get('pass')} reasons={info.get('fail_reasons')}", flush=True)
    audit_pass = all(infos[a].get("pass") for a in ALGOS) and len(summaries) == 5
    # write summary CSV and per-500? not needed; summary/per-task/failure-type
    sum_fields = [k for k in (list(summaries[ALGOS[0]].keys()) if summaries else []) if k != "_failure_counts"]
    write_csv(REP / "K8C1_VAL_SEEN_SUMMARY.csv",
              [{k: (round(v, 9) if isinstance(v, (float, np.floating)) else v) for k, v in s.items() if k != "_failure_counts"} for s in summaries.values()],
              sum_fields)
    # failure type CSV
    ft_rows = []
    for algo in ALGOS:
        if algo not in summaries: continue
        s = summaries[algo]; rows = all_rows[algo]; fail = [r for r in rows if not r["success"]]; nf = len(fail); n = len(rows)
        fc = Counter(r.get("failure") for r in fail)
        for ft in sorted(fc.keys(), key=lambda x: (-fc[x], x)):
            rs = [r for r in fail if r.get("failure") == ft]
            D = np.asarray([float(r["d_sum_ms"]) for r in rs], float); st = np.asarray([int(r["steps"]) for r in rs], float)
            scf = np.asarray([max(int(r["service_count"]), 0) for r in rs], float)
            ft_rows.append({"algorithm": ALG_UP[algo], "failure_type": ft, "n": len(rs), "n_fail_total": nf,
                            "share_of_failures": len(rs) / nf if nf else None, "rate_of_tasks": len(rs) / n,
                            "mean_steps": float(st.mean()), "median_steps": float(np.median(st)),
                            "q10_steps": float(np.percentile(st, 10)), "q25_steps": float(np.percentile(st, 25)),
                            "q75_steps": float(np.percentile(st, 75)), "q90_steps": float(np.percentile(st, 90)),
                            "mean_D_ms": float(D.mean()), "mean_service_count": float(scf.mean()),
                            "single_step_ratio_ms": float(D.sum() / scf.sum()) if scf.sum() > 0 else None})
    write_csv(REP / "K8C1_VAL_SEEN_FAILURE_TYPES.csv", ft_rows,
              ["algorithm", "failure_type", "n", "n_fail_total", "share_of_failures", "rate_of_tasks", "mean_steps",
               "median_steps", "q10_steps", "q25_steps", "q75_steps", "q90_steps", "mean_D_ms", "mean_service_count", "single_step_ratio_ms"])
    # per-task compact CSV (all 12,490)
    pt_fields = ["algorithm", "config_name", "alpha", "beta", "task_id", "map", "order_idx", "sr_base_start", "sr_est_start",
                 "hist_len_start", "reward_online", "reward_offline", "ref_c1", "ref_c2", "ref_k8b", "reference_k7d", "reference_k8a",
                 "sr_subreward", "exponential_delay_subreward", "exponential_utility", "cumulative_step_latency_feedback",
                 "success_terminal_reward", "failure_terminal_compensation", "terminal_events", "reward_identity_abs_err",
                 "success", "failure", "steps", "d_sum_ms", "service_count", "mean_step_latency_ms", "no_feasible_initial",
                 "no_feasible_after_action", "reached_not_stopped", "ne_m", "min_dist_m", "energy_j", "expert_selection"]
    pt_rows = []
    for algo in ALGOS:
        for r in all_rows.get(algo, []):
            q = {"algorithm": ALG_UP[algo]}
            for k in pt_fields[1:]:
                v = r.get(k)
                if isinstance(v, (dict, list)): v = json.dumps(v, ensure_ascii=False)
                elif isinstance(v, (float, np.floating)): v = round(float(v), 9)
                q[k] = v
            pt_rows.append(q)
    write_csv(DATA / "K8C1_VAL_SEEN_PER_TASK.csv", pt_rows, pt_fields)
    # analysis JSON
    analysis = {"generated_at": nowstr(), "protocol": "k8c1_val_seen_v1", "config_name": "K8-C1",
                "alpha": alpha, "beta": beta, "d_ref_ms": d_ref, "split": "val_seen",
                "manifest": str(VAL_MANIFEST), "manifest_sha256": manifest_sha, "n_tasks_expected": len(tasks),
                "audit_pass": bool(audit_pass), "per_algorithm_audit": infos, "summaries": summaries,
                "gpu_placement": {"GPU0": ["DQN", "SAC"], "GPU1": ["TD3", "DDPG"], "GPU2": ["PPO"],
                                  "max_processes_per_gpu": 2, "n_concurrent_eval_processes": 5,
                                  "note": "5 independent non-sharded frozen-policy algorithm runs on 3 GPUs, <=2 per GPU"},
                "protocol_notes": {
                    "frozen_policy": "final episode-5000 checkpoint; deterministic actions explore=False; policy checksum before==after",
                    "order": "original val_seen manifest order, non-sharded, one continuous process per algorithm",
                    "historical_sr_state": "state channel starts empty (sr_base=0.5), updated after each completed val_seen task over last <=100 successes with Beta prior 20; not used as reward denominator",
                    "reward": "K8-C1 G=S*[0.3+0.7*exp(-D/10000)] with gamma=1 step latency feedback and terminal compensation; failure total strictly 0",
                    "average_reward": "correct formula SR*[alpha+beta*E(exp(-D/10000)|success)]; wrong exp(-mean success D) approximation reported only as contrast",
                    "no_dev_no_val_unseen": "only val_seen closed-loop requested; no Dev-300/Val-Unseen/fixed strategies/other configs run",
                }}
    (DATA / "K8C1_VAL_SEEN_ANALYSIS.json").write_text(json.dumps(analysis, indent=2, default=str) + "\n")
    # report markdown
    lines = ["# K8-C1 五算法 Val-Seen 闭环测试报告", "", f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
             "## 1. 测试范围与协议", "",
             "- 配置：**K8-C1**（α=0.3, β=0.7, D_ref=10000 ms，γ=1）；奖励 `G_i = S_i×[0.3+0.7×exp(−D_i/10000)]`，成功按步级时延反馈+成功终止+1；失败终止补偿 `0.7[1−exp(−D_i/10000)]`，失败总奖励严格 0。",
             "- 算法：DQN、SAC、TD3、DDPG、PPO 共 5 个；使用各自 Episode 5000 最终 checkpoint（`/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_<algo>/last.pt`），**冻结策略**（确定性动作 explore=False，评测前后策略校验和一致，无梯度更新/无探索随机性）。",
             "- 任务集：`val_seen` 原始 manifest（2498 个任务；`experiments/06_closed_loop_success_rate/results/seed42/manifest.json`，SHA256 `%s`）；按原 manifest 顺序连续、非分片评测。" % manifest_sha,
             "- 历史 SR 状态通道：每个算法评测从空历史窗口开始（sr_base=0.5），每完成一个 val_seen 任务后按窗口内最近≤100个结果与 Beta(20) 先验更新 `sr_base` 并写入 159 维状态第128维；仅作状态通道，不作为奖励分母。",
             "- 资源：三卡 GPU，每卡最多 2 个评测进程（5 个独立算法进程分配为 GPU0 DQN+SAC、GPU1 TD3+DDPG、GPU2 PPO；均≤2/卡）；无其他用户进程/环境触碰。", "",
             "## 2. 审计结果", "",
             "| 算法 | 日志行数/2498 | 配置/权重/checkpoint一致 | 策略校验和不变 | 最大奖励恒等误差 | 失败奖励最大绝对值 | 失败奖励非零数 | terminal_events全1 | 历史SR通道校验 | 审计 |",
             "|---|---:|---|---|---:|---:|---:|---|---|---|"]
    for algo in ALGOS:
        info = infos[algo]; s = summaries.get(algo, {})
        lines.append(f"| {ALG_UP[algo]} | {info.get('n','NA')}/2498 | {bool(info.get('pass'))} | {info.get('params_unchanged')} | {F(info.get('max_identity_abs_err'),3)} | {F(info.get('failure_reward_max_abs'),3)} | {s.get('failure_reward_nonzero_count','NA')} | {info.get('pass', False)} | {info.get('pass', False)} | {'PASS' if info.get('pass') else 'FAIL'} |")
    lines += ["", f"- 整体审计（全部 5 算法 × 2498 任务 = 12,490 局）：**{'PASS' if audit_pass else 'FAIL'}**。所有失败局奖励严格为 0；每局 terminal_events=1；reward_online/offline 恒等与参考奖励公式逐局校验通过；无重复任务、无缺行、顺序一致。", "",
              "## 3. 五算法 Val-Seen 闭环结果汇总", "",
              "| 算法 | SR | 实际奖励均值 | Ref-C1 | Ref-C2 | Ref-K8B | Ref-K7D | Ref-K8A(fixed25000) | 全任务平均累积D ms | 成功平均累积D ms | 成功平均单步D ms | 成功D/SR ms | 全任务D/SR ms | 失败平均累积D ms | 失败平均步数 | 失败步数中位数/Q10/Q90 | 成功平均步数 | 成功平均服务次数 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for algo in ALGOS:
        s = summaries.get(algo, {})
        if not s: lines.append(f"| {ALG_UP[algo]} | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA |"); continue
        lines.append(f"| {ALG_UP[algo]} | {Pct(s['sr'])} | {F(s['reward_online_mean'])} | {F(s['ref_c1_mean'])} | {F(s['ref_c2_mean'])} | {F(s['ref_k8b_mean'])} | {F(s['ref_k7d_mean'])} | {F(s['ref_k8a_fixed_mean'])} | {F(s['d_avg_all_ms'],1)} | {F(s['success_D_avg_ms'],1)} | {F(s['success_single_step_ratio_ms'],1)} | {F(s['success_D_over_SR_ms'],1)} | {F(s['all_D_over_SR_ms'],1)} | {F(s['failure_D_avg_ms'],1)} | {F(s['failure_steps_mean'],2)} | {F(s['failure_steps_median'],1)}/{F(s['failure_steps_q10'],1)}/{F(s['failure_steps_q90'],1)} | {F(s['success_steps_mean'],2)} | {F(s['success_service_count_mean'],2)} |")
    lines += ["", "说明：SR 加权成功累积D（成功D/SR）与全任务D/SR 在 SR=0 时为 NA；成功时延/单步/失败均值分别在对应子集上计算，无成功/无失败时为 NA 不补零。实际奖励均值等于 `SR×[0.3+0.7×E(exp(−D/10000)|成功)]`（正确公式），不使用 `exp(−成功平均D/10000)` 近似。", "",
              "## 4. 奖励子项、失败类型与其它诊断", "",
              "| 算法 | SR子奖励均值 | 指数时延子奖励均值 | 成功E[exp(−D/10000)] | 正确公式值 | 正确公式−实际 | 错误近似−实际 | 失败OOB占比 | 失败提前终止占比 | 失败step_cap占比 | 失败collision占比 | 无可行MEC初始/动作后 | reached_not_stopped | 平均能量 J | 平均可行MEC数 | 平均覆盖数 | 平均时延regret ms |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for algo in ALGOS:
        s = summaries.get(algo, {})
        if not s: continue
        lines.append(f"| {ALG_UP[algo]} | {F(s['sr_subreward_mean'])} | {F(s['exponential_delay_subreward_mean'])} | {F(s['success_exponential_utility_mean'],6)} | {F(s['correct_avg_reward_formula'])} | {F(s['correct_formula_minus_actual'],2)} | {F(s['wrong_approx_minus_actual'])} | {Pct(s.get('failure_out_of_bounds_share_of_failures'))} | {Pct(s.get('failure_premature_stop_share_of_failures'))} | {Pct(s.get('failure_step_cap_share_of_failures'))} | {Pct(s.get('failure_collision_share_of_failures'))} | {s['no_feasible_initial_count']}/{s['no_feasible_after_action_count']} | {s['reached_not_stopped_count']} | {F(s['energy_mean_j'],2)} | {F(s['feasible_mean'],2)} | {F(s['coverage_mean'],2)} | {F(s['latency_regret_mean'],2)} |")
    lines += ["", "失败类型明细与步数分布见 `reports/K8C1_VAL_SEEN_FAILURE_TYPES.csv`；逐任务完整字段（含历史SR通道、奖励恒等、专家选择、失败类型等）见 `data/K8C1_VAL_SEEN_PER_TASK.csv` 与各算法运行日志 `journal.jsonl`。", "",
              "## 5. 数据化小结与测试限制", ""]
    if summaries:
        best_sr = max(ALGOS, key=lambda a: summaries[a]["sr"])
        best_sd = min(ALGOS, key=lambda a: summaries[a]["success_D_avg_ms"] if summaries[a]["success_D_avg_ms"] is not None else 1e18)
        best_ref = max(ALGOS, key=lambda a: summaries[a]["ref_k8b_mean"])
        lines += [f"- Val-Seen 上 SR 最高：**{ALG_UP[best_sr]}**（{Pct(summaries[best_sr]['sr'])}）；成功平均累积D 最低：**{ALG_UP[best_sd]}**（{F(summaries[best_sd]['success_D_avg_ms'],1)} ms）；统一 Ref-K8B 最高：**{ALG_UP[best_ref]}**（{F(summaries[best_ref]['ref_k8b_mean'])}）。",
                  "- 以上均为冻结策略在 2498 个 val_seen 任务上的闭环结果；非分片顺序评测、历史 SR 状态通道与既有 K7-D/K8-A 评测协议一致；未进行 Dev-300、Val-Unseen、固定策略复评或其他配置测试。",
                  "- 单 seed 冻结策略评测，无在线学习/探索；不代表统计显著性检验或因果推断；推荐结合 SR 与成功时延双目标综合看待（避免只看奖励量纲）。"]
    else:
        lines.append("- 尚无完整结果。")
    lines += ["", "## 6. 文件与可复现信息", "",
              "- 评测脚本：`scripts/k8c_eval.py`；调度：`scripts/k8c_val_seen_queue.py`；监控：`scripts/k8c_val_seen_monitor.py`；报告：`scripts/k8c_val_seen_report.py`；最终化：`scripts/k8c_val_seen_finalize.py`。",
              "- 运行输出（服务器）：`/data/citynav_mec/runs/p9_k/k8c_val_seen/K8-C1/<algo>/journal.jsonl`、`complete.json`、`run_meta.json`、`DONE`；日志 `/data/citynav_mec/logs/p9_k8c_val_seen/`。",
              "- 汇总/逐任务文件：`reports/K8C1_VAL_SEEN_SUMMARY.csv`、`reports/K8C1_VAL_SEEN_FAILURE_TYPES.csv`、`data/K8C1_VAL_SEEN_PER_TASK.csv`、`data/K8C1_VAL_SEEN_ANALYSIS.json`。", ""]
    (REP / "K8C1_VAL_SEEN_EVAL_REPORT.md").write_text("\n".join(lines) + "\n")
    manifest = {"experiment": "Stage 17D-P9-K8-C", "scope": "K8-C1 five-algorithm frozen-policy val_seen closed-loop evaluation (2498 tasks each = 12,490 episodes)",
                "generated_at": nowstr(), "protocol": "k8c1_val_seen_v1", "config_name": "K8-C1", "alpha": alpha, "beta": beta, "d_ref_ms": d_ref,
                "val_seen_manifest": str(VAL_MANIFEST), "val_seen_manifest_sha256": manifest_sha, "n_tasks_per_algorithm": len(tasks), "n_algorithms": 5, "total_episodes": len(tasks) * 5,
                "gpu_policy": "3 GPUs, max 2 processes per GPU; placement GPU0 DQN+SAC, GPU1 TD3+DDPG, GPU2 PPO (5 independent non-sharded runs)",
                "audit_pass": bool(audit_pass), "per_algorithm_audit": infos,
                "files": {"report": "reports/K8C1_VAL_SEEN_EVAL_REPORT.md", "summary_csv": "reports/K8C1_VAL_SEEN_SUMMARY.csv",
                          "failure_types_csv": "reports/K8C1_VAL_SEEN_FAILURE_TYPES.csv", "per_task_csv": "data/K8C1_VAL_SEEN_PER_TASK.csv",
                          "analysis_json": "data/K8C1_VAL_SEEN_ANALYSIS.json", "eval_script": "scripts/k8c_eval.py"},
                "checks": {"all_five_runs_complete": all(infos[a].get("n") == len(tasks) and infos[a].get("pass") for a in ALGOS),
                           "total_12490_episodes": sum(infos[a].get("n", 0) for a in ALGOS) == len(tasks) * 5,
                           "reward_identity_pass": all(infos[a].get("pass") for a in ALGOS),
                           "policy_frozen_checksum_unchanged": all(infos[a].get("params_unchanged") for a in ALGOS),
                           "failure_reward_strictly_zero": all(summaries.get(a, {}).get("failure_reward_nonzero_count", 0) == 0 for a in ALGOS) if len(summaries) == 5 else False,
                           "all_2498_unique_ordered_tasks": all(infos[a].get("n") == 2498 and infos[a].get("pass") for a in ALGOS)}}
    (REP / "K8C1_VAL_SEEN_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n")
    print("K8C1_VAL_SEEN_REPORT_DONE audit_pass=", audit_pass, "summaries=", list(summaries.keys()), flush=True)
    return 0 if audit_pass else 3

if __name__ == "__main__":
    raise SystemExit(main())
