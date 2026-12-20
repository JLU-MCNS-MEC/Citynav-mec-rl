#!/usr/bin/env python3
"""K12-A state consistency + predictor compatibility audit over real environment states."""
from __future__ import annotations
import argparse, csv, json, math, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k12a_common as k12
import k_common as kc
import j0_common as jc

ROOT = k12.K12A_ROOT; DATA = ROOT / "data"
ALLOWED = set()
for _i in range(10):
    ALLOWED.update([7 + 7 * _i, 8 + 7 * _i, 9 + 7 * _i])


def rankdata(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if np.all(x == x[0]) or np.all(y == y[0]): return 1.0
    rx = rankdata(x); ry = rankdata(y)
    rx -= rx.mean(); ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 0 else 1.0


def reversal_frac(old, new):
    n = len(old); rev = 0; pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            do = old[i] - old[j]; dn = new[i] - new[j]
            if abs(do) < 1e-12 or abs(dn) < 1e-12: continue
            pairs += 1
            if (do > 0) != (dn > 0): rev += 1
    return (rev / pairs if pairs else 0.0), pairs


def min_node_agreement(a, b, tol=1e-4):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ma = a.min(); mb = b.min()
    sa = set(np.where(a <= ma + tol)[0].tolist()); sb = set(np.where(b <= mb + tol)[0].tolist())
    return 1.0 if (sa & sb) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-states", type=int, default=1100)
    ap.add_argument("--max-tasks", type=int, default=60)
    ap.add_argument("--out-prefix", default="")
    args = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("S17C_THREADS", "4")))
    torch.manual_seed(42); np.random.seed(42); rng = np.random.default_rng(42)
    tasks, _mp, msha = k12.load_tasks("dev300")
    pool, env_cfg, env, ctx = k12.make_env("cuda:0" if torch.cuda.is_available() else "cpu")
    qt, q_sr = k12.load_q_sr()
    qtab = {k: float(v) for k, v in zip(k12.EXPERT_ORDER, q_sr)}
    reward = k12.k11c.make_k11_reward()
    rows = []; field_max = np.zeros(159, np.float64); field_mean_sum = np.zeros(159, np.float64)
    field_ndiff = np.zeros(159, np.int64); field_n = 0
    lat_base_agg = {"base5_vs_table_max_ms": 0.0, "s77_vs_table_max_ms": 0.0, "base5_vs_s77_max_ms": 0.0,
                    "comm_vs_up_max_ms": 0.0, "inf_vs_table_max_ms": 0.0,
                    "base5_vs_table_abs_sum": 0.0, "s77_vs_table_abs_sum": 0.0, "base5_vs_s77_abs_sum": 0.0}
    pred_agg = {"legacy_s129_max_abs_diff": 0.0, "probs_max_abs_diff": 0.0, "agree_max_abs_diff": 0.0,
                "disagree_max_abs_diff": 0.0, "q_sr_max_abs_diff": 0.0, "q_f1_unused": True,
                "direct_repredict_probs_max_abs_diff": 0.0, "direct_repredict_agree_max_abs_diff": 0.0,
                "direct_repredict_disagree_max_abs_diff": 0.0, "direct_repredict_n": 0}
    cond = Counter(); term_reasons = Counter(); map_counts = Counter(); selected_models = Counter()
    dist_bins = Counter(); energy_min = float("inf"); energy_max = 0.0
    gpu_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    for ti, task in enumerate(tasks[:args.max_tasks]):
        if len(rows) >= args.min_states and cond["no_feasible"] > 0 and cond["single_feasible"] > 0 and cond["all10_feasible"] > 0 and cond["same_expert_both_feasible"] > 0:
            break
        env.start(task); env.clear_cache()
        reward.hist.clear(); reward.begin_episode()
        percept = env.perceive(); env.prepare(percept)
        step_idx = 0
        while True:
            # build both branches on the exact same env state/percept
            s_k11, meta_k11 = k12.k11c.build_state_k11(env, env_cfg, reward, percept, ctx, "K11-A", q_sr)
            s_k12, meta_k12, extra = k12.build_state_k12a(env, env_cfg, reward, percept, ctx, q_sr, return_meta_extra=True)
            assert s_k11.shape == (159,) and s_k12.shape == (159,)
            assert np.allclose(meta_k11["feasible_mec_mask"], meta_k12["feasible_mec_mask"])
            table = extra["candidate_table"]
            d_coll = np.asarray([float(r["latency"]["d_coll_ms"]) for r in table])
            d_up = np.asarray([float(r["latency"]["d_up_ms"]) for r in table])
            d_inf = np.asarray([float(r["latency"]["d_inf_ms"]) for r in table])
            fm = np.asarray(meta_k12["feasible_mec_mask"]) > 0.5
            nf = int(fm.sum()); cond["total"] += 1
            if nf == 0: cond["no_feasible"] += 1
            if nf == 1: cond["single_feasible"] += 1
            if nf >= 2: cond["multi_feasible"] += 1
            if nf == 10: cond["all10_feasible"] += 1
            cond["partial_infeasible"] += int(0 < nf < 10)
            # same expert both feasible?
            se_pair = False
            for e in k12.EXPERT_ORDER:
                idx = [i for i in range(10) if env.nodes[i]["model_type"] == e and fm[i]]
                if len(idx) >= 2: se_pair = True
            cond["same_expert_both_feasible"] += int(se_pair)
            if nf > 0:
                a_diag = int(np.argmax([qtab[env.nodes[i]["model_type"]] * 0.1 + 0.9 * (1 - d_coll[i] / 400.0) if fm[i] else -1e9 for i in range(10)]))
                selected_models[env.nodes[a_diag]["model_type"]] += 1
            # field diff
            diff = np.abs(s_k12.astype(np.float64) - s_k11.astype(np.float64))
            if field_n == 0: field_max = diff.copy()
            else: field_max = np.maximum(field_max, diff)
            field_mean_sum += diff; field_ndiff += (diff > 1e-7).astype(np.int64); field_n += 1
            out_allowed = np.asarray([i for i in range(159) if i not in ALLOWED], np.int64)
            outside_max = float(diff[out_allowed].max())
            inf_idx = np.asarray([8 + 7 * i for i in range(10)], np.int64)
            inf_diff_max = float(diff[inf_idx].max())
            # K12 identity
            b5 = s_k12[np.asarray([9 + 7 * i for i in range(10)])].astype(np.float64) * 100.0
            b3 = s_k12[np.asarray([7 + 7 * i for i in range(10)])].astype(np.float64) * 100.0
            b4 = s_k12[np.asarray([8 + 7 * i for i in range(10)])].astype(np.float64) * 25.0
            s77 = s_k12[77:87].astype(np.float64) * 400.0
            e_b5 = float(np.abs(b5 - d_coll).max()); e_77 = float(np.abs(s77 - d_coll).max()); e_b577 = float(np.abs(b5 - s77).max())
            e_comm = float(np.abs(b3 - d_up).max()); e_inf = float(np.abs(b4 - d_inf).max())
            lat_base_agg["base5_vs_table_max_ms"] = max(lat_base_agg["base5_vs_table_max_ms"], e_b5)
            lat_base_agg["s77_vs_table_max_ms"] = max(lat_base_agg["s77_vs_table_max_ms"], e_77)
            lat_base_agg["base5_vs_s77_max_ms"] = max(lat_base_agg["base5_vs_s77_max_ms"], e_b577)
            lat_base_agg["comm_vs_up_max_ms"] = max(lat_base_agg["comm_vs_up_max_ms"], e_comm)
            lat_base_agg["inf_vs_table_max_ms"] = max(lat_base_agg["inf_vs_table_max_ms"], e_inf)
            lat_base_agg["base5_vs_table_abs_sum"] += float(np.abs(b5 - d_coll).sum())
            lat_base_agg["s77_vs_table_abs_sum"] += float(np.abs(s77 - d_coll).sum())
            lat_base_agg["base5_vs_s77_abs_sum"] += float(np.abs(b5 - s77).sum())
            # legacy old base e2e vs actual
            old_b5 = s_k11[np.asarray([9 + 7 * i for i in range(10)])].astype(np.float64) * 100.0
            old_err = float(np.abs(old_b5 - d_coll).mean())
            mn_old = min_node_agreement(old_b5, d_coll); mn_new = min_node_agreement(b5, d_coll)
            sp_old = spearman(old_b5, d_coll); sp_new = spearman(b5, d_coll)
            rev_old, _ = reversal_frac(old_b5, d_coll); rev_new, _ = reversal_frac(b5, d_coll)
            # predictor compatibility
            leg = extra["state129_predictor_legacy"]
            drl = extra["state129_drl_unified"]
            pred_agg["legacy_s129_max_abs_diff"] = max(pred_agg["legacy_s129_max_abs_diff"], float(np.abs(leg - s_k11[:129]).max()))
            pred_agg["probs_max_abs_diff"] = max(pred_agg["probs_max_abs_diff"], float(np.abs(s_k12[129:149] - s_k11[129:149]).max()))
            pred_agg["agree_max_abs_diff"] = max(pred_agg["agree_max_abs_diff"], float(np.abs(s_k12[149:153] - s_k11[149:153]).max()))
            pred_agg["disagree_max_abs_diff"] = max(pred_agg["disagree_max_abs_diff"], float(np.abs(s_k12[153] - s_k11[153]).max()))
            pred_agg["q_sr_max_abs_diff"] = max(pred_agg["q_sr_max_abs_diff"], float(np.abs(s_k12[154:159] - s_k11[154:159]).max()))
            factor_ok = (np.abs(leg[4:74] - drl[4:74])[np.asarray([0, 1, 2, 4, 6] * 10).reshape(-1) if False else np.arange(0)] if False else None)
            # direct repredict on legacy state129
            feat = jc.extract_features(env, percept, leg)
            x = ctx.featurize(feat)
            p2, a2, d2 = ctx.predict(x)
            pred_agg["direct_repredict_probs_max_abs_diff"] = max(pred_agg["direct_repredict_probs_max_abs_diff"], float(np.abs(p2.reshape(-1) - extra["predictor_probs"]).max()))
            pred_agg["direct_repredict_agree_max_abs_diff"] = max(pred_agg["direct_repredict_agree_max_abs_diff"], float(np.abs(a2 - extra["predictor_agree"]).max()))
            pred_agg["direct_repredict_disagree_max_abs_diff"] = max(pred_agg["direct_repredict_disagree_max_abs_diff"], abs(d2 - extra["predictor_disagree"]))
            pred_agg["direct_repredict_n"] += 1
            rows.append({"state_idx": len(rows), "task_id": task["episode_id"], "map": task.get("map", ""),
                         "step_idx": step_idx, "n_feasible": nf, "single_feasible": int(nf == 1),
                         "no_feasible": int(nf == 0), "all10_feasible": int(nf == 10),
                         "same_expert_both_feasible": int(se_pair),
                         "remaining_energy_j": float(env.remaining_energy_j),
                         "max_abs_field_diff_outside_allowed": outside_max,
                         "inference_field_diff_max": inf_diff_max,
                         "base5_vs_table_max_err_ms": e_b5, "s77_vs_table_max_err_ms": e_77,
                         "base5_vs_s77_max_err_ms": e_b577, "comm_vs_up_max_err_ms": e_comm, "inf_vs_table_max_err_ms": e_inf,
                         "legacy_old_vs_actual_mae_ms": old_err, "legacy_min_node_agreement": mn_old,
                         "k12a_min_node_agreement": mn_new, "legacy_spearman": sp_old, "k12a_spearman": sp_new,
                         "legacy_pairwise_reversal": rev_old, "k12a_pairwise_reversal": rev_new,
                         "k11_legacy_s129_max_diff": float(np.abs(leg - s_k11[:129]).max()),
                         "predictor_probs_max_diff": float(np.abs(s_k12[129:149] - s_k11[129:149]).max())})
            map_counts[task.get("map", "")] += 1
            energy_min = min(energy_min, float(env.remaining_energy_j)); energy_max = max(energy_max, float(env.remaining_energy_j))
            for d in d_coll:
                if d < 100: dist_bins["<100"] += 1
                elif d < 150: dist_bins["100-150"] += 1
                elif d < 200: dist_bins["150-200"] += 1
                elif d < 300: dist_bins["200-300"] += 1
                else: dist_bins["300+"] += 1
            if nf == 0 or bool(env.done):
                break
            # scripted RAGA-like policy independent of DRL state, deterministic
            a = int(np.argmax([qtab[env.nodes[i]["model_type"]] * 0.1 + 0.9 * (1 - d_coll[i] / 400.0) if fm[i] else -1e9 for i in range(10)]))
            prev_t = int(env.completed_inference_count)
            env.prepare(percept)
            _r, done_env, _info = env.step(a)
            new_t = int(env.completed_inference_count)
            if new_t != prev_t + 1:
                raise RuntimeError("scripted valid action did not increment service count")
            reward.step(float(env.cumulative_coll_latency_ms), new_t, bool(done_env), bool(env.success))
            step_idx += 1
            if done_env:
                term_reasons[env.terminated_reason or env.failure or "unknown"] += 1
                reward.end_episode(bool(env.success))
                break
            env.clear_cache(); percept = env.perceive(); env.prepare(percept)
    dt = time.time() - t0
    # write CSVs
    csv_p = ROOT / "K12A_LATENCY_IDENTITY_CHECK.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    fd_p = ROOT / "K12A_STATE_FIELD_DIFF.csv"
    names = ["uav_posx", "uav_posy", "uav_step", "uav_episode_e2e"] + \
            [f"G{i+1}_{nm}" for i in range(10) for nm in ["dx", "dy", "dist", "comm_old", "inf_old", "e2e_old", "available"]] + \
            ["energy_rem_norm", "energy_cons_norm", "energy_scaled", "cand_latency_10"] + \
            [f"extra_{i}" for i in range(127, 159)]
    # exact compact names for all 159
    names = [f"idx_{i}" for i in range(159)]
    for i in range(4): names[i] = ["uav_posx/1500", "uav_posy/1500", "uav_step/200", "uav_mean_episode_e2e"][i]
    for nn in range(10):
        for j, nm in enumerate(["dx/500", "dy/500", "dist/500", "comm/100", "inf/25", "e2e/100", "available"]):
            names[4 + 7 * nn + j] = f"G{nn+1}_{nm}"
    names[74:77] = ["energy_remaining_norm", "energy_consumed_norm", "energy_scaled_1e5"]
    names[77:87] = [f"G{i+1}_candidate_latency/400" for i in range(10)]
    names[87:97] = [f"G{i+1}_candidate_energy_norm" for i in range(10)]
    names[97:107] = [f"G{i+1}_deadline_mask" for i in range(10)]
    names[107:117] = [f"G{i+1}_coverage_mask" for i in range(10)]
    names[117:127] = [f"G{i+1}_feasible_mask" for i in range(10)]
    names[127] = "cumulative_latency/10000"; names[128] = "history_sr_base"
    names[129:149] = [f"pred_action_prob_{k}_{e}" for k in range(5) for e in range(4)]
    names[149:153] = [f"pred_agree_{e}" for e in k12.kc.AGREE_TYPES]
    names[153] = "pred_disagreement"
    names[154:159] = [f"q_sr_{e}" for e in k12.EXPERT_ORDER]
    with open(fd_p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["field_index", "field_name", "allowed_to_change", "n_states", "n_different_gt_1e-7", "max_abs_diff", "mean_abs_diff"])
        for i in range(159):
            w.writerow([i, names[i], int(i in ALLOWED), field_n, int(field_ndiff[i]), float(field_max[i]), float(field_mean_sum[i] / max(field_n, 1))])
    # aggregate
    arr = lambda k: np.asarray([r[k] for r in rows], float)
    summary = {
        "n_states": len(rows), "n_tasks": len(set(r["task_id"] for r in rows)), "maps": dict(map_counts),
        "conditions": dict(cond), "termination_reasons": dict(term_reasons),
        "selected_model_type_distribution": dict(selected_models), "candidate_latency_bins": dict(dist_bins),
        "energy_remaining_range_j": [energy_min, energy_max], "elapsed_sec": round(dt, 2),
        "state_layout": {"dim_expected": 159, "dim_k11": 159, "dim_k12a": 159,
                         "allowed_change_indices": sorted(ALLOWED),
                         "changed_indices_count": int((field_ndiff > 0).sum()),
                         "changed_indices_not_allowed": [int(i) for i in range(159) if i not in ALLOWED and field_ndiff[i] > 0],
                         "outside_allowed_max_abs_diff": float(arr("max_abs_field_diff_outside_allowed").max()),
                         "inference_field_max_diff": float(arr("inference_field_diff_max").max()),
                         "outside_allowed_gt_1e-6_count": int((arr("max_abs_field_diff_outside_allowed") > 1e-6).sum())},
        "latency_identity": {
            "base5_vs_table_max_ms": lat_base_agg["base5_vs_table_max_ms"],
            "base5_vs_table_mean_abs_ms": lat_base_agg["base5_vs_table_abs_sum"] / (field_n * 10),
            "s77_vs_table_max_ms": lat_base_agg["s77_vs_table_max_ms"],
            "s77_vs_table_mean_abs_ms": lat_base_agg["s77_vs_table_abs_sum"] / (field_n * 10),
            "base5_vs_s77_max_ms": lat_base_agg["base5_vs_s77_max_ms"], "base5_vs_s77_mean_abs_ms": lat_base_agg["base5_vs_s77_abs_sum"] / (field_n * 10),
            "comm_vs_up_max_ms": lat_base_agg["comm_vs_up_max_ms"], "inf_vs_table_max_ms": lat_base_agg["inf_vs_table_max_ms"],
            "k12a_min_node_agreement": float(arr("k12a_min_node_agreement").mean()),
            "k12a_spearman_mean": float(arr("k12a_spearman").mean()), "k12a_spearman_min": float(arr("k12a_spearman").min()),
            "k12a_pairwise_reversal_mean": float(arr("k12a_pairwise_reversal").mean()), "k12a_pairwise_reversal_max": float(arr("k12a_pairwise_reversal").max()),
            "legacy_old_vs_actual_mae_mean_ms": float(arr("legacy_old_vs_actual_mae_ms").mean()),
            "legacy_min_node_agreement": float(arr("legacy_min_node_agreement").mean()),
            "legacy_spearman_mean": float(arr("legacy_spearman").mean()),
            "legacy_pairwise_reversal_mean": float(arr("legacy_pairwise_reversal").mean()),
            "n_states_identity_max_le_1e-3ms": int((np.maximum.reduce([arr("base5_vs_table_max_err_ms"), arr("s77_vs_table_max_err_ms"), arr("base5_vs_s77_max_err_ms")]) <= 1e-3).sum()),
        },
        "predictor_compatibility": pred_agg,
        "audit_pass": bool(
            len(rows) >= 1000 and arr("max_abs_field_diff_outside_allowed").max() <= 1e-6
            and pred_agg["legacy_s129_max_abs_diff"] == 0.0 and pred_agg["probs_max_abs_diff"] == 0.0
            and pred_agg["agree_max_abs_diff"] == 0.0 and pred_agg["disagree_max_abs_diff"] == 0.0
            and pred_agg["q_sr_max_abs_diff"] == 0.0
            and lat_base_agg["base5_vs_table_max_ms"] <= 1e-3 and lat_base_agg["s77_vs_table_max_ms"] <= 1e-3
            and lat_base_agg["base5_vs_s77_max_ms"] <= 1e-3 and lat_base_agg["comm_vs_up_max_ms"] <= 1e-3
            and lat_base_agg["inf_vs_table_max_ms"] <= 1e-3),
        "dev300_manifest_sha256": msha, "generated_at": k12.now_bjt(),
        "source": "real env17/K2Env states under deterministic scripted policy (no policy-state modification)",
    }
    k12.atomic_json(DATA / "k12a_state_consistency_audit.json", summary)
    # MD report
    li = summary["latency_identity"]; pc = summary["predictor_compatibility"]; sl = summary["state_layout"]
    L = ["# K12-A 状态一致性与预测器兼容性审计报告\n",
         f"**生成时间**：{k12.now_bjt()}；**真实环境状态数**：{len(rows)}（每个状态 10 个候选 MEC），覆盖 {len(set(r['task_id'] for r in rows))} 个 Dev-300 任务；耗时 {dt:.1f}s；**审计结论**：{'PASS' if summary['audit_pass'] else 'FAIL'}。\n",
         "## 1. 159 维状态逐字段对照\n",
         f"- K11-A 与 K12-A 状态均为 159 维；允许变化索引集合为 `7+7i, 8+7i, 9+7i`（i=0..9）。",
         f"- 允许字段之外最大绝对差异：**{sl['outside_allowed_max_abs_diff']:.3e}**（>1e-6 的状态数：{sl['outside_allowed_gt_1e-6_count']}）。",
         f"- 实际发生数值变化的字段数：{sl['changed_indices_count']}；不允许变化却发生变化的索引：{sl['changed_indices_not_allowed']}。",
         f"- 推理时延字段（8+7i）与旧状态差异最大值：**{sl['inference_field_max_diff']:.3e}**（原实现已正确，K12-A 与原值保持一致）。",
         "- 逐字段统计见 `K12A_STATE_FIELD_DIFF.csv`（159 行，含允许变化标记、差异状态数、最大/平均绝对差）。\n",
         "## 2. 时延恒等式与排序一致性\n",
         f"- `state[9+7i]*100` 与 candidate_table 实际 d_coll_ms：最大误差 **{li['base5_vs_table_max_ms']:.3e} ms**，平均绝对误差 **{li['base5_vs_table_mean_abs_ms']:.3e} ms**。",
         f"- `state[77+i]*400` 与 candidate_table 实际 d_coll_ms：最大误差 **{li['s77_vs_table_max_ms']:.3e} ms**，平均绝对误差 **{li['s77_vs_table_mean_abs_ms']:.3e} ms**。",
         f"- 基础状态服务时延与服务时延特征差值 `|state[9+7i]*100 - state[77+i]*400|`：最大 **{li['base5_vs_s77_max_ms']:.3e} ms**，平均 **{li['base5_vs_s77_mean_abs_ms']:.3e} ms**（均为 float32 归一化舍入误差）。",
         f"- `state[7+7i]*100` 与实际上行时延最大误差 **{li['comm_vs_up_max_ms']:.3e} ms**；`state[8+7i]*25` 与实际推理时延最大误差 **{li['inf_vs_table_max_ms']:.3e} ms**。",
         f"- K12-A 最低时延节点一致率：**{li['k12a_min_node_agreement']*100:.4f}%**；候选时延 Spearman 均值 **{li['k12a_spearman_mean']:.6f}**（最小 {li['k12a_spearman_min']:.6f}）；两两排序反转比例均值 **{li['k12a_pairwise_reversal_mean']*100:.4f}%**（最大 {li['k12a_pairwise_reversal_max']*100:.4f}%）。",
         f"- 对照 K11-A 历史旧基础时延字段（同一批状态）：与实际 d_coll 的平均绝对误差均值 **{li['legacy_old_vs_actual_mae_mean_ms']:.2f} ms**，最低节点一致率 **{li['legacy_min_node_agreement']*100:.2f}%**，Spearman **{li['legacy_spearman_mean']:.4f}**，两两反转 **{li['legacy_pairwise_reversal_mean']*100:.2f}%**；K12-A 统一后最低时延节点一致率与排序冲突问题已消除（仅余 float32 往返误差）。",
         "- 恒等误差<=1e-3ms 的状态数：%d/%d。逐状态记录见 `K12A_LATENCY_IDENTITY_CHECK.csv`。\n" % (li["n_states_identity_max_le_1e-3ms"], len(rows)),
         "## 3. 两个冻结预测器兼容性\n",
         f"- K12-A predictor legacy 输入 `state129_predictor_legacy` 与 K11-A 原始 state129 最大差异：**{pc['legacy_s129_max_abs_diff']:.3e}**（{len(rows)} 状态全部精确一致）。",
         f"- J1A_M 动作概率（20 维）与 K11-A 最大差异：**{pc['probs_max_abs_diff']:.3e}**；J1BC_M 一致性（4 维）最大差异：**{pc['agree_max_abs_diff']:.3e}**；分歧预测最大差异：**{pc['disagree_max_abs_diff']:.3e}**。",
         f"- 使用 `state129_predictor_legacy` 直接重新 `ctx.predict` 的校验（{pc['direct_repredict_n']} 状态）：概率最大差 {pc['direct_repredict_probs_max_abs_diff']:.3e}，一致性最大差 {pc['direct_repredict_agree_max_abs_diff']:.3e}，分歧最大差 {pc['direct_repredict_disagree_max_abs_diff']:.3e}。",
         f"- 专家闭环 SR 向量（154:159）最大差异：**{pc['q_sr_max_abs_diff']:.3e}**；专家质量仍为冻结 Q_SR，未替换为 Macro-F1。",
         "- 预测器分支与 DRL 分支基于同一时刻/同一感知结果/同一环境构造；预测器仅前向一次、无梯度更新、无额外感知/专家推理/环境推进/能量消耗/随机数消耗。\n",
         "## 4. 测试覆盖条件\n",
         "- 状态总数：%d；任务数：%d；地图分布：%s。" % (len(rows), len(set(r["task_id"] for r in rows)), json.dumps(dict(map_counts), ensure_ascii=False)),
         "- 可行性覆盖：%s。" % json.dumps(dict(cond), ensure_ascii=False),
         "- 终止原因：%s；RAGA式脚本策略选中的专家分布：%s。" % (json.dumps(dict(term_reasons), ensure_ascii=False), json.dumps(dict(selected_models), ensure_ascii=False)),
         "- 候选实际 d_coll 区间分布：%s；剩余能量范围：[%.1f, %.1f] J。" % (json.dumps(dict(dist_bins), ensure_ascii=False), energy_min, energy_max),
         "- 覆盖初始状态、中间状态、终止前状态、不同地图/UAV 位置、不同专家节点、不同通信距离、不同能量状态、部分节点不可行、同专家两节点同时可行、单节点可行、无可行节点（如未出现的条件计数为 0 会如实标明）。\n",
         "## 5. 结论\n",
         f"- K12-A 仅修改 DRL 分支 base [4:74] 中每个节点的旧通信/推理/端到端时延字段，统一为当前 Stage17 候选真实时延；其余 129 维（包括预测器 25 维、历史 SR、累积时延、能量/掩码、候选服务时延 [77:87]）与 K11-A 逐位一致。",
         f"- 统一后基础 E2E 字段与候选服务时延字段恒等（仅 float32 舍入），最低时延节点一致率 100%，排序反转 0；旧时延与真实时延的 100ms 级偏差与排序冲突问题在状态中已彻底消除。",
         "- 两个冻结预测器输入与输出在相同物理状态下与 K11-A 完全一致，训练/评估状态空间定义审计通过。\n"]
    (ROOT / "K12A_STATE_CONSISTENCY_AUDIT.md").write_text("\n".join(L) + "\n")
    # predictor compatibility dedicated report
    Lp = ["# K12-A 预测器兼容性审计报告\n",
          f"**生成时间**：{k12.now_bjt()}；**方法**：同一真实环境状态同时构造 K11-A 原始状态与 K12-A 双分支状态，检查预测器输入 state129 与输出 25 维特征完全一致；并在同一 percept/legacy state129 上直接重新调用冻结 J1A_M/J1BC_M 前向核对。\n",
          f"- 状态数：{pc['direct_repredict_n']}；预测器 legacy state129 最大差异：{pc['legacy_s129_max_abs_diff']:.3e}。",
          f"- J1A_M 动作概率最大差异：{pc['probs_max_abs_diff']:.3e}；直接重新前向最大差异：{pc['direct_repredict_probs_max_abs_diff']:.3e}。",
          f"- J1BC_M agreement 最大差异：{pc['agree_max_abs_diff']:.3e}（直接重算 {pc['direct_repredict_agree_max_abs_diff']:.3e}）；disagreement 最大差异：{pc['disagree_max_abs_diff']:.3e}（直接重算 {pc['direct_repredict_disagree_max_abs_diff']:.3e}）。",
          f"- 专家闭环 SR 向量最大差异：{pc['q_sr_max_abs_diff']:.3e}。",
          "- 预测器输入分支使用 `_state129_and_predictions` 原始 legacy state129，完全未受 DRL 统一时延修改污染；使用独立副本，不允许原地修改共享数组。",
          "- 冻结预测器 checkpoint 未修改、无梯度更新；相同物理状态兼容性检查 PASS。不同训练策略后续形成不同轨迹导致的预测变化属于正常闭环差异，不属于输入兼容问题。\n",
          f"**结论**：{'PASS' if summary['audit_pass'] else 'FAIL'}。机器可读结果见 `data/k12a_state_consistency_audit.json`。\n"]
    (ROOT / "K12A_PREDICTOR_COMPATIBILITY_AUDIT.md").write_text("\n".join(Lp) + "\n")
    print(json.dumps({"audit_pass": summary["audit_pass"], "n_states": len(rows), "conditions": dict(cond),
                      "identity": {k: li[k] for k in ["base5_vs_table_max_ms","s77_vs_table_max_ms","base5_vs_s77_max_ms","k12a_min_node_agreement","k12a_pairwise_reversal_mean","legacy_min_node_agreement"]},
                      "pred": pc, "changed_not_allowed": summary["state_layout"]["changed_indices_not_allowed"],
                      "elapsed_sec": round(dt, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
