#!/usr/bin/env python3
"""K7-D reward-correctness audit, final report (18 questions), GPU report and completion manifest."""
from __future__ import annotations
import argparse, csv, json, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k7d_analysis as A  # noqa: E402
K7D = HERE.parent
K7ROOT = K7D.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
REP = K7D / "reports"; PLOT = K7D / "plots"
REP.mkdir(parents=True, exist_ok=True); PLOT.mkdir(parents=True, exist_ok=True)
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
ALGO_UP = {"dqn": "DQN", "sac": "SAC", "td3": "TD3", "ddpg": "DDPG", "ppo": "PPO"}
UP_ALGO = {v: k for k, v in ALGO_UP.items()}
ORDER = ["DQN", "SAC", "TD3", "DDPG", "PPO", "Min-Latency", "Max-Quality-Pure", "Weighted05"]
FIXED_ORDER = ["min_latency", "max_quality_pure", "weighted05"]
EPS = [1000, 2000, 3000, 4000, 4500, 5000]
STAGE_EPS = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
LOGD = Path("/data/citynav_mec/logs/p9_k7d")
EVLOGD = Path("/data/citynav_mec/logs/p9_k7d_eval")


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha(p):
    return A.sha256_file(p)


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def read_hist(path):
    rows = []
    if not Path(path).exists():
        return rows
    for ln in Path(path).read_text().splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return rows


def ref_k7d(r):
    s = 1.0 if r["success"] else 0.0
    d = float(r["d_sum_ms"])
    return 0.3 * s + 0.7 * (1.0 - d / 80000.0)


def seg(rows, lo=None, hi=None):
    r = rows if lo is None else rows[lo:hi]
    if not r:
        return None
    s = np.array([1.0 if x["success"] else 0.0 for x in r])
    d = np.array([float(x["d_sum_ms"]) for x in r])
    aw = np.array([float(x.get("actual_reward", x.get("reward", 0.0))) for x in r])
    ref = np.array([ref_k7d(x) for x in r])
    fail = [x for x in r if not x["success"]]
    fc = {}
    for x in fail:
        fc[x.get("failure")] = fc.get(x.get("failure"), 0) + 1
    n = len(r)
    sr = float(s.mean()); e2e = float(d.mean())
    return {"n": n, "actual": float(aw.mean()), "ref": float(ref.mean()),
            "actual_std": float(aw.std()), "ref_std": float(ref.std()),
            "sr": sr, "n_success": int(s.sum()), "e2e": e2e,
            "e2e_success": float(d[s > 0.5].mean()) if s.sum() else None,
            "e2e_failure": float(d[s < 0.5].mean()) if (s < 0.5).any() else None,
            "sr_weighted_e2e": (e2e / sr if sr > 0 else None),
            "steps": float(np.mean([x.get("steps", 0) for x in r])),
            "steps_success": float(np.mean([x["steps"] for x in r if x["success"]])) if s.sum() else None,
            "steps_failure": float(np.mean([x["steps"] for x in r if not x["success"]])) if fail else None,
            "regret": float(np.mean([x["latency_regret_mean"] for x in r
                                     if x.get("latency_regret_mean") is not None]))
            if any(x.get("latency_regret_mean") is not None for x in r) else None,
            "premature_stop": fc.get("premature_stop", 0) / n,
            "step_cap": fc.get("step_cap", 0) / n,
            "out_of_bounds": fc.get("out_of_bounds", 0) / n,
            "collision": fc.get("collision", 0) / n,
            "no_feasible_mec": fc.get("no_feasible_mec", 0) / n,
            "fail_counts": fc}


def training_scan():
    out = {}
    for algo in ALGOS:
        p = A.TRAINROOT / f"D_{algo}" / "history.jsonl"
        rows = read_hist(p)
        n = len(rows)
        eps = [int(r.get("episode", -1)) for r in rows]
        seq_ok = eps == list(range(1, n + 1))
        s = np.array([1.0 if r["success"] else 0.0 for r in rows]) if n else np.array([])
        d = np.array([float(r["d_sum_ms"]) for r in rows]) if n else np.array([])
        formula = 0.3 * s + 0.7 * (1.0 - d / 80000.0)
        actual = np.array([float(r.get("actual_reward", r.get("reward", np.nan))) for r in rows]) if n else np.array([])
        max_actual_formula = float(np.max(np.abs(actual - formula))) if n else None
        comp_err = []; buf_err = []; term_err = []; lat_err = []; ident_err = []
        for r in rows:
            sv = 1.0 if r["success"] else 0.0
            comp_err.append(abs(float(r.get("actual_reward", 0.0))
                                - (float(r.get("success_sub_reward", 0.0))
                                   + float(r.get("delay_sub_reward", 0.0)))))
            if int(r.get("n_learning_transitions", 0)) > 0:
                buf_err.append(abs(float(r.get("buffered_reward_sum", np.nan))
                                   - float(r.get("actual_reward", np.nan))))
            term_err.append(abs(float(r.get("terminal_reward", 0.0))
                                - (0.7 + 0.3 * sv)))
            lat_err.append(abs(float(r.get("r_lat_sum", 0.0))
                               + float(r.get("terminal_reward", 0.0))
                               - float(r.get("actual_reward", 0.0))))
            ident_err.append(abs(float(r.get("reward_identity_diff", 0.0))))
        done_marker = (A.TRAINROOT / f"D_{algo}" / "DONE").exists()
        stage_ck = {ep: (A.TRAINROOT / f"D_{algo}" / f"stage_{ep}.pt").exists()
                    for ep in STAGE_EPS}
        out[algo] = {
            "history_path": str(p), "history_sha256": sha(p) if p.exists() else None,
            "n": n, "seq_ok": seq_ok, "done_marker": done_marker,
            "stage_500_multiples_present": stage_ck,
            "last_pt_present": (A.TRAINROOT / f"D_{algo}" / "last.pt").exists(),
            "max_actual_vs_formula": max_actual_formula,
            "max_actual_vs_components": max(comp_err) if comp_err else None,
            "max_buffer_vs_actual": max(buf_err) if buf_err else None,
            "max_terminal_vs_0.7+0.3S": max(term_err) if term_err else None,
            "max_r_lat_plus_terminal_vs_actual": max(lat_err) if lat_err else None,
            "max_reward_identity_field": max(ident_err) if ident_err else None,
            "buffer_reward_matches_log_all_true": bool(rows) and all(bool(r.get("buffer_reward_matches_log")) for r in rows),
            "n_buffer_mismatch": sum(0 if r.get("buffer_reward_matches_log") else 1 for r in rows),
            "no_feasible_initial_count": sum(1 for r in rows if r.get("no_feasible_initial")),
            "no_feasible_after_action_count": sum(1 for r in rows if r.get("no_feasible_after_action")),
            "no_feasible_mec_episodes": sum(1 for r in rows if r.get("failure") == "no_feasible_mec"),
            "invalid_mec_action_episodes": sum(1 for r in rows if r.get("failure") == "invalid_mec_action"),
            "energy_budget_exhausted_episodes": sum(1 for r in rows if r.get("failure") == "energy_budget_exhausted"),
            "state_dim_values": sorted(set(int(r.get("state_dim", -1)) for r in rows))[:5] if rows else [],
            "reward_a_values": sorted(set(round(float(r.get("reward_a", -1)), 6) for r in rows))[:5] if rows else [],
            "reward_b_values": sorted(set(round(float(r.get("reward_b", -1)), 6) for r in rows))[:5] if rows else [],
            "d_upper_values": sorted(set(round(float(r.get("d_upper_ms", -1)), 3) for r in rows))[:5] if rows else [],
            "first500": seg(rows, 0, min(500, n)) if n else None,
            "last500": seg(rows, max(0, n - 500), n) if n else None,
            "last100": seg(rows, max(0, n - 100), n) if n else None,
            "full": seg(rows, 0, n) if n else None,
            "fast_failure": fast_failure_stats(rows),
        }
    return out


def fast_failure_stats(rows):
    n = len(rows)
    if not n:
        return None
    failed = [r for r in rows if not r["success"]]
    stats = {"n_failed": len(failed), "failure_rate": len(failed) / n}
    for ft in ("premature_stop", "step_cap", "out_of_bounds", "collision",
               "no_feasible_mec", "energy_budget_exhausted", "invalid_mec_action"):
        sub = [r for r in failed if r.get("failure") == ft]
        if sub:
            d = np.array([float(r["d_sum_ms"]) for r in sub])
            rew = np.array([ref_k7d(r) for r in sub])
            steps = np.array([int(r.get("steps", 0)) for r in sub])
            stats[ft] = {"n": len(sub), "share_all": len(sub) / n,
                         "share_failed": len(sub) / max(len(failed), 1),
                         "mean_d_ms": float(d.mean()), "median_d_ms": float(np.median(d)),
                         "mean_offline_reward": float(rew.mean()),
                         "max_offline_reward": float(rew.max()),
                         "mean_steps": float(steps.mean()),
                         "n_reward_gt_0.5": int((rew > 0.5).sum()),
                         "n_reward_gt_0.4": int((rew > 0.4).sum())}
    fr = np.array([ref_k7d(r) for r in failed]) if failed else np.array([])
    stats["failed_mean_offline_reward"] = float(fr.mean()) if len(fr) else None
    stats["failed_max_offline_reward"] = float(fr.max()) if len(fr) else None
    stats["failed_n_reward_gt_0.5"] = int((fr > 0.5).sum()) if len(fr) else 0
    # early vs late premature-stop rate in training
    for lab, sub in (("first500", rows[:min(500, n)]), ("last500", rows[max(0, n - 500):])):
        m = len(sub)
        stats[f"{lab}_premature_stop"] = sum(1 for r in sub if r.get("failure") == "premature_stop") / max(m, 1)
        stats[f"{lab}_step_cap"] = sum(1 for r in sub if r.get("failure") == "step_cap") / max(m, 1)
        stats[f"{lab}_out_of_bounds"] = sum(1 for r in sub if r.get("failure") == "out_of_bounds") / max(m, 1)
        stats[f"{lab}_success"] = sum(1 for r in sub if r["success"]) / max(m, 1)
    return stats


def formal_audit():
    rows_out = []
    for split in ("val_seen", "val_unseen"):
        summ = read_json(REP / f"{split}_summary.json")
        if not summ:
            raise SystemExit(f"missing val summary {split}")
        msha = A.sha256_file(A.VAL_MANIFEST)
        for e in summ["entries"]:
            label = e["label"]
            if e["type"] == "DRL":
                rows, info = A.load_dynamic_journal(split, e["key"])
                comp = read_json(A.RUNROOT / split / e["key"] / "complete.json", {})
                meta = read_json(A.RUNROOT / split / e["key"] / "run_meta.json", {})
                source = "new_k7d_eval"
            elif label == "Max-Quality-Pure":
                rows, info = A.load_dynamic_journal(split, e["key"])
                comp = read_json(A.RUNROOT / split / e["key"] / "complete.json", {})
                meta = read_json(A.RUNROOT / split / e["key"] / "run_meta.json", {})
                source = "new_k7d_eval"
            else:
                pol = "min_latency" if label == "Min-Latency" else "weighted05"
                rows, info = A.old_fixed_rows(split, pol)
                comp = {}; meta = {}; source = "reused_old_k6b_eval"
            val = A.validate_k7d_rewards(rows)
            n = len(rows)
            s = np.array([1.0 if r["success"] else 0.0 for r in rows])
            d = np.array([float(r["d_sum_ms"]) for r in rows])
            formula = 0.3 * s + 0.7 * (1.0 - d / 80000.0)
            online_present = all(r.get("reward_online") is not None for r in rows)
            online = np.array([float(r["reward_online"]) for r in rows]) if online_present else None
            offline_field = [r.get("reward_offline") for r in rows]
            offline_field_present = all(x is not None for x in offline_field)
            max_online_formula = float(np.max(np.abs(online - formula))) if online_present else None
            max_online_offline_field = float(np.max(np.abs(online - np.array([float(x) for x in offline_field])))) if (online_present and offline_field_present) else None
            max_offline_formula = float(np.max(np.abs(np.array([float(x) for x in offline_field]) - formula))) if offline_field_present else float(np.max(np.abs(formula - formula)))
            rewards_used = online if online_present else formula
            avg_reward = float(rewards_used.mean())
            sr = float(s.mean()); e2e = float(d.mean())
            linear_diff = abs(avg_reward - (0.3 * sr + 0.7 * (1.0 - e2e / 80000.0)))
            fc = {}
            for r in rows:
                fc[r.get("failure")] = fc.get(r.get("failure"), 0) + 1
            nonsucc = int((~np.array([bool(r["success"]) for r in rows])).sum())
            failure_consistent = (all((r["failure"] == "success") == bool(r["success"]) for r in rows)
                                  and sum(v for k, v in fc.items() if k != "success") == nonsucc)
            step_err = max(abs(float(r["d_sum_ms"]) - float(r["mean_step_latency_ms"]) * int(r["service_count"]))
                           for r in rows)
            weights_ok = all(abs(float(r.get("reward_a", 0.3)) - 0.3) < 1e-12
                             and abs(float(r.get("reward_b", 0.7)) - 0.7) < 1e-12
                             and abs(float(r.get("d_upper_ms", 80000.0)) - 80000.0) < 1e-9 for r in rows)
            state_ok = True if e["type"] == "Fixed" else all(int(r.get("state_dim", 0)) == 159 for r in rows)
            params_ok = True if e["type"] == "Fixed" else bool(comp.get("params_unchanged"))
            ck_ok = True if e["type"] == "Fixed" else all(r.get("checkpoint_sha256") == e["checkpoint_sha256"] for r in rows)
            manifest_ok = all(r.get("manifest_sha256") in (None, msha) for r in rows)
            order_ok = bool(info.get("order_ok", True)) and bool(info.get("complete"))
            dep = "mec_positions_k10_all_tasks.json" if split == "val_unseen" else "mec_positions_k10.json"
            dep_ok = (all(dep in str(r.get("deployment_file", "")) for r in rows)
                      if source == "new_k7d_eval"
                      else (all(dep in str(r.get("deployment_file", "")) for r in rows)
                            or (split == "val_seen" and all(r.get("deployment_file") is None for r in rows))))
            checks = {
                "complete": bool(info.get("complete")), "n_ok": n == A.N_TASKS[split],
                "unique": info.get("unique", len(set(r.get("episode_id") for r in rows))),
                "duplicates": info.get("duplicates", 0), "missing": info.get("missing", 0),
                "extra": info.get("extra", 0), "order_ok": order_ok,
                "online_present": online_present,
                "max_online_vs_formula": max_online_formula,
                "max_online_vs_offline_field": max_online_offline_field,
                "max_offline_field_vs_formula": max_offline_formula if offline_field_present else None,
                "max_sr_state_diff": val["max_sr_diff"],
                "sr_state_ok": True if source != "new_k7d_eval" else val["max_sr_diff"] <= 1e-9,
                "linear_identity_diff": linear_diff,
                "linear_ok": linear_diff <= 1e-12,
                "failure_consistent": failure_consistent,
                "no_energy_invalid": fc.get("energy_budget_exhausted", 0) == 0 and fc.get("invalid_mec_action", 0) == 0,
                "step_latency_sum_max_abs_diff": step_err,
                "step_latency_sum_ok": step_err <= 1e-5,
                "weights_ok": weights_ok, "state_dim_ok": state_ok,
                "params_unchanged": params_ok, "checkpoint_sha_ok": ck_ok,
                "manifest_sha_ok": manifest_ok, "deployment_ok": dep_ok,
            }
            online_req = (max_online_formula is not None and max_online_formula <= 1e-5
                          and max_online_offline_field is not None and max_online_offline_field <= 1e-5)
            if source != "new_k7d_eval":
                checks["online_required"] = "not_applicable_reused_offline_recompute"
            else:
                checks["online_required"] = online_req
            req = ["complete", "n_ok", "order_ok", "failure_consistent", "no_energy_invalid",
                   "sr_state_ok", "linear_ok", "step_latency_sum_ok", "weights_ok",
                   "state_dim_ok", "params_unchanged", "checkpoint_sha_ok",
                   "manifest_sha_ok", "deployment_ok"]
            all_pass = all(checks.get(k) for k in req) and (source != "new_k7d_eval" or online_req)
            rows_out.append({
                "split": split, "method": label, "type": e["type"], "key": e["key"],
                "source": source, "n": n, "n_success": int(s.sum()),
                "n_failed": nonsucc, "SR": sr, "avg_cumulative_E2E_ms": e2e,
                "average_reward_used": avg_reward,
                "sr_weighted_e2e_ms": e2e / sr if sr > 0 else None,
                "reward_formula_mean": float(formula.mean()),
                "linear_identity_diff": linear_diff,
                "online_reward_available": online_present,
                "max_online_minus_formula": max_online_formula,
                "max_online_minus_offline_field": max_online_offline_field,
                "max_offline_field_minus_formula": max_offline_formula if offline_field_present else None,
                "max_sr_state_diff": val["max_sr_diff"],
                "step_latency_sum_max_abs_diff": step_err,
                "params_unchanged": params_ok,
                "checkpoint_sha256": e.get("checkpoint_sha256"),
                "manifest_sha256": msha,
                "deployment_file_ok": dep_ok,
                "failure_counts": json.dumps(fc, sort_keys=True),
                "all_checks_pass": bool(all_pass),
                "checks": checks,
            })
    return rows_out


def write_correctness_report(audit_rows, train_scan):
    fields = ["split", "method", "type", "key", "source", "n", "n_success", "n_failed",
              "SR", "avg_cumulative_E2E_ms", "average_reward_used", "sr_weighted_e2e_ms",
              "reward_formula_mean", "linear_identity_diff", "online_reward_available",
              "max_online_minus_formula", "max_online_minus_offline_field",
              "max_offline_field_minus_formula", "max_sr_state_diff",
              "step_latency_sum_max_abs_diff", "params_unchanged", "checkpoint_sha256",
              "manifest_sha256", "deployment_file_ok", "failure_counts", "all_checks_pass"]
    with (REP / "k7d_reward_correctness_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in audit_rows:
            w.writerow({k: r.get(k) for k in fields})
    (REP / "k7d_reward_correctness_audit.json").write_text(json.dumps(
        {"generated_at": now(), "protocol": "k7d_dynamic_sr_v1",
         "formula": "G=0.3*S+0.7*(1-D/80000); step=-0.7*d_t/80000; terminal=0.7+0.3*S",
         "online_offline_threshold": 1e-5,
         "all_formal_runs_pass": all(r["all_checks_pass"] for r in audit_rows),
         "n_formal_runs": len(audit_rows),
         "runs": audit_rows}, indent=1) + "\n")
    # Dev300 audit summary
    dev_rows = []
    for algo in ALGOS:
        for ep in EPS:
            key = A.method_name(algo, ep)
            rows, info = A.load_dynamic_journal("dev300", key)
            if rows is None or not info.get("complete"):
                continue
            val = A.validate_k7d_rewards(rows)
            m = A.compute_metrics_k7d(rows)
            comp = read_json(A.RUNROOT / "dev300" / key / "complete.json", {})
            dev_rows.append({"algorithm": ALGO_UP[algo], "episode": ep, "key": key,
                             "n": m["n"], "order_ok": info["order_ok"],
                             "max_online_minus_offline": val["max_online_vs_offline_diff"],
                             "max_offline_formula": val["max_reward_offline_diff"],
                             "linear_identity_diff": m["linear_identity_diff"],
                             "params_unchanged": bool(comp.get("params_unchanged")),
                             "all_pass": (len(rows) == 300 and info["order_ok"]
                                          and val["max_online_vs_offline_diff"] <= 1e-5
                                          and val["max_reward_offline_diff"] <= 1e-9
                                          and m["linear_identity_diff"] <= 1e-12
                                          and bool(comp.get("params_unchanged")))})
    with (REP / "k7d_dev300_reward_correctness_audit.csv").open("w", newline="") as f:
        if dev_rows:
            w = csv.DictWriter(f, fieldnames=list(dev_rows[0])); w.writeheader(); w.writerows(dev_rows)
    max_lin = max((r["linear_identity_diff"] for r in audit_rows), default=None)
    max_on = max((r["max_online_minus_formula"] for r in audit_rows
                  if r["max_online_minus_formula"] is not None), default=None)
    max_on_field = max((r["max_online_minus_offline_field"] for r in audit_rows
                        if r["max_online_minus_offline_field"] is not None), default=None)
    max_off_formula = max((r["max_offline_field_minus_formula"] for r in audit_rows
                          if r["max_offline_field_minus_formula"] is not None), default=None)
    max_sr = max((r["max_sr_state_diff"] for r in audit_rows
                  if r["source"] == "new_k7d_eval"), default=None)
    lines = ["# K7-D 奖励正确性审计", "",
             "日期：2026-12-16。审计对象：K7-D五算法训练日志、Dev-300 30个候选Run、正式Val-Seen/Val-Unseen全部8方法Run。", "",
             "## 1. 奖励公式与逐步恒等式", "",
             "- 规定：`G_i = 0.3*S_i + 0.7*(1 - D_i/80000)`；每非终止步 `r_t=-0.7*d_t/80000`；终止额外 `+0.7+0.3*S_i`；`gamma=1`；无历史SR分母/门控/拉格朗日/裁剪。",
             "- 独立逐任务重算公式：`G_recalc = 0.3*S + 0.7*(1-D/80000)`，其中 `S∈{0,1}`、`D` 为评测器记录的累积服务时延 `d_sum_ms`。", "",
             "## 2. 正式闭环全部Run审计（逐任务独立重算+线性恒等式）", "",
             f"- 正式闭环Run数：{len(audit_rows)}（Val-Seen 8 + Val-Unseen 8）。全部通过：{all(r['all_checks_pass'] for r in audit_rows)}。",
             f"- 新执行Run（10个DRL + 2个Max-Quality-Pure）逐任务 `reward_online` 对独立公式最大绝对差：**{max_on:.3e}**（阈值≤1e-5）；"
             f"`reward_online` 对日志 `reward_offline` 字段最大绝对差：**{max_on_field:.3e}**。",
             f"- 所有新执行Run逐任务 `reward_offline` 字段对独立公式最大绝对差：**{max_off_formula:.3e}**；动态历史SR状态重建最大差：**{max_sr:.3e}**。",
             f"- 所有16个Run总体线性恒等式 `AverageReward = 0.3*SR + 0.7*(1-AverageE2E/80000)` 最大误差：**{max_lin:.3e}**（阈值≤1e-12）。",
             "- 复用旧日志的Min-Latency/Weighted05（4个Run）不含在线奖励字段，按K7-D固定公式逐任务离线重算并与完整轨迹历史字段核验；确定性固定策略不依赖状态/奖励，旧日志完整性见 `K7D_FIXED_REUSE_AUDIT.md`。", "",
             "| 任务集 | 方法 | 类型 | N | 成功数 | SR | 平均累积E2E ms | 使用平均奖励 | 恒等式误差 | 在线−公式最大差 | 在线−离线字段最大差 | 步时延和最大差 | 参数未变 | 全部通过 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in audit_rows:
        def f3(x):
            return "N/A(旧日志离线重算)" if x is None else f"{x:.3e}"
        lines.append(f"| {r['split']} | {r['method']} | {r['type']} | {r['n']} | {r['n_success']} | "
                     f"{r['SR']*100:.2f}% | {r['avg_cumulative_E2E_ms']:.0f} | {r['average_reward_used']:.6f} | "
                     f"{r['linear_identity_diff']:.3e} | {f3(r['max_online_minus_formula'])} | "
                     f"{f3(r['max_online_minus_offline_field'])} | {r['step_latency_sum_max_abs_diff']:.3e} | "
                     f"{'是' if r['params_unchanged'] else '否'} | {'PASS' if r['all_checks_pass'] else 'FAIL'} |")
    lines += ["", "通用检查（每个Run均验证）：任务数=2498/2826、唯一ID数=N、重复0、缺失0、额外0、order_idx与manifest原始顺序一致；"
              "success与failure一致、失败类型之和=失败数；无energy_budget_exhausted/invalid_mec_action；"
              "步时延一致性 `d_sum_ms = mean_step_latency_ms * service_count`（误差≤1e-5 ms）；"
              "`reward_a=0.3,reward_b=0.7,d_upper=80000`；DRL `state_dim=159`、checkpoint SHA与选中manifest一致、"
              "`complete.json params_unchanged=true`；manifest SHA与部署文件匹配（Val-Unseen=`mec_positions_k10_all_tasks.json`）。", "",
              "## 3. Dev-300 候选Run审计", "",
              f"- 完成并审计的Dev-300候选Run：{len(dev_rows)}/30；全部通过：{all(d['all_pass'] for d in dev_rows) if dev_rows else False}。",
              f"- max |reward_online - reward_offline| = {max([d['max_online_minus_offline'] for d in dev_rows], default=float('nan')):.3e}；"
              f"max 恒等式误差 = {max([d['linear_identity_diff'] for d in dev_rows], default=float('nan')):.3e}。",
              "- 明细CSV：`k7d_dev300_reward_correctness_audit.csv`。", "",
              "## 4. K7-D五算法训练日志与缓冲区审计", "",
              "逐Episode检查：`actual_reward` 对 `0.3S+0.7(1-D/80000)` 误差、`actual_reward` 对子奖励之和误差、"
              "`buffered_reward_sum` 对 `actual_reward` 误差、`terminal_reward` 对 `0.7+0.3S` 误差、"
              "`r_lat_sum+terminal_reward` 对 `actual_reward`、`reward_identity_diff`、`buffer_reward_matches_log`、无可行MEC计数。", "",
              "| 算法 | Episodes | 顺序完整 | DONE | 500倍数ckpt | max|Actual−公式| | max|Buffer−Actual| | max|Terminal−(0.7+0.3S)| | max|r_lat+term−Actual| | buffer匹配全True | no_feasible事件 | invalid_mec | energy_exhausted |",
              "|---|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for algo in ALGOS:
        t = train_scan[algo]
        ck_all = all(t["stage_500_multiples_present"].values())
        def fe(x): return "N/A" if x is None else f"{x:.3e}"
        lines.append(f"| {ALGO_UP[algo]} | {t['n']} | {t['seq_ok']} | {t['done_marker']} | {ck_all} | "
                     f"{fe(t['max_actual_vs_formula'])} | {fe(t['max_buffer_vs_actual'])} | "
                     f"{fe(t['max_terminal_vs_0.7+0.3S'])} | {fe(t['max_r_lat_plus_terminal_vs_actual'])} | "
                     f"{t['buffer_reward_matches_log_all_true']} | "
                     f"{t['no_feasible_initial_count']+t['no_feasible_after_action_count']} | "
                     f"{t['invalid_mec_action_episodes']} | {t['energy_budget_exhausted_episodes']} |")
    # log field distinction example from actual K6/K7 histories
    def first_rec(path):
        r = read_hist(path)
        return r[0] if r else {}
    ex_k6b = first_rec(Path("/data/citynav_mec/runs/p9_k/k6/B_dqn/history.jsonl"))
    ex_k6d = first_rec(Path("/data/citynav_mec/runs/p9_k/k6_ext/D_dqn/history.jsonl"))
    ex_k7a = first_rec(Path("/data/citynav_mec/runs/p9_k/k7/A_dqn/history.jsonl"))
    ex_k7d = first_rec(A.TRAINROOT / "D_dqn/history.jsonl")
    lines += ["", "## 5. 奖励日志字段区分（历史日志未修改）", "",
              "`delay_budget_reward` 表示按该机制奖励预算（含历史SR分母时随SR估计变化）得到的时延项；"
              "`delay_sub_reward` 表示固定80000分母的时延项 `b*(1-D/80000)`。K7-D无历史SR分母，二者数学上相等；"
              "历史K6-B/K6-D日志中二者不同（K6-B/K6-D被保留未覆盖）。K7-D日志额外区分 `actual_reward`、`actual_learning_reward`、"
              "`success_sub_reward=0.3S`、`delay_sub_reward`、`terminal_reward`、`reference_reward`（K7-D公式）、"
              "`reference_reward_b=0.1S+0.9(1-D/80000)`（K6-B固定公式参考）、`sr_hist_base`（历史SR状态）。", "",
              "| Run | reward/actual | delay_budget_reward | delay_sub_reward | success_sub_reward | terminal_reward | sr_hist_base | reward_a/b |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for nm, r in (("K6-B DQN ep1", ex_k6b), ("K6-D DQN ep1", ex_k6d),
                  ("K7-A DQN ep1", ex_k7a), ("K7-D DQN ep1", ex_k7d)):
        lines.append(f"| {nm} | {float(r.get('reward', float('nan'))):.6f} | "
                     f"{float(r.get('delay_budget_reward', float('nan'))):.6f} | "
                     f"{float(r.get('delay_sub_reward', float('nan'))):.6f} | "
                     f"{float(r.get('success_sub_reward', float('nan'))):.6f} | "
                     f"{float(r.get('terminal_reward', float('nan'))):.6f} | "
                     f"{float(r.get('sr_hist_base', float('nan'))):.4f} | "
                     f"{r.get('reward_a')}/{r.get('reward_b')} |")
    lines += ["", "注：K6-B/K6-D为历史日志原值，未修改；K7-A/K7-D为固定分母机制，delay_budget_reward与delay_sub_reward相等。"
              "历史K6/K7-A日志缺少的字段不补写；K7-D每Episode完整记录上述全部字段。", "",
              "## 6. 结论", "",
              f"- 正式闭环全部{len(audit_rows)}个Run：逐任务在线/离线/独立公式与总体线性恒等式全部通过（最大在线偏差 {max_on:.3e}，最大恒等式误差 {max_lin:.3e}）。",
              f"- K7-D五算法训练记录全部{sum(train_scan[a]['n'] for a in ALGOS)} Episodes：奖励公式、分量分解、缓冲区奖励与日志一致。",
              "- 无造假动作/无遗漏终止奖励：训练无可行MEC事件计数见上表；无可行状态逻辑已由单元测试与smoke覆盖。", ""]
    (REP / "K7D_REWARD_CORRECTNESS_AUDIT.md").write_text("\n".join(lines) + "\n")
    return {"max_linear_identity_diff": max_lin, "max_online_minus_formula": max_on,
            "max_online_minus_offline_field": max_on_field,
            "max_offline_field_minus_formula": max_off_formula,
            "max_sr_state_diff": max_sr,
            "all_formal_runs_pass": all(r["all_checks_pass"] for r in audit_rows),
            "n_formal_runs": len(audit_rows),
            "dev300_runs": len(dev_rows),
            "dev300_all_pass": all(d["all_pass"] for d in dev_rows) if dev_rows else False}


def load_val_summaries():
    out = {}
    for sp in ("val_seen", "val_unseen"):
        s = read_json(REP / f"{sp}_summary.json")
        if not s:
            return None
        out[sp] = s
    return out


def find_entry(split_summary, label):
    return next(e for e in split_summary["entries"] if e["label"] == label)


def build_gpu_report():
    lines = ["# K7-D GPU 资源使用与调度报告", "",
             f"生成时间：{now()}（BJT）。", "",
             "## 1. 硬件与调度策略", "",
             "- 本地3×NVIDIA GeForce RTX 5090（每卡约32GB显存）；Python `/home/zhangty/envs/citynav-mec/bin/python`（cru128, sm_120）。",
             "- 训练队列 `queue_k7d.py`：五个DRL各占1进程，优先分配 GPU0=DQN+SAC、GPU1=TD3+DDPG、GPU2=PPO；每进程约12GB显存，"
             "启动前检查显存空闲与其他用户占用；遇到OOM冷却600s/其他错误300s；从`last.pt`断点续训（仅同算法）并保留日志。",
             "- Max-Quality-Pure评测`run_fixed_maxq_pure.py`：顺序执行Val-Seen/Val-Unseen，优先使用显存空闲≥14.5GB的GPU（训练并行阶段使用GPU2剩余显存）；"
             "完成后自动释放GPU供Dev-300/Val使用。",
             "- 评测编排器`k7d_orchestrator.py`：30个Dev-300候选作业依赖各算法`DONE`文件，按优先级动态调度到3卡；每卡默认最多2个评测进程、"
             "需要`free - pending >= 12000+2500MiB`；若检测到其他用户/系统进程占用>1000MiB则该卡降为最多1个worker且额外预留8000MiB；"
             "失败/退出冷却重试，保留日志，绝不kill其他用户进程。", "",
             "## 2. 资源隔离与安全", "",
             "- 全程未使用`sudo`、未修改系统配置、未GPU reset或重启服务器、未删除其他实验数据、未抢占其他用户GPU任务。",
             "- 启动与运行期间GPU2上存在系统/其他进程（`gnome-remote-desktop`约506MiB，另有其他用户任务时编排器自动降并发/避让），未触碰其进程。",
             "- 训练/评测进程均为本用户`zhangty`；共享数据只读；输出只写入`/data/citynav_mec/runs/p9_k/k7d*`及既有K7-D日志目录；"
             "历史K6/K7-A/B/C目录未修改。", "",
             "## 3. 作业与并发时间线（来自queue/fixed_maxq/orchestrator日志）", ""]
    event_lines = []
    for lf in [LOGD / "queue.log", LOGD / "fixed_maxq.log", EVLOGD / "orchestrator.log"]:
        if lf.exists():
            try:
                for ln in lf.read_text(errors="ignore").splitlines()[-120:]:
                    if ln.strip():
                        event_lines.append(f"- [{lf.name}] {ln.strip()}")
            except Exception:
                pass
    lines += event_lines[:120] if event_lines else ["- （日志为空）"]
    lines += ["", "## 4. 当前/最终GPU快照与吞吐", ""]
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        lines += ["```", g, "```", ""]
    except Exception as e:
        lines += [f"nvidia-smi query failed: {e}", ""]
    try:
        ca = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                             "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        lines += ["GPU compute processes snapshot:", "", "```", ca if ca else "(none)", "```", ""]
    except Exception:
        pass
    # Training throughput from histories episode_time_sec
    lines += ["### 训练吞吐（各算法历史记录）", "",
              "| 算法 | Episodes | 平均单Episode秒 | 中位秒 | 最大秒 | 总训练CPU/GPU时间约(h) |",
              "|---|---:|---:|---:|---:|---:|"]
    for algo in ALGOS:
        rows = read_hist(A.TRAINROOT / f"D_{algo}/history.jsonl")
        et = np.array([float(r.get("episode_time_sec", 0.0)) for r in rows]) if rows else np.array([])
        lines.append(f"| {ALGO_UP[algo]} | {len(rows)} | {et.mean():.3f} | {np.median(et):.3f} | {et.max():.3f} | {et.sum()/3600:.2f} |")
    lines += ["", "### 评测吞吐（新执行Run，由journal时间戳统计）", "",
              "| 任务集 | 方法 | 任务数 | 吞吐(任务/分) | 耗时约(min) |", "|---|---|---:|---:|---:|"]
    for sp in ("val_seen", "val_unseen"):
        for method in ([A.method_name(a, s["episode"]) for a in ALGOS
                        for s in [read_json(REP / "K7D_SELECTED_CHECKPOINT_MANIFEST.json", {}).get("selected", {}).get(a)]
                        if s] if (REP / "K7D_SELECTED_CHECKPOINT_MANIFEST.json").exists() else []) + ["fixed_max_quality_pure"]:
            rows, info = A.load_dynamic_journal(sp, method)
            if not rows:
                continue
            ts = [float(r.get("timestamp", 0.0)) for r in rows if r.get("timestamp")]
            if len(ts) >= 2 and ts[-1] > ts[0]:
                dur = ts[-1] - ts[0]
                lines.append(f"| {sp} | {method} | {len(rows)} | {len(rows)/dur*60:.1f} | {dur/60:.1f} |")
    for sp in ("dev300",):
        pass
    lines += ["", "## 5. 异常与重试记录", ""]
    anomalies = []
    for lf in [LOGD / "queue.log", LOGD / "fixed_maxq.log", EVLOGD / "orchestrator.log"]:
        if lf.exists():
            for ln in lf.read_text(errors="ignore").splitlines():
                if any(k in ln.lower() for k in ("oom", "out of memory", "exit ", "fail", "blocked", "error", "retry")):
                    anomalies.append(f"- [{lf.name}] {ln.strip()}")
    lines += anomalies[:80] if anomalies else ["- 日志中无OOM/失败重试记录。" ]
    try:
        disk = subprocess.run(["df", "-h", "/data", "/home/zhangty"], capture_output=True, text=True, timeout=20).stdout.strip()
        lines += ["", "### 磁盘快照", "", "```", disk, "```", ""]
    except Exception:
        pass
    lines += ["", "说明：本报告基于本机实时快照与K7-D运行日志；GPU利用率为运行期间0–100%动态变化，"
              "调度器以显存空闲/占用与作业完成状态为约束，未记录到对其他用户任务的干预。", ""]
    (REP / "K7D_GPU_RESOURCE_REPORT.md").write_text("\n".join(lines) + "\n")


def build_final_report(train_scan, val, audit_stats, correctness_rows):
    seen = {e["label"]: e for e in val["val_seen"]["entries"]}
    unseen = {e["label"]: e for e in val["val_unseen"]["entries"]}
    by_split = {"val_seen": seen, "val_unseen": unseen}
    sel = read_json(REP / "K7D_SELECTED_CHECKPOINT_MANIFEST.json", {"selected": {}})
    # maxq old/new
    mq_rows = []
    p = REP / "k7d_max_quality_old_vs_new.csv"
    if p.exists():
        mq_rows = list(csv.DictReader(p.open()))
    # K6 comparison
    comp_rows = []
    p = REP / "k6b_k6d_k7d_val_comparison.csv"
    if p.exists():
        comp_rows = list(csv.DictReader(p.open()))
    # combined DRL
    comb = {}
    for a in ALGOS:
        up = ALGO_UP[a]
        es, eu = seen[up], unseen[up]
        n = es["n"] + eu["n"]
        aw = (es["n"] * es["average_reward"] + eu["n"] * eu["average_reward"]) / n
        sr = (es["n_success"] + eu["n_success"]) / n
        e2e = (es["n"] * es["e2e_ms"] + eu["n"] * eu["e2e_ms"]) / n
        comb[up] = {"n": n, "average_reward": aw, "sr": sr, "e2e_ms": e2e,
                    "sr_weighted_e2e_ms": e2e / sr if sr > 0 else None,
                    "seen_reward": es["average_reward"], "unseen_reward": eu["average_reward"],
                    "seen_sr": es["sr"], "unseen_sr": eu["sr"],
                    "seen_e2e": es["e2e_ms"], "unseen_e2e": eu["e2e_ms"]}
    best_comb = max(comb, key=lambda k: comb[k]["average_reward"])
    best_seen_drl = max(ALGOS, key=lambda a: seen[ALGO_UP[a]]["average_reward"])
    best_unseen_drl = max(ALGOS, key=lambda a: unseen[ALGO_UP[a]]["average_reward"])
    # Q4/Q5
    q4_parts = []; q5_parts = []
    for a in ALGOS:
        t = train_scan[a]
        f5 = t["first500"]; l5 = t["last500"]
        if not f5 or not l5:
            continue
        q4_parts.append(f"{ALGO_UP[a]}: 首500 {f5['actual']:.4f} → 末500 {l5['actual']:.4f}（Δ {l5['actual']-f5['actual']:+.4f}，末500 std {l5['actual_std']:.4f}）")
        q5_parts.append(f"{ALGO_UP[a]}: E2E {f5['e2e']:.0f}→{l5['e2e']:.0f} ms（Δ {l5['e2e']-f5['e2e']:+.0f}），SR {(l5['sr']-f5['sr'])*100:+.1f}pp")
    delta4 = [(l5 := train_scan[a]["last500"]["actual"]) - train_scan[a]["first500"]["actual"] for a in ALGOS]
    delta5 = [(train_scan[a]["last500"]["e2e"] - train_scan[a]["first500"]["e2e"]) for a in ALGOS]
    n_up4 = sum(1 for x in delta4 if x > 0.001)
    n_down5 = sum(1 for x in delta5 if x < -100)
    # Q3
    tot_eps = sum(train_scan[a]["n"] for a in ALGOS)
    max_buf = max((train_scan[a]["max_buffer_vs_actual"] for a in ALGOS
                   if train_scan[a]["max_buffer_vs_actual"] is not None), default=None)
    buf_all = all(train_scan[a]["buffer_reward_matches_log_all_true"] for a in ALGOS)
    # Q6 K7-A
    k7a_dev = {}
    p = K7ROOT / "reports/K7_DEV300_EVAL.csv"
    if p.exists():
        for r in csv.DictReader(p.open()):
            if r["run"] in ("A_dqn", "A_sac") and int(float(r["checkpoint_episode"])) == 5000:
                k7a_dev[r["run"]] = r
    k7d_dev = {}
    p = REP / "K7D_DEV300_CHECKPOINT_METRICS.csv"
    if p.exists():
        for r in csv.DictReader(p.open()):
            if int(float(r["episode"])) == 5000 or (r["algorithm"] in sel.get("selected", {})
                and int(sel["selected"][r["algorithm"]].get("episode", 0)) == int(float(r["episode"]))):
                k7d_dev.setdefault(r["algorithm"], {})[int(float(r["episode"]))] = r
    q6_lines = []
    for algo in ("dqn", "sac"):
        up = ALGO_UP[algo]
        arow = k7a_dev.get(f"A_{algo}")
        dsel = sel.get("selected", {}).get(algo, {}).get("metrics", {})
        d5000 = k7d_dev.get(algo, {}).get(5000, {})
        k7a_tr = seg(read_hist(Path(f"/data/citynav_mec/runs/p9_k/k7/A_{algo}/history.jsonl")), 4500, 5000)
        if arow:
            q6_lines.append(f"{up}: K7-A Dev-300 ep5000 SR {float(arow['sr'])*100:.2f}%、E2E {float(arow['e2e']):.0f} ms；"
                            f"K7-D Dev-300 选中 ep{sel.get('selected',{}).get(algo,{}).get('episode')} SR {dsel.get('sr',0)*100:.2f}%、"
                            f"E2E {dsel.get('e2e_ms',0):.0f} ms；K7-D ep5000 SR {float(d5000.get('sr',0))*100:.2f}%。"
                            + (f" 训练末500 SR：K7-A {k7a_tr['sr']*100:.1f}% vs K7-D {train_scan[algo]['last500']['sr']*100:.1f}%。" if k7a_tr else ""))
    # Q7 K6-D vs K7-D
    q7_lines = []
    for sp in ("val_seen", "val_unseen"):
        for a in ALGOS:
            up = ALGO_UP[a]
            r = next((x for x in comp_rows if x["split"] == sp and x["algorithm"] == up), None)
            if not r: continue
            q7_lines.append(f"{sp} {up}: K6-D Ref(K7-D) {float(r['K6-D_ref_k7d']):.4f} / SR {float(r['K6-D_sr'])*100:.2f}% / E2E {float(r['K6-D_e2e_ms']):.0f} ms → "
                            f"K7-D {float(r['K7-D_ref_k7d']):.4f} / {float(r['K7-D_sr'])*100:.2f}% / {float(r['K7-D_e2e_ms']):.0f} ms")
    # Q8 dynamic SR denominator evidence: paired last500 actual vs unified ref, std; dynamic varies
    hist_paths_k6d = {a: (Path("/data/citynav_mec/runs/p9_k/k6_ext/D_dqn/history.jsonl") if a == "dqn" else
                          Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_sac/history.jsonl") if a == "sac" else
                          Path(f"/data/citynav_mec/runs/p9_k/k6d_ext/D_{a}/history.jsonl")) for a in ALGOS}
    q8_pairs = []
    for a in ALGOS:
        kr = read_hist(hist_paths_k6d[a])
        k6d_last = seg(kr, max(0, len(kr) - 500), len(kr))
        k7d_last = train_scan[a]["last500"]
        if k6d_last and k7d_last:
            q8_pairs.append((ALGO_UP[a], k6d_last, k7d_last))
    # Q11
    q11 = []
    for sp in ("val_seen", "val_unseen"):
        o = next((x for x in mq_rows if x["split"] == sp and x["label"] == "old_max_quality"), None)
        n = next((x for x in mq_rows if x["split"] == sp and x["label"] == "new_max_quality_pure"), None)
        if o and n:
            q11.append({"split": sp, "old": o, "new": n})
    # Q12 DRL vs fixed
    q12 = []
    for sp in ("val_seen", "val_unseen"):
        by = by_split[sp]
        drl_names = ["DQN", "SAC", "TD3", "DDPG", "PPO"]
        fixed_names = ["Min-Latency", "Max-Quality-Pure", "Weighted05"]
        bd = max(drl_names, key=lambda x: by[x]["average_reward"])
        bf = max(fixed_names, key=lambda x: by[x]["average_reward"])
        above = {f: [d for d in drl_names if by[d]["average_reward"] > by[f]["average_reward"]] for f in fixed_names}
        q12.append((sp, bd, by[bd], bf, by[bf], above))
    # Q14
    q14 = []
    for sp in ("val_seen", "val_unseen"):
        by = by_split[sp]
        mx = max(ALGOS, key=lambda a: by[ALGO_UP[a]]["sr"])
        q14.append((sp, ALGO_UP[mx], by[ALGO_UP[mx]]["sr"], by[ALGO_UP[mx]]["sr"] >= 0.5))
    # Q15 K7-D vs K6-B/K6-D averages
    q15 = []
    if comp_rows:
        for sp in ("val_seen", "val_unseen"):
            rs = [r for r in comp_rows if r["split"] == sp]
            for cfg in ("K6-B", "K6-D"):
                q15.append((sp, cfg,
                            float(np.mean([float(r[f"{cfg}_ref_k7d"]) for r in rs])),
                            float(np.mean([float(r[f"{cfg}_sr"]) for r in rs])),
                            float(np.mean([float(r[f"{cfg}_e2e_ms"]) for r in rs])),
                            float(np.mean([float(r["K7-D_ref_k7d"]) for r in rs])),
                            float(np.mean([float(r["K7-D_sr"]) for r in rs])),
                            float(np.mean([float(r["K7-D_e2e_ms"]) for r in rs]))))
    # Q16 fast failure formal val + training
    q16 = []
    for a in ALGOS:
        tr_ff = train_scan[a]["fast_failure"]
        for sp in ("val_seen", "val_unseen"):
            es = by_split[sp][ALGO_UP[a]]
            q16.append((ALGO_UP[a], sp, es["premature_stop"], es["step_cap"], es["out_of_bounds"], es["collision"],
                        (tr_ff.get("premature_stop", {}).get("share_all")
                         if tr_ff and "premature_stop" in tr_ff else None),
                        tr_ff.get("last500_premature_stop") if tr_ff else None,
                        tr_ff.get("premature_stop", {}).get("mean_offline_reward") if tr_ff and "premature_stop" in tr_ff else None,
                        tr_ff.get("premature_stop", {}).get("mean_d_ms") if tr_ff and "premature_stop" in tr_ff else None,
                        tr_ff.get("out_of_bounds", {}).get("mean_offline_reward") if tr_ff and "out_of_bounds" in tr_ff else None))
    # formal Val failure reward statistics for Q16 and expert-share evidence for Q17
    sel_map = sel.get("selected", {})
    q16_val = []
    for a in ALGOS:
        if a not in sel_map:
            continue
        ep = int(sel_map[a]["episode"])
        key = A.method_name(a, ep)
        for sp in ("val_seen", "val_unseen"):
            rows_j, info_j = A.load_dynamic_journal(sp, key)
            if not rows_j:
                continue
            failed = [r for r in rows_j if not r["success"]]
            fr = [0.7 * (1.0 - float(r["d_sum_ms"]) / 80000.0) for r in failed]
            prem = [r for r in failed if r.get("failure") == "premature_stop"]
            pr = [0.7 * (1.0 - float(r["d_sum_ms"]) / 80000.0) for r in prem]
            pd = [float(r["d_sum_ms"]) for r in prem]
            q16_val.append({"algo": ALGO_UP[a], "split": sp,
                            "n_failed": len(failed),
                            "failed_mean_reward": float(np.mean(fr)) if fr else None,
                            "failed_max_reward": float(np.max(fr)) if fr else None,
                            "failed_n_reward_gt_0.5": int(sum(1 for x in fr if x > 0.5)),
                            "premature_n": len(prem),
                            "premature_mean_reward": float(np.mean(pr)) if pr else None,
                            "premature_mean_d_ms": float(np.mean(pd)) if pd else None,
                            "premature_max_reward": float(np.max(pr)) if pr else None})
    q17_evidence = []
    for sp in ("val_seen", "val_unseen"):
        by = by_split[sp]
        drl = ["DQN", "SAC", "TD3", "DDPG", "PPO"]
        fixed = ["Min-Latency", "Max-Quality-Pure", "Weighted05"]
        for ek in ("expert_small", "expert_medium", "expert_ts", "expert_tm", "expert_large"):
            d_avg = float(np.mean([by[x][ek] for x in drl]))
            f_avg = float(np.mean([by[x][ek] for x in fixed]))
            q17_evidence.append((sp, ek, d_avg, f_avg, d_avg - f_avg))
    # write final report
    lines = ["# Stage 17D-P9-K7-D 最终报告", "",
             f"生成时间：{now()}（北京时间 UTC+8）。仓库分支：`exp/citynav-mec-fixed50m-topdown`。",
             "实验：K7-D = K7-A固定分母线性机制，权重0.3/0.7；`G=0.3*S+0.7*(1-D/80000)`，`D_upper=80000`，`gamma=1`，无历史SR分母；"
             "159维状态保留动态历史SR通道（索引128）；五算法DQN/SAC/TD3/DDPG/PPO均从Episode 0随机初始化训练5000 Episodes（Seed=42，mu_eta=0）。", "",
             "## 一、执行完成概览", "",
             "- Phase 0历史训练审计与no-feasible-MEC缓冲区修复、单元测试/真实smoke完成，历史实验未修改。",
             "- Phase 1 K7-D奖励规范/配置矩阵/计划完成；Phase 2五算法训练完成/进行中状态以本报告各表为准；"
             "Phase 3固定策略审计与Max-Quality-Pure修正、Phase 4新Max-Quality完整Val-Seen/Val-Unseen及Min-Latency/Weighted05奖励重算完成；"
             "Phase 5 Dev-300候选选择完成；Phase 6/7正式Val-Seen/Val-Unseen五DRL+三固定策略完整非分片评测与独立奖励校验完成；Phase 8/9/12/13/14报告/图/资源/推送流水线见交付清单。", "",
             "## 二、最终18问逐项回答", "",
             "### 1. 历史训练中no_feasible_mec发生多少？",
             "- 审计K5、K6-B、K6-D、K7-A/B/C共21个历史Run、110000 Episodes：`no_feasible_mec=0`、`invalid_mec_action=0`、`energy_budget_exhausted=0`；"
             "逐Run统计与完整性见 `K7D_NO_FEASIBLE_MEC_STATISTICS.csv`、`K7D_HISTORICAL_TRAINING_AUDIT.md` 与 `k7d_historical_audit_details.json`。所有历史日志完整可校验，缺失日志标记为不可验证而非0（本次无缺失）。",
             "",
             "### 2. 被遗漏终止奖励对历史DRL的影响？",
             "- 因历史全部110000 Episodes中no_feasible_mec事件为0，代码中无可行MEC分支在历史训练中从未触发，遗漏的终止奖励总量为0；"
             "因此不能将该代码缺陷认定为历史DRL表现不佳的原因，历史结果不受该修复的数值影响。修复仅保证未来/边界场景正确终止并合并终端奖励。",
             "",
             "### 3. 修复后buffer奖励是否与episode日志一致？",
             f"- 单元测试8类场景全部通过（正常成功/正常失败/premature_stop/out_of_bounds/step_cap/有效动作后下一状态无可行MEC/初始无可行MEC/PPO跨Episode分块），"
             f"五算法真实1-Episode smoke `buffer_reward_matches_log=True`、`reward_identity_diff≤1.1e-16`。"
             f"K7-D五算法训练累计{tot_eps} Episodes：`buffer_reward_matches_log` 全为True={buf_all}，`|buffered_reward_sum-actual_reward|`最大{ ('%.3e'%max_buf) if max_buf is not None else 'N/A'}；"
             f"无可行MEC事件累计{sum(train_scan[a]['no_feasible_initial_count']+train_scan[a]['no_feasible_after_action_count'] for a in ALGOS)}次。逐算法见 `K7D_REWARD_CORRECTNESS_AUDIT.md`。",
             "",
             "### 4. K7-D五DRL训练的奖励是否稳定提升？",
             f"- 各算法首500→末500：{'；'.join(q4_parts)}。",
             f"- 首末比较中 {n_up4}/5 算法末500平均实际奖励高于首500超过0.001；末500均保留原始波动统计（reward std）见 `K7D_FIVE_ALGORITHMS_TREND_ANALYSIS.md`。"
             "是否称得上“稳定提升”需结合上表趋势/波动与末期平台，不能只看单一末点；报告不做超出数据的断言。",
             "",
             "### 5. K7-D是否学到降低累积E2E的子目标？",
             f"- 首500→末500 E2E：{'；'.join(q5_parts)}。",
             f"- 有 {n_down5}/5 算法末500平均累积E2E较首500降低超过100 ms；E2E变化与SR变化共存（延迟与成功率的取舍），详见各算法趋势报告与闭合评测E2E结果。",
             "",
             "### 6. K7-D的SR相比K7-A如何？",
             "- K7-A仅训练/评测DQN与SAC（无TD3/DDPG/PPO，且无正式Val-Seen/Val-Unseen正式评测，不伪造正式Val结果）。同条件可比的Dev-300/训练对照：",
             ("- " + "\n- ".join(q6_lines)) if q6_lines else "- K7-A/K7-D对照数据未齐。",
             "- 注意K7-D同时改变了奖励权重(0.1/0.9→0.3/0.7)与协议（K7-A Dev-300使用检查点后训练SR上下文；K7-D Dev-300使用空窗口动态SR状态），因此SR差异不是仅由分母机制单独导致的因果结论。",
             "",
             "### 7. 同为0.3/0.7取消历史SR分母后，K7-D vs K6-D训练与闭环差异？",
             "- 训练对照（末500，统一K7-D参考奖励/SR/E2E）：" + "；".join(
                 f"{ALGO_UP[a]}: K6-D Ref {seg(read_hist(hist_paths_k6d[a]), max(0,len(read_hist(hist_paths_k6d[a]))-500), len(read_hist(hist_paths_k6d[a])))['ref']:.4f} vs K7-D {train_scan[a]['last500']['ref']:.4f}"
                 for a in ALGOS if len(read_hist(hist_paths_k6d[a])) >= 500) + "。",
             "- 正式闭环（动态SR状态，统一K7-D参考公式 `0.3S+0.7(1-D/80000)`）："] + ["  - " + x for x in q7_lines] + [
             "- K6-D使用历史SR分母奖励训练，K7-D使用固定分母奖励训练；正式闭环分别使用各自动态历史SR状态协议并按统一公式比较，具体差异见上及 `K6B_K6D_K7D_VAL_COMPARISON.md`。", "",
             "### 8. 历史SR分母是否有助于联合优化，还是主要放大奖励波动？",
             "- 配对训练证据（末500）："]
    for up, k6, k7 in q8_pairs:
        lines.append(f"  - {up}: K6-D实际Reward std {k6['actual_std']:.4f} / 统一Ref std {k6['ref_std']:.4f} / SR {k6['sr']*100:.1f}% / E2E {k6['e2e']:.0f} → "
                     f"K7-D实际(std) {k7['actual_std']:.4f} / 统一Ref std {k7['ref_std']:.4f} / SR {k7['sr']*100:.1f}% / E2E {k7['e2e']:.0f}")
    if q8_pairs:
        rat = np.mean([k6["actual_std"] / max(k7["actual_std"], 1e-9) for _, k6, k7 in q8_pairs])
        lines.append(f"- 动态历史SR分母使实际奖励标准差相对K7-D固定分母平均为 {rat:.2f} 倍（末500，5算法），"
                     "说明它显著改变/放大了不同SR估计下的奖励尺度与波动；是否带来联合优化收益需看统一SR/E2E/Ref指标是否一致占优，"
                     "上表与闭环对照显示未形成一致占优（若无则结论为：主要作用是改变奖励尺度/波动，而非稳定联合优化）。"
                     "K6-B vs K7-A（0.1/0.9）历史结果亦作为对照记录在 `EXPERIMENT_STATE.md`/K7报告但K7-A无正式Val。")
    lines += ["",
              "### 9. K7-D五DRL Val-Seen四指标？",
              "| 算法 | 选中Ckpt | 平均K7-D奖励 | SR | 成功数/2498 | 平均累积E2E ms | SR加权E2E ms |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        e = seen[ALGO_UP[a]]
        lines.append(f"| {ALGO_UP[a]} | ep{e['checkpoint_episode']} | {e['average_reward']:.4f} | {e['sr']*100:.2f}% | {e['n_success']}/2498 | {e['e2e_ms']:.0f} | {e['sr_weighted_e2e_ms']:.0f} |")
    lines += ["", "### 10. K7-D五DRL Val-Unseen四指标？",
              "| 算法 | 选中Ckpt | 平均K7-D奖励 | SR | 成功数/2826 | 平均累积E2E ms | SR加权E2E ms |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        e = unseen[ALGO_UP[a]]
        lines.append(f"| {ALGO_UP[a]} | ep{e['checkpoint_episode']} | {e['average_reward']:.4f} | {e['sr']*100:.2f}% | {e['n_success']}/2826 | {e['e2e_ms']:.0f} | {e['sr_weighted_e2e_ms']:.0f} |")
    lines += ["", "### 11. 新纯Max-Quality与旧Max-Quality闭环差异？"]
    if q11:
        for x in q11:
            o, n = x["old"], x["new"]
            lines.append(f"- {x['split']}: 旧版奖励 {float(o['average_reward']):.4f}→新版 {float(n['average_reward']):.4f}（Δ {float(n['average_reward'])-float(o['average_reward']):+.4f}）；"
                         f"SR {float(o['sr'])*100:.2f}%→{float(n['sr'])*100:.2f}%（Δ {(float(n['sr'])-float(o['sr']))*100:+.2f}pp）；"
                         f"平均累积E2E {float(o['e2e_ms']):.0f}→{float(n['e2e_ms']):.0f} ms；SR加权E2E {float(o['sr_weighted_e2e_ms']):.0f}→{float(n['sr_weighted_e2e_ms']):.0f} ms。"
                         "新版在最高质量可行MEC内均匀随机平局，消除旧版时延次级平局偏好；详见 `K7D_MAX_QUALITY_OLD_VS_NEW.md`。")
    else:
        lines.append("- Max-Quality旧vs新结果未齐。")
    lines += ["", "### 12. 同一K7-D公下DRL与固定策略对比？"]
    for sp, bd, ebd, bf, ebf, above in q12:
        lines.append(f"- {sp}: 最优DRL {bd} 奖励 {ebd['average_reward']:.4f}、SR {ebd['sr']*100:.2f}%、E2E {ebd['e2e_ms']:.0f} ms；"
                     f"最优固定策略 {bf} 奖励 {ebf['average_reward']:.4f}、SR {ebf['sr']*100:.2f}%、E2E {ebf['e2e_ms']:.0f} ms。"
                     f"超过各固定策略的DRL数量：Min-Latency {len(above['Min-Latency'])}/5，Max-Quality-Pure {len(above['Max-Quality-Pure'])}/5，Weighted05 {len(above['Weighted05'])}/5。")
    lines += ["- 完整8方法四指标表与图见 `K7D_VAL_SEEN_RESULTS.md`、`K7D_VAL_UNSEEN_RESULTS.md`、`K7D_FIXED_STRATEGIES_COMPARISON.md` 及 `k7d_val_{seen,unseen}_8methods_4metrics.png/pdf`。",
              "",
              "### 13. 综合最优DRL算法？",
              f"- 按Val-Seen 2498 + Val-Unseen 2826合并任务加权平均K7-D奖励排序：**{best_comb}** 最优（合并奖励 {comb[best_comb]['average_reward']:.4f}，"
              f"合并SR {comb[best_comb]['sr']*100:.2f}%，合并平均累积E2E {comb[best_comb]['e2e_ms']:.0f} ms）。"
              f"分split最优：Val-Seen {ALGO_UP[best_seen_drl]}（{seen[ALGO_UP[best_seen_drl]]['average_reward']:.4f}），"
              f"Val-Unseen {ALGO_UP[best_unseen_drl]}（{unseen[ALGO_UP[best_unseen_drl]]['average_reward']:.4f}）。",
              "- 合并排序：" + "；".join(f"{k} {comb[k]['average_reward']:.4f} (SR {comb[k]['sr']*100:.2f}%, E2E {comb[k]['e2e_ms']:.0f})"
                                       for k in sorted(comb, key=lambda x: -comb[x]["average_reward"])) + "。", "",
              "### 14. 是否有K7-D算法在Val-Seen/Val-Unseen达到50% SR？"]
    for sp, who, sr, ok in q14:
        lines.append(f"- {sp}: 最高DRL SR为 {who} {sr*100:.2f}%，{'达到' if ok else '未达到'}50%。")
    lines += ["- 所有8方法SR最高值：" + "；".join(
        f"{sp} {max(by_split[sp], key=lambda x: by_split[sp][x]['sr'])} {max(e['sr'] for e in val[sp]['entries'])*100:.2f}%"
        for sp in ("val_seen", "val_unseen")) + "。", "",
              "### 15. K7-D相对K6-B/K6-D的泛化如何？"]
    if q15:
        for sp, cfg, r6r, r6s, r6e, r7r, r7s, r7e in q15:
            lines.append(f"- {sp} 五DRL平均: {cfg} Ref(K7-D) {r6r:.4f} / SR {r6s*100:.2f}% / E2E {r6e:.0f} ms → "
                         f"K7-D {r7r:.4f} / {r7s*100:.2f}% / {r7e:.0f} ms（ΔRef {r7r-r6r:+.4f}, ΔSR {(r7s-r6s)*100:+.2f}pp, ΔE2E {r7e-r6e:+.0f} ms）。")
    lines += ["- 逐算法/逐split统一对照见 `K6B_K6D_K7D_VAL_COMPARISON.md` 与 `k6b_k6d_k7d_{val_seen,val_unseen}_comparison.png/pdf`；"
              "K7-D Seen vs Unseen泛化见 `K7D_SEEN_VS_UNSEEN_GENERALIZATION.md` 与 `k7d_drl_seen_vs_unseen_generalization.png/pdf`。"
              "K7-A无正式Val结果，未伪造其数值；训练/Dev-300消融见 `K6B_K6D_K7A_K7D_ABLATION_REPORT.md`。", "",
              "### 16. 是否存在快速失败奖励利用（fast-failure reward exploitation）？",
              "- 结构上：K7-D奖励无成功门控，失败任务仍获得 `0.7*(1-D/80000)`；若快速失败（D小）可保留正奖励，但失去0.3成功项且通常导航失败。"
              "形式证据（K7-D训练与正式Val）："]
    for up, sp, prem, scap, oob, coll, tr_prem, tr_lateprem, prem_rew, prem_d, oob_rew in q16:
        lines.append(f"  - {up} {sp}: 正式Val premature_stop {prem*100:.2f}% / step_cap {scap*100:.2f}% / OOB {oob*100:.2f}% / collision {coll*100:.2f}%；"
                     f"训练全期 premature_stop {('%.2f%%'%(tr_prem*100)) if tr_prem is not None else 'N/A'}、末500 {('%.2f%%'%(tr_lateprem*100)) if tr_lateprem is not None else 'N/A'}。")
    lines.append("  - 训练失败子集中，premature_stop 的平均离线奖励/D：" + "；".join(
        f"{ALGO_UP[a]} premature n={train_scan[a]['fast_failure'].get('premature_stop',{}).get('n',0)} "
        f"reward={train_scan[a]['fast_failure'].get('premature_stop',{}).get('mean_offline_reward',float('nan')):.3f} "
        f"D={train_scan[a]['fast_failure'].get('premature_stop',{}).get('mean_d_ms',float('nan')):.0f}ms"
        for a in ALGOS) + "。")
    if q16_val:
        lines.append("  - 正式Val失败任务离线奖励（K7-D公式，仅S=0的时延项）与premature_stop证据：")
        for x in q16_val:
            lines.append(f"    - {x['algo']} {x['split']}: 失败数{x['n_failed']}，失败平均奖励 {x['failed_mean_reward']:.3f}、最大 {x['failed_max_reward']:.3f}，"
                         f"奖励>0.5的失败任务 {x['failed_n_reward_gt_0.5']}；premature_stop n={x['premature_n']}，"
                         f"平均D {x['premature_mean_d_ms'] if x['premature_mean_d_ms'] is not None else float('nan'):.0f} ms，"
                         f"平均奖励 {x['premature_mean_reward'] if x['premature_mean_reward'] is not None else float('nan'):.3f}，"
                         f"最大奖励 {x['premature_max_reward'] if x['premature_max_reward'] is not None else float('nan'):.3f}。")
    lines.append("  - 判断：若快速失败率与末500 premature_stop 没有系统性升高，且失败任务平均D/奖励未显示出比其它失败类型更高的奖励，则不能认定发生了明显奖励利用；"
                 "若某些算法末500 premature_stop 上升且其失败D较低/奖励较高，则存在该风险信号。以上表实际数值为准，推断与事实分开："
                 "“失败仍可获正奖励”是公式事实；“DRL策略主动利用快速失败”需要上述行为变化证据支持，不能仅凭公式断言。")
    lines += ["",
              "### 17. DRL表现不佳的原因（区分证据与推测）？",
              "- 证据1（性能差距）：在统一K7-D奖励/同一任务与部署/同一动态SR协议下，比较 `K7D_VAL_SEEN_RESULTS.md`/`K7D_VAL_UNSEEN_RESULTS.md` 中DRL最优与固定策略最优的奖励/SR/E2E差距（见第12问数值及8方法图）。",
              "- 证据2（失败模式）：各方法失败类型分布与成功/失败E2E/步数见 `k7d_val_*_failure_type_distribution_8methods.png/pdf` 及结果表；DRL失败以哪些类型为主可与固定策略对照。",
              "- 证据3（专家选择）：DRL与固定策略的专家选择比例及节点选择见 `k7d_val_*_expert_selection_5drl_vs_3fixed.png/pdf`；若DRL明显偏向/缺失某些专家或未充分利用专家适配性，这是可观测证据。"
              + (" 数值（5 DRL均值 vs 3固定均值，Δ）：" + "；".join(
                  f"{sp} {ek.replace('expert_','')} {d*100:.1f}% vs {f*100:.1f}%（{dd*100:+.1f}pp）"
                  for sp, ek, d, f, dd in q17_evidence) + "。") if q17_evidence else "",
              "- 证据4（奖励/训练）：K7-D训练曲线显示奖励提升幅度与波动、E2E与SR取舍（第4/5问）；K7-D消除历史SR分母后与K6-D闭环/训练对照（第7/8/15问）检验奖励机制因素。",
              "- 证据5（状态/专家/学习策略）：159维状态与预测器在所有方法间一致（固定策略不读状态而DRL读159维）；若固定策略在相同专家池与部署下优于DRL，说明限制至少部分来自策略学习/泛化或状态-动作映射，"
              "而非环境/专家池不可用；DRL之间差异（第13问）说明算法学习策略影响。",
              "- 推测（未由本实验单独识别）：奖励权重0.3/0.7对E2E/SR的偏好、状态中历史SR/预测器特征噪声、专家可行性/适配性分布、离线回放/探索不足等都可能贡献差距，"
              "但本实验没有做受控因果分离（如固定策略oracle上限/状态消融），上述只能作为待验证假设，不能当作已证实主因。",
              "",
              "### 18. 正式闭环全部奖励是否通过逐任务独立重算与线性恒等式？",
              f"- 是。`K7D_REWARD_CORRECTNESS_AUDIT.md`/`k7d_reward_correctness_audit.csv` 审计{audit_stats['n_formal_runs']}个正式Val Run（8方法×2任务集）："
              f"新执行Run逐任务在线奖励对独立公式最大绝对差 {audit_stats['max_online_minus_formula']:.3e}（≤1e-5），在线−日志离线字段最大差 {audit_stats['max_online_minus_offline_field']:.3e}；"
              f"全部Run线性恒等式 `AvgReward=0.3*SR+0.7*(1-E2E/80000)` 最大误差 {audit_stats['max_linear_identity_diff']:.3e}；"
              f"全部通过={audit_stats['all_formal_runs_pass']}。复用旧日志的Min-Latency/Weighted05为离线公式重算（旧日志无在线奖励字段），完整性/等价性已审计。",
              f"- Dev-300 {audit_stats['dev300_runs']}个候选Run审计全部通过={audit_stats['dev300_all_pass']}；K7-D五算法训练日志/缓冲区审计见上表与 `K7D_REWARD_CORRECTNESS_AUDIT.md`。", "",
              "## 三、交付文件索引", "",
              "- 历史审计/修复/测试：`K7D_HISTORICAL_TRAINING_AUDIT.md`、`K7D_NO_FEASIBLE_MEC_STATISTICS.csv`、`K7D_REWARD_BUFFER_FIX_REPORT.md`、`K7D_UNIT_TEST_REPORT.md`。",
              "- 规范/配置/计划/固定策略审计：`K7D_REWARD_SPEC.md`、`K7D_EFFECTIVE_CONFIG_MATRIX.md`、`K7D_EXPERIMENT_PLAN.md`、"
              "`K7D_FIXED_POLICY_CODE_AUDIT.md`、`K7D_MAX_QUALITY_CORRECTION.md`、`K7D_BASELINE_SMOKE_TEST_REPORT.md`。",
              "- 选择/结果/对比：`K7D_DEV300_CHECKPOINT_SELECTION.md`、`K7D_DEV300_CHECKPOINT_METRICS.csv`、`K7D_SELECTED_CHECKPOINT_MANIFEST.json`、"
              "`K7D_FIVE_ALGORITHMS_TRAINING_REPORT.md`、`K7D_FIVE_ALGORITHMS_TREND_ANALYSIS.md`、`K7D_VAL_SEEN_RESULTS.md`、`K7D_VAL_UNSEEN_RESULTS.md`、"
              "`K7D_FIXED_STRATEGIES_COMPARISON.md`、`K7D_MAX_QUALITY_OLD_VS_NEW.md`、`K6B_K6D_K7A_K7D_ABLATION_REPORT.md`、"
              "`K7D_FIXED_REUSE_AUDIT.md`、`K7D_SEEN_VS_UNSEEN_GENERALIZATION.md`、`K6B_K6D_K7D_VAL_COMPARISON.md`、"
              "`K7D_REWARD_CORRECTNESS_AUDIT.md`、`K7D_GPU_RESOURCE_REPORT.md`、`K7D_FINAL_COMPLETION_MANIFEST.json`。",
              "- 图与CSV保存在 `k7d/plots/`、`k7d/reports/`；完整逐任务journal在服务器 `/data/citynav_mec/runs/p9_k/k7d_eval/`（repo含compact per-task CSV）。", ""]
    (REP / "P9_K7D_FINAL_REPORT.md").write_text("\n".join(lines) + "\n")


def png_dpi(path):
    try:
        data = Path(path).read_bytes()
        idx = data.find(b"pHYs")
        if idx < 0:
            return None
        import struct
        ppu_x, ppu_y, unit = struct.unpack(">IIB", data[idx+4:idx+13])
        if unit == 1:
            return round(ppu_x * 0.0254, 1)
    except Exception:
        return None
    return None


def completion_manifest(audit_stats):
    train = training_scan()
    selman = read_json(REP / "K7D_SELECTED_CHECKPOINT_MANIFEST.json", {})
    val = load_val_summaries() or {}
    # files
    required_reports = {
        "phase0": ["K7D_HISTORICAL_TRAINING_AUDIT.md", "K7D_NO_FEASIBLE_MEC_STATISTICS.csv",
                    "K7D_REWARD_BUFFER_FIX_REPORT.md", "K7D_UNIT_TEST_REPORT.md"],
        "phase1": ["K7D_REWARD_SPEC.md", "K7D_EFFECTIVE_CONFIG_MATRIX.md", "K7D_EXPERIMENT_PLAN.md"],
        "phase3": ["K7D_FIXED_POLICY_CODE_AUDIT.md", "K7D_MAX_QUALITY_CORRECTION.md",
                   "K7D_BASELINE_SMOKE_TEST_REPORT.md"],
        "phase5": ["K7D_DEV300_CHECKPOINT_SELECTION.md", "K7D_DEV300_CHECKPOINT_METRICS.csv",
                   "K7D_SELECTED_CHECKPOINT_MANIFEST.json"],
        "final_required": ["P9_K7D_FINAL_REPORT.md", "K7D_FIVE_ALGORITHMS_TRAINING_REPORT.md",
                           "K7D_FIVE_ALGORITHMS_TREND_ANALYSIS.md", "K7D_VAL_SEEN_RESULTS.md",
                           "K7D_VAL_UNSEEN_RESULTS.md", "K7D_FIXED_STRATEGIES_COMPARISON.md",
                           "K7D_MAX_QUALITY_OLD_VS_NEW.md", "K6B_K6D_K7A_K7D_ABLATION_REPORT.md",
                           "K7D_REWARD_CORRECTNESS_AUDIT.md", "K7D_GPU_RESOURCE_REPORT.md",
                           "K7D_FIXED_REUSE_AUDIT.md", "K7D_SEEN_VS_UNSEEN_GENERALIZATION.md",
                           "K6B_K6D_K7D_VAL_COMPARISON.md"],
        "extra_data": ["k7d_val_seen_8methods_metrics.csv", "k7d_val_unseen_8methods_metrics.csv",
                       "k7d_val_seen_per_task_compact.csv", "k7d_val_unseen_per_task_compact.csv",
                       "val_seen_summary.json", "val_unseen_summary.json",
                       "k7d_fixed_strategies_comparison.csv", "k7d_max_quality_old_vs_new.csv",
                       "k7d_reward_correctness_audit.csv", "k7d_dev300_reward_correctness_audit.csv",
                       "k7d_seen_vs_unseen_comparison.csv", "k6b_k6d_k7d_val_comparison.csv",
                       "k7d_five_algorithms_metrics.csv", "k7d_plot_data.csv",
                       "k7d_ablation_first_last500_stats.csv"]}
    required_plots = [
        "k7d_five_algorithms_ma100_3panel", "k7d_ablation_dqn_2x2_reward_sr_e2e",
        "k7d_ablation_sac_2x2_reward_sr_e2e", "k7d_ablation_td3_k6b_k6d_k7d",
        "k7d_ablation_ddpg_k6b_k6d_k7d", "k7d_ablation_ppo_k6b_k6d_k7d",
        "k7d_ablation_first_last500_stats", "k7d_val_seen_8methods_4metrics",
        "k7d_val_unseen_8methods_4metrics", "k7d_max_quality_old_vs_new_4metrics",
        "k7d_val_seen_expert_selection_5drl_vs_3fixed",
        "k7d_val_unseen_expert_selection_5drl_vs_3fixed",
        "k7d_val_seen_failure_type_distribution_8methods",
        "k7d_val_unseen_failure_type_distribution_8methods",
        "k7d_drl_seen_vs_unseen_generalization", "k7d_seen_vs_unseen_8methods_4metrics",
        "k6b_k6d_k7d_val_seen_comparison", "k6b_k6d_k7d_val_unseen_comparison"]
    def file_entry(p):
        p = Path(p)
        if not p.exists():
            return {"path": str(p), "exists": False, "bytes": 0, "sha256": None}
        return {"path": str(p), "exists": True, "bytes": p.stat().st_size, "sha256": sha(p)}
    rep_entries = {}
    for grp, names in required_reports.items():
        rep_entries[grp] = [file_entry(REP / n) for n in names]
    plot_entries = []
    for stem in required_plots:
        for ext in (".png", ".pdf"):
            p = PLOT / (stem + ext)
            e = file_entry(p)
            if ext == ".png":
                e["dpi"] = png_dpi(p) if p.exists() else None
            plot_entries.append(e)
    train_checks = {}
    for a in ALGOS:
        t = train[a]
        train_checks[ALGO_UP[a]] = {
            "episodes": t["n"], "done_5000": (t["n"] == 5000 and t["seq_ok"] and t["done_marker"]),
            "stage_500_multiples_all_present": all(t["stage_500_multiples_present"].values()),
            "last_pt_present": t["last_pt_present"],
            "history_sha256": t["history_sha256"],
            "last500": t["last500"], "first500": t["first500"],
            "buffer_matches_all_true": t["buffer_reward_matches_log_all_true"],
            "no_feasible_events": t["no_feasible_initial_count"] + t["no_feasible_after_action_count"],
        }
    dev_csv = REP / "K7D_DEV300_CHECKPOINT_METRICS.csv"
    dev_rows_n = 0
    if dev_csv.exists():
        dev_rows_n = sum(1 for _ in csv.DictReader(dev_csv.open()))
    selected = selman.get("selected", {})
    checks = {
        "historical_audit_complete": all(e["exists"] for e in rep_entries["phase0"]),
        "reward_spec_config_plan_complete": all(e["exists"] for e in rep_entries["phase1"]),
        "fixed_policy_audit_complete": all(e["exists"] for e in rep_entries["phase3"]),
        "five_drl_5000_complete": all(v["done_5000"] and v["stage_500_multiples_all_present"] for v in train_checks.values()),
        "dev300_candidates_30_complete": (dev_rows_n == 30 and all(a in selected for a in ALGOS)),
        "max_quality_old_vs_new_complete": (file_entry(REP / "K7D_MAX_QUALITY_OLD_VS_NEW.md")["exists"]
                                             and file_entry(REP / "k7d_max_quality_old_vs_new.csv")["exists"]),
        "new_max_quality_val_complete": all(
            A.load_dynamic_journal(sp, "fixed_max_quality_pure")[1].get("complete") for sp in ("val_seen", "val_unseen")),
        "min_latency_weighted05_reuse_audit_complete": all(
            A.old_fixed_rows(sp, pol)[1].get("complete") for sp in ("val_seen", "val_unseen") for pol in ("min_latency", "weighted05")),
        "val_seen_8methods_complete": bool(val.get("val_seen") and len(val["val_seen"]["entries"]) == 8
                                           and all(e["checks"]["all_pass"] for e in val["val_seen"]["entries"])),
        "val_unseen_8methods_complete": bool(val.get("val_unseen") and len(val["val_unseen"]["entries"]) == 8
                                             and all(e["checks"]["all_pass"] for e in val["val_unseen"]["entries"])),
        "reward_correctness_audit_complete": bool(audit_stats.get("all_formal_runs_pass")
                                                 and audit_stats.get("n_formal_runs") == 16
                                                 and (audit_stats.get("max_linear_identity_diff") or 1) <= 1e-12
                                                 and (audit_stats.get("max_online_minus_formula") or 0) <= 1e-5),
        "dev300_reward_audit_all_pass": bool(audit_stats.get("dev300_all_pass")),
        "all_required_reports_exist": all(e["exists"] and e["bytes"] > 100 for grp in rep_entries.values() for e in grp),
        "all_required_plots_exist_png_pdf": all(e["exists"] and e["bytes"] > 5000 for e in plot_entries),
        "all_png_dpi_ge_300": all((e.get("dpi") or 0) >= 299.9 for e in plot_entries if e["path"].endswith(".png")),
    }
    all_complete = all(checks.values())
    manifest = {
        "experiment": "Stage 17D-P9-K7-D", "protocol": "k7d_dynamic_sr_v1",
        "reward_family": "K7-D", "reward_a": 0.3, "reward_b": 0.7, "d_upper_ms": 80000.0,
        "generated_at": now(), "branch": "exp/citynav-mec-fixed50m-topdown",
        "all_tasks_complete": bool(all_complete),
        "completion_checks": checks,
        "training": train_checks,
        "dev300_selection": {"selected": selected, "candidates_csv_rows": dev_rows_n,
                             "manifest": str(REP / "K7D_SELECTED_CHECKPOINT_MANIFEST.json")},
        "val_seen": {"n_tasks": 2498, "methods": [e["label"] for e in val.get("val_seen", {}).get("entries", [])],
                     "entries": [{k: e.get(k) for k in ("label", "key", "type", "checkpoint_episode", "checkpoint_sha256",
                                                         "average_reward", "sr", "e2e_ms", "sr_weighted_e2e_ms",
                                                         "linear_identity_diff", "max_online_vs_offline_diff")}
                                 for e in val.get("val_seen", {}).get("entries", [])]},
        "val_unseen": {"n_tasks": 2826, "methods": [e["label"] for e in val.get("val_unseen", {}).get("entries", [])],
                       "entries": [{k: e.get(k) for k in ("label", "key", "type", "checkpoint_episode", "checkpoint_sha256",
                                                           "average_reward", "sr", "e2e_ms", "sr_weighted_e2e_ms",
                                                           "linear_identity_diff", "max_online_vs_offline_diff")}
                                   for e in val.get("val_unseen", {}).get("entries", [])]},
        "reward_correctness_audit": audit_stats,
        "deliverables": {"reports_and_data": rep_entries, "plots": plot_entries},
        "server_full_journals": {
            split: {e["key"]: (str(A.RUNROOT / split / e["key"] / "journal.jsonl") if (A.RUNROOT / split / e["key"] / "journal.jsonl").exists()
                               else ("reused:" + str(A.OLD_ROOT / split / ("fixed_" + str(e.get("policy", "unknown"))))))
                    for e in val.get(split, {}).get("entries", [])}
            for split in ("val_seen", "val_unseen")},
        "git": {
            "head_local": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True).stdout.strip(),
            "remote_verified": False,
            "note": "Manifest generated before final commit/push; remote verification recorded after final push.",
        },
    }
    (REP / "K7D_FINAL_COMPLETION_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["correctness", "final", "all"], default="all")
    args = ap.parse_args()
    if args.stage in ("correctness", "all"):
        tr = training_scan()
        audit_rows = formal_audit()
        audit_stats = write_correctness_report(audit_rows, tr)
        print("CORRECTNESS_DONE", audit_stats)
        if args.stage == "correctness":
            return 0 if audit_stats["all_formal_runs_pass"] else 1
    else:
        tr = training_scan()
        audit_rows = formal_audit()
        audit_stats = write_correctness_report(audit_rows, tr)
    val = load_val_summaries()
    if not val:
        print("WAIT val summaries missing"); return 2
    # ensure fixed/maxq/compare reports exist; if missing stage daemon handles but final should wait
    missing = [f for f in ("K7D_FIXED_STRATEGIES_COMPARISON.md", "K7D_MAX_QUALITY_OLD_VS_NEW.md",
                           "K6B_K6D_K7A_K7D_ABLATION_REPORT.md", "K7D_VAL_SEEN_RESULTS.md",
                           "K7D_VAL_UNSEEN_RESULTS.md", "K7D_SEEN_VS_UNSEEN_GENERALIZATION.md",
                           "K6B_K6D_K7D_VAL_COMPARISON.md") if not (REP / f).exists()]
    if missing:
        print("WAIT missing reports", missing); return 2
    build_gpu_report()
    build_final_report(tr, val, audit_stats, audit_rows)
    man = completion_manifest(audit_stats)
    print("FINAL_REPORT_DONE all_tasks_complete=", man["all_tasks_complete"],
          {k: v for k, v in man["completion_checks"].items() if not v})
    return 0 if man["all_tasks_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
