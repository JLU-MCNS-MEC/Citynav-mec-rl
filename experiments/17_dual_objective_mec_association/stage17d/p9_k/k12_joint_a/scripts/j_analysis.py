#!/usr/bin/env python3
"""Stage4 full training-only analysis for K12-Joint-A.

Produces per-algorithm final metrics, 12-window resource/metric analysis, task/step
resource scopes, distance/node/expert diagnostics, Spearman correlations, offline
deterministic policy saturation audit, same-state fixed-resource counterfactual
analysis, fixed-resource baseline comparison, reward/completeness/feasibility audits.
No closed-loop evaluation (no Dev-300/C1/Val-Seen/Val-Unseen/Test).
"""
from __future__ import annotations
import argparse, csv, gzip, json, math, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_export as je
import j_action as ja
import j_train as jt
import j_nets as jn
import k10_common as k10c
import torch

ALGOS = jc.ALGO_IDS
LABEL = jc.ALGO_LABEL
TARGET = int(jc.TARGET_EPISODES)
LAST_START = TARGET - 499
LAST1000_START = TARGET - 999
N_WINDOWS = TARGET // 500
EXTRA_UAV_MS = 0.00365
EXTRA_E_J = 15.0 * EXTRA_UAV_MS / 1000.0
HOVER_W = 79.86 + 88.63
P_ENC_W = 15.0
NOISE_CONST = 10.0 ** (-19.5)  # W/Hz after PSD(-174 dBm/Hz)+NF(9)+dBm->W

try:
    from scipy.stats import spearmanr as _spearman
    def spearman(x, y):
        x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0: return None, None
        r, p = _spearman(x[m], y[m]); return float(r), float(p)
except Exception:
    def _rank(a):
        a = np.asarray(a, np.float64); order = a.argsort(); r = np.empty_like(order, dtype=np.float64); r[order] = np.arange(len(a))
        return r
    def spearman(x, y):
        x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0: return None, None
        r = float(np.corrcoef(_rank(x[m]), _rank(y[m]))[0, 1]); return r, None

def run_dir(aid): return Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])

def cf_metrics(rec, P, B):
    g = float(rec["channel_gain_linear"])
    d_uav = float(rec["UAV_compute_latency_ms"]); d_inf = float(rec["MEC_inference_latency_ms"])
    payload = float(rec["payload_bits"])
    B = float(B); P = float(P)
    noise = NOISE_CONST * B
    snr = P * g / max(noise, 1e-30)
    rate = max(B * math.log2(1.0 + snr), 1e-15)
    t_up = payload / rate * 1e3
    t_coll = d_uav + t_up + d_inf + EXTRA_UAV_MS
    e_hover = HOVER_W * (t_coll / 1e3)
    e_tx = P * (t_up / 1e3)
    e_enc = P_ENC_W * (d_uav / 1e3)
    total_e = e_hover + e_enc + e_tx + EXTRA_E_J
    return {"rate": rate, "t_up": t_up, "t_coll": t_coll, "e_tx": e_tx, "e_hover": e_hover,
            "total_e": total_e, "deadline_ok": t_coll <= 400.0 + 1e-9,
            "energy_ok": total_e <= float(rec.get("remaining_energy_before_j", 1e18)) + 1e-9}

class Acc:
    def __init__(self):
        self.n = 0; self.P = 0.0; self.P2 = 0.0; self.B = 0.0; self.B2 = 0.0
        self.sat95p = 0; self.sat95b = 0; self.sat95j = 0
        self.sat90p = 0; self.sat90b = 0; self.sat90j = 0
        self.sat99p = 0; self.sat99b = 0; self.sat99j = 0
        self.exactmaxp = 0; self.exactmaxb = 0; self.exactmaxj = 0
        self.rate = 0.0; self.uplat = 0.0; self.servlat = 0.0
        self.txe = 0.0; self.hove = 0.0; self.tote = 0.0
        self.constraint = 0; self.proj = 0; self.norm95p = 0; self.norm95b = 0; self.norm95j = 0
    def add(self, rec):
        P = float(rec["selected_power_w"]); B = float(rec["selected_bandwidth_hz"])
        UP = float(rec.get("normalized_power_action", 0.0)); UB = float(rec.get("normalized_bandwidth_action", 0.0))
        self.n += 1; self.P += P; self.P2 += P * P; self.B += B; self.B2 += B * B
        self.sat95p += P >= 0.95 * ja.P_MAX_W; self.sat95b += B >= 0.95 * ja.B_MAX_HZ
        self.sat95j += (P >= 0.95 * ja.P_MAX_W and B >= 0.95 * ja.B_MAX_HZ)
        self.sat90p += P >= 0.90 * ja.P_MAX_W; self.sat90b += B >= 0.90 * ja.B_MAX_HZ
        self.sat90j += (P >= 0.90 * ja.P_MAX_W and B >= 0.90 * ja.B_MAX_HZ)
        self.sat99p += P >= 0.99 * ja.P_MAX_W; self.sat99b += B >= 0.99 * ja.B_MAX_HZ
        self.sat99j += (P >= 0.99 * ja.P_MAX_W and B >= 0.99 * ja.B_MAX_HZ)
        self.exactmaxp += abs(P - ja.P_MAX_W) <= 1e-9; self.exactmaxb += abs(B - ja.B_MAX_HZ) <= 1.0
        self.exactmaxj += (abs(P - ja.P_MAX_W) <= 1e-9 and abs(B - ja.B_MAX_HZ) <= 1.0)
        self.norm95p += (UP + 1.0) / 2.0 >= 0.95; self.norm95b += (UB + 1.0) / 2.0 >= 0.95
        self.norm95j += ((UP + 1.0) / 2.0 >= 0.95 and (UB + 1.0) / 2.0 >= 0.95)
        self.rate += float(rec["uplink_rate_bps"]); self.uplat += float(rec["uplink_latency_ms"])
        self.servlat += float(rec["service_latency_ms"])
        self.txe += float(rec["transmission_energy_j"]); self.hove += float(rec["hovering_energy_j"])
        self.tote += float(rec["total_service_energy_j"])
        self.constraint += bool(rec.get("resource_constraint_active", False))
        self.proj += bool(rec.get("projection_flag", False))
    def out(self, prefix=""):
        n = self.n
        if n == 0: return {f"{prefix}n": 0}
        mp = self.P / n; mb = self.B / n
        sp = math.sqrt(max(self.P2 / n - mp * mp, 0.0)); sb = math.sqrt(max(self.B2 / n - mb * mb, 0.0))
        return {f"{prefix}n": n, f"{prefix}mean_power_w": mp, f"{prefix}std_power_w": sp,
                f"{prefix}mean_bandwidth_hz": mb, f"{prefix}std_bandwidth_hz": sb,
                f"{prefix}min_power_w": None, f"{prefix}max_power_w": None,
                f"{prefix}power_sat95": self.sat95p / n, f"{prefix}bandwidth_sat95": self.sat95b / n,
                f"{prefix}joint_sat95": self.sat95j / n,
                f"{prefix}power_sat90": self.sat90p / n, f"{prefix}bandwidth_sat90": self.sat90b / n,
                f"{prefix}joint_sat90": self.sat90j / n,
                f"{prefix}power_sat99": self.sat99p / n, f"{prefix}bandwidth_sat99": self.sat99b / n,
                f"{prefix}joint_sat99": self.sat99j / n,
                f"{prefix}power_exact_max": self.exactmaxp / n, f"{prefix}bandwidth_exact_max": self.exactmaxb / n,
                f"{prefix}joint_exact_max": self.exactmaxj / n,
                f"{prefix}norm_power_ge95": self.norm95p / n, f"{prefix}norm_bandwidth_ge95": self.norm95b / n,
                f"{prefix}norm_joint_ge95": self.norm95j / n,
                f"{prefix}mean_uplink_rate_bps": self.rate / n, f"{prefix}mean_uplink_latency_ms": self.uplat / n,
                f"{prefix}mean_service_latency_ms": self.servlat / n,
                f"{prefix}mean_transmission_energy_j": self.txe / n, f"{prefix}mean_hovering_energy_j": self.hove / n,
                f"{prefix}mean_total_service_energy_j": self.tote / n,
                f"{prefix}resource_constraint_active_ratio": self.constraint / n,
                f"{prefix}projection_flag_ratio": self.proj / n}

def summary_history_scopes(rows, success_filter=None):
    sub = [r for r in rows if success_filter is None or bool(r.get("success")) == success_filter]
    fields = ["mean_power_w", "std_power_w", "min_power_w", "max_power_w",
              "power_p10_w", "power_p25_w", "power_p50_w", "power_p75_w", "power_p90_w", "power_p95_w",
              "mean_bandwidth_hz", "std_bandwidth_hz", "min_bandwidth_hz", "max_bandwidth_hz",
              "bandwidth_p10_hz", "bandwidth_p25_hz", "bandwidth_p50_hz", "bandwidth_p75_hz", "bandwidth_p90_hz", "bandwidth_p95_hz",
              "power_sat95", "bandwidth_sat95", "joint_sat95", "power_sat90", "bandwidth_sat90", "joint_sat90",
              "power_sat99", "bandwidth_sat99", "joint_sat99", "power_exact_max", "bandwidth_exact_max", "joint_exact_max",
              "norm_power_ge95", "norm_bandwidth_ge95", "norm_joint_ge95",
              "mean_uplink_rate_bps", "mean_uplink_latency_ms", "mean_transmission_energy_j",
              "mean_hovering_energy_j", "mean_total_service_energy_j", "resource_constraint_active_ratio",
              "projection_flag_ratio", "mean_p_lo_w", "mean_b_lo_hz", "max_node_share", "node_entropy_norm",
              "max_expert_share", "expert_entropy_norm"]
    out = {"n_episodes": len(sub)}
    for k in fields:
        vals = [float(r[k]) for r in sub if r.get(k) is not None and isinstance(r.get(k), (int, float)) and math.isfinite(float(r[k]))]
        out[k] = float(np.mean(vals)) if vals else None
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); args = ap.parse_args()
    jc.ensure_dirs()
    hist = {a: je.load_rows(run_dir(a)) for a in ALGOS}
    for a in ALGOS:
        if len(hist[a]) < TARGET: raise SystemExit(f"{a} history has {len(hist[a])} < {TARGET}; Stage4 requires complete target training")
    # ---------- 1. 12 windows ----------
    windows = [(1 + 500 * i, 500 * (i + 1)) for i in range(N_WINDOWS)]
    win_rows = []; win_last_rows = []
    for aid in ALGOS:
        rows = hist[aid]
        for st, en in windows:
            m = je.summarize_window(rows, st, en)
            sub = [r for r in rows if st <= int(r["episode"]) <= en]
            tot_steps = sum(int(r.get("steps", 0) or 0) for r in sub)
            nf_ev = sum(int(r.get("no_feasible_mec_count", 0) or 0) for r in sub)
            m.update({
                "algorithm_id": aid, "Algorithm": LABEL[aid], "window": f"{st}-{en}", "window_start": st, "window_end": en,
                "no_feasible_mec_ratio": (nf_ev / tot_steps) if tot_steps > 0 else None,
                "mean_power_sat95": m.get("power_sat95"), "mean_bandwidth_sat95": m.get("bandwidth_sat95"),
                "mean_joint_sat95": m.get("joint_sat95"),
                "mean_max_node_share": m.get("mean_max_node_share"), "mean_action_entropy": m.get("mean_action_entropy"),
            })
            win_rows.append(m)
        for st, en, tag in [(LAST_START, TARGET, "last500"), (LAST1000_START, TARGET, "last1000")]:
            m = je.summarize_window(rows, st, en)
            sub = [r for r in rows if st <= int(r["episode"]) <= en]
            tot_steps = sum(int(r.get("steps", 0) or 0) for r in sub)
            nf_ev = sum(int(r.get("no_feasible_mec_count", 0) or 0) for r in sub)
            m.update({"algorithm_id": aid, "Algorithm": LABEL[aid], "window": tag, "window_start": st, "window_end": en,
                      "no_feasible_mec_ratio": (nf_ev / tot_steps) if tot_steps > 0 else None})
            win_last_rows.append(m)
    all_win_fields = []
    for r in win_rows:
        for k in r:
            if k not in all_win_fields: all_win_fields.append(k)
    _wfn = f"window_metrics_{N_WINDOWS}.csv"
    jc.write_csv(jc.REPORTS / _wfn, win_rows, fieldnames=all_win_fields)
    jc.write_csv(jc.DATA / _wfn, win_rows, fieldnames=all_win_fields)
    all_last_fields = []
    for r in win_last_rows:
        for k in r:
            if k not in all_last_fields: all_last_fields.append(k)
    jc.write_csv(jc.REPORTS / "window_metrics_last500_last1000.csv", win_last_rows, fieldnames=all_last_fields)
    # ---------- 2/3/4/5/6/7/8: per-algo step-level pass ----------
    scope_rows = []; sat_rows = []; dist_rows = []; node_rows = []; corr_rows = []
    cf_rows = []; cf_regret_rows = []
    disc_rows = []; disc_freq_rows = []
    reward_audit = {"per_algo": {}, "max_abs_error": 0.0, "sum_abs_error": 0.0, "n_episodes": 0, "abnormal_episodes": 0}
    completeness = {"per_algo": {}, "all_pass": True}
    feasibility_audit = {"per_algo": {}, "all_pass": True}
    actual_last1000 = {}
    mapping = jc.mapping_for_episode(jc.load_mapping())
    exp_order = ["small", "medium", "ts", "tm", "large"]
    bin_edges = [0, 100, 200, 300, 400, 500]
    bin_labels = ["0-100m", "100-200m", "200-300m", "300-400m", "400-500m"]
    for aid in ALGOS:
        rows = hist[aid]; ep_success = {int(r["episode"]): bool(r["success"]) for r in rows}
        ep_steps = {int(r["episode"]): int(r.get("steps", 1) or 1) for r in rows}
        # reward identity
        errs = []
        for r in rows:
            direct = k10c.ref_k10a(bool(r["success"]), float(r["D_i_ms"]), int(r["T_i"]))
            errs.append(abs(float(r["episode_reward"]) - float(direct)))
        reward_audit["per_algo"][aid] = {"n": len(rows), "max_abs_error": max(errs), "mean_abs_error": float(np.mean(errs)),
                                        "abnormal": int(sum(e > 1e-8 for e in errs))}
        reward_audit["max_abs_error"] = max(reward_audit["max_abs_error"], max(errs))
        reward_audit["sum_abs_error"] += float(np.sum(errs)); reward_audit["n_episodes"] += len(rows)
        reward_audit["abnormal_episodes"] += int(sum(e > 1e-8 for e in errs))
        # completeness/order
        eps = [int(r["episode"]) for r in rows]
        tids = [r["task_id"] for r in rows]
        ref_tids = [mapping[e]["task_id"] for e in range(1, TARGET + 1)]
        contig = (len(rows) == TARGET and eps == list(range(1, TARGET + 1)) and len(set(eps)) == TARGET)
        order_ok = (tids == ref_tids)
        tasks_list = jc.load_tasks()
        task_ok = all(tids[i] == f"{tasks_list[int(mapping[i+1]['task_order'])]['map']}:{int(tasks_list[int(mapping[i+1]['task_order'])]['index'])}" for i in range(TARGET))
        completeness["per_algo"][aid] = {"n_rows": len(rows), "target_episodes": TARGET, "episodes_1_target_contiguous_unique": bool(contig),
                                        "task_sequence_matches_official_mapping": bool(order_ok and task_ok),
                                        "done_marker": (run_dir(aid) / "DONE").exists(),
                                        "n_unique_tasks": len(set(tids)), "n_zero_service": int(sum(bool(r.get("zero_service_task")) for r in rows))}
        completeness["all_pass"] &= bool(contig and order_ok and task_ok and (run_dir(aid) / "DONE").exists() and len(set(tids)) == 1000)
        # accumulators
        all_acc = Acc(); succ_acc = Acc(); fail_acc = Acc(); last1000_acc = Acc(); last500_acc = Acc()
        dist_acc = {k: {"n": 0, "p": 0.0, "b": 0.0, "up": 0.0, "serv": 0.0, "satp": 0, "satb": 0, "satj": 0, "maxshare": 0.0} for k in range(5)}
        node_acc = {}; expert_acc = {}
        P_list = []; B_list = []; succP = []; succB = []; failP = []; failB = []
        corr_vars = {k: [] for k in ["P", "B", "distance", "gain", "remaining", "candidate_count",
                                     "task_progress", "agreement", "disagreement", "success"]}
        cf_sum = {k: {"n": 0, "rate": 0.0, "up": 0.0, "serv": 0.0, "tx": 0.0, "hov": 0.0, "tot": 0.0, "deadline_bad": 0, "energy_bad": 0}
                  for k in ["A_actual", "B_historical_fixed", "C_max_fixed", "D_min_fixed"]}
        cf_regret = []; cf_gain = []; cf_infeas = {k: 0 for k in ["B_historical_fixed", "C_max_fixed", "D_min_fixed"]}
        feas_bad = 0; feas_n = 0; feas_examples = []; feas_rect_outside = 0
        disc_act_counts = np.zeros(240, np.int64) if aid in ("dqn", "ddqn") else None
        disc_node_counts = np.zeros(10, np.int64); disc_power_counts = np.zeros(4, np.int64); disc_bw_counts = np.zeros(6, np.int64)
        steps_path = run_dir(aid) / "steps.jsonl.gz"
        if not steps_path.exists():
            raise SystemExit(f"missing step log {steps_path}")
        with jc.tolerant_gzip_lines(steps_path, encoding="utf-8", errors="replace") as f:
            for ln in f:
                if not ln.strip(): continue
                try: rec = json.loads(ln)
                except Exception: continue
                ep = int(rec.get("episode", 0)); succ = ep_success.get(ep, False)
                # feasibility
                feas_n += 1
                P = float(rec["selected_power_w"]); B = float(rec["selected_bandwidth_hz"])
                bounds_p = rec.get("feasible_power_bounds") or [0, ja.P_MAX_W]
                bounds_b = rec.get("feasible_bandwidth_bounds") or [0, ja.B_MAX_HZ]
                sl = float(rec["service_latency_ms"]); te = float(rec["total_service_energy_j"]); rem_before = float(rec.get("remaining_energy_before_j", 1e18))
                global_ok = (ja.P_MIN_W - 1e-7 <= P <= ja.P_MAX_W + 1e-7 and ja.B_MIN_HZ - 1 <= B <= ja.B_MAX_HZ + 1)
                physics_ok = (sl <= 400.0 + 1e-6 and te <= rem_before + 1e-4)
                rect_ok = (bounds_p[0] - 1e-6 <= P <= bounds_p[1] + 1e-6 and bounds_b[0] - 1.0 <= B <= bounds_b[1] + 1.0)
                if aid in ("dqn", "ddqn"):
                    # Discrete actions are masked over all 240 combinations by exact per-action physics; node-level
                    # conditional rectangle is a conservative continuous-mapping diagnostic, not the discrete mask.
                    if not rect_ok: feas_rect_outside += 1
                    discrete_ok = (any(abs(P - x) < 1e-9 for x in ja.P_SET_W) and any(abs(B - x) < 1.0 for x in ja.B_SET_HZ))
                    ok = global_ok and physics_ok and discrete_ok
                else:
                    ok = global_ok and physics_ok and rect_ok
                if not ok:
                    feas_bad += 1
                    if len(feas_examples) < 3: feas_examples.append({"episode": ep, "step": rec.get("step"), "P": P, "B": B, "bounds_p": bounds_p, "bounds_b": bounds_b, "lat": sl, "E": te, "rem": rem_before})
                all_acc.add(rec)
                if disc_act_counts is not None:
                    ai = rec.get("action_id")
                    if ai is None:
                        mm = int(rec["selected_mec"])
                        pi = int(np.argmin(np.abs(np.asarray(ja.P_SET_W) - P)))
                        bi = int(np.argmin(np.abs(np.asarray(ja.B_SET_HZ) - B)))
                        ai = ja.encode_joint_action(mm, pi, bi)
                    ai = int(ai); mm, pi, bi = ja.decode_joint_action(ai)
                    disc_act_counts[ai] += 1; disc_node_counts[mm] += 1
                    disc_power_counts[pi] += 1; disc_bw_counts[bi] += 1
                (succ_acc if succ else fail_acc).add(rec)
                if ep >= LAST1000_START: last1000_acc.add(rec)
                if ep >= LAST_START: last500_acc.add(rec)
                P_list.append(P); B_list.append(B)
                (succP if succ else failP).append(P); (succB if succ else failB).append(B)
                di = float(rec["horizontal_distance_m"])
                bi = min(4, max(0, int(di // 100)))
                da = dist_acc[bi]; da["n"] += 1; da["p"] += P; da["b"] += B
                da["up"] += float(rec["uplink_latency_ms"]); da["serv"] += sl
                da["satp"] += P >= 0.95 * ja.P_MAX_W; da["satb"] += B >= 0.95 * ja.B_MAX_HZ
                da["satj"] += (P >= 0.95 * ja.P_MAX_W and B >= 0.95 * ja.B_MAX_HZ)
                da["maxshare"] += max(P / ja.P_MAX_W, B / ja.B_MAX_HZ)
                # node/expert groups
                mk = int(rec["selected_mec"])
                nd = node_acc.setdefault(mk, {"n": 0, "P": 0.0, "B": 0.0, "satp": 0, "satb": 0, "satj": 0})
                nd["n"] += 1; nd["P"] += P; nd["B"] += B; nd["satp"] += P >= 0.95 * ja.P_MAX_W; nd["satb"] += B >= 0.95 * ja.B_MAX_HZ
                nd["satj"] += (P >= 0.95 * ja.P_MAX_W and B >= 0.95 * ja.B_MAX_HZ)
                ex = str(rec["selected_expert"])
                ed = expert_acc.setdefault(ex, {"n": 0, "P": 0.0, "B": 0.0, "satp": 0, "satb": 0, "satj": 0})
                ed["n"] += 1; ed["P"] += P; ed["B"] += B; ed["satp"] += P >= 0.95 * ja.P_MAX_W; ed["satb"] += B >= 0.95 * ja.B_MAX_HZ
                ed["satj"] += (P >= 0.95 * ja.P_MAX_W and B >= 0.95 * ja.B_MAX_HZ)
                # correlations
                corr_vars["P"].append(P); corr_vars["B"].append(B); corr_vars["distance"].append(di)
                corr_vars["gain"].append(float(rec.get("channel_gain_linear", np.nan)))
                corr_vars["remaining"].append(rem_before)
                corr_vars["candidate_count"].append(float(rec.get("candidate_count", np.nan)))
                corr_vars["task_progress"].append(float(rec.get("step", 0)) / max(float(ep_steps.get(ep, 1)), 1.0))
                corr_vars["agreement"].append(float(rec.get("expert_agreement_mean", np.nan)))
                corr_vars["disagreement"].append(float(rec.get("expert_disagreement", np.nan)))
                corr_vars["success"].append(1.0 if succ else 0.0)
                # counterfactual
                ra = float(rec.get("uplink_rate_bps", 0.0)); ua = float(rec.get("uplink_latency_ms", 0.0))
                sl_a = sl; tx_a = float(rec["transmission_energy_j"]); hv_a = float(rec["hovering_energy_j"]); te_a = te
                sets = {"A_actual": (ra, ua, sl_a, tx_a, hv_a, te_a, sl_a <= 400.0 + 1e-9, te_a <= rem_before + 1e-9)}
                for sname, Ps, Bs in (("B_historical_fixed", 0.1, 5e6), ("C_max_fixed", 0.2, 10e6), ("D_min_fixed", 0.05, 2e6)):
                    m = cf_metrics(rec, Ps, Bs)
                    if not m["deadline_ok"]: cf_sum[sname]["deadline_bad"] += 1
                    if not m["energy_ok"]:
                        cf_sum[sname]["energy_bad"] += 1; cf_infeas[sname] += 1
                    else:
                        pass
                    sets[sname] = (m["rate"], m["t_up"], m["t_coll"], m["e_tx"], m["e_hover"], m["total_e"], m["deadline_ok"], m["energy_ok"])
                for sname, vals in sets.items():
                    d = cf_sum[sname]; d["n"] += 1; d["rate"] += vals[0]; d["up"] += vals[1]; d["serv"] += vals[2]
                    d["tx"] += vals[3]; d["hov"] += vals[4]; d["tot"] += vals[5]
                    if not (vals[6] and vals[7]): pass
                cf_regret.append(sets["A_actual"][2] - sets["C_max_fixed"][2])
                cf_gain.append(sets["B_historical_fixed"][2] - sets["A_actual"][2])
        if disc_act_counts is not None:
            used = np.flatnonzero(disc_act_counts > 0)
            top = int(np.argmax(disc_act_counts))
            tot_a = int(disc_act_counts.sum()) or 1
            disc_rows.append({"algorithm_id": aid, "Algorithm": LABEL[aid],
                              "n_steps": int(disc_act_counts.sum()), "n_possible_actions": 240,
                              "unique_actions_used": int(len(used)), "coverage_ratio": float(len(used) / 240.0),
                              "never_selected_actions": int(240 - len(used)),
                              "most_frequent_action_id": top,
                              "most_frequent_action_mec": int(ja.decode_joint_action(top)[0]),
                              "most_frequent_action_power_w": float(ja.P_SET_W[ja.decode_joint_action(top)[1]]),
                              "most_frequent_action_bandwidth_hz": float(ja.B_SET_HZ[ja.decode_joint_action(top)[2]]),
                              "most_frequent_action_count": int(disc_act_counts[top]),
                              "most_frequent_action_share": float(disc_act_counts[top] / tot_a),
                              "mec_marginal_distribution": json.dumps((disc_node_counts / tot_a).round(6).tolist()),
                              "power_marginal_distribution": json.dumps((disc_power_counts / tot_a).round(6).tolist()),
                              "bandwidth_marginal_distribution": json.dumps((disc_bw_counts / tot_a).round(6).tolist())})
            for ai in range(240):
                mm, pi, bi = ja.decode_joint_action(ai)
                disc_freq_rows.append({"algorithm_id": aid, "Algorithm": LABEL[aid], "action_id": ai,
                                       "mec_index": mm, "power_index": pi, "bandwidth_index": bi,
                                       "power_w": ja.P_SET_W[pi], "bandwidth_mhz": ja.B_SET_MHZ[bi],
                                       "count": int(disc_act_counts[ai]), "frequency": float(disc_act_counts[ai] / tot_a)})
        feasibility_audit["per_algo"][aid] = {"n_valid_steps": feas_n, "violations": feas_bad, "examples": feas_examples,
                                             "conditional_rectangle_outside_action_steps": feas_rect_outside,
                                             "conditional_rectangle_applies_to_action": aid not in ("dqn", "ddqn"),
                                             "note": ("discrete 240-action mask evaluates exact per-action physics (coverage/deadline/energy); node conditional rectangle is logged for diagnostics only" if aid in ("dqn", "ddqn") else "continuous action must lie inside conditional feasible rectangle")}
        feasibility_audit["all_pass"] &= (feas_bad == 0)
        # write scope rows: step-weighted and episode-equal
        for scope_name, acc in [("all_steps", all_acc), ("success_tasks_steps", succ_acc), ("failure_tasks_steps", fail_acc)]:
            row = {"algorithm_id": aid, "Algorithm": LABEL[aid], "scope": scope_name, **acc.out()}
            scope_rows.append(row)
        for scope_name, flt in [("episode_equal_all", None), ("episode_equal_success", True), ("episode_equal_failure", False)]:
            hs = summary_history_scopes(rows, flt)
            scope_rows.append({"algorithm_id": aid, "Algorithm": LABEL[aid], "scope": scope_name,
                               "n": hs.get("n_episodes"), **{k: v for k, v in hs.items() if k != "n_episodes"}})
        # percentiles for step scopes
        for scope_name, Pl, Bl in [("all_steps", P_list, B_list), ("success_tasks_steps", succP, succB), ("failure_tasks_steps", failP, failB)]:
            if Pl:
                for q in (10, 25, 50, 75, 90, 95):
                    pass
                row = next(r for r in scope_rows if r["algorithm_id"] == aid and r["scope"] == scope_name)
                row["min_power_w"] = float(np.min(Pl)); row["max_power_w"] = float(np.max(Pl))
                row["min_bandwidth_hz"] = float(np.min(Bl)); row["max_bandwidth_hz"] = float(np.max(Bl))
                for q in (10, 25, 50, 75, 90, 95):
                    row[f"power_p{q}_w"] = float(np.percentile(Pl, q)); row[f"bandwidth_p{q}_hz"] = float(np.percentile(Bl, q))
        # saturation summary rows (last500/last1000/all step-weighted + episode-equal)
        for tag, st, en, acc in [("last500", LAST_START, TARGET, last500_acc), ("last1000", LAST1000_START, TARGET, last1000_acc), (f"all{TARGET}", 1, TARGET, all_acc)]:
            hs = summary_history_scopes([r for r in rows if st <= int(r["episode"]) <= en])
            row = {"algorithm_id": aid, "Algorithm": LABEL[aid], "window": tag, "window_start": st, "window_end": en}
            row.update(hs)
            row.update(acc.out(prefix="step_weighted_"))
            sat_rows.append(row)
        actual_last1000[aid] = last1000_acc.out(prefix="step_weighted_")
        # distance rows
        for bi, lab in enumerate(bin_labels):
            d = dist_acc[bi]; n = d["n"]
            dist_rows.append({"algorithm_id": aid, "Algorithm": LABEL[aid], "distance_group": lab, "n_steps": n,
                              "mean_power_w": d["p"] / n if n else None, "mean_bandwidth_hz": d["b"] / n if n else None,
                              "mean_bandwidth_mhz": d["b"] / n / 1e6 if n else None,
                              "mean_uplink_latency_ms": d["up"] / n if n else None,
                              "mean_service_latency_ms": d["serv"] / n if n else None,
                              "power_sat95": d["satp"] / n if n else None,
                              "bandwidth_sat95": d["satb"] / n if n else None,
                              "joint_sat95": d["satj"] / n if n else None,
                              "mean_max_resource_share": d["maxshare"] / n if n else None})
        # node/expert rows
        for mt, mtk in [("MEC_node", node_acc), ("expert_type", expert_acc)]:
            keys = [str(i) for i in range(10)] if mt == "MEC_node" else exp_order
            for k in keys:
                v = mtk.get(int(k) if mt == "MEC_node" else k)
                if not v: continue
                node_rows.append({"algorithm_id": aid, "Algorithm": LABEL[aid], "group_type": mt, "key": str(k),
                                  "n_steps": v["n"], "share": v["n"] / max(all_acc.n, 1),
                                  "mean_power_w": v["P"] / v["n"], "mean_bandwidth_hz": v["B"] / v["n"],
                                  "mean_bandwidth_mhz": v["B"] / v["n"] / 1e6,
                                  "power_sat95": v["satp"] / v["n"], "bandwidth_sat95": v["satb"] / v["n"],
                                  "joint_sat95": v["satj"] / v["n"]})
        # correlations
        for target in ["P", "B"]:
            for var in ["distance", "gain", "remaining", "candidate_count", "task_progress", "agreement", "disagreement", "success"]:
                r, p = spearman(corr_vars[target], corr_vars[var])
                n_valid = int(np.sum(np.isfinite(np.asarray(corr_vars[var], np.float64))))
                corr_rows.append({"algorithm_id": aid, "Algorithm": LABEL[aid], "scope": "training_executed_steps",
                                  "target": target, "variable": var, "spearman_r": r, "p_value": p,
                                  "n": n_valid})
        # counterfactual rows
        for sname in ["A_actual", "B_historical_fixed", "C_max_fixed", "D_min_fixed"]:
            d = cf_sum[sname]; n = d["n"] or 1
            cf_rows.append({"algorithm_id": aid, "Algorithm": LABEL[aid], "setting": sname, "n_steps": d["n"],
                            "mean_uplink_rate_bps": d["rate"] / n, "mean_uplink_latency_ms": d["up"] / n,
                            "mean_service_latency_ms": d["serv"] / n, "mean_transmission_energy_j": d["tx"] / n,
                            "mean_hovering_energy_j": d["hov"] / n, "mean_total_service_energy_j": d["tot"] / n,
                            "deadline_violation_ratio": d["deadline_bad"] / n, "energy_infeasible_ratio": d["energy_bad"] / n})
        cr = np.asarray(cf_regret, np.float64); cg = np.asarray(cf_gain, np.float64)
        cf_regret_rows.append({"algorithm_id": aid, "Algorithm": LABEL[aid], "n_steps": len(cr),
                               "mean_LatencyRegret_max_ms": float(np.mean(cr)) if len(cr) else None,
                               "median_LatencyRegret_max_ms": float(np.median(cr)) if len(cr) else None,
                               "p95_LatencyRegret_max_ms": float(np.percentile(cr, 95)) if len(cr) else None,
                               "mean_LatencyGain_ref_ms": float(np.mean(cg)) if len(cg) else None,
                               "median_LatencyGain_ref_ms": float(np.median(cg)) if len(cg) else None,
                               "p95_LatencyGain_ref_ms": float(np.percentile(cg, 95)) if len(cg) else None,
                               "B_historical_fixed_energy_infeasible_ratio": cf_infeas["B_historical_fixed"] / max(len(cr), 1),
                               "C_max_fixed_energy_infeasible_ratio": cf_infeas["C_max_fixed"] / max(len(cr), 1),
                               "D_min_fixed_energy_infeasible_ratio": cf_infeas["D_min_fixed"] / max(len(cr), 1),
                               "B_historical_fixed_deadline_violation_ratio": cf_sum["B_historical_fixed"]["deadline_bad"] / max(len(cr), 1),
                               "C_max_fixed_deadline_violation_ratio": cf_sum["C_max_fixed"]["deadline_bad"] / max(len(cr), 1),
                               "D_min_fixed_deadline_violation_ratio": cf_sum["D_min_fixed"]["deadline_bad"] / max(len(cr), 1)})
    # write step/scope outputs
    def write_all(name, rows):
        fields = []
        for r in rows:
            for k in r:
                if k not in fields: fields.append(k)
        jc.write_csv(jc.REPORTS / name, rows, fieldnames=fields); jc.write_csv(jc.DATA / name, rows, fieldnames=fields)
    write_all("resource_stats_by_scope.csv", scope_rows)
    write_all("resource_saturation_summary.csv", sat_rows)
    write_all("distance_resource_diagnostics.csv", dist_rows)
    write_all("resource_by_mec_expert.csv", node_rows)
    write_all("counterfactual_summary.csv", cf_rows)
    write_all("counterfactual_regret_summary.csv", cf_regret_rows)
    if disc_rows:
        write_all("discrete_240_action_coverage.csv", disc_rows)
        write_all("discrete_240_action_frequency.csv", disc_freq_rows)
    jc.write_json_atomic(jc.AUDIT / "reward_consistency_full.json", reward_audit)
    jc.write_json_atomic(jc.AUDIT / "completeness_integrity_audit.json", completeness)
    jc.write_json_atomic(jc.AUDIT / "step_feasibility_audit.json", feasibility_audit)
    # ---------- 9. deterministic offline policy audit ----------
    det_rows = []; det_summary = []
    state_file = {a: run_dir(a) / "offline_states.jsonl" for a in ALGOS}
    for aid in ALGOS:
        ck = None
        for cand in [run_dir(aid) / f"stage_{TARGET}.pt", run_dir(aid) / "last.pt"]:
            if cand.exists(): ck = torch.load(cand, map_location="cpu", weights_only=False); break
        if ck is None: raise SystemExit(f"missing checkpoint for {aid}")
        task_cfg = jc.CONFIG["algorithms"][aid]
        ag = jt.make_agents(aid, "cpu", task_cfg)
        jn.load_policy_state_dicts(ag, ck["policy"])
        for m in ag.values():
            if isinstance(m, torch.nn.Module):
                m.eval()
        del ck
        sample_rows = jc.read_jsonl(state_file[aid])
        if not sample_rows: raise SystemExit(f"missing offline states {state_file[aid]}")
        detP = []; detB = []; detUp = []; detUb = []; detAgree = []; detDis = []; detMec = []
        for srow in sample_rows:
            s = np.asarray(srow["state"], np.float32)
            mask = np.asarray(srow["node_mask"], np.float32)
            p_lo = np.asarray(srow["p_lo"], np.float32); b_lo = np.asarray(srow["b_lo"], np.float32)
            st = torch.as_tensor(s[None], dtype=torch.float32)
            with torch.no_grad():
                if aid in ("ppo", "sac"):
                    out = ag["ac"](st); p = jn.masked_softmax(out["logits"], torch.as_tensor(mask[None]))
                    mec = int(torch.argmax(p[0]).item())
                    up = float(torch.tanh(out["mu_p"][0]).item()); ub = float(torch.tanh(out["mu_b"][0]).item())
                    P = float(p_lo[mec]) + 0.5 * (up + 1.0) * (ja.P_MAX_W - float(p_lo[mec]))
                    B = float(b_lo[mec]) + 0.5 * (ub + 1.0) * (ja.B_MAX_HZ - float(b_lo[mec]))
                    mode = "deterministic_mean_tanh"
                elif aid in ("ddpg", "td3"):
                    out = ag["pi"](st); p = jn.masked_softmax(out["logits"], torch.as_tensor(mask[None]))
                    mec = int(torch.argmax(p[0]).item())
                    up = float(out["raw_u_p"][0].item()); ub = float(out["raw_u_b"][0].item())
                    P = float(p_lo[mec]) + 0.5 * (up + 1.0) * (ja.P_MAX_W - float(p_lo[mec]))
                    B = float(b_lo[mec]) + 0.5 * (ub + 1.0) * (ja.B_MAX_HZ - float(b_lo[mec]))
                    mode = "deterministic_tanh"
                else:
                    q = ag["q"](st)[0].numpy(); m240 = np.asarray(srow.get("mask240"), np.float32)
                    qm = np.where(m240 > 0.5, q, -1e18); a = int(np.argmax(qm))
                    mec, pi, bi = ja.decode_joint_action(a); P = ja.P_SET_W[pi]; B = ja.B_SET_HZ[bi]
                    up = float(ja.global_physical_to_norm(P, B)[0]); ub = float(ja.global_physical_to_norm(P, B)[1]); mode = "deterministic_q_argmax_240"
            dp = P >= 0.95 * ja.P_MAX_W; db = B >= 0.95 * ja.B_MAX_HZ; dj = dp and db
            detP.append(P); detB.append(B); detUp.append(up); detUb.append(ub); detMec.append(mec)
            detAgree.append(float(np.mean(s[149:153]))); detDis.append(float(s[153]))
            det_rows.append({"algorithm_id": aid, "Algorithm": LABEL[aid], "episode": srow.get("episode"),
                             "task_id": srow.get("task_id"), "mode": mode, "selected_mec": mec,
                             "selected_power_w": P, "selected_bandwidth_hz": B,
                             "power_sat95": int(dp), "bandwidth_sat95": int(db), "joint_sat95": int(dj),
                             "expert_agreement_mean": detAgree[-1], "expert_disagreement": detDis[-1],
                             "raw_u_p": up, "raw_u_b": ub})
        act = actual_last1000[aid]
        det_summary.append({
            "algorithm_id": aid, "Algorithm": LABEL[aid], "n_fixed_states": len(detP),
            "deterministic_power_sat95": float(np.mean([x >= 0.95 * ja.P_MAX_W for x in detP])),
            "deterministic_bandwidth_sat95": float(np.mean([x >= 0.95 * ja.B_MAX_HZ for x in detB])),
            "deterministic_joint_sat95": float(np.mean([(x >= 0.95 * ja.P_MAX_W and y >= 0.95 * ja.B_MAX_HZ) for x, y in zip(detP, detB)])),
            "deterministic_mean_power_w": float(np.mean(detP)), "deterministic_mean_bandwidth_hz": float(np.mean(detB)),
            "actual_training_last1000_power_sat95": act.get("step_weighted_power_sat95"),
            "actual_training_last1000_bandwidth_sat95": act.get("step_weighted_bandwidth_sat95"),
            "actual_training_last1000_joint_sat95": act.get("step_weighted_joint_sat95"),
            "delta_power_sat95_det_minus_actual": float(np.mean([x >= 0.95 * ja.P_MAX_W for x in detP])) - float(act.get("step_weighted_power_sat95") or 0.0),
            "delta_bandwidth_sat95_det_minus_actual": float(np.mean([x >= 0.95 * ja.B_MAX_HZ for x in detB])) - float(act.get("step_weighted_bandwidth_sat95") or 0.0),
            "delta_joint_sat95_det_minus_actual": float(np.mean([(x >= 0.95 * ja.P_MAX_W and y >= 0.95 * ja.B_MAX_HZ) for x, y in zip(detP, detB)])) - float(act.get("step_weighted_joint_sat95") or 0.0),
            "deterministic_vs_training_scope_note": "actual training executed saturation is step-weighted last1000 episodes; deterministic action is final checkpoint forward-only on fixed training state samples (no environment steps).",
        })
        # add offline sample correlations
        for target, arr in [("P", detP), ("B", detB)]:
            for var, varr in [("agreement", detAgree), ("disagreement", detDis), ("distance", [float(r.get("horizontal_distance_m")) if r.get("horizontal_distance_m") is not None else np.nan for r in sample_rows])]:
                r, pval = spearman(arr, varr)
                corr_rows.append({"algorithm_id": aid, "Algorithm": LABEL[aid], "scope": "offline_deterministic_samples",
                                  "target": target, "variable": var, "spearman_r": r, "p_value": pval, "n": len(arr)})
    write_all("deterministic_offline_resource_audit.csv", det_summary)
    write_all("offline_deterministic_actions.csv", det_rows)
    write_all("resource_correlation_spearman.csv", corr_rows)
    # ---------- 10. final metrics, ranking, fixed-vs-joint comparison ----------
    final_rows = []
    comp_rows = []
    for aid in ALGOS:
        rows = hist[aid]; new = je.summarize_window(rows, LAST_START, TARGET)
        old_rows_all = je.old_baseline_metrics(aid)
        old_rows = [r for r in old_rows_all if int(r.get("episode", 0)) <= TARGET]
        old = je.summarize_window(old_rows, LAST_START, TARGET)
        old_full = je.summarize_window(old_rows_all, 5501, 6000) if len(old_rows_all) >= 6000 else {}
        old_eps, old_curves = je.rolling_series(old_rows, (100, 150, 200))
        new_eps, new_curves = je.rolling_series(rows, (100, 150, 200))
        def conv(eps, curves, W=200):
            vals = [v for v in curves[W]["reward"] if v is not None]
            if not vals: return None
            lastv = vals[-1]
            for i, v in enumerate(curves[W]["reward"]):
                if v is not None and v >= lastv - 0.01: return eps[int(i)]
            return None
        def late_std(curves, W=100, tail=500):
            vals = [v for v in curves[W]["reward"][-tail:] if v is not None]
            return float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        # old convergence speed: episode where M200 reaches final-0.01
        final_row = {"algorithm_id": aid, "Algorithm": LABEL[aid],
                     "training_reward_last500": new.get("reward_mean"), "SR_percent": new.get("sr_pct"),
                     "L_success_ms": new.get("L_success_ms"), "training_SLE": new.get("training_sle"),
                     "reward_std_last500": new.get("reward_std"),
                     "mean_power_w": new.get("mean_power_w"), "mean_bandwidth_mhz": new.get("mean_bandwidth_mhz"),
                     "PowerSat95": new.get("power_sat95"), "BandwidthSat95": new.get("bandwidth_sat95"),
                     "JointSat95": new.get("joint_sat95"), "MaxNodeShare": new.get("mean_max_node_share"),
                     "ActionEntropy": new.get("mean_action_entropy"),
                     "NoFeasibleRatio": (sum(int(r.get("no_feasible_mec_count", 0) or 0) for r in rows if LAST_START <= int(r.get("episode", 0)) <= TARGET) / max(sum(int(r.get("steps", 0) or 0) for r in rows if LAST_START <= int(r.get("episode", 0)) <= TARGET), 1)),
                     "ZeroServiceTasks": new.get("zero_service_tasks"),
                     "M200_final_reward": [v for v in new_curves[200]["reward"] if v is not None][-1],
                     "convergence_episode_M200_within0.01": conv(new_eps, new_curves),
                     "late_M100_std_last500": late_std(new_curves),
                     "mean_steps": new.get("mean_steps"), "mean_T": new.get("mean_T")}
        final_rows.append(final_row)
        comp_rows.append({
            "algorithm_id": aid, "Algorithm": LABEL[aid],
            "Fixed_Resources": "P=0.1W, B=5MHz", "Joint_Resources": "learned P in [0.05,0.2]W, B in [2,10]MHz",
            "Old_TrainingReward_last500": old.get("reward_mean"), "New_TrainingReward_last500": new.get("reward_mean"),
            "Delta_Reward": (new.get("reward_mean") - old.get("reward_mean")) if new.get("reward_mean") is not None and old.get("reward_mean") is not None else None,
            "OldFull6000_TrainingReward_last500": old_full.get("reward_mean"), "OldFull6000_SR_percent": old_full.get("sr_pct"),
            "OldFull6000_L_success_ms": old_full.get("L_success_ms"), "OldFull6000_training_SLE": old_full.get("training_sle"),
            "Comparison_Window": f"new Ep{LAST_START}-{TARGET}; old fixed-resource same prefix Ep{LAST_START}-{TARGET} (old run originally 6000; full-6000 last500 columns appended for reference)",
            "Old_SR_percent": old.get("sr_pct"), "New_SR_percent": new.get("sr_pct"),
            "Delta_SR_pp": (new.get("sr_pct") - old.get("sr_pct")) if new.get("sr_pct") is not None and old.get("sr_pct") is not None else None,
            "Old_L_success_ms": old.get("L_success_ms"), "New_L_success_ms": new.get("L_success_ms"),
            "Delta_L_success_ms": (new.get("L_success_ms") - old.get("L_success_ms")) if new.get("L_success_ms") is not None and old.get("L_success_ms") is not None else None,
            "Old_training_SLE": old.get("training_sle"), "New_training_SLE": new.get("training_sle"),
            "Delta_training_SLE": (new.get("training_sle") - old.get("training_sle")) if new.get("training_sle") is not None and old.get("training_sle") is not None else None,
            "Old_reward_std_last500": old.get("reward_std"), "New_reward_std_last500": new.get("reward_std"),
            "Old_convergence_ep_M200": conv(old_eps, old_curves), "New_convergence_ep_M200": conv(new_eps, new_curves),
            "Old_late_M100_std_last500": late_std(old_curves), "New_late_M100_std_last500": late_std(new_curves),
            "Old_fixed_power_w": 0.1, "Old_fixed_bandwidth_mhz": 5.0,
            "New_mean_power_w": new.get("mean_power_w"), "New_mean_bandwidth_mhz": new.get("mean_bandwidth_mhz"),
            "New_PowerSat95": new.get("power_sat95"), "New_BandwidthSat95": new.get("bandwidth_sat95"),
            "New_JointSat95": new.get("joint_sat95"),
            "Resource_UpperBound_Caveat": "New experiment permits up to 2x transmit power (0.2W vs 0.1W) and 2x bandwidth (10MHz vs 5MHz); performance change is not attributable to algorithm optimization alone.",
        })
    # ranks for final metrics
    def rank_desc(key):
        vals = sorted([(r[key], r["algorithm_id"]) for r in final_rows if r[key] is not None], reverse=True)
        return {aid: i + 1 for i, (v, aid) in enumerate(vals)}
    r_rew = rank_desc("training_reward_last500"); r_sr = rank_desc("SR_percent"); r_sle = rank_desc("training_SLE")
    vals_l = sorted([(r["L_success_ms"], r["algorithm_id"]) for r in final_rows if r["L_success_ms"] is not None])
    r_l = {aid: i + 1 for i, (v, aid) in enumerate(vals_l)}
    for r in final_rows:
        aid = r["algorithm_id"]
        r["Rank_Reward_last500"] = r_rew.get(aid); r["Rank_SR"] = r_sr.get(aid)
        r["Rank_L_success_lower_better"] = r_l.get(aid); r["Rank_SLE_train"] = r_sle.get(aid)
    write_all("final_algo_metrics.csv", final_rows)
    write_all("fixed_vs_joint_comparison.csv", comp_rows)
    # ---------- 11. raw step log manifest SHA256/size ----------
    man = []
    for aid in ALGOS:
        rd = run_dir(aid)
        for fn in ["history.jsonl", "steps.jsonl.gz", "offline_states.jsonl", "last.pt", f"stage_{TARGET}.pt"]:
            p = rd / fn
            if p.exists():
                man.append({"algorithm_id": aid, "file": fn, "server_path": str(p), "size_bytes": p.stat().st_size,
                            "sha256": jc.sha256_file(p)})
    write_all("raw_step_log_manifest.csv", man)
    # ---------- 12. summary JSON/MD ----------
    summary = {"time": jc.now_bjt(), "algorithm_count": len(ALGOS), "target_episodes": TARGET, "total_target_episodes": int(jc.TARGET_TOTAL_EPISODES), "final_metrics": final_rows,
               "reward_audit": reward_audit, "completeness": completeness, "feasibility": feasibility_audit,
               "deterministic_audit": det_summary, "counterfactual_regret": cf_regret_rows,
               "fixed_vs_joint": comp_rows, "note": "Training-only 1000x6 single-seed analysis; no closed-loop evaluation; no statistical significance claim."}
    jc.write_json_atomic(jc.DATA / "analysis_summary.json", summary)
    md = ["# K12-Joint-A Stage4 Analysis Summary", "", f"- Time: {jc.now_bjt()}",
          f"- Scope: six algorithms first {TARGET} episodes (1000 tasks x {TARGET//1000} complete rounds; user-revised target {TARGET} from original 6000 plan) training-only; no Dev-300/C1/Val-Seen/Val-Unseen/Test.",
          "- Fixed-resource baseline metrics computed from historical formal histories; new joint resource results from actual training logs.",
          "", "## Last500 training metrics and resource saturation", "",
          "| Algorithm | Reward | SR% | L(ms) | SLE_train | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | RankReward | RankSR | RankL(lower) | RankSLE |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def f(x, d=4): return "—" if x is None else f"{float(x):.{d}f}"
    for r in final_rows:
        md.append(f"| {r['Algorithm']} | {f(r['training_reward_last500'])} | {f(r['SR_percent'],2)} | {f(r['L_success_ms'],2)} | {f(r['training_SLE'])} | {f(r['mean_power_w'])} | {f(r['mean_bandwidth_mhz'],3)} | {f(r['PowerSat95'])} | {f(r['BandwidthSat95'])} | {f(r['JointSat95'])} | {r['Rank_Reward_last500']} | {r['Rank_SR']} | {r['Rank_L_success_lower_better']} | {r['Rank_SLE_train']} |")
    md += ["", "## Fixed vs joint last500", "", "| Algorithm | OldReward | NewReward | ΔReward | OldSR% | NewSR% | ΔSRpp | OldL | NewL | ΔL | OldSLE | NewSLE | ΔSLE |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in comp_rows:
        md.append(f"| {r['Algorithm']} | {f(r['Old_TrainingReward_last500'])} | {f(r['New_TrainingReward_last500'])} | {f(r['Delta_Reward'])} | {f(r['Old_SR_percent'],2)} | {f(r['New_SR_percent'],2)} | {f(r['Delta_SR_pp'],2)} | {f(r['Old_L_success_ms'],2)} | {f(r['New_L_success_ms'],2)} | {f(r['Delta_L_success_ms'],2)} | {f(r['Old_training_SLE'])} | {f(r['New_training_SLE'])} | {f(r['Delta_training_SLE'])} |")
    md += ["", "## Deterministic offline policy saturation audit", "", "| Algorithm | Actual PowerSat95 | Det PowerSat95 | Actual BandwidthSat95 | Det BandwidthSat95 | Actual JointSat95 | Det JointSat95 | n_states |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in det_summary:
        md.append(f"| {r['Algorithm']} | {f(r['actual_training_last1000_power_sat95'])} | {f(r['deterministic_power_sat95'])} | {f(r['actual_training_last1000_bandwidth_sat95'])} | {f(r['deterministic_bandwidth_sat95'])} | {f(r['actual_training_last1000_joint_sat95'])} | {f(r['deterministic_joint_sat95'])} | {r['n_fixed_states']} |")
    md += ["", "## Counterfactual latency regret/gain (same-state offline; not closed-loop)", "", "| Algorithm | LatencyRegret_max mean(ms) | p95 | LatencyGain_ref mean(ms) | p95 | Ref deadline viol | Ref energy infeas |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in cf_regret_rows:
        md.append(f"| {r['Algorithm']} | {f(r['mean_LatencyRegret_max_ms'],3)} | {f(r['p95_LatencyRegret_max_ms'],3)} | {f(r['mean_LatencyGain_ref_ms'],3)} | {f(r['p95_LatencyGain_ref_ms'],3)} | {f(r['B_historical_fixed_deadline_violation_ratio'])} | {f(r['B_historical_fixed_energy_infeasible_ratio'])} |")
    md += ["", "## Audits", "",
           f"- Reward K10-A full history identity: max_abs_error={reward_audit['max_abs_error']}, abnormal={reward_audit['abnormal_episodes']}/{reward_audit['n_episodes']}.",
           f"- Completeness/order/DONE: all_pass={completeness['all_pass']}.",
           f"- Step feasibility (bounds/deadline/energy): all_pass={feasibility_audit['all_pass']}.",
           "- Note: for DQN/DDQN discrete actions, the 240-action mask filters each (m,P,B) by exact actual physics; the node-level conditional feasible rectangle (used for continuous mapping and diagnostics) can be narrower, so discrete actions may lie outside that diagnostic rectangle while satisfying coverage/400ms/energy and the discrete set. Such steps are recorded as conditional_rectangle_outside_action_steps, not violations.",
           "- Raw step logs stay on server; paths/sizes/SHA256 in `reports/raw_step_log_manifest.csv` and `data/raw_step_log_manifest.csv`.",
           "- Caveat: new experiment permits larger max resources (P up to 0.2W, B up to 10MHz) than fixed baseline (0.1W,5MHz); not all improvements attributable to optimization.", ""]
    jc.write_text_atomic(jc.REPORTS / "ANALYSIS_SUMMARY.md", "\n".join(md) + "\n")
    jc.write_text_atomic(jc.REPORTS / "Stage4_ANALYSIS_SUMMARY.md", "\n".join(md) + "\n")
    print(json.dumps({"ok": True, "time": jc.now_bjt(), "completeness": completeness["all_pass"],
                      "feasibility": feasibility_audit["all_pass"],
                      "reward_max_err": reward_audit["max_abs_error"]}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    sys.exit(main())
