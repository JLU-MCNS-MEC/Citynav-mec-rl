#!/usr/bin/env python3
"""Shared constants, frozen expert quality loading, exact SWGA rule, original
K10-A reward, task loading, audit and metrics for K11-A SWGA evaluation."""
from __future__ import annotations
import hashlib, json, math, os, sys
from collections import deque
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[4]
CONFIG = json.loads((ROOT / "configs/config.json").read_text())
P9K = ROOT.parent
OLD_ROOT = Path(CONFIG["prior_experiment_dir"])
VAL_MANIFEST = Path(CONFIG["val_seen"]["manifest"])
ENV_CONFIG_PATH = Path(CONFIG["env"]["config_path"])
NORM_FILE = Path(CONFIG["env"]["norm_file"])
POOL_VERSION = CONFIG["env"]["pool_version"]
POOL_CONFIG_PATH = Path(CONFIG["env"]["pool_config"])
DEPLOYMENT_FILE = Path(CONFIG["env"]["deployment_file"])
PRIOR_PATH = Path(CONFIG["expert_quality"]["prior_path"])
SERVER_RUN_ROOT = Path(CONFIG["server_run_root"])
SERVER_LOG_ROOT = Path(CONFIG["server_log_dir"])
EXPERIMENT_ORDER = list(CONFIG["expert_quality"]["expert_order"])
VAL_N = int(CONFIG["val_seen"]["n_tasks"])
LCSR_THRESHOLDS = [80, 90, 100, 110, 120, 130, 140, 150, 160, 180, 200, 250, 300, 350, 400]
LCSR_PRIMARY = 120

for _p in [
    str(P9K / "k10_additive_single_step_latency/scripts"),
    str(P9K / "k11_expert_quality_prior/scripts"),
    str(P9K / "k11_expert_quality_prior/k11a_extension/scripts"),
    str(P9K / "k10_additive_single_step_latency/k10a_dev300_val_seen/scripts"),
    str(P9K / "scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/src"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_revised/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_j/scripts"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from k10_common import (K10Reward, ref_k10a, D_REF_MS, K10_ALPHA, K10_BETA,
                        HIST_WINDOW, HIST_PRIOR_WEIGHT, sr_estimate)  # noqa: E402
import k_common as kcenv  # noqa: E402
import train17c as base  # noqa: E402
import k11_common as k11c  # noqa: E402

SWGA_LATENCY_COEFF = 0.9
SWGA_D_REF_MS = 400.0
SWGA_EXPECTED_FORMULA = "U_SWGA(m,t) = Q_m * (1 - 0.9*D_m(t)/400) = Q_m * [0.1 + 0.9*(1 - D_m(t)/400)]"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def now_bjt() -> str:
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def _json_default(x):
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating): return float(x)
    if isinstance(x, np.ndarray): return x.tolist()
    raise TypeError(type(x))


def _jsonable(x):
    if isinstance(x, dict): return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.floating): return float(x)
    return x


def write_json_atomic(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default) + "\n")
    os.replace(tmp, p)


def append_journal_row(path, row, fsync=True):
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line); f.flush()
        if fsync: os.fsync(f.fileno())


def read_journal(path, drop_partial=False):
    p = Path(path)
    if not p.exists(): return []
    data = p.read_bytes()
    if data and not data.endswith(b"\n"):
        if not drop_partial: raise ValueError(f"partial trailing line in {p}")
        cut = data.rfind(b"\n"); new_len = cut + 1 if cut >= 0 else 0
        with open(p, "r+b") as f: f.truncate(new_len)
        data = data[:new_len]
    rows = []
    for i, ln in enumerate(data.decode("utf-8").splitlines()):
        if not ln.strip(): continue
        try: rows.append(json.loads(ln))
        except Exception as e: raise ValueError(f"corrupt journal line {i+1} in {p}: {e}")
    return rows


def load_tasks():
    raw = json.loads(VAL_MANIFEST.read_text())
    tasks = [t for t in raw["tasks"] if t.get("split") == "val_seen"]
    msha = sha256_file(VAL_MANIFEST)
    ids_sha = hashlib.sha256("\n".join(str(t["episode_id"]) for t in tasks).encode()).hexdigest()
    if len(tasks) != VAL_N: raise RuntimeError(f"Val-Seen n {len(tasks)} != {VAL_N}")
    if msha != CONFIG["val_seen"]["manifest_sha256"]: raise RuntimeError("Val-Seen manifest sha mismatch")
    if ids_sha != CONFIG["val_seen"]["task_ids_sha256"]: raise RuntimeError("Val-Seen task ids sha mismatch")
    return tasks, VAL_MANIFEST, msha, ids_sha


def load_expert_quality():
    """Read frozen Q_SR via the same original loader used by K11-A/RAGA-SR.
    The realized float32 table exactly matches K11-A/RAGA-SR historical use;
    raw double values from the original frozen JSON are also recorded."""
    psha = sha256_file(PRIOR_PATH)
    pool_sha = sha256_file(POOL_CONFIG_PATH)
    if psha != CONFIG["expert_quality"]["prior_sha256"]:
        raise RuntimeError(f"expert prior sha mismatch {psha}")
    if pool_sha != CONFIG["expert_quality"]["pool_config_sha256"]:
        raise RuntimeError(f"pool config sha mismatch {pool_sha}")
    prior_raw = json.loads(PRIOR_PATH.read_text())
    if not prior_raw.get("frozen"): raise RuntimeError("Q_SR prior not frozen")
    if not prior_raw.get("no_val_seen_or_val_unseen_used"): raise RuntimeError("Q_SR prior Val-Seen flag")
    qt = k11c.load_expert_quality_tables()
    if list(k11c.EXPERT_ORDER) != EXPERIMENT_ORDER:
        raise RuntimeError("expert order mismatch")
    q_table = np.asarray(qt["q_sr"], np.float32)
    realized = {k: float(q_table[i]) for i, k in enumerate(EXPERIMENT_ORDER)}
    raw = {k: float(qt["q_sr_raw"] if "q_sr_raw" in qt else prior_raw["experts"][k]["Q_SR"]) for k in EXPERIMENT_ORDER}
    # verify raw prior values against predefined reference and 0-1 range
    ref = CONFIG["expert_quality"]["expected_q_sr"]
    for k in EXPERIMENT_ORDER:
        if not (0.0 <= raw[k] <= 1.0): raise RuntimeError(f"Q_SR out of [0,1] for {k}")
        if abs(raw[k] - float(ref[k])) > 1e-12:
            raise RuntimeError(f"Q_SR mismatch vs frozen reference {k}: {raw[k]} vs {ref[k]}")
        if abs(realized[k] - raw[k]) > 1e-6:
            raise RuntimeError(f"float32 Q_SR table drift too large for {k}")
    expert_checks = []
    for k in EXPERIMENT_ORDER:
        pe = prior_raw["experts"][k]
        ce = qt["expert_checks"][k]
        expert_checks.append({
            "expert_type": k, "expert_name": pe.get("expert_name"),
            "checkpoint": pe.get("checkpoint"),
            "checkpoint_sha256_prior": pe.get("checkpoint_sha256"),
            "checkpoint_sha256_pool": ce.get("checkpoint_sha256"),
            "checkpoint_sha_match": pe.get("checkpoint_sha256") == ce.get("checkpoint_sha256"),
            "Q_SR_raw_double": raw[k], "Q_SR_realized_float32_table": realized[k],
            "abs_raw_minus_float32": abs(raw[k] - realized[k]),
            "closed_loop_success_count": pe.get("closed_loop_success_count"),
            "closed_loop_n_tasks": pe.get("closed_loop_n_tasks"),
            "calibration_task_set": pe.get("calibration_task_set"),
        })
    if not all(e["checkpoint_sha_match"] for e in expert_checks):
        raise RuntimeError("expert checkpoint SHA mismatch prior vs pool")
    meta = {
        "generated_at": now_bjt(),
        "prior_path": str(PRIOR_PATH), "prior_sha256": psha,
        "pool_config_path": str(POOL_CONFIG_PATH), "pool_config_sha256": pool_sha,
        "expert_order": EXPERIMENT_ORDER,
        "q_sr_raw_double": raw,
        "q_sr_realized_float32_table": realized,
        "max_abs_raw_minus_float32": max(abs(raw[k] - realized[k]) for k in EXPERIMENT_ORDER),
        "prior_meta": {k: v for k, v in prior_raw.items() if k != "experts"},
        "expert_checks": expert_checks,
        "no_val_seen_or_val_unseen_used": bool(prior_raw.get("no_val_seen_or_val_unseen_used")),
        "source_loader": "k11_common.load_expert_quality_tables() -> K7D_EXPERT_SR_PRIOR.json",
        "note": "Q_SR is frozen Dev-300 training-side calibration; historical K11-A and RAGA-SR used this same float32 table; raw double values agree to ~1e-8.",
    }
    return realized, raw, meta


def make_reward() -> K10Reward:
    return K10Reward("K10-A", K10_ALPHA, K10_BETA, 0.0, D_REF_MS,
                     window=HIST_WINDOW, prior=HIST_PRIOR_WEIGHT)


def k10a_reward_value(success, d_ms, n_service) -> float:
    return float(ref_k10a(bool(success), float(d_ms), int(n_service)))


def swga_utility(q_raw: float, d_ms: float) -> float:
    """Exact SWGA utility: Q_m * (1 - 0.9 * D_m(t) / 400)."""
    return float(q_raw) * (1.0 - SWGA_LATENCY_COEFF * float(d_ms) / SWGA_D_REF_MS)


def choose_swga(rows, feas, prior_values):
    """Exact SWGA greedy MEC association on the current candidate table.
    rows[i] must carry model_type and latency['d_coll_ms'] and feasible flag.
    Ties: numpy argmax over feasible list in ascending candidate order ->
    first feasible candidate, matching original RAGA-SR framework.
    No history SR, no min-max normalization, no quality/latency thresholds,
    no future success information."""
    if not feas:
        return None, {
            "n_feasible": 0, "no_feasible": 1, "single_feasible": 0,
            "tie_utility": 0, "chosen_model_type": None, "chosen_q_sr": None,
            "chosen_d_coll_ms": None, "chosen_utility": None,
            "candidate_utilities": [],
        }
    q = np.asarray([float(prior_values[rows[i]["model_type"]]) for i in feas], dtype=np.float64)
    d = np.asarray([float(rows[i]["latency"]["d_coll_ms"]) for i in feas], dtype=np.float64)
    u = q * (1.0 - SWGA_LATENCY_COEFF * d / SWGA_D_REF_MS)
    k = int(u.argmax())
    a = int(feas[k])
    tie = int(np.sum(u == u.max()))
    return a, {
        "n_feasible": int(len(feas)),
        "no_feasible": 0,
        "single_feasible": int(len(feas) == 1),
        "tie_utility": tie,
        "chosen_model_type": rows[a]["model_type"],
        "chosen_q_sr": float(q[k]),
        "chosen_d_coll_ms": float(d[k]),
        "chosen_utility": float(u[k]),
        "candidate_utilities": [float(x) for x in u],
    }


def compute_extended_metrics(rows):
    n = len(rows)
    if n == 0: return {"n": 0}
    rewards = []; succ = 0; l_success = []; c_success = []
    l_fail = []; c_fail = []; rew_succ = []; rew_fail = []; steps_succ = []; steps_fail = []
    zero_service = 0
    lcsr_counts = {int(t): 0 for t in LCSR_THRESHOLDS}
    swse_contrib_sum = 0.0; reward_success_contrib = 0.0; reward_failure_contrib = 0.0
    lcsr_contrib_120 = 0.0
    for r in rows:
        S = bool(r["success"])
        T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", 0)))
        D = float(r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms", 0.0)))
        R = float(r.get("actual_episode_reward", r.get("original_reward", 0.0)))
        rewards.append(R)
        if T <= 0:
            zero_service += 1
            if S: raise ValueError("success with T=0")
            L = None
        else:
            L = D / T
            logged = r.get("avg_single_step_latency_ms")
            if logged is not None and abs(float(logged) - L) > 1e-7:
                raise ValueError(f"avg_single_step_latency mismatch: {logged} vs {L}")
        if S:
            succ += 1; l_success.append(L); c_success.append(D)
            steps_succ.append(int(r.get("navigation_steps", r.get("decision_steps", -1))))
            rew_succ.append(R); reward_success_contrib += R
            swse_contrib_sum += R
            for tau in LCSR_THRESHOLDS:
                if L <= float(tau): lcsr_counts[int(tau)] += 1
            if L <= 120.0: lcsr_contrib_120 += 1.0
            swse_i = 1.0 - 0.9 * L / 400.0
            if abs(swse_i - R) > 1e-7:
                raise ValueError(f"SLE/SWSE identity mismatch: {swse_i} vs R={R}")
        else:
            reward_failure_contrib += R; rew_fail.append(R)
            steps_fail.append(int(r.get("navigation_steps", r.get("decision_steps", -1))))
            if L is not None:
                l_fail.append(L); c_fail.append(D)
    avg_reward = float(np.mean(rewards))
    sr = succ / n
    l_succ = float(np.mean(l_success)) if succ else None
    c_succ = float(np.mean(c_success)) if succ else None
    sle = float(swse_contrib_sum / n)
    out = {
        "n": n, "n_success": int(succ), "n_failure": int(n - succ), "n_zero_service": int(zero_service),
        "sr": sr, "sr_pct": sr * 100.0, "avg_reward": avg_reward,
        "success_avg_single_step_latency_ms": l_succ,
        "success_avg_cumulative_latency_ms": c_succ,
        "success_avg_cumulative_latency_s": (c_succ / 1000.0) if c_succ is not None else None,
        # SLE is the new display name; swse fields kept for CSV backward compatibility
        "sle": sle, "sle_x100": sle * 100.0,
        "swse": sle, "swse_x100": sle * 100.0,
        "sle_sr_times_latency_formula": (sr * (1.0 - 0.9 * l_succ / 400.0)) if l_succ is not None else None,
        "swse_sr_times_latency_formula": (sr * (1.0 - 0.9 * l_succ / 400.0)) if l_succ is not None else None,
        "sle_formula_max_abs_diff": abs(sle - (sr * (1.0 - 0.9 * l_succ / 400.0))) if l_succ is not None else None,
        "swse_formula_max_abs_diff": abs(sle - (sr * (1.0 - 0.9 * l_succ / 400.0))) if l_succ is not None else None,
        "lcsr_primary_tau_ms": 120, "lcsr_120": lcsr_counts[120] / n, "lcsr_120_pct": 100.0 * lcsr_counts[120] / n,
        "lcsr_curve_counts": lcsr_counts,
        "reward_success_contrib": reward_success_contrib / n,
        "reward_failure_contrib": reward_failure_contrib / n,
        "reward_contrib_sum": (reward_success_contrib + reward_failure_contrib) / n,
        "reward_contrib_sum_abs_diff_from_avg": abs((reward_success_contrib + reward_failure_contrib) / n - avg_reward),
        "sle_minus_reward_success_contrib": abs(sle - reward_success_contrib / n),
        "failure_reward_share": (reward_failure_contrib / (reward_success_contrib + reward_failure_contrib)) if (reward_success_contrib + reward_failure_contrib) != 0 else None,
        "success_conditional_avg_reward": float(np.mean(rew_succ)) if rew_succ else None,
        "failure_conditional_avg_reward": float(np.mean(rew_fail)) if rew_fail else None,
        "success_decision_steps_mean": float(np.mean(steps_succ)) if steps_succ else None,
        "failure_decision_steps_mean": float(np.mean(steps_fail)) if steps_fail else None,
        "failure_successful_service_latency_mean_ms": float(np.mean(l_fail)) if l_fail else None,
        "n_failure_with_services": len(l_fail),
        "failure_avg_cumulative_latency_ms_with_services": float(np.mean(c_fail)) if c_fail else None,
    }
    for tau in LCSR_THRESHOLDS:
        out[f"lcsr_{int(tau)}"] = lcsr_counts[int(tau)] / n
        out[f"lcsr_{int(tau)}_pct"] = 100.0 * lcsr_counts[int(tau)] / n
    return out


def lcsr_full_curve(rows, tau_max=400, step=1):
    n = len(rows)
    ls = []
    for r in rows:
        T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", 0)))
        if bool(r["success"]) and T > 0:
            D = float(r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms", 0.0)))
            ls.append(D / T)
    taus = list(range(0, int(tau_max) + 1, int(step)))
    arr = np.asarray(ls, np.float64)
    return taus, [float(np.sum(arr <= t) / n) if n else None for t in taus]


def audit_rows(rows, tasks, split, require_history=True, allow_t0_zero=True):
    errs = []
    n_expected = len(tasks)
    if len(rows) != n_expected: errs.append(f"row count {len(rows)} != expected {n_expected}")
    seen = set(); hist = deque(maxlen=HIST_WINDOW)
    max_reward_err = 0.0; max_logged_formula_err = 0.0; max_step_err = 0.0
    max_hist_before_err = 0.0; max_hist_after_err = 0.0
    any_hist = any(("history_sr_before" in r) for r in rows)
    for i, r in enumerate(rows):
        tid = str(r.get("task_id", ""))
        if tid in seen: errs.append(f"duplicate task_id {tid} at {i}")
        seen.add(tid)
        if i < len(tasks):
            t = tasks[i]
            if tid != str(t["episode_id"]): errs.append(f"task order mismatch at {i}: {tid} != {t['episode_id']}")
            if int(r.get("task_index", -999)) != int(t["index"]): errs.append(f"task_index mismatch at {i}")
            if str(r.get("map", r.get("map_id"))) != str(t["map"]): errs.append(f"map mismatch at {i}")
        S = bool(r.get("success"))
        T = int(r.get("valid_mec_service_count", r.get("valid_service_steps", -1)))
        D = float(r.get("cumulative_e2e_ms", r.get("cumulative_e2e_latency_ms", float("nan"))))
        if not math.isfinite(D) or D < -1e-9: errs.append(f"bad D at {i}: {D}")
        if T < 0: errs.append(f"negative T at {i}: {T}")
        if S and T <= 0: errs.append(f"success with T<=0 at {i}")
        if T <= 0:
            if S: errs.append(f"zero-service success at {i}")
            if allow_t0_zero and abs(float(r.get("actual_episode_reward", r.get("original_reward", 0.0)))) > 1e-10:
                errs.append(f"zero-service reward nonzero at {i}")
            if r.get("avg_single_step_latency_ms") is not None: errs.append(f"zero-service latency non-null at {i}")
        else:
            L = D / T; logged_L = r.get("avg_single_step_latency_ms")
            if logged_L is None or abs(float(logged_L) - L) > 1e-7: errs.append(f"avg_single_step_latency mismatch at {i}")
        formula = k10a_reward_value(S, D, T)
        actual = float(r.get("actual_episode_reward", r.get("original_reward", float("nan"))))
        max_reward_err = max(max_reward_err, abs(actual - formula))
        if abs(actual - formula) > 1e-7: errs.append(f"reward formula mismatch at {i}: {actual} vs {formula}")
        if r.get("formula_episode_reward") is not None:
            lf = float(r["formula_episode_reward"]); max_logged_formula_err = max(max_logged_formula_err, abs(lf - formula))
            if abs(lf - formula) > 1e-7: errs.append(f"logged formula mismatch at {i}: {lf} vs {formula}")
        if r.get("sum_step_rewards") is not None:
            e = abs(float(r["sum_step_rewards"]) - actual); max_step_err = max(max_step_err, e)
            if e > 1e-6: errs.append(f"sum_step_rewards mismatch at {i}: {e}")
        if require_history and any_hist:
            exp_b = float(sr_estimate(hist)[0]); got_b = float(r.get("history_sr_before", exp_b))
            max_hist_before_err = max(max_hist_before_err, abs(got_b - exp_b))
            if abs(got_b - exp_b) > 1e-9: errs.append(f"history_sr_before mismatch at {i}: {got_b} vs {exp_b}")
            hist.append(1 if S else 0)
            exp_a = float(sr_estimate(hist)[0]); got_a = float(r.get("history_sr_after", exp_a))
            max_hist_after_err = max(max_hist_after_err, abs(got_a - exp_a))
            if abs(got_a - exp_a) > 1e-9: errs.append(f"history_sr_after mismatch at {i}: {got_a} vs {exp_a}")
    if n_expected == len(rows) and len(tasks) > 0:
        expected_ids = {str(t["episode_id"]) for t in tasks}
        if seen != expected_ids: errs.append("task_id set mismatch")
    metrics = compute_extended_metrics(rows) if rows else {"n": 0}
    return {"n": len(rows), "n_expected": n_expected, "audit_pass": len(errs) == 0,
            "n_errors": len(errs), "errors": errs[:20], "metrics": metrics,
            "max_actual_formula_error": max_reward_err, "max_logged_formula_error": max_logged_formula_err,
            "max_sum_step_reward_error": max_step_err,
            "max_history_before_error": max_hist_before_err, "max_history_after_error": max_hist_after_err}
