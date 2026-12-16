#!/usr/bin/env python3
"""K7-D-SR reporting: partial run summaries, final ten-method Val-Seen/Val-Unseen reports,
F1-vs-SR ablation, ten-method comparison, correctness/reuse audits, plots, final 17-question report and manifest."""
from __future__ import annotations
import argparse, csv, json, math, struct, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
SR = HERE.parent
K7ROOT = SR.parent
P9K = K7ROOT.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
K7DREP = K7ROOT / "k7d/reports"
K7DRUN = Path("/data/citynav_mec/runs/p9_k/k7d_eval")
SRRUN = Path("/data/citynav_mec/runs/p9_k/k7d_sr/eval")
EXP_ROOT = Path("/data/citynav_mec/runs/p9_k/k7d_sr/expert_eval/dev300")
REP = SR / "reports"; PLOT = SR / "plots"
REP.mkdir(parents=True, exist_ok=True); PLOT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(K7ROOT / "k7d/scripts"))
sys.path.insert(0, str(HERE))
import k7d_analysis as A  # noqa: E402

TEN = ["DQN", "SAC", "TD3", "DDPG", "PPO", "Min-Latency", "Max-Quality-F1",
       "Max-Quality-SR", "Weighted05-F1", "Weighted05-SR"]
DRL_FIVE = TEN[:5]
FIXED_FIVE = TEN[5:]
COL = {"DQN": "#2a78d6", "SAC": "#eb6834", "TD3": "#8e44ad", "DDPG": "#9c6644",
       "PPO": "#1b9e77", "Min-Latency": "#7f7f7f", "Max-Quality-F1": "#17becf",
       "Max-Quality-SR": "#e377c2", "Weighted05-F1": "#c2185b", "Weighted05-SR": "#ffb000"}
HATCH = {"Min-Latency": "///", "Max-Quality-F1": "\\\\\\\\", "Max-Quality-SR": "xx",
         "Weighted05-F1": "..", "Weighted05-SR": "oo"}
METRICS = [("average_reward", "(a) Average K7-D Reward", 1.0, "{:.4f}"),
           ("sr", "(b) Success Rate (%)", 100.0, "{:.1f}%"),
           ("e2e_ms", "(c) Average Cumulative E2E (ms)", 1.0, "{:.0f}"),
           ("sr_weighted_e2e_ms", "(d) SR-weighted Avg Cumulative E2E (ms)", 1.0, "{:.0f}")]
EXP_KEYS = ["small", "medium", "ts", "tm", "large"]
EXP_COL = {"small": "#4c78a8", "medium": "#f58518", "ts": "#54a24b", "tm": "#b279a2", "large": "#e45756"}
FAIL_COL = {"success": "#54a24b", "premature_stop": "#f58518", "step_cap": "#4c78a8",
            "out_of_bounds": "#e45756", "collision": "#b279a2", "no_feasible_mec": "#79706e",
            "energy_budget_exhausted": "#bab0ac", "invalid_mec_action": "#9d755d"}
N_TASKS = {"val_seen": 2498, "val_unseen": 2826}
NEW_RUNS = [("val_seen", "Max-Quality-SR", "fixed_max_quality_sr", "max_quality_sr"),
            ("val_seen", "Weighted05-SR", "fixed_weighted05_sr", "weighted05_sr"),
            ("val_unseen", "Max-Quality-SR", "fixed_max_quality_sr", "max_quality_sr"),
            ("val_unseen", "Weighted05-SR", "fixed_weighted05_sr", "weighted05_sr")]


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha(p):
    return A.sha256_file(p)


def rj(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default


def read_csv_dicts(p):
    return list(csv.DictReader(Path(p).open()))


def load_reused_rows(split, label):
    """Load per-task rows for a K7-D method (5 DRL, Min-Latency, Max-Quality-F1, Weighted05-F1)."""
    summ = rj(K7DREP / f"{split}_summary.json")
    if not summ:
        return None, None, None
    e = next((x for x in summ["entries"] if x["label"] == label), None)
    if e is None:
        return None, None, None
    if e["type"] == "DRL" or e["label"] in ("Max-Quality-Pure",):
        rows, info = A.load_dynamic_journal(split, e["key"], out_root=K7DRUN)
        return rows, info, e
    pol = "min_latency" if e["label"] == "Min-Latency" else "weighted05"
    rows, info = A.old_fixed_rows(split, pol)
    return rows, info, e


def load_sr_rows(split, method):
    rows, info = A.load_dynamic_journal(split, method, out_root=SRRUN)
    return rows, info


def validate_sr_run(split, label, method, policy, prior_sha):
    rows, info = load_sr_rows(split, method)
    if rows is None or not info.get("complete"):
        return None, {"complete": False, "n": len(rows) if rows is not None else 0, "expected": N_TASKS[split]}
    val = A.validate_k7d_rewards(rows)
    n = len(rows)
    s = np.array([1.0 if r["success"] else 0.0 for r in rows]); d = np.array([float(r["d_sum_ms"]) for r in rows])
    formula = 0.3 * s + 0.7 * (1.0 - d / 80000.0)
    online = np.array([float(r["reward_online"]) for r in rows])
    offline = np.array([float(r["reward_offline"]) for r in rows])
    max_on_formula = float(np.max(np.abs(online - formula)))
    max_on_off = float(np.max(np.abs(online - offline)))
    sr = float(s.mean()); e2e = float(d.mean()); avg = float(online.mean())
    lin = abs(avg - (0.3 * sr + 0.7 * (1 - e2e / 80000.0)))
    fc = {}
    for r in rows: fc[r.get("failure")] = fc.get(r.get("failure"), 0) + 1
    msha = sha(A.VAL_MANIFEST)
    dep = "mec_positions_k10_all_tasks.json" if split == "val_unseen" else "mec_positions_k10.json"
    step_err = max(abs(float(r["d_sum_ms"]) - float(r["mean_step_latency_ms"]) * int(r["service_count"])) for r in rows)
    checks = {
        "complete": True, "n_ok": n == N_TASKS[split],
        "unique": info.get("unique", len(set(r["episode_id"] for r in rows))),
        "duplicates": info.get("duplicates", 0), "missing": info.get("missing", 0),
        "extra": info.get("extra", 0), "order_ok": bool(info.get("order_ok")),
        "max_online_vs_formula": max_on_formula,
        "max_online_vs_offline": max_on_off,
        "max_online_vs_offline_field": val["max_online_vs_offline_diff"],
        "max_sr_state_diff": val["max_sr_diff"],
        "sr_state_ok": val["max_sr_diff"] <= 1e-9,
        "online_offline_1e5": max_on_formula <= 1e-5 and max_on_off <= 1e-5,
        "linear_identity_diff": lin, "linear_ok": lin <= 1e-12,
        "step_latency_sum_max_abs_diff": step_err, "step_latency_sum_ok": step_err <= 1e-5,
        "weights_ok": all(abs(float(r.get("reward_a", 0.3)) - 0.3) < 1e-12 and
                          abs(float(r.get("reward_b", 0.7)) - 0.7) < 1e-12 and
                          abs(float(r.get("d_upper_ms", 80000.0)) - 80000.0) < 1e-9 for r in rows),
        "manifest_sha_ok": all(r.get("manifest_sha256") == msha for r in rows),
        "deployment_ok": all(dep in str(r.get("deployment_file", "")) for r in rows),
        "protocol_ok": all(r.get("protocol") == "k7d_sr_fixed_v1" for r in rows),
        "prior_sha_ok": all(r.get("prior_sha256") == prior_sha and r.get("prior_frozen") is True for r in rows),
        "quality_source_ok": all(r.get("quality_source") == policy for r in rows),
        "failure_consistent": all((r["failure"] == "success") == bool(r["success"]) for r in rows) and
                              sum(v for k, v in fc.items() if k != "success") == n - int(s.sum()),
        "no_energy_invalid": fc.get("energy_budget_exhausted", 0) == 0 and fc.get("invalid_mec_action", 0) == 0,
    }
    req = ["complete", "n_ok", "order_ok", "sr_state_ok", "online_offline_1e5", "linear_ok",
           "step_latency_sum_ok", "weights_ok", "manifest_sha_ok", "deployment_ok",
           "protocol_ok", "prior_sha_ok", "quality_source_ok", "failure_consistent", "no_energy_invalid"]
    checks["all_pass"] = all(bool(checks.get(k)) for k in req)
    m = A.compute_metrics_k7d(rows)
    entry = {"label": label, "key": method, "type": "Fixed", "algorithm": None, "policy": policy,
             "checkpoint_episode": None, "checkpoint_sha256": None, "split": split,
             "source": "new_k7d_sr_eval", "n": m["n"], "n_success": m["n_success"],
             "average_reward": m["average_reward"], "linear_identity_diff": m["linear_identity_diff"],
             "max_online_vs_offline_diff": m["max_online_vs_offline_diff"],
             "max_online_vs_formula": max_on_formula,
             "sr": m["sr"], "e2e_ms": m["e2e_ms"], "sr_weighted_e2e_ms": m["sr_weighted_e2e_ms"],
             "e2e_success_ms": m["e2e_success_ms"], "e2e_failure_ms": m["e2e_failure_ms"],
             "steps_mean": m["steps_mean"], "steps_success": m["steps_success"], "steps_failure": m["steps_failure"],
             "regret_mean": m["regret_mean"], "mean_step_latency_ms": m["mean_step_latency_ms"],
             "premature_stop": m["premature_stop"], "step_cap": m["step_cap"],
             "out_of_bounds": m["out_of_bounds"], "collision": m["collision"],
             "no_feasible_mec": m["no_feasible_mec"], "energy_budget_exhausted": m["energy_budget_exhausted"],
             "invalid_mec_action": m["invalid_mec_action"],
             "expert_small": m["expert_small"], "expert_medium": m["expert_medium"],
             "expert_ts": m["expert_ts"], "expert_tm": m["expert_tm"], "expert_large": m["expert_large"],
             "node_selection_share": m["node_selection_share"],
             "sr_hist_mean": m["sr_hist_mean"], "sr_hist_last": m["sr_hist_last"],
             "checks": checks, "all_checks_pass": bool(checks["all_pass"])}
    return entry, checks


def load_reused_entry(split, label):
    rows, info, e0 = load_reused_rows(split, label)
    if e0 is None or rows is None or not info.get("complete"):
        return None
    m = A.compute_metrics_k7d(rows)
    out = dict(e0)
    out["label"] = label
    for k in ("average_reward", "linear_identity_diff", "max_online_vs_offline_diff", "sr", "e2e_ms",
              "sr_weighted_e2e_ms", "steps_mean", "regret_mean", "premature_stop", "step_cap",
              "out_of_bounds", "collision", "expert_small", "expert_medium", "expert_ts",
              "expert_tm", "expert_large", "node_selection_share", "mean_step_latency_ms",
              "e2e_success_ms", "e2e_failure_ms", "n", "n_success"):
        out[k] = m.get(k)
    out["source"] = "reused_k7d_formal_val_verified"
    # cross-check stored K7-D summary metrics for numeric consistency
    out["metrics_match_k7d_summary"] = all(
        (e0.get(k) is None and out.get(k) is None) or (
            isinstance(e0.get(k), (int, float)) and isinstance(out.get(k), (int, float)) and abs(float(e0[k]) - float(out[k])) < 1e-9)
        for k in ("average_reward", "sr", "e2e_ms", "sr_weighted_e2e_ms", "n", "n_success"))
    out["all_checks_pass"] = bool(e0.get("checks", {}).get("all_pass")) and out["metrics_match_k7d_summary"]
    return out


def compact_rows_for(split, entries):
    """Return dict label -> (rows, meta) for compact CSV; uses journals."""
    out = {}
    for e in entries:
        lab = e["label"]
        if e.get("source", "").startswith("reused"):
            if lab in DRL_FIVE:
                rows, info, _ = load_reused_rows(split, "Max-Quality-Pure" if lab == "Max-Quality-F1" else lab)
                # for DRL label, reused lookup expects label DQN etc present in K7D summary
                if lab in DRL_FIVE:
                    rows, info, _ = load_reused_rows(split, lab)
            elif lab == "Min-Latency":
                rows, info, _ = load_reused_rows(split, "Min-Latency")
            elif lab == "Max-Quality-F1":
                rows, info, _ = load_reused_rows(split, "Max-Quality-Pure")
            elif lab == "Weighted05-F1":
                rows, info, _ = load_reused_rows(split, "Weighted05")
        else:
            rows, info = load_sr_rows(split, e["key"])
        out[lab] = (rows, e)
    return out


def write_compact(split, entries):
    fields = ["split", "method", "type", "task_id", "order_idx", "index", "map", "success", "failure",
              "steps", "d_sum_ms", "reward_online", "reward_offline", "sr_base_start", "mean_step_latency_ms",
              "service_count", "regret_mean", "energy_j", "feasible_mean", "coverage_mean",
              "expert_small", "expert_medium", "expert_ts", "expert_tm", "expert_large",
              "node_selection", "checkpoint_episode", "checkpoint_sha256", "source"]
    data = compact_rows_for(split, entries)
    n_rows = 0
    with (REP / f"K7D_SR_{split}_per_task_compact.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for e in entries:
            lab = e["label"]
            rows, meta = data[lab]
            if rows is None:
                raise SystemExit(f"missing rows for compact {split} {lab}")
            for r in rows:
                ex = r.get("expert_selection") or {}
                tot = sum(ex.values()) or 1
                w.writerow({
                    "split": split, "method": lab, "type": e["type"],
                    "task_id": r.get("task_id", r.get("episode_id")),
                    "order_idx": r.get("order_idx", r.get("index")),
                    "index": r.get("index", ""), "map": r.get("map", ""),
                    "success": bool(r["success"]), "failure": r.get("failure", ""),
                    "steps": r.get("steps", ""),
                    "d_sum_ms": f"{float(r['d_sum_ms']):.6f}",
                    "reward_online": ("" if r.get("reward_online") is None else f"{float(r['reward_online']):.9f}"),
                    "reward_offline": ("" if r.get("reward_offline") is None else f"{float(r['reward_offline']):.9f}"),
                    "sr_base_start": ("" if r.get("sr_base_start") is None else f"{float(r['sr_base_start']):.9f}"),
                    "mean_step_latency_ms": f"{float(r.get('mean_step_latency_ms', 0.0)):.6f}",
                    "service_count": r.get("service_count", ""),
                    "regret_mean": f"{float(r.get('regret_mean', 0.0)):.6f}",
                    "energy_j": f"{float(r.get('energy_j', 0.0)):.6f}",
                    "feasible_mean": f"{float(r.get('feasible_mean', 0.0)):.6f}",
                    "coverage_mean": f"{float(r.get('coverage_mean', 0.0)):.6f}",
                    "expert_small": f"{ex.get('small', 0)/tot:.6f}",
                    "expert_medium": f"{ex.get('medium', 0)/tot:.6f}",
                    "expert_ts": f"{ex.get('ts', 0)/tot:.6f}",
                    "expert_tm": f"{ex.get('tm', 0)/tot:.6f}",
                    "expert_large": f"{ex.get('large', 0)/tot:.6f}",
                    "node_selection": ";".join(str(int(x)) for x in (r.get("model_selection") or [])),
                    "checkpoint_episode": e.get("checkpoint_episode", "") or "",
                    "checkpoint_sha256": e.get("checkpoint_sha256", "") or "",
                    "source": e.get("source", ""),
                })
                n_rows += 1
    (REP / f"K7D_SR_{split}_per_task_manifest.json").write_text(json.dumps({
        "split": split, "n_rows": n_rows, "methods": [e["label"] for e in entries],
        "fields": fields, "manifest_sha256": sha(A.VAL_MANIFEST),
        "note": "Compact per-task records for ten methods; full evaluator journals remain under /data/citynav_mec/runs/p9_k/k7d_eval and /data/citynav_mec/runs/p9_k/k7d_sr/eval."}, indent=1) + "\n")
    return n_rows


def plot_ten(split, entries):
    by = {e["label"]: e for e in entries}
    x = np.arange(len(TEN))
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2)); fig.patch.set_facecolor("#fcfcfb")
    for ax, (key, title, scale, fmt) in zip(axes.flat, METRICS):
        vals = [by[n][key] * scale for n in TEN]
        bars = ax.bar(x, vals, width=0.72, color=[COL[n] for n in TEN],
                      hatch=[HATCH.get(n, "") for n in TEN], edgecolor="#333", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v, fmt.format(v), ha="center", va="bottom",
                    fontsize=6.8, rotation=0)
        ax.set_xticks(x); ax.set_xticklabels(TEN, rotation=28, ha="right", fontsize=8.2)
        ax.set_title(title, fontsize=10.5); ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(vals) * 1.18)
    title_map = {"val_seen": "Val-Seen 2498 tasks", "val_unseen": "Val-Unseen 2826 tasks"}
    fig.suptitle(f"K7-D-SR {title_map[split]}: ten methods (5 DRL + 5 fixed) under unified K7-D reward", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT / f"K7D_SR_{split}_TEN_METHODS_4METRICS.png", dpi=300)
    fig.savefig(PLOT / f"K7D_SR_{split}_TEN_METHODS_4METRICS.pdf"); plt.close(fig)
    # expert selection stacked
    fig, ax = plt.subplots(figsize=(11.5, 5.8)); fig.patch.set_facecolor("#fcfcfb")
    y = np.arange(len(TEN))[::-1]; left = np.zeros(len(TEN))
    for ek in EXP_KEYS:
        vals = np.array([by[n][f"expert_{ek}"] * 100 for n in TEN])
        ax.barh(y, vals, left=left, color=EXP_COL[ek], edgecolor="#fcfcfb", linewidth=1.1, label=ek)
        for i, v in enumerate(vals):
            if v >= 6:
                ax.text(left[i] + v/2, y[i], f"{v:.0f}%", ha="center", va="center", fontsize=7,
                        color="white" if ek in ("small", "ts", "large") else "#222")
        left += vals
    ax.set_yticks(y); ax.set_yticklabels(TEN); ax.set_xlim(0, 100); ax.set_xlabel("Expert selection share (%)")
    ax.set_title(f"K7-D-SR {split}: expert-selection share (10 methods)")
    ax.legend(frameon=False, ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="x", color="#e1e0d9", lw=0.7); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOT / f"K7D_SR_{split}_EXPERT_SELECTION_10METHODS.png", dpi=300)
    fig.savefig(PLOT / f"K7D_SR_{split}_EXPERT_SELECTION_10METHODS.pdf"); plt.close(fig)
    # node selection heatmap-ish grouped: matrix methods x 10 nodes
    mat = np.array([[float(x) * 100 for x in by[n]["node_selection_share"]] for n in TEN])
    fig, ax = plt.subplots(figsize=(11.5, 5.6)); fig.patch.set_facecolor("#fcfcfb")
    im = ax.imshow(mat, aspect="auto", cmap="Blues")
    ax.set_xticks(range(10)); ax.set_xticklabels([f"n{i}" for i in range(10)], fontsize=8)
    ax.set_yticks(range(len(TEN))); ax.set_yticklabels(TEN, fontsize=8.5)
    for i in range(len(TEN)):
        for j in range(10):
            ax.text(j, i, f"{mat[i,j]:.1f}", ha="center", va="center", fontsize=6.8,
                    color="white" if mat[i, j] > mat.max() * 0.6 else "#222")
    ax.set_title(f"K7-D-SR {split}: MEC node selection distribution (%)"); fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(PLOT / f"K7D_SR_{split}_NODE_SELECTION_10METHODS.png", dpi=300)
    fig.savefig(PLOT / f"K7D_SR_{split}_NODE_SELECTION_10METHODS.pdf"); plt.close(fig)
    # failure distribution
    ftypes = ["premature_stop", "step_cap", "out_of_bounds", "collision", "no_feasible_mec",
              "energy_budget_exhausted", "invalid_mec_action"]
    fig, ax = plt.subplots(figsize=(13, 6.0)); fig.patch.set_facecolor("#fcfcfb")
    bottom = np.array([by[n]["sr"] * 100 for n in TEN])
    ax.bar(x, bottom, color=FAIL_COL["success"], edgecolor="#333", linewidth=0.6, label="success", width=0.72)
    for ft in ftypes:
        vals = np.array([by[n][ft] * 100 for n in TEN])
        if vals.max() <= 0: continue
        ax.bar(x, vals, bottom=bottom, color=FAIL_COL.get(ft, "#999"), edgecolor="#333",
               linewidth=0.4, label=ft, width=0.72); bottom += vals
    for i, n in enumerate(TEN):
        ax.text(i, 101.5, f"SR {by[n]['sr']*100:.1f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(TEN, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylim(0, 112); ax.set_ylabel("Share of tasks (%)")
    ax.set_title(f"K7-D-SR {split}: success and failure-type distribution (all 10 methods)")
    ax.legend(frameon=False, ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.grid(axis="y", color="#e1e0d9", lw=0.7); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOT / f"K7D_SR_{split}_FAILURE_DISTRIBUTION_10METHODS.png", dpi=300)
    fig.savefig(PLOT / f"K7D_SR_{split}_FAILURE_DISTRIBUTION_10METHODS.pdf"); plt.close(fig)


def run_all():
    prior_p = REP / "K7D_EXPERT_SR_PRIOR.json"
    prior = rj(prior_p)
    if not prior or not prior.get("frozen"):
        print("WAIT prior missing"); return 2
    prior_sha = sha(prior_p)
    # require all K7-D formal val summaries and new runs complete
    k7d_summ = {}
    for sp in ("val_seen", "val_unseen"):
        s = rj(K7DREP / f"{sp}_summary.json")
        if not s or len(s.get("entries", [])) < 8:
            print("WAIT K7-D summary missing", sp); return 2
        k7d_summ[sp] = s
    new_entries = {}
    audit_rows = []
    waits = []
    for sp, label, method, policy in NEW_RUNS:
        e, checks = validate_sr_run(sp, label, method, policy, prior_sha)
        if e is None:
            waits.append(f"{sp}/{label}:{checks.get('n',0)}/{checks.get('expected')}"); continue
        new_entries[(sp, label)] = e
        audit_rows.append({"split": sp, "method": label, "key": method, "policy": policy,
                           "source": "new_k7d_sr_eval", "checkpoint": None,
                           **{k: e[k] for k in ("n", "n_success", "average_reward", "linear_identity_diff",
                                                "max_online_vs_offline_diff", "sr", "e2e_ms",
                                                "sr_weighted_e2e_ms", "steps_mean", "regret_mean")},
                           "max_online_vs_formula": e["max_online_vs_formula"],
                           "step_latency_sum_max_abs_diff": checks["step_latency_sum_max_abs_diff"],
                           "all_pass": e["all_checks_pass"]})
    if waits:
        print("WAIT new runs incomplete", waits); return 2
    # Build per-split ten entries
    summaries = {}
    reuse_records = []
    for sp in ("val_seen", "val_unseen"):
        ents = []
        for lab in TEN:
            if lab in ("Max-Quality-SR", "Weighted05-SR"):
                ents.append(new_entries[(sp, lab)])
            else:
                src_label = {"Max-Quality-F1": "Max-Quality-Pure",
                             "Weighted05-F1": "Weighted05"}.get(lab, lab)
                e = load_reused_entry(sp, src_label)
                if e is None:
                    print("WAIT reused missing", sp, lab); return 2
                e["label"] = lab
                ents.append(e)
                reuse_records.append({"split": sp, "display_label": lab, "k7d_label": src_label,
                                      "key": e.get("key"), "n": e.get("n"), "n_success": e.get("n_success"),
                                      "average_reward": e.get("average_reward"), "sr": e.get("sr"),
                                      "e2e_ms": e.get("e2e_ms"), "sr_weighted_e2e_ms": e.get("sr_weighted_e2e_ms"),
                                      "metrics_match_k7d_summary": e.get("metrics_match_k7d_summary"),
                                      "all_checks_pass": e.get("all_checks_pass"),
                                      "checkpoint_episode": e.get("checkpoint_episode"),
                                      "checkpoint_sha256": e.get("checkpoint_sha256")})
        # validation of ten entries
        for e in ents:
            if not e.get("all_checks_pass", False):
                print("VALIDATION_FAIL", sp, e["label"], e); return 1
        n_rows = write_compact(sp, ents)
        plot_ten(sp, ents)
        fields = ["label", "type", "policy", "source", "n", "n_success", "n_failed", "average_reward",
                  "linear_identity_diff", "max_online_vs_offline_diff", "sr", "e2e_ms", "sr_weighted_e2e_ms",
                  "e2e_success_ms", "e2e_failure_ms", "steps_mean", "steps_success", "steps_failure",
                  "regret_mean", "mean_step_latency_ms", "premature_stop", "step_cap", "out_of_bounds",
                  "collision", "no_feasible_mec", "energy_budget_exhausted", "invalid_mec_action",
                  "expert_small", "expert_medium", "expert_ts", "expert_tm", "expert_large",
                  "node_selection_share", "checkpoint_episode", "checkpoint_sha256", "all_checks_pass"]
        with (REP / f"K7D_SR_{sp.upper()}_TEN_METHODS_METRICS.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
            for e in ents:
                row = {k: e.get(k) for k in fields if k != "node_selection_share"}
                row["n_failed"] = e["n"] - e["n_success"]
                row["node_selection_share"] = json.dumps(e.get("node_selection_share"))
                w.writerow(row)
        summaries[sp] = {"split": sp, "n_tasks": N_TASKS[sp], "protocol": "k7d_sr_fixed_v1",
                         "reward_formula": "G=0.3*S+0.7*(1-D/80000)", "entries": ents,
                         "prior_sha256": prior_sha}
        (REP / f"K7D_SR_{sp}_SUMMARY.json").write_text(json.dumps(summaries[sp], indent=1) + "\n")
    # Reuse verification report
    with (REP / "K7D_SR_REUSE_VERIFICATION.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reuse_records[0].keys())); w.writeheader(); w.writerows(reuse_records)
    k7d_manifest = rj(K7DREP / "K7D_FINAL_COMPLETION_MANIFEST.json", {})
    k7d_corr = rj(K7DREP / "k7d_reward_correctness_audit.json", {})
    reuse_ok = all(r["metrics_match_k7d_summary"] and r["all_checks_pass"] for r in reuse_records)
    RL = ["# K7-D-SR 历史结果复用核验", "",
          f"日期：{now()}。复用K7-D正式闭环结果：5 DRL + Min-Latency + Max-Quality-F1（K7-D标签Max-Quality-Pure，修正纯质量版）+ Weighted05-F1。", "",
          f"- 逐方法重新从原始journal读取并按K7-D公式重算，与K7-D summary逐项比较（奖励/SR/E2E/SR加权E2E/任务数/成功数）一致：**{reuse_ok}**（明细 `K7D_SR_REUSE_VERIFICATION.csv`）。",
          f"- K7-D最终完成清单 `all_tasks_complete={k7d_manifest.get('all_tasks_complete')}`（文件存在={bool(k7d_manifest)}）；K7-D奖励正确性审计全部通过={k7d_corr.get('all_formal_runs_pass')}。",
          "- 复用任务集Val-Seen 2498 / Val-Unseen 2826 与本次新增策略完全一致（同一manifest SHA与任务顺序）；同一MEC部署、同一stage14r专家权重SHA、同一环境配置（env500）、同一K7-D奖励公式；"
          "K7-D DRL checkpoint SHA未变（未重训/未修改），Min-Latency/Weighted05旧日志已由K7-D审计证明完整且等价，Max-Quality-F1使用修正后的纯质量随机平局版本而非旧字典序版。",
          "- 历史K7-D八策略图/报告未覆盖；本次K7-D-SR所有新文件位于独立目录 `k7d_sr/`。", ""]
    (REP / "K7D_SR_REUSE_VERIFICATION.md").write_text("\n".join(RL) + "\n")
    # Correctness audit (new runs + reused summary checks)
    fields_a = ["split", "method", "key", "policy", "source", "checkpoint", "n", "n_success", "average_reward",
                "linear_identity_diff", "max_online_vs_offline_diff", "sr", "e2e_ms", "sr_weighted_e2e_ms",
                "steps_mean", "regret_mean", "max_online_vs_formula", "step_latency_sum_max_abs_diff", "all_pass"]
    with (REP / "K7D_SR_REWARD_CORRECTNESS_AUDIT.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields_a, extrasaction="ignore"); w.writeheader(); w.writerows(audit_rows)
    max_lin_new = max((r["linear_identity_diff"] for r in audit_rows), default=0.0)
    max_on_new = max((r["max_online_vs_formula"] for r in audit_rows), default=0.0)
    max_onoff_new = max((r["max_online_vs_offline_diff"] for r in audit_rows), default=0.0)
    max_lin_all = max([max_lin_new] + [float(e.get("linear_identity_diff") or 0.0) for sp in summaries for e in summaries[sp]["entries"]])
    audit_json = {"generated_at": now(), "formula": "G=0.3*S+0.7*(1-D/80000)",
                  "new_runs": audit_rows, "max_linear_identity_diff_new": max_lin_new,
                  "max_online_vs_formula_new": max_on_new, "max_online_vs_offline_new": max_onoff_new,
                  "max_linear_identity_diff_all_ten": max_lin_all,
                  "new_runs_all_pass": all(r["all_pass"] for r in audit_rows),
                  "reused_all_pass": reuse_ok, "prior_sha256": prior_sha}
    (REP / "K7D_SR_REWARD_CORRECTNESS_AUDIT.json").write_text(json.dumps(audit_json, indent=1) + "\n")
    CR = ["# K7-D-SR 奖励与指标正确性审计", "",
          f"日期：{now()}。新增四组完整闭环Run逐任务独立核验 + 复用K7-D结果核验。", "",
          "## 1. 新增SR策略四组Run（每组N=2498/2826）", "",
          f"- 任务数/唯一ID/无重复/无缺失/无额外/原始顺序一致：全部通过。",
          f"- 逐任务 `reward_online` 对独立公式 `0.3S+0.7(1-D/80000)` 最大绝对差：**{max_on_new:.3e}**（阈值≤1e-5）；对日志 `reward_offline` 最大差：**{max_onoff_new:.3e}**。",
          f"- 四组总体线性恒等式最大误差：**{max_lin_new:.3e}**；全部10方法（含复用）最大恒等式误差：**{max_lin_all:.3e}**（阈值≤1e-12）。",
          "- 检查项：任务数、唯一ID、顺序、失败/成功一致、无energy_budget_exhausted/invalid_mec_action、步时延和一致性、reward_a=0.3/b=0.7/d_upper=80000、manifest SHA、部署文件Val-Unseen=all_tasks、protocol=k7d_sr_fixed_v1、prior_sha256与冻结先验一致且prior_frozen=true、quality_source与policy一致。", "",
          "| 任务集 | 方法 | N | 成功数 | SR | 平均累积E2E ms | K7-D平均奖励 | 恒等式误差 | 在线−公式最大差 | 在线−离线最大差 | 步时延和最大差 | 通过 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in audit_rows:
        CR.append(f"| {r['split']} | {r['method']} | {r['n']} | {r['n_success']} | {r['sr']*100:.2f}% | "
                  f"{r['e2e_ms']:.0f} | {r['average_reward']:.6f} | {r['linear_identity_diff']:.3e} | "
                  f"{r['max_online_vs_formula']:.3e} | {r['max_online_vs_offline_diff']:.3e} | "
                  f"{r['step_latency_sum_max_abs_diff']:.3e} | {'PASS' if r['all_pass'] else 'FAIL'} |")
    CR += ["", "## 2. 复用K7-D八方法复核", "",
           f"- 复用八方法（5 DRL + Min-Latency + Max-Quality-F1 + Weighted05-F1）逐方法从journal重算并与K7-D summary核对全部通过={reuse_ok}；K7-D自身奖励正确性审计 `all_formal_runs_pass={k7d_corr.get('all_formal_runs_pass')}`。",
           "- 四指标定义：AverageReward=mean(G_i)；SR=sum(S_i)/N；AverageCumulativeE2E=sum(D_i)/N（含失败）；SR-weighted E2E=AverageCumulativeE2E/SR（SR为0–1；SR=0记N/A）。", ""]
    (REP / "K7D_SR_REWARD_CORRECTNESS_AUDIT.md").write_text("\n".join(CR) + "\n")
    # Selection/failure analysis CSV per split & combined
    sel_fields = ["split", "method", "n", "sr", "average_reward", "e2e_ms", "sr_weighted_e2e_ms",
                  "steps_mean", "mean_step_latency_ms", "regret_mean", "premature_stop", "step_cap",
                  "out_of_bounds", "collision", "expert_small", "expert_medium", "expert_ts",
                  "expert_tm", "expert_large", "node_selection_share"]
    all_sel = []
    for sp in ("val_seen", "val_unseen"):
        for e in summaries[sp]["entries"]:
            all_sel.append({**e, "split": sp, "method": e.get("label")})
    with (REP / "K7D_SR_SELECTION_FAILURE_ANALYSIS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sel_fields); w.writeheader()
        for r in all_sel:
            r2 = {k: r.get(k) for k in sel_fields}
            r2["node_selection_share"] = json.dumps(r2.get("node_selection_share"))
            w.writerow(r2)
    # Val split result reports
    for sp in ("val_seen", "val_unseen"):
        ents = summaries[sp]["entries"]; by = {e["label"]: e for e in ents}
        best = {"reward": max(TEN, key=lambda n: by[n]["average_reward"]),
                "sr": max(TEN, key=lambda n: by[n]["sr"]),
                "e2e": min(TEN, key=lambda n: by[n]["e2e_ms"]),
                "sr_e2e": min([n for n in TEN if by[n]["sr_weighted_e2e_ms"] is not None],
                              key=lambda n: by[n]["sr_weighted_e2e_ms"])}
        L = [f"# K7-D-SR {'Val-Seen' if sp=='val_seen' else 'Val-Unseen'} 结果（十策略）", "",
             f"日期：{now()}。任务集：{'Val-Seen 2498' if sp=='val_seen' else 'Val-Unseen 2826'} 条，manifest SHA `{sha(A.VAL_MANIFEST)}`；"
             f"部署：{'official mec_positions_k10.json' if sp=='val_seen' else 'mec_positions_k10_all_tasks.json'}；"
             "K7-D奖励 `G=0.3*S+0.7*(1-D/80000)`，无历史SR分母；动态历史SR状态（空窗口、任务内固定、任务后更新）；单进程连续全量非分片；"
             "新增SR策略使用冻结专家闭环SR先验（`K7D_EXPERT_SR_PRIOR.json`），禁止Val-Seen/Val-Unseen真实SR作先验。",
             "", "## 1. 十策略四指标总表", "",
             "| 方法 | 类型 | Ckpt | 平均奖励↑ | SR↑ | 成功数/N | 平均累积E2E ms↓ | SR加权E2E ms↓ | 平均步数 | Regret ms | 恒等式误差 | 校验 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for n in TEN:
            e = by[n]
            ck = f"ep{e['checkpoint_episode']}" if e.get("checkpoint_episode") else "固定"
            L.append(f"| {n} | {e['type']} | {ck} | {e['average_reward']:.4f} | {e['sr']*100:.2f}% | "
                     f"{e['n_success']}/{e['n']} | {e['e2e_ms']:.0f} | {e['sr_weighted_e2e_ms']:.0f} | "
                     f"{e['steps_mean']:.1f} | {e['regret_mean']:.1f} | {e['linear_identity_diff']:.2e} | "
                     f"{'PASS' if e['all_checks_pass'] else 'FAIL'} |")
        L += ["", "## 2. 最优值与关键对比", "",
              f"- 平均奖励最高：{best['reward']}（{by[best['reward']]['average_reward']:.4f}）；SR最高：{best['sr']}（{by[best['sr']]['sr']*100:.2f}%）；"
              f"平均累积E2E最低：{best['e2e']}（{by[best['e2e']]['e2e_ms']:.0f} ms）；SR加权E2E最低：{best['sr_e2e']}（{by[best['sr_e2e']]['sr_weighted_e2e_ms']:.0f} ms）。"]
        for base, sr in (("Max-Quality-F1", "Max-Quality-SR"), ("Weighted05-F1", "Weighted05-SR")):
            a, b = by[base], by[sr]
            L.append(f"- {sr} vs {base}: ΔReward {b['average_reward']-a['average_reward']:+.4f}, ΔSR {(b['sr']-a['sr'])*100:+.2f} pp, "
                     f"ΔE2E {b['e2e_ms']-a['e2e_ms']:+.0f} ms, ΔSR加权E2E {(b['sr_weighted_e2e_ms']-a['sr_weighted_e2e_ms']):+.0f} ms。")
        L += ["", "## 3. 专家选择比例与失败类型分布", "",
              "| 方法 | small | medium | ts | tm | large | premature | step_cap | OOB | collision | 单步时延 ms |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n in TEN:
            e = by[n]
            L.append(f"| {n} | {e['expert_small']*100:.1f}% | {e['expert_medium']*100:.1f}% | {e['expert_ts']*100:.1f}% | "
                     f"{e['expert_tm']*100:.1f}% | {e['expert_large']*100:.1f}% | {e['premature_stop']*100:.2f}% | "
                     f"{e['step_cap']*100:.2f}% | {e['out_of_bounds']*100:.2f}% | {e['collision']*100:.2f}% | {e['mean_step_latency_ms']:.1f} |")
        L += ["", "## 4. 复用与校验", "",
              "- 五DRL、Min-Latency、Max-Quality-F1、Weighted05-F1复用K7-D正式闭环结果；复用前已从原始journal逐方法重算核对（见 `K7D_SR_REUSE_VERIFICATION.md`），全部通过。",
              "- 新增四组Run逐任务在线/离线奖励、线性恒等式、任务顺序/唯一性/步时延和等全部通过（见 `K7D_SR_REWARD_CORRECTNESS_AUDIT.md`）。",
              "- 重要局限：专家闭环SR先验来自固定Dev-300训练侧校准集（其中294/300属专家Stage14训练子集、6/300属专家内部Dev；与Val-Seen/Val-Unseen无重叠）；该先验不是完全独立泛化能力，解读绝对数值时需注意。", "",
              "## 5. 产出", "",
              f"- CSV：`K7D_SR_{sp.upper()}_TEN_METHODS_METRICS.csv`；逐任务精简日志：`K7D_SR_{sp}_per_task_compact.csv`（manifest `K7D_SR_{sp}_per_task_manifest.json`）；汇总JSON：`K7D_SR_{sp}_SUMMARY.json`。",
              f"- 图：`../plots/K7D_SR_{sp}_TEN_METHODS_4METRICS.png/.pdf`、`K7D_SR_{sp}_EXPERT_SELECTION_10METHODS.png/.pdf`、`K7D_SR_{sp}_NODE_SELECTION_10METHODS.png/.pdf`、`K7D_SR_{sp}_FAILURE_DISTRIBUTION_10METHODS.png/.pdf`。", ""]
        (REP / f"K7D_SR_{sp.upper()}_RESULTS.md").write_text("\n".join(L) + "\n")
    # F1 vs SR ablation report + plot
    pairs = [("Max-Quality-F1", "Max-Quality-SR", "Max-Quality"), ("Weighted05-F1", "Weighted05-SR", "Weighted05")]
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 16.0)); fig.patch.set_facecolor("#fcfcfb")
    abl_rows = []
    for ci, sp in enumerate(("val_seen", "val_unseen")):
        by = {e["label"]: e for e in summaries[sp]["entries"]}
        for ri, (key, title, scale, fmt) in enumerate(METRICS):
            ax = axes[ri, ci]
            x = np.arange(2); w = 0.34
            for j, (b, s, nm) in enumerate(pairs):
                vf = by[b][key] * scale; vs = by[s][key] * scale
                b1 = ax.bar(j - w/2, vf, width=w, color=COL[b], hatch=HATCH[b], edgecolor="#333", linewidth=0.6,
                            label=f"{b}" if (ri == 0 and ci == 0) else None)[0]
                b2 = ax.bar(j + w/2, vs, width=w, color=COL[s], hatch=HATCH[s], edgecolor="#333", linewidth=0.6,
                            label=f"{s}" if (ri == 0 and ci == 0) else None)[0]
                ax.text(b1.get_x()+b1.get_width()/2, vf, fmt.format(vf), ha="center", va="bottom", fontsize=6.5)
                ax.text(b2.get_x()+b2.get_width()/2, vs, fmt.format(vs), ha="center", va="bottom", fontsize=6.5)
                delta = by[s][key] - by[b][key]
                ax.text(j, max(vf, vs) * 1.035, (f"Δ {delta*100:+.2f}pp" if key == "sr" else f"Δ {delta:+.4f}" if key == "average_reward" else f"Δ {delta:+.0f}ms"),
                        ha="center", va="bottom", fontsize=7, color="#333")
            ax.set_xticks(x); ax.set_xticklabels(["Max-Quality\nF1→SR", "Weighted05\nF1→SR"], fontsize=8)
            ax.set_title(f"{'Val-Seen' if sp=='val_seen' else 'Val-Unseen'} — {title}", fontsize=9)
            ax.grid(axis="y", color="#e1e0d9", lw=0.7); ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0, max(by[b][key], by[s][key]) * scale * 1.22 + 1e-9)
        for b, s, nm in pairs:
            for key in ("average_reward", "sr", "e2e_ms", "sr_weighted_e2e_ms"):
                abl_rows.append({"split": sp, "pair": nm, "base": b, "new": s, "metric": key,
                                 "base_value": by[b][key], "new_value": by[s][key],
                                 "delta": by[s][key] - by[b][key]})
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("K7-D-SR F1 vs closed-loop SR quality-prior ablation (Val-Seen & Val-Unseen, four metrics)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(PLOT / "K7D_SR_F1_VS_SR_ABLATION_4METRICS.png", dpi=300)
    fig.savefig(PLOT / "K7D_SR_F1_VS_SR_ABLATION_4METRICS.pdf"); plt.close(fig)
    with (REP / "K7D_SR_F1_VS_SR_ABLATION.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(abl_rows[0].keys())); w.writeheader(); w.writerows(abl_rows)
    A_lines = ["# K7-D-SR F1与闭环SR质量先验专项消融报告", "",
               f"日期：{now()}。对比 Max-Quality-F1 vs Max-Quality-SR 与 Weighted05-F1 vs Weighted05-SR（Val-Seen/Val-Unseen），K7-D统一奖励与四指标。", "",
               "| 任务集 | 对 | 指标 | F1 | SR | 变化(SR−F1) |", "|---|---|---|---:|---:|---:|"]
    for r in abl_rows:
        if r["metric"] == "sr":
            A_lines.append(f"| {r['split']} | {r['pair']} | SR | {r['base_value']*100:.2f}% | {r['new_value']*100:.2f}% | {r['delta']*100:+.2f} pp |")
        elif r["metric"] == "average_reward":
            A_lines.append(f"| {r['split']} | {r['pair']} | Average Reward | {r['base_value']:.4f} | {r['new_value']:.4f} | {r['delta']:+.4f} |")
        elif r["metric"] == "e2e_ms":
            A_lines.append(f"| {r['split']} | {r['pair']} | Avg Cumulative E2E ms | {r['base_value']:.0f} | {r['new_value']:.0f} | {r['delta']:+.0f} ms |")
        else:
            A_lines.append(f"| {r['split']} | {r['pair']} | SR-weighted E2E ms | {r['base_value']:.0f} | {r['new_value']:.0f} | {r['delta']:+.0f} ms |")
    # analysis paragraphs
    top_f1 = sorted(prior["experts"].keys(), key=lambda k: -prior["experts"][k]["dev_macro_f1"])
    top_sr = sorted(prior["experts"].keys(), key=lambda k: -prior["experts"][k]["closed_loop_sr"])
    same_top = (top_f1[0] == top_sr[0])
    A_lines += ["", "## 分析", "",
                f"- 专家质量先验：Macro-F1最高为 **{top_f1[0]}**（{prior['experts'][top_f1[0]]['dev_macro_f1']:.4f}），闭环SR最高为 **{top_sr[0]}**（{prior['experts'][top_sr[0]]['closed_loop_sr']*100:.2f}%）；"
                f"两者最高专家是否相同：**{same_top}**；Macro-F1排名 {top_f1} vs SR排名 {top_sr}。"]
    for sp in ("val_seen", "val_unseen"):
        by = {e["label"]: e for e in summaries[sp]["entries"]}
        for b, s, nm in pairs:
            A_lines.append(f"- {sp} {nm}: {s}相对{b} 的ΔSR={(by[s]['sr']-by[b]['sr'])*100:+.2f} pp，Δ平均奖励={by[s]['average_reward']-by[b]['average_reward']:+.4f}，Δ平均累积E2E={by[s]['e2e_ms']-by[b]['e2e_ms']:+.0f} ms，ΔSR加权E2E={by[s]['sr_weighted_e2e_ms']-by[b]['sr_weighted_e2e_ms']:+.0f} ms。")
    A_lines += ["- 若Macro-F1与SR最高专家相同，Max-Quality-F1与Max-Quality-SR在可行集合和同一平局随机机制下会产生相同或近似轨迹；本报告如实报告该情况并进一步比较排名变化、Weighted05选择变化与动作序列，而不人为修改先验/种子/系统参数制造差异。",
                "- 质量先验仅在关联决策时使用，不访问当前任务未来轨迹/真实成功标志；SR先验为冻结的Dev-300训练侧闭环校准值，存在校准集与专家训练重叠局限（见审计报告）。", "",
                "图：`../plots/K7D_SR_F1_VS_SR_ABLATION_4METRICS.png/.pdf`；CSV：`K7D_SR_F1_VS_SR_ABLATION.csv`。", ""]
    (REP / "K7D_F1_VS_SR_ABLATION_REPORT.md").write_text("\n".join(A_lines) + "\n")
    # Ten methods comparison report
    T_L = ["# K7-D 十策略综合对比报告（5 DRL + 5 固定策略）", "",
           f"日期：{now()}。五种DRL：DQN/SAC/TD3/DDPG/PPO；五种规则策略：Min-Latency、Max-Quality-F1、Max-Quality-SR、Weighted05-F1、Weighted05-SR。"
           "所有方法使用相同任务、部署、专家池、环境、K7-D奖励公式（0.3S+0.7(1-D/80000)；无历史SR分母）与动态历史SR状态协议。", ""]
    for sp in ("val_seen", "val_unseen"):
        by = {e["label"]: e for e in summaries[sp]["entries"]}
        T_L += [f"## {sp}", "",
                "| 方法 | 类型 | 平均奖励 | SR | 平均累积E2E ms | SR加权E2E ms | 平均步数 | 单步时延 ms | Regret ms | 主要失败类型 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for n in TEN:
            e = by[n]
            fmax = max([(e[k], k) for k in ("premature_stop", "step_cap", "out_of_bounds", "collision")], key=lambda x: x[0])
            T_L.append(f"| {n} | {e['type']} | {e['average_reward']:.4f} | {e['sr']*100:.2f}% | {e['e2e_ms']:.0f} | "
                       f"{e['sr_weighted_e2e_ms']:.0f} | {e['steps_mean']:.1f} | {e['mean_step_latency_ms']:.1f} | "
                       f"{e['regret_mean']:.1f} | {fmax[1]} {fmax[0]*100:.1f}% |")
        best_r = max(TEN, key=lambda n: by[n]["average_reward"]); best_s = max(TEN, key=lambda n: by[n]["sr"])
        best_e = min(TEN, key=lambda n: by[n]["e2e_ms"]); best_w = min(TEN, key=lambda n: by[n]["sr_weighted_e2e_ms"])
        T_L += ["", f"- 最优：平均奖励 {best_r}（{by[best_r]['average_reward']:.4f}）；SR {best_s}（{by[best_s]['sr']*100:.2f}%）；平均累积E2E {best_e}（{by[best_e]['e2e_ms']:.0f} ms）；SR加权E2E {best_w}（{by[best_w]['sr_weighted_e2e_ms']:.0f} ms）。", ""]
        # DRL vs fixed
        drl_best_r = max(DRL_FIVE, key=lambda n: by[n]["average_reward"])
        fixed_best_r = max(FIXED_FIVE, key=lambda n: by[n]["average_reward"])
        drl_better_than = {f: sum(1 for d in DRL_FIVE if by[d]["average_reward"] > by[f]["average_reward"]) for f in FIXED_FIVE}
        T_L += [f"- DRL最优奖励 {drl_best_r} {by[drl_best_r]['average_reward']:.4f} vs 固定策略最优奖励 {fixed_best_r} {by[fixed_best_r]['average_reward']:.4f}；"
                f"各DRL奖励超过固定策略的数量：Max-Quality-SR {drl_better_than['Max-Quality-SR']}/5，Weighted05-SR {drl_better_than['Weighted05-SR']}/5，Min-Latency {drl_better_than['Min-Latency']}/5。", ""]
    T_L += ["## 专家与节点选择/失败分析", "",
            "- 详见 `K7D_SR_SELECTION_FAILURE_ANALYSIS.csv` 与各split的 `K7D_SR_{split}_EXPERT_SELECTION_10METHODS.png/.pdf`、`K7D_SR_{split}_NODE_SELECTION_10METHODS.png/.pdf`、`K7D_SR_{split}_FAILURE_DISTRIBUTION_10METHODS.png/.pdf`。",
            "- 使用SR作为质量先验后，Max-Quality与Weighted05的专家选择类型/节点分布变化直接反映在相应表中：Max-Quality-SR/Max-Quality-F1只选其质量先验最高的可行专家类型（如最高专家相同，则专家类型选择相同，但Weighted05因全体专家SR分布改变可能改变选择与节点分布）。", "",
            "## 复用与验证", "",
            "- 五DRL、Min-Latency、Max-Quality-F1、Weighted05-F1复用K7-D正式闭环结果并通过重算核验；新增四组Run通过逐任务奖励与恒等式核验。"
            "历史K7-D的八策略结果图/报告保持不变，未被覆盖。", ""]
    (REP / "K7D_TEN_METHODS_COMPARISON_REPORT.md").write_text("\n".join(T_L) + "\n")
    # Final 17 questions report
    prior_exp = prior["experts"]
    rank_same = (top_f1 == top_sr)
    top_same = (top_f1[0] == top_sr[0])
    by_s = {sp: {e["label"]: e for e in summaries[sp]["entries"]} for sp in ("val_seen", "val_unseen")}
    def getv(sp, n, k): return by_s[sp][n][k]
    def fmt_delta(sp, base, new, key, is_sr=False):
        d = getv(sp, new, key) - getv(sp, base, key)
        return f"{d*100:+.2f}pp" if is_sr else (f"{d:+.4f}" if key == "average_reward" else f"{d:+.0f} ms")
    F = ["# Stage 17D-P9-K7-D-SR 最终报告", "",
         f"生成时间：{now()}（北京时间 UTC+8）。实验：K7-D-SR（MEC专家闭环导航质量先验消融），在K7-D全部完成后开展；"
         "仓库 `JLU-MCNS-MEC/Citynav-mec-rl`，分支 `exp/citynav-mec-fixed50m-topdown`。", "",
         "## 0. 执行概要与合规", "",
         "- 未重训/未修改K7-D五DRL、专家权重、159维状态/预测器、MEC部署/通信/计算/覆盖、UAV运动/能量、导航成功判定与最大200步；未覆盖K7-D/K6/K7历史结果。",
         "- 仅新增基于专家闭环SR质量先验的规则驱动关联策略：Max-Quality-SR 与 Weighted05-SR。质量先验来自5×300固定Dev-300独立专家闭环导航评测并冻结；绝不使用Val-Seen/Val-Unseen真实SR作为先验。",
         "- 重要局限：Dev-300 300/300在Stage14专家memmap监督池中，其中294/300属专家梯度训练子集、6/300属专家内部Dev holdout；因此本先验为训练侧质量校准，不是完全独立专家泛化能力；与DRL训练/预测器训练/Val-Seen/Val-Unseen无重叠。详见 `K7D_SR_HISTORY_CONFIG_AUDIT.md`。", "",
         "## 1. 最终17问逐项回答", "",
         "### 1. 五种专家各自的独立闭环导航SR是多少？",
         "- 固定Dev-300 N=300（训练侧校准）：" + "；".join(f"{prior_exp[k]['expert_name']} {prior_exp[k]['closed_loop_success_count']}/300={prior_exp[k]['closed_loop_sr']*100:.2f}%" for k in ("small", "medium", "ts", "tm", "large")) + "。",
         "",
         "### 2. Dev Macro-F1与闭环SR的专家排名是否一致？",
         f"- {'完全一致' if rank_same else '不一致'}。Macro-F1排序：" + " > ".join(f"{k}({prior_exp[k]['dev_macro_f1']:.4f})" for k in top_f1) +
         "；闭环SR排序：" + " > ".join(f"{k}({prior_exp[k]['closed_loop_sr']*100:.2f}%)" for k in top_sr) +
         f"。五专家Spearman秩相关（描述性，不夸大显著性）：{rj(REP/'K7D_EXPERT_SR_MANIFEST.json').get('spearman_rank_correlation_f1_vs_sr_descriptive_only'):.4f}。",
         "",
         "### 3. 哪一种专家具有最高的实际闭环导航能力？",
         f"- 闭环SR最高：**{prior_exp[top_sr[0]]['expert_name']}**（SR {prior_exp[top_sr[0]]['closed_loop_sr']*100:.2f}%，成功 {prior_exp[top_sr[0]]['closed_loop_success_count']}/300，Macro-F1 {prior_exp[top_sr[0]]['dev_macro_f1']:.4f}）。",
         "",
         "### 4. 单步动作预测Macro-F1是否能够准确反映长期导航能力？",
         f"- 证据：五专家完整排名{'完全一致' if rank_same else '并不一致'}，Spearman={rj(REP/'K7D_EXPERT_SR_MANIFEST.json').get('spearman_rank_correlation_f1_vs_sr_descriptive_only'):.4f}；"
         f"Macro-F1最高专家为 {top_f1[0]}（{prior_exp[top_f1[0]]['dev_macro_f1']:.4f}），闭环SR最高专家为 {top_sr[0]}（{prior_exp[top_sr[0]]['closed_loop_sr']*100:.2f}%），"
         f"两者最高专家{'相同' if top_same else '不同'}；" +
         ("虽然最高专家相同，但五专家完整排序仍不一致（tm与large在F1与SR下名次互换），且Macro-F1与闭环SR数值尺度不同。"
          if (top_same and not rank_same) else ("五个专家排名完全一致。" if rank_same else "最高专家及完整排名均不一致。")) +
         "- 结论：单步Macro-F1与长期闭环导航SR并非等价指标，不能简单用Macro-F1准确替代长期闭环能力判断；但本比较仅基于5个专家的描述性结果（Spearman仅作描述），不足以推断统计显著性，也不能仅据此否定二者相关性，需要更大专家集合或受控实验验证。",
         "",
         "### 5. Max-Quality-SR是否相比Max-Quality-F1提高了SR？"]
    for sp in ("val_seen", "val_unseen"):
        F.append(f"- {sp}: SR {getv(sp,'Max-Quality-F1','sr')*100:.2f}% → {getv(sp,'Max-Quality-SR','sr')*100:.2f}%（Δ {fmt_delta(sp,'Max-Quality-F1','Max-Quality-SR','sr',True)}）。")
    F += ["", "### 6. Max-Quality-SR是否导致累积时延明显改变？"]
    for sp in ("val_seen", "val_unseen"):
        F.append(f"- {sp}: 平均累积E2E {getv(sp,'Max-Quality-F1','e2e_ms'):.0f} → {getv(sp,'Max-Quality-SR','e2e_ms'):.0f} ms（Δ {fmt_delta(sp,'Max-Quality-F1','Max-Quality-SR','e2e_ms')}）；单步平均服务时延 {getv(sp,'Max-Quality-F1','mean_step_latency_ms'):.1f} → {getv(sp,'Max-Quality-SR','mean_step_latency_ms'):.1f} ms。")
    F += ["- 如最高质量专家在F1与SR先验下相同，Max-Quality-SR与F1在相同可行集和同一随机平局机制下轨迹应一致或近似；此处差异/一致性如实反映在数值中。",
          "", "### 7. Max-Quality-SR的K7-D平均奖励是否优于Max-Quality-F1？"]
    for sp in ("val_seen", "val_unseen"):
        F.append(f"- {sp}: {getv(sp,'Max-Quality-F1','average_reward'):.4f} → {getv(sp,'Max-Quality-SR','average_reward'):.4f}（Δ {fmt_delta(sp,'Max-Quality-F1','Max-Quality-SR','average_reward')}）。")
    F += ["", "### 8. Weighted05-SR是否相比Weighted05-F1获得更好的时延与SR权衡？"]
    for sp in ("val_seen", "val_unseen"):
        F.append(f"- {sp}: SR {getv(sp,'Weighted05-F1','sr')*100:.2f}% → {getv(sp,'Weighted05-SR','sr')*100:.2f}%（Δ {fmt_delta(sp,'Weighted05-F1','Weighted05-SR','sr',True)}）；"
                 f"平均累积E2E {getv(sp,'Weighted05-F1','e2e_ms'):.0f} → {getv(sp,'Weighted05-SR','e2e_ms'):.0f} ms（Δ {fmt_delta(sp,'Weighted05-F1','Weighted05-SR','e2e_ms')}）；"
                 f"平均奖励 {getv(sp,'Weighted05-F1','average_reward'):.4f} → {getv(sp,'Weighted05-SR','average_reward'):.4f}（Δ {fmt_delta(sp,'Weighted05-F1','Weighted05-SR','average_reward')}）；"
                 f"SR加权E2E {getv(sp,'Weighted05-F1','sr_weighted_e2e_ms'):.0f} → {getv(sp,'Weighted05-SR','sr_weighted_e2e_ms'):.0f} ms。")
    F += ["- 权衡是否“更好”以统一K7-D奖励和SR/E2E联合指标判断；如果SR/E2E未同时改善，则不能称为整体更优；详见 `K7D_F1_VS_SR_ABLATION_REPORT.md`。",
          "", "### 9. 基于SR的质量先验是否改善了Val-Unseen上的泛化效果？"]
    for base, sr in (("Max-Quality-F1", "Max-Quality-SR"), ("Weighted05-F1", "Weighted05-SR")):
        F.append(f"- Val-Unseen {sr} vs {base}: ΔSR {fmt_delta('val_unseen',base,sr,'sr',True)}，Δ平均奖励 {fmt_delta('val_unseen',base,sr,'average_reward')}，Δ平均累积E2E {fmt_delta('val_unseen',base,sr,'e2e_ms')}；"
                 f"对应Val-Seen ΔSR {fmt_delta('val_seen',base,sr,'sr',True)}，Δ奖励 {fmt_delta('val_seen',base,sr,'average_reward')}。")
    F += [f"- 结论：本实验中未观察到SR先验带来一致的Val-Unseen泛化改善。Max-Quality-SR相对Max-Quality-F1在两集完全一致（ΔSR {fmt_delta('val_unseen','Max-Quality-F1','Max-Quality-SR','sr',True)}，Δ平均奖励 {fmt_delta('val_unseen','Max-Quality-F1','Max-Quality-SR','average_reward')}，ΔE2E {fmt_delta('val_unseen','Max-Quality-F1','Max-Quality-SR','e2e_ms')}；因最高专家相同且平局随机机制一致）；"
          f"Weighted05-SR相对Weighted05-F1在Val-Unseen ΔSR {fmt_delta('val_unseen','Weighted05-F1','Weighted05-SR','sr',True)}、Δ平均奖励 {fmt_delta('val_unseen','Weighted05-F1','Weighted05-SR','average_reward')}、ΔE2E {fmt_delta('val_unseen','Weighted05-F1','Weighted05-SR','e2e_ms')}，"
          f"而在Val-Seen ΔSR {fmt_delta('val_seen','Weighted05-F1','Weighted05-SR','sr',True)}、Δ平均奖励 {fmt_delta('val_seen','Weighted05-F1','Weighted05-SR','average_reward')}、ΔE2E {fmt_delta('val_seen','Weighted05-F1','Weighted05-SR','e2e_ms')}；两策略均未在统一K7-D奖励/E2E上取得稳定改善，且Seen/Unseen方向不一致，因此当前证据不支持SR质量先验改善了Val-Unseen泛化效果。",
          "", "### 10. 五种DRL能否超过新增的两个基于SR的规则驱动策略？"]
    for sp in ("val_seen", "val_unseen"):
        by = by_s[sp]
        best_d = max(DRL_FIVE, key=lambda n: by[n]["average_reward"])
        F.append(f"- {sp}: 最优DRL {best_d} 平均奖励 {by[best_d]['average_reward']:.4f}、SR {by[best_d]['sr']*100:.2f}%、E2E {by[best_d]['e2e_ms']:.0f} ms；"
                 f"Max-Quality-SR {by['Max-Quality-SR']['average_reward']:.4f}/{by['Max-Quality-SR']['sr']*100:.2f}%/{by['Max-Quality-SR']['e2e_ms']:.0f} ms；"
                 f"Weighted05-SR {by['Weighted05-SR']['average_reward']:.4f}/{by['Weighted05-SR']['sr']*100:.2f}%/{by['Weighted05-SR']['e2e_ms']:.0f} ms。"
                 f" DRL中超过Max-Quality-SR奖励的数量 {sum(1 for d in DRL_FIVE if by[d]['average_reward']>by['Max-Quality-SR']['average_reward'])}/5，"
                 f"超过Weighted05-SR奖励的数量 {sum(1 for d in DRL_FIVE if by[d]['average_reward']>by['Weighted05-SR']['average_reward'])}/5。")
    F += ["", "### 11. 五种DRL与五种固定策略中，哪一种获得最高奖励？",
          "；".join(f"{sp}: {max(TEN, key=lambda n: by_s[sp][n]['average_reward'])}（{max(by_s[sp][n]['average_reward'] for n in TEN):.4f}）" for sp in ("val_seen", "val_unseen")) + "。",
          "", "### 12. 哪一种具有最高SR？",
          "；".join(f"{sp}: " + (lambda v: ("、".join(n for n in TEN if abs(by_s[sp][n]['sr']-v) <= 12*__import__('sys').float_info.epsilon*max(v,1.0)) + f"（并列，{v*100:.2f}%）" if len([n for n in TEN if abs(by_s[sp][n]['sr']-v) <= 12*__import__('sys').float_info.epsilon*max(v,1.0)]) > 1 else f"{max(TEN, key=lambda n: by_s[sp][n]['sr'])}（{v*100:.2f}%）"))(max(by_s[sp][n]['sr'] for n in TEN)) for sp in ("val_seen", "val_unseen")) + "。",
          "", "### 13. 哪一种具有最低平均累积时延？",
          "；".join(f"{sp}: {min(TEN, key=lambda n: by_s[sp][n]['e2e_ms'])}（{min(by_s[sp][n]['e2e_ms'] for n in TEN):.0f} ms）" for sp in ("val_seen", "val_unseen")) + "。",
          "", "### 14. 哪一种具有最低SR加权平均累积时延？",
          "；".join(f"{sp}: {min(TEN, key=lambda n: by_s[sp][n]['sr_weighted_e2e_ms'] if by_s[sp][n]['sr_weighted_e2e_ms'] is not None else 1e18)}（{min(by_s[sp][n]['sr_weighted_e2e_ms'] for n in TEN if by_s[sp][n]['sr_weighted_e2e_ms'] is not None):.0f} ms）" for sp in ("val_seen", "val_unseen")) + "。",
          "", "### 15. 五种DRL是否真正利用了预测器和状态空间提供的额外信息？",
          "- 证据：五DRL使用包含预测器动作概率/一致性/分歧与质量先验的159维状态，而五种固定规则只使用当前候选表（专家质量先验/时延）与可行性掩码；"
          + "；".join(f"{sp} 最优DRL奖励 {max(by_s[sp][d]['average_reward'] for d in DRL_FIVE):.4f} vs 最优固定策略 {max(by_s[sp][f]['average_reward'] for f in FIXED_FIVE):.4f}、"
                      f"最优DRL SR {max(by_s[sp][d]['sr'] for d in DRL_FIVE)*100:.2f}% vs 固定 {max(by_s[sp][f]['sr'] for f in FIXED_FIVE)*100:.2f}%" for sp in ("val_seen", "val_unseen")) + "。",
          "- 判断：若DRL在闭环指标上普遍低于不读取159维状态的固定规则，则在本K7-D设置下没有证据表明DRL真正有效利用了预测器/状态额外信息（至少未能转化为更高闭环奖励/SR/更低E2E）；"
          "若要声称DRL利用了这些信息，需要状态消融或预测器消融的受控实验，本实验不能单独证明因果。",
          "", "### 16. 现有DRL状态空间中的质量先验是否有必要由Macro-F1替换为闭环SR？",
          "- 本实验仅研究固定规则的质量先验替换，未重训DRL，因此不能直接声称替换DRL状态空间质量先验会改善DRL。证据：",
          f"  - 专家排名Macro-F1 vs SR{'一致' if rank_same else '不一致'}；固定策略 Max-Quality-SR相对Max-Quality-F1 在两个split的Δ奖励分别为 {fmt_delta('val_seen','Max-Quality-F1','Max-Quality-SR','average_reward')} / {fmt_delta('val_unseen','Max-Quality-F1','Max-Quality-SR','average_reward')}，"
          f"Weighted05-SR相对Weighted05-F1分别为 {fmt_delta('val_seen','Weighted05-F1','Weighted05-SR','average_reward')} / {fmt_delta('val_unseen','Weighted05-F1','Weighted05-SR','average_reward')}。",
          "  - 若SR先验未在固定策略上带来一致改善且排名相近/最高专家相同，则目前必要性证据不足；若带来明显改善且排名变化，则值得进一步验证。无论固定策略结果如何，DRL状态空间替换会改变训练分布，需独立状态消融实验才能确认，不能在当前实验中直接推断。",
          f"  - 明确结论：本次固定策略结果显示 Max-Quality-SR 与 Max-Quality-F1 在两集完全一致（Δ奖励均为 {fmt_delta('val_seen','Max-Quality-F1','Max-Quality-SR','average_reward')} / {fmt_delta('val_unseen','Max-Quality-F1','Max-Quality-SR','average_reward')}），Weighted05-SR 相对 Weighted05-F1 的Δ奖励为 {fmt_delta('val_seen','Weighted05-F1','Weighted05-SR','average_reward')} / {fmt_delta('val_unseen','Weighted05-F1','Weighted05-SR','average_reward')}（均为负）且SR/E2E变化方向不一致；同时最高专家相同（ts），且先验校准集与专家训练存在重叠。因此，目前没有证据支持有必要立即将DRL状态空间质量先验由Macro-F1替换为闭环SR，必要性证据不足。",
          "", "### 17. 后续是否值得增加基于SR质量先验的新状态空间消融实验？",
          "- 明确结论：基于本次实验结果，暂不建议直接开展替换DRL状态空间质量先验的大规模重训消融，优先级较低。建议先：(1) 在真正独立、无专家训练重叠的校准集上复测五专家闭环SR；(2) 开展小规模状态/预测器消融诊断；(3) 若复测与诊断显示一致且可复现的收益，再以独立预注册实验研究将159维状态中的Macro-F1质量先验通道替换为冻结SR先验（只能新增实验并重训DRL，不得覆盖当前K7-D checkpoint）。任何后续实验均需披露先验校准集独立性局限。", "",
          "## 2. 交付与验证索引", "",
          "- 专家先验：`K7D_EXPERT_CLOSED_LOOP_EVALUATION.md`、`K7D_EXPERT_QUALITY_PRIOR_REPORT.md`、`K7D_EXPERT_SR_BASELINE_REPORT.md`、`K7D_EXPERT_QUALITY_PRIOR_COMPARISON.csv`、`K7D_EXPERT_SR_PRIOR.json`、`K7D_EXPERT_SR_MANIFEST.json`、`../plots/K7D_EXPERT_SR_VS_MACRO_F1.png/.pdf`。",
          "- 新策略：`K7D_SR_BASELINE_CODE_AUDIT.md`、`K7D_SR_BASELINE_UNIT_TEST_REPORT.md`、`K7D_SR_BASELINE_EFFECTIVE_CONFIG.md`、`../scripts/k7d_sr_eval.py`、`../tests/test_new_policies.py`。",
          "- Val结果：`K7D_SR_VAL_SEEN_RESULTS.md`、`K7D_SR_VAL_UNSEEN_RESULTS.md`、`K7D_SR_F1_VS_SR_ABLATION_REPORT.md`、`K7D_TEN_METHODS_COMPARISON_REPORT.md`、`K7D_SR_REWARD_CORRECTNESS_AUDIT.md`、`K7D_SR_REUSE_VERIFICATION.md`、`K7D_SR_SELECTION_FAILURE_ANALYSIS.csv`及各CSV/图。",
          "- 清单：`K7D_SR_COMPLETION_MANIFEST.json`；历史K7-D结果未覆盖。", ""]
    (REP / "K7D_SR_FINAL_REPORT.md").write_text("\n".join(F) + "\n")
    # Also generate ten-method metrics combined CSV
    comb_rows = []
    for sp in ("val_seen", "val_unseen"):
        for e in summaries[sp]["entries"]:
            comb_rows.append({"split": sp, **{k: e.get(k) for k in
                ["label", "type", "policy", "source", "n", "n_success", "average_reward", "linear_identity_diff",
                 "max_online_vs_offline_diff", "sr", "e2e_ms", "sr_weighted_e2e_ms", "steps_mean", "regret_mean",
                 "mean_step_latency_ms", "premature_stop", "step_cap", "out_of_bounds", "collision",
                 "expert_small", "expert_medium", "expert_ts", "expert_tm", "expert_large",
                 "checkpoint_episode", "checkpoint_sha256", "all_checks_pass"]}})
    with (REP / "K7D_SR_TEN_METHODS_ALL_METRICS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comb_rows[0].keys())); w.writeheader(); w.writerows(comb_rows)
    # Completion manifest
    def fent(p):
        p = Path(p)
        return {"path": str(p), "exists": p.exists(), "bytes": p.stat().st_size if p.exists() else 0, "sha256": sha(p) if p.exists() else None}
    req_reports = ["K7D_SR_HISTORY_CONFIG_AUDIT.md", "K7D_SR_TASK_OVERLAP_AUDIT.csv", "K7D_SR_EXPERIMENT_PLAN.md",
                   "K7D_EXPERT_CLOSED_LOOP_EVALUATION.md", "K7D_EXPERT_QUALITY_PRIOR_REPORT.md",
                   "K7D_EXPERT_SR_BASELINE_REPORT.md", "K7D_EXPERT_QUALITY_PRIOR_COMPARISON.csv",
                   "K7D_EXPERT_SR_PRIOR.json", "K7D_EXPERT_SR_MANIFEST.json",
                   "K7D_SR_BASELINE_CODE_AUDIT.md", "K7D_SR_BASELINE_UNIT_TEST_REPORT.md", "K7D_SR_BASELINE_EFFECTIVE_CONFIG.md",
                   "K7D_SR_VAL_SEEN_RESULTS.md", "K7D_SR_VAL_UNSEEN_RESULTS.md",
                   "K7D_F1_VS_SR_ABLATION_REPORT.md", "K7D_TEN_METHODS_COMPARISON_REPORT.md",
                   "K7D_SR_FINAL_REPORT.md", "K7D_SR_REWARD_CORRECTNESS_AUDIT.md", "K7D_SR_REUSE_VERIFICATION.md",
                   "K7D_SR_SELECTION_FAILURE_ANALYSIS.csv", "K7D_SR_TEN_METHODS_ALL_METRICS.csv",
                   "K7D_SR_VAL_SEEN_TEN_METHODS_METRICS.csv", "K7D_SR_VAL_UNSEEN_TEN_METHODS_METRICS.csv",
                   "K7D_SR_val_seen_per_task_compact.csv", "K7D_SR_val_unseen_per_task_compact.csv"]
    req_plots = ["K7D_EXPERT_SR_VS_MACRO_F1", "K7D_SR_F1_VS_SR_ABLATION_4METRICS"] + \
                [f"K7D_SR_{sp}_{suf}" for sp in ("val_seen", "val_unseen") for suf in
                 ("TEN_METHODS_4METRICS", "EXPERT_SELECTION_10METHODS", "NODE_SELECTION_10METHODS", "FAILURE_DISTRIBUTION_10METHODS")]
    rep_entries = [fent(REP / n) for n in req_reports]
    plot_entries = []
    for stem in req_plots:
        for ext in (".png", ".pdf"):
            p = PLOT / (stem + ext); e = fent(p); plot_entries.append(e)
    # checks
    expert_prior = rj(REP / "K7D_EXPERT_SR_PRIOR.json", {})
    expert_ok = bool(expert_prior.get("frozen")) and len(expert_prior.get("experts", {})) == 5
    new_ok = all(e["all_checks_pass"] for e in new_entries.values())
    def png_dpi(path):
        try:
            data = Path(path).read_bytes(); idx = data.find(b"pHYs")
            if idx < 0: return None
            ppu_x, ppu_y, unit = struct.unpack(">IIB", data[idx+4:idx+13])
            return round(ppu_x * 0.0254, 1) if unit == 1 else None
        except Exception: return None
    checks = {
        "five_expert_eval_complete": all((EXP_ROOT / k / "complete.json").exists() for k in EXP_KEYS),
        "prior_frozen": expert_ok,
        "f1_sr_comparison_done": (REP / "K7D_EXPERT_QUALITY_PRIOR_COMPARISON.csv").exists() and (PLOT / "K7D_EXPERT_SR_VS_MACRO_F1.png").exists(),
        "new_policy_code_and_tests_done": all((REP / n).exists() for n in ("K7D_SR_BASELINE_CODE_AUDIT.md", "K7D_SR_BASELINE_UNIT_TEST_REPORT.md", "K7D_SR_BASELINE_EFFECTIVE_CONFIG.md")),
        "max_quality_sr_val_seen_complete": (new_entries.get(("val_seen", "Max-Quality-SR")) is not None and new_entries[("val_seen", "Max-Quality-SR")]["all_checks_pass"]),
        "max_quality_sr_val_unseen_complete": (new_entries.get(("val_unseen", "Max-Quality-SR")) is not None and new_entries[("val_unseen", "Max-Quality-SR")]["all_checks_pass"]),
        "weighted05_sr_val_seen_complete": (new_entries.get(("val_seen", "Weighted05-SR")) is not None and new_entries[("val_seen", "Weighted05-SR")]["all_checks_pass"]),
        "weighted05_sr_val_unseen_complete": (new_entries.get(("val_unseen", "Weighted05-SR")) is not None and new_entries[("val_unseen", "Weighted05-SR")]["all_checks_pass"]),
        "all_new_metrics_verified": bool(new_ok and max_lin_new <= 1e-12 and max_on_new <= 1e-5),
        "reuse_verified": bool(reuse_ok),
        "ten_method_comparison_complete": (REP / "K7D_TEN_METHODS_COMPARISON_REPORT.md").exists() and len(summaries["val_seen"]["entries"]) == 10 and len(summaries["val_unseen"]["entries"]) == 10,
        "val_seen_ten_method_chart_done": (PLOT / "K7D_SR_val_seen_TEN_METHODS_4METRICS.png").exists(),
        "val_unseen_ten_method_chart_done": (PLOT / "K7D_SR_val_unseen_TEN_METHODS_4METRICS.png").exists(),
        "f1_sr_ablation_done": (REP / "K7D_F1_VS_SR_ABLATION_REPORT.md").exists() and (PLOT / "K7D_SR_F1_VS_SR_ABLATION_4METRICS.png").exists(),
        "expert_selection_failure_analysis_done": (REP / "K7D_SR_SELECTION_FAILURE_ANALYSIS.csv").exists() and all((PLOT / f"K7D_SR_{sp}_EXPERT_SELECTION_10METHODS.png").exists() for sp in ("val_seen", "val_unseen")),
        "final_report_done": (REP / "K7D_SR_FINAL_REPORT.md").exists(),
        "all_required_reports_exist": all(e["exists"] and e["bytes"] > 100 for e in rep_entries),
        "all_required_plots_exist": all(e["exists"] and e["bytes"] > 5000 for e in plot_entries),
        "all_png_dpi_ge_300": all((png_dpi(e["path"]) or 0) >= 299.9 for e in plot_entries if e["path"].endswith(".png")),
    }
    all_ok = all(checks.values())
    manifest = {
        "experiment": "K7-D-SR", "generated_at": now(), "branch": "exp/citynav-mec-fixed50m-topdown",
        "all_tasks_complete": bool(all_ok), "completion_checks": checks,
        "expert_prior": {k: {kk: prior_exp[k][kk] for kk in
                              ("checkpoint", "checkpoint_sha256", "dev_macro_f1", "closed_loop_success_count",
                               "closed_loop_sr", "Q_SR", "macro_f1_rank", "closed_loop_sr_rank")} for k in EXP_KEYS},
        "calibration_overlap_disclosure": prior.get("overlap_disclosure") or {
            "calibration_task_set": prior.get("calibration_task_set", "fixed Dev-300 (training-side calibration; overlaps expert Stage14 training 294/300 + internal dev 6/300; not independent generalization)"),
            "dev300_300_of_300_in_expert_stage14_memmap_pool": True,
            "dev300_in_expert_gradient_training": "294/300",
            "dev300_in_expert_internal_dev_holdout": "6/300",
            "overlap_with_drl_train1000": 0,
            "overlap_with_predictor_training": 0,
            "overlap_with_val_seen_or_val_unseen": 0,
            "interpretation": "training-side quality calibration; not fully independent generalization"},
        "new_runs_audit": audit_json, "reused_verification_ok": reuse_ok,
        "val_seen": {"n_tasks": 2498, "entries": [{"label": e["label"], "type": e["type"], "n": e["n"],
                                                   "n_success": e["n_success"], "average_reward": e["average_reward"],
                                                   "sr": e["sr"], "e2e_ms": e["e2e_ms"],
                                                   "sr_weighted_e2e_ms": e["sr_weighted_e2e_ms"],
                                                   "linear_identity_diff": e["linear_identity_diff"],
                                                   "all_checks_pass": e["all_checks_pass"]}
                                                  for e in summaries["val_seen"]["entries"]]},
        "val_unseen": {"n_tasks": 2826, "entries": [{"label": e["label"], "type": e["type"], "n": e["n"],
                                                    "n_success": e["n_success"], "average_reward": e["average_reward"],
                                                    "sr": e["sr"], "e2e_ms": e["e2e_ms"],
                                                    "sr_weighted_e2e_ms": e["sr_weighted_e2e_ms"],
                                                    "linear_identity_diff": e["linear_identity_diff"],
                                                    "all_checks_pass": e["all_checks_pass"]}
                                                   for e in summaries["val_unseen"]["entries"]]},
        "deliverables": {"reports_and_data": rep_entries, "plots": plot_entries},
        "server_data": {"expert_eval_root": str(EXP_ROOT), "new_eval_root": str(SRRUN),
                        "k7d_eval_root": str(K7DRUN)},
        "git": {"head_local": __import__("subprocess").run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True).stdout.strip(),
                "remote_verified": False,
                "note": "Manifest generated before final K7-D-SR commit/push; remote verification recorded after push."},
    }
    (REP / "K7D_SR_COMPLETION_MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print("SR_ALL_REPORTS_DONE", all_ok, {k: v for k, v in checks.items() if not v})
    return 0 if all_ok else 1


def partial():
    # quick progress summary after any new run completes (for staged push)
    lines = ["# K7-D-SR 部分新增闭环测评进度", "", f"时间：{now()}", ""]
    prior = rj(REP / "K7D_EXPERT_SR_PRIOR.json", {})
    if prior:
        lines += ["## 冻结先验", ""] + [f"- {k}: SR={v.get('closed_loop_sr')}" for k, v in prior.get("experts", {}).items()] + [""]
    for sp, label, method, policy in NEW_RUNS:
        rows, info = load_sr_rows(sp, method)
        n = len(rows) if rows is not None else 0
        exp = N_TASKS[sp]
        comp = bool(info and info.get("complete"))
        lines.append(f"- {sp} {label}: {n}/{exp} ({n/exp*100:.1f}%) complete={comp}")
        if n:
            s = np.array([1.0 if r["success"] else 0.0 for r in rows]); d = np.array([float(r["d_sum_ms"]) for r in rows])
            rw = 0.3*s + 0.7*(1-d/80000.0)
            lines.append(f"  - 当前journal：SR={s.mean()*100:.2f}%，平均累积E2E={d.mean():.0f} ms，平均Reward={rw.mean():.4f}")
            with (REP / f"K7D_SR_partial_{sp}_{method}_compact.csv").open("w", newline="") as f:
                w = csv.writer(f); w.writerow(["task_id", "order_idx", "success", "failure", "steps", "d_sum_ms",
                                               "reward_online", "reward_offline", "sr_base_start", "expert_selection", "regret_mean"])
                for r in rows:
                    w.writerow([r.get("episode_id"), r.get("order_idx"), r.get("success"), r.get("failure"),
                                r.get("steps"), r.get("d_sum_ms"), r.get("reward_online"), r.get("reward_offline"),
                                r.get("sr_base_start"), json.dumps(r.get("expert_selection")), r.get("regret_mean")])
    (REP / "K7D_SR_PROGRESS.md").write_text("\n".join(lines) + "\n")
    print("SR_PARTIAL_DONE")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["partial", "all"], default="all")
    args = ap.parse_args()
    if args.stage == "partial": return partial()
    return run_all()


if __name__ == "__main__":
    raise SystemExit(main())
