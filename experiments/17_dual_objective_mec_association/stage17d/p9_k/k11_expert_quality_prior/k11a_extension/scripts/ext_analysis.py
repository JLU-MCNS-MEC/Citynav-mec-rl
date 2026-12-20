#!/usr/bin/env python3
"""K11-A Extension full analysis: all metrics, C1 checkpoint table, paired common-success
bootstrap, expert selection ratios, RAGA counterfactual, training stats, Pareto, LCSR."""
from __future__ import annotations
import csv, json, sys
from collections import deque
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import ext_common as ec
import ext_metrics as em
import k11_analysis as k11an
from k11_common import load_tasks, sha256_file
from k10_common import ref_k10a

EXT = ec.EXT_ROOT
DATA = EXT / "data"; DATA.mkdir(exist_ok=True)
K10A = ec.K10A_DIR
K11_ROOT = ec.K11_ROOT
K11A_ROOT = ec.K11A_ROOT
K11D_ROOT = ec.K11D_ROOT
ALGOS5 = ["dqn", "ddpg", "td3", "sac", "ppo"]
ALGOS_NEW = ["sac", "td3"]
EPS = ec.EPS
ALPHAS = [round(i / 10.0, 1) for i in range(11)]
DEV_N, VAL_N = 300, 2498
EXPERT_ORDER = ["small", "medium", "ts", "tm", "large"]
write_csv = k11an.write_csv
paired_comparison = k11an.paired_comparison


def now():
    return ec.now_bjt()


def safe_audit(rows, tasks, split, ep=None, sha=None):
    try:
        return em.audit_journal(rows, tasks, split, expect_checkpoint_episode=ep, expect_checkpoint_sha256=sha)
    except Exception as e:
        return {"audit_pass": False, "n_errors": 1, "errors": [str(e)], "max_reward_error": None,
                "max_history_before_error": None, "max_history_after_error": None,
                "metrics": em.compute_metrics(rows) if rows else em.compute_metrics([])}


def metric_row(**kw):
    base = {"experiment": "", "group": "", "split": "", "variant": "", "strategy": "", "strategy_name": "",
            "algorithm": "", "checkpoint_episode": "", "alpha": "", "n": 0, "n_success": 0, "n_failure": 0,
            "n_zero_service": 0, "avg_reward": None, "sr": None,
            "success_avg_single_step_latency_ms": None, "success_avg_cumulative_latency_ms": None,
            "success_avg_cumulative_latency_s": None, "lcsr_100": None, "lcsr_120": None,
            "lcsr_150": None, "lcsr_200": None, "lcsr_primary": None,
            "result_source": "", "reuse_status": "", "source_journal": "", "journal_sha256": "",
            "checkpoint_sha256": "", "audit_pass": False, "max_reward_error": None, "max_history_error": None}
    base.update(kw); return base


def collect(tasks_cache):
    rows_out = []; curves = []; raw = {}
    def add(exp, group, split, variant, strategy, sname, algo, ep, alpha, jp, rsrc, reuse, sha=None, max_n=None):
        jp = Path(jp)
        if not jp.exists(): return None
        rows = em.read_journal(jp)
        if max_n and len(rows) > max_n: rows = rows[:max_n]
        tasks, _, _ = tasks_cache[split]
        eep = int(ep) if ep not in ("", None) else (rows[0].get("checkpoint_episode") if rows else None)
        esha = sha if sha else (rows[0].get("checkpoint_sha256") if rows else None)
        aud = safe_audit(rows, tasks, split, eep, esha)
        m = aud["metrics"]
        rr = metric_row(experiment=exp, group=group, split=split, variant=variant, strategy=strategy,
                        strategy_name=sname, algorithm=algo, checkpoint_episode=(ep if ep not in ("", None) else ""),
                        alpha=(alpha if alpha not in ("", None) else ""), n=m.get("n", len(rows)),
                        n_success=m.get("n_success", 0), n_failure=m.get("n_failure", 0),
                        n_zero_service=m.get("n_zero_service", 0), avg_reward=m.get("avg_reward"), sr=m.get("sr"),
                        success_avg_single_step_latency_ms=m.get("success_avg_single_step_latency_ms"),
                        success_avg_cumulative_latency_ms=m.get("success_avg_cumulative_latency_ms"),
                        success_avg_cumulative_latency_s=m.get("success_avg_cumulative_latency_s"),
                        lcsr_100=m.get("lcsr_100"), lcsr_120=m.get("lcsr_120"), lcsr_150=m.get("lcsr_150"),
                        lcsr_200=m.get("lcsr_200"), lcsr_primary=m.get("lcsr_primary"), result_source=rsrc,
                        reuse_status=reuse, source_journal=str(jp), journal_sha256=sha256_file(jp),
                        checkpoint_sha256=(esha or ""), audit_pass=bool(aud.get("audit_pass") and len(rows) == len(tasks)),
                        max_reward_error=aud.get("max_reward_error"),
                        max_history_error=max(aud.get("max_history_before_error") or 0.0, aud.get("max_history_after_error") or 0.0))
        rows_out.append(rr)
        raw[(exp, group, split, strategy, str(ep), str(alpha))] = (rows, jp)
        taus, vals = em.lcsr_curve(rows, 0, 400, 1)
        for t, v in zip(taus, vals):
            curves.append({"experiment": exp, "group": group, "split": split, "variant": variant,
                           "strategy": strategy, "strategy_name": sname, "algorithm": algo,
                           "checkpoint_episode": rr["checkpoint_episode"], "alpha": rr["alpha"], "tau_ms": t, "lcsr": v})
        print(f"loaded {group}/{split}/{strategy}/ep{rr['checkpoint_episode']}/a{rr['alpha']} n={len(rows)} pass={rr['audit_pass']} rew={m.get('avg_reward')}")
        return rr

    # K10-A 5 formal Val-Seen + 5 C1 Dev-300
    k10a_c1 = {}
    for algo in ALGOS5:
        mp = K10A / f"val_seen/{algo}/metrics.json"
        mm = json.loads(mp.read_text())
        add("K10-A", "k10a_five_val_seen", "val_seen", "K10-A", algo, algo.upper(), algo, mm.get("checkpoint_episode"), "",
            K10A / f"val_seen/{algo}/journal.jsonl", "K10-A historical formal Val-Seen C1 (read-only reused)",
            "historical_reused_k10a", mm.get("checkpoint_sha256"))
        # C1 per algo from K10-A Dev-300 45 journals
        cands = []
        for ep in EPS:
            jp = K10A / f"dev300/{algo}/ep{ep}/journal.jsonl"
            if not jp.exists(): continue
            rr0 = em.read_journal(jp); m = em.compute_metrics(rr0)
            cands.append((m["avg_reward"], m["sr"], -m["success_avg_single_step_latency_ms"], -ep, ep, m))
        best = sorted(cands, key=lambda x: (-x[0], -x[1], -x[2], -x[3]))[0]
        epb = best[4]; k10a_c1[algo] = epb
        add("K10-A", "k10a_c1_dev300", "dev300", "K10-A", algo, algo.upper(), algo, epb, "",
            K10A / f"dev300/{algo}/ep{epb}/journal.jsonl", "K10-A historical Dev-300 C1 selected (read-only reused)",
            "historical_reused_k10a", None)
    # K11-A 5 historical/new Val-Seen
    for algo in ["dqn", "ddpg", "ppo"]:
        sel = json.loads((K11A_ROOT / f"data/selection_{algo}.json").read_text())
        add("K11-A", "k11a_five_val_seen", "val_seen", "K11-A", algo, algo.upper(), algo, sel["selected_episode"], "",
            K11A_ROOT / f"val_seen/{algo}/journal.jsonl", "K11-A historical Val-Seen C1 selected (reused)",
            "historical_reused_k11a", sel["selected_checkpoint_sha256"])
    for algo in ALGOS_NEW:
        sel = json.loads((EXT / f"data/selection_{algo}.json").read_text())
        add("K11-A", "k11a_five_val_seen", "val_seen", "K11-A", algo, algo.upper(), algo, sel["selected_episode"], "",
            EXT / f"val_seen/{algo}/journal.jsonl", "K11-A Extension new continuous Val-Seen C1 selected",
            "new_continuous_k11a_extension", sel["selected_checkpoint_sha256"])
    # K11-A 5 all 45 Dev-300 candidates
    for algo in ["dqn", "ddpg", "ppo"]:
        for ep in EPS:
            add("K11-A", "k11a_five_dev300", "dev300", "K11-A", algo, algo.upper(), algo, ep, "",
                K11A_ROOT / f"dev300/{algo}/ep{ep}/journal.jsonl", "K11-A historical Dev-300 candidate (reused)",
                "historical_reused_k11a", None)
    for algo in ALGOS_NEW:
        for ep in EPS:
            add("K11-A", "k11a_five_dev300", "dev300", "K11-A", algo, algo.upper(), algo, ep, "",
                EXT / f"dev300/{algo}/ep{ep}/journal.jsonl", "K11-A Extension new continuous Dev-300 candidate",
                "new_continuous_k11a_extension", None)
    # K11-D 11 weighted Val-Seen (and Dev-300 for weight reference)
    for a in ALPHAS:
        tag = f"{a:.1f}"
        p = K11D_ROOT / f"val_seen/weighted_alpha_{tag}/journal.jsonl"
        comp_p = K11D_ROOT / f"val_seen/weighted_alpha_{tag}/complete.json"
        reuse = "historical_reused_exact_equivalent"
        if p.exists():
            comp = json.loads(comp_p.read_text()) if comp_p.exists() else {}
            reuse = "historical_reused_exact_equivalent" if comp.get("reused_historical") else "new_continuous_k11d"
            add("K11-D", "k11d_val_seen", "val_seen", "K11-D", f"weighted_alpha_{tag}", f"Weighted-SR alpha={tag}", "", None, tag,
                p, "K11-D Val-Seen weighted alpha (reused read-only)", reuse, None)
        elif a == 0.0:
            add("K11-D", "k11d_val_seen", "val_seen", "K11-D", "weighted_alpha_0.0", "Weighted-SR alpha=0.0", "", None, "0.0",
                K10A / "val_seen/min_latency/journal.jsonl", "K11-D Val-Seen alpha=0.0 exact equivalent Min-Latency (reused)", "historical_reused_exact_equivalent", None)
        elif a == 0.5:
            add("K11-D", "k11d_val_seen", "val_seen", "K11-D", "weighted_alpha_0.5", "Weighted-SR alpha=0.5", "", None, "0.5",
                K10A / "val_seen/weighted05_sr/journal.jsonl", "K11-D Val-Seen alpha=0.5 exact equivalent Weighted05-SR (reused)", "historical_reused_exact_equivalent", None)
        p = K11D_ROOT / f"dev300/weighted_alpha_{tag}/journal.jsonl"
        if p.exists():
            add("K11-D", "k11d_dev300", "dev300", "K11-D", f"weighted_alpha_{tag}", f"Weighted-SR alpha={tag}", "", None, tag,
                p, "K11-D Dev-300 weighted alpha (reused read-only)", "new_continuous_k11d", None)
    # K10-A fixed heuristics Val-Seen
    for fk, disp in [("min_latency", "Min-Latency"), ("max_quality_sr", "Max-Quality-SR"), ("weighted05_sr", "Weighted05-SR")]:
        add("K10-A", "k10a_fixed_val_seen", "val_seen", "K10-A", fk, disp, "", None, "",
            K10A / f"val_seen/{fk}/journal.jsonl", "K10-A historical fixed heuristic (reused)",
            "historical_reused_fixed", None)
    # Extension heuristic alias group (Weighted01/03/05 + MinLatency + MaxQuality) and RAGA
    for strat, sname, alpha, jp in [
            ("weighted01_sr", "Weighted01-SR (0.1/0.9 dynamic min-max)", 0.1, K11D_ROOT / "val_seen/weighted_alpha_0.1/journal.jsonl"),
            ("weighted03_sr", "Weighted03-SR (0.3/0.7 dynamic min-max)", 0.3, K11D_ROOT / "val_seen/weighted_alpha_0.3/journal.jsonl"),
            ("weighted05_sr", "Weighted05-SR (0.5/0.5 dynamic min-max)", 0.5, K10A / "val_seen/weighted05_sr/journal.jsonl")]:
        add("K11-A-EXT", "ext_heuristic_val_seen", "val_seen", "K11-A-EXT", strat, sname, "", None, alpha, jp,
            f"Heuristic {sname} reused exact historical/audited result", "historical_reused_exact_equivalent", None)
    for strat, sname, jp in [("min_latency", "Min-Latency", K10A / "val_seen/min_latency/journal.jsonl"),
                              ("max_quality_sr", "Max-Quality-SR", K10A / "val_seen/max_quality_sr/journal.jsonl")]:
        add("K11-A-EXT", "ext_heuristic_val_seen", "val_seen", "K11-A-EXT", strat, sname, "", None, "", jp,
            f"Heuristic {sname} reused exact historical result", "historical_reused_exact_equivalent", None)
    add("K11-A-EXT", "ext_heuristic_val_seen", "val_seen", "K11-A-EXT", "raga", "RAGA (fixed 400ms denom, raw Q_SR)",
        "", None, "", EXT / "raga/val_seen/journal.jsonl", "K11-A Extension new continuous Val-Seen RAGA",
        "new_continuous_k11a_extension", None)
    add("K11-A-EXT", "ext_raga_dev300", "dev300", "K11-A-EXT", "raga", "RAGA (fixed 400ms denom, raw Q_SR)",
        "", None, "", EXT / "raga/dev300/journal.jsonl", "K11-A Extension new continuous Dev-300 RAGA",
        "new_continuous_k11a_extension", None)
    for strat, alpha, jp in [("weighted01_sr", 0.1, K11D_ROOT / "dev300/weighted_alpha_0.1/journal.jsonl"),
                              ("weighted03_sr", 0.3, K11D_ROOT / "dev300/weighted_alpha_0.3/journal.jsonl"),
                              ("weighted05_sr", 0.5, K11D_ROOT / "dev300/weighted_alpha_0.5/journal.jsonl")]:
        add("K11-A-EXT", "ext_heuristic_dev300", "dev300", "K11-A-EXT", strat,
            f"Dev-300 Weighted alpha={alpha:.1f}", "", None, alpha, jp, "reused K11-D Dev-300", "new_continuous_k11d", None)
    return rows_out, curves, raw, k10a_c1


def build_c1_table(rows):
    # all 45 K11-A Dev-300 candidates + C1 selection per algo
    dev = [r for r in rows if r["group"] == "k11a_five_dev300"]
    sel = {}
    for algo in ALGOS5:
        sp = (K11A_ROOT if algo in ("dqn", "ddpg", "ppo") else EXT) / "data" / f"selection_{algo}.json"
        sel[algo] = int(json.loads(sp.read_text())["selected_episode"])
    out = []
    for r in sorted(dev, key=lambda x: (ALGOS5.index(x["algorithm"]), int(x["checkpoint_episode"]))):
        epi = int(r["checkpoint_episode"])
        out.append({"variant": "K11-A", "algorithm": r["algorithm"], "checkpoint_episode": epi,
                    "checkpoint_path": str((ec.K11_RUN_ROOT if r["algorithm"] in ("dqn", "ddpg", "ppo") else ec.SERVER_RUN_ROOT)
                                           / "K11-A" / f"D_{r['algorithm']}" / f"stage_{epi}.pt"),
                    "checkpoint_sha256": r["checkpoint_sha256"],
                    "dev300_n": r["n"], "dev300_audit_pass": r["audit_pass"],
                    "dev300_avg_reward": r["avg_reward"], "dev300_sr": r["sr"],
                    "dev300_success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                    "dev300_success_avg_cumulative_latency_ms": r["success_avg_cumulative_latency_ms"],
                    "dev300_lcsr_100": r["lcsr_100"], "dev300_lcsr_120": r["lcsr_120"],
                    "dev300_lcsr_150": r["lcsr_150"], "dev300_lcsr_200": r["lcsr_200"],
                    "selected_C1_for_algorithm": bool(epi == sel[r["algorithm"]]),
                    "result_source": r["result_source"], "reuse_status": r["reuse_status"],
                    "selection_rule": "C1 max full-precision Dev-300 mean K10-A reward; tie higher SR, lower latency, lower episode"})
    write_csv(EXT / "K11A_C1_CHECKPOINT_SELECTION.csv", out)
    summary = {}
    for algo in ALGOS5:
        rr = [x for x in out if x["algorithm"] == algo and x["selected_C1_for_algorithm"]]
        if rr:
            x = rr[0]
            summary[algo] = {k: x[k] for k in ["algorithm", "checkpoint_episode", "checkpoint_path", "checkpoint_sha256", "dev300_avg_reward", "dev300_sr", "dev300_success_avg_single_step_latency_ms", "dev300_success_avg_cumulative_latency_ms", "dev300_lcsr_120"]}
    (DATA / "k11a_c1_selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return out, summary


def get_rows(raw, group, split, strategy):
    for k, (r, jp) in raw.items():
        if k[1] == group and k[2] == split and k[3] == strategy:
            return r
    return None


def build_paired(raw, rows):
    out = []
    val_k10 = {a: get_rows(raw, "k10a_five_val_seen", "val_seen", a) for a in ALGOS5}
    val_k11 = {a: get_rows(raw, "k11a_five_val_seen", "val_seen", a) for a in ALGOS5}
    raga_v = get_rows(raw, "ext_heuristic_val_seen", "val_seen", "raga")
    w01_v = get_rows(raw, "ext_heuristic_val_seen", "val_seen", "weighted01_sr")
    w03_v = get_rows(raw, "ext_heuristic_val_seen", "val_seen", "weighted03_sr")
    w05_v = get_rows(raw, "ext_heuristic_val_seen", "val_seen", "weighted05_sr")
    minlat_v = get_rows(raw, "ext_heuristic_val_seen", "val_seen", "min_latency")
    maxq_v = get_rows(raw, "ext_heuristic_val_seen", "val_seen", "max_quality_sr")
    for a in ALGOS5:
        if val_k11[a] and val_k10[a]:
            c = paired_comparison(f"K11-A:{a.upper()}", val_k11[a], f"K10-A:{a.upper()}", val_k10[a], "val_seen", "k10a_vs_k11a_val_seen")
            if c: out.append(c)
        for label, rr in [("RAGA", raga_v), ("Weighted01-SR", w01_v), ("Weighted05-SR", w05_v)]:
            if val_k11[a] and rr:
                c = paired_comparison(f"K11-A:{a.upper()}", val_k11[a], label, rr, "val_seen", "k11a_drl_vs_greedy")
                if c: out.append(c)
    for name_a, ra, name_b, rb, grp in [("RAGA", raga_v, "Weighted01-SR", w01_v, "greedy_pairwise"),
                                         ("RAGA", raga_v, "Weighted05-SR", w05_v, "greedy_pairwise"),
                                         ("RAGA", raga_v, "Min-Latency", minlat_v, "greedy_pairwise"),
                                         ("RAGA", raga_v, "Weighted03-SR", w03_v, "greedy_pairwise"),
                                         ("RAGA", raga_v, "Max-Quality-SR", maxq_v, "greedy_pairwise")]:
        if ra and rb:
            c = paired_comparison(name_a, ra, name_b, rb, "val_seen", grp)
            if c: out.append(c)
    # Dev-300 selected C1 per algo vs RAGA dev300 + K10-A C1 selected
    raga_d = get_rows(raw, "ext_raga_dev300", "dev300", "raga")
    sel = json.loads((DATA / "k11a_c1_selection_summary.json").read_text())
    for a in ALGOS5:
        ep = sel[a]["checkpoint_episode"]
        rr = None
        for k, (r_, jp) in raw.items():
            if k[1] == "k11a_five_dev300" and k[3] == a and k[4] == str(ep):
                rr = r_; break
        if rr and raga_d:
            c = paired_comparison(f"K11-A:{a.upper()}", rr, "RAGA", raga_d, "dev300", "k11a_drl_vs_greedy_dev300")
            if c: out.append(c)
        k10d = get_rows(raw, "k10a_c1_dev300", "dev300", a)
        if rr and k10d:
            c = paired_comparison(f"K11-A:{a.upper()}", rr, f"K10-A:{a.upper()}(C1)", k10d, "dev300", "k10a_vs_k11a_dev300")
            if c: out.append(c)
    write_csv(EXT / "K11A_PAIRED_SUCCESS_ANALYSIS.csv", out)
    (DATA / "k11a_ext_paired_success_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    print("paired rows", len(out))
    return out


def expert_analysis(raw, rows):
    val_rows = [r for r in rows if r["split"] == "val_seen" and r["group"] in (
        "k10a_five_val_seen", "k11a_five_val_seen", "ext_heuristic_val_seen")]
    out = []
    for r in sorted(val_rows, key=lambda x: (x["group"], x["strategy"])):
        jp = Path(r["source_journal"]); jr = em.read_journal(jp)
        cnt = {k: 0 for k in EXPERT_ORDER}
        tot_svc = 0; succ_svc = []; fail_svc = []; no_feas = 0; zero = 0
        cf = None
        if r["group"] == "ext_heuristic_val_seen" and r["strategy"] == "raga":
            comp = json.loads((EXT / "raga/val_seen/complete.json").read_text())
            cf = comp.get("boundary_audit_totals", {})
        for x in jr:
            ecnt = x.get("expert_selection_counts") or {}
            for k in EXPERT_ORDER: cnt[k] += int(ecnt.get(k, 0))
            T = int(x.get("valid_mec_service_count", 0)); tot_svc += T
            no_feas += int(x.get("no_feasible_mec_count", 0) or 0)
            if T == 0: zero += 1
            if x.get("success"): succ_svc.append(T)
            else: fail_svc.append(T)
        total = sum(cnt.values()) or 1
        out.append({"experiment": r["experiment"], "group": r["group"], "strategy": r["strategy"],
                    "strategy_name": r["strategy_name"], "algorithm": r["algorithm"], "checkpoint_episode": r["checkpoint_episode"],
                    "n_tasks": len(jr), "total_expert_selections": total,
                    "count_small": cnt["small"], "count_medium": cnt["medium"], "count_ts": cnt["ts"],
                    "count_tm": cnt["tm"], "count_large": cnt["large"],
                    "ratio_small": cnt["small"] / total, "ratio_medium": cnt["medium"] / total,
                    "ratio_ts": cnt["ts"] / total, "ratio_tm": cnt["tm"] / total, "ratio_large": cnt["large"] / total,
                    "ratio_high_quality_ts_large": (cnt["ts"] + cnt["large"]) / total,
                    "avg_valid_service_per_task": tot_svc / len(jr),
                    "success_avg_valid_service": float(np.mean(succ_svc)) if succ_svc else None,
                    "failure_avg_valid_service": float(np.mean(fail_svc)) if fail_svc else None,
                    "total_no_feasible_mec_events": no_feas, "zero_service_tasks": zero})
    write_csv(EXT / "K11A_EXPERT_SELECTION_RATIOS.csv", out)
    # RAGA counterfactual summary
    raga_cf = {}
    for split, jp, cp in [("dev300", EXT / "raga/dev300/journal.jsonl", EXT / "raga/dev300/complete.json"),
                          ("val_seen", EXT / "raga/val_seen/journal.jsonl", EXT / "raga/val_seen/complete.json")]:
        jr = em.read_journal(jp); comp = json.loads(cp.read_text())
        ndec = sum(int(x.get("raga_decision_steps", 0)) for x in jr)
        mm = sum(int(x.get("raga_counterfactual_weighted01_mismatch", 0)) for x in jr)
        bt = comp.get("boundary_audit_totals", {})
        raga_cf[split] = {"journal_rows": len(jr), "decision_steps": ndec, "counterfactual_weighted01_mismatch": mm,
                          "mismatch_rate": mm / ndec if ndec else None,
                          "complete_boundary_totals": bt,
                          "tie_utility_decisions": bt.get("tie_utility_decisions"), "no_feasible_decisions": bt.get("no_feasible_decisions"),
                          "single_feasible_decisions": bt.get("single_feasible_decisions"),
                          "counterfactual_same_model_type": bt.get("counterfactual_weighted01_same_model_type"),
                          "counterfactual_diff_model_type": bt.get("counterfactual_weighted01_diff_model_type")}
    (DATA / "k11a_raga_counterfactual_analysis.json").write_text(json.dumps(raga_cf, indent=2) + "\n")
    return out, raga_cf


def five_algorithm_comparison(rows):
    def mean_block(group, split):
        rr = [r for r in rows if r["group"] == group and r["split"] == split and r["algorithm"] in ALGOS5]
        out = {}
        for a in ALGOS5:
            x = [r for r in rr if r["algorithm"] == a]
            if x: out[a] = x[0]
        return out
    k10 = mean_block("k10a_five_val_seen", "val_seen")
    k11 = mean_block("k11a_five_val_seen", "val_seen")
    def mean_metrics(d):
        if len(d) != 5: return None
        out = {}
        for key in ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_s", "lcsr_120", "lcsr_100", "lcsr_150", "lcsr_200"]:
            vals = [float(d[a][key]) for a in ALGOS5 if d[a].get(key) is not None]
            out[key] = float(np.mean(vals)) if len(vals) == 5 else None
        out["n_success_total"] = int(sum(int(d[a]["n_success"]) for a in ALGOS5))
        out["n_failure_total"] = int(sum(int(d[a]["n_failure"]) for a in ALGOS5))
        out["n_tasks_total"] = int(sum(int(d[a]["n"]) for a in ALGOS5))
        return out
    m10 = mean_metrics(k10); m11 = mean_metrics(k11)
    deltas = {}
    if m10 and m11:
        for key in ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_s", "lcsr_120", "lcsr_100", "lcsr_150", "lcsr_200"]:
            if m10[key] is not None and m11[key] is not None:
                deltas[key] = m11[key] - m10[key]
        deltas["sr_pp"] = (m11["sr"] - m10["sr"]) * 100.0
        deltas["lcsr_120_pp"] = (m11["lcsr_120"] - m10["lcsr_120"]) * 100.0
        deltas["n_success_total"] = m11["n_success_total"] - m10["n_success_total"]
    per_algo = {}
    for a in ALGOS5:
        if a in k10 and a in k11:
            per_algo[a] = {k: {"K10-A": k10[a][k], "K11-A": k11[a][k],
                               "delta": ((float(k11[a][k]) - float(k10[a][k])) if isinstance(k10[a][k], (int, float)) and isinstance(k11[a][k], (int, float)) else None)}
                          for k in ["checkpoint_episode", "avg_reward", "sr", "n_success", "n_failure", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200"]}
    res = {"generated_at": now(), "algorithms": ALGOS5, "K10-A_five_mean": m10, "K11-A_five_mean": m11,
           "delta_K11A_minus_K10A": deltas, "per_algorithm_val_seen": per_algo,
           "identical_algorithm_set": list(k10.keys()) == ALGOS5 and list(k11.keys()) == ALGOS5}
    (DATA / "k10a_vs_k11a_five_drl_comparison.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def training_stats():
    stats = {"generated_at": now(), "runs": {}, "m100_curves": []}
    paths = []
    for algo in ALGOS5:
        paths.append(("K10-A", algo, Path("/data/citynav_mec/runs/p9_k/k10/K10-A") / f"D_{algo}" / "history.jsonl"))
    for algo in ["dqn", "ddpg", "ppo"]:
        paths.append(("K11-A", algo, ec.K11_RUN_ROOT / "K11-A" / f"D_{algo}" / "history.jsonl"))
    for algo in ALGOS_NEW:
        paths.append(("K11-A", algo, ec.SERVER_RUN_ROOT / "K11-A" / f"D_{algo}" / "history.jsonl"))
    for variant, algo, p in paths:
        if not p.exists(): print("missing history", p); continue
        rows = []
        for ln in open(p):
            if ln.strip():
                try: rows.append(json.loads(ln))
                except Exception: pass
        rows = [r for r in rows if "episode" in r]
        rows.sort(key=lambda r: int(r["episode"]))
        def agg(sub):
            if not sub: return None
            n = len(sub); succ = [r for r in sub if r.get("success")]
            rew = [float(r["actual_episode_reward"]) for r in sub]
            ls = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
            return {"n": n, "avg_reward": float(np.mean(rew)), "sr": len(succ) / n,
                    "success_avg_single_step_latency_ms": (float(np.mean(ls)) if ls else None),
                    "success_avg_cumulative_latency_ms": (float(np.mean([float(r["cumulative_e2e_ms"]) for r in succ])) if succ else None),
                    "reward_std": float(np.std(rew)),
                    "sr_std_episode": float(np.std([1.0 if r.get("success") else 0.0 for r in sub])),
                    "n_zero_service": sum(1 for r in sub if int(r.get("valid_mec_service_count", 0)) <= 0)}
        first500 = agg(rows[:500]); last500 = agg(rows[-500:]); last1000 = agg(rows[-1000:]); first1000 = agg(rows[:1000])
        m100 = []; win = deque(maxlen=100)
        for r in rows:
            win.append(r)
            ep = int(r["episode"])
            if ep % 5 == 0 or ep == 1 or ep == 5000:
                succ = [x for x in win if x.get("success")]
                ls = [float(x["avg_single_step_latency_ms"]) for x in succ if x.get("avg_single_step_latency_ms") is not None]
                m100.append({"episode": ep, "reward_m100": float(np.mean([float(x["actual_episode_reward"]) for x in win])),
                             "sr_m100": len(succ) / len(win), "latency_m100_ms": (float(np.mean(ls)) if ls else None),
                             "m100_window_len": len(win)})
        m100_sr = [x["sr_m100"] for x in m100 if x["episode"] >= max(1, rows[-1]["episode"] - 500)]
        stats["runs"][f"{variant}:{algo}"] = {
            "variant": variant, "algorithm": algo, "history_path": str(p), "history_sha256": sha256_file(p),
            "n_episodes": len(rows), "first500": first500, "last500": last500, "last1000": last1000, "first1000": first1000,
            "change_last500_minus_first500_reward": last500["avg_reward"] - first500["avg_reward"],
            "change_last1000_minus_first1000_reward": last1000["avg_reward"] - first1000["avg_reward"],
            "last500_reward_mean": last500["avg_reward"], "last500_reward_std": last500["reward_std"],
            "last1000_reward_mean": last1000["avg_reward"], "last1000_reward_std": last1000["reward_std"],
            "last500_sr": last500["sr"], "last1000_sr": last1000["sr"],
            "sr_fluctuation_last500_episode_std": last500["sr_std_episode"],
            "sr_fluctuation_last1000_episode_std": last1000["sr_std_episode"],
            "m100_sr_last500_std": float(np.std(m100_sr)) if m100_sr else None,
            "change_last500_minus_first500_success_latency_ms": (
                None if (last500["success_avg_single_step_latency_ms"] is None or first500["success_avg_single_step_latency_ms"] is None)
                else last500["success_avg_single_step_latency_ms"] - first500["success_avg_single_step_latency_ms"])}
        for x in m100: stats["m100_curves"].append({"variant": variant, "algorithm": algo, **x})
    (DATA / "k11a_training_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    crows = []
    for k, v in stats["runs"].items():
        crows.append({"run": k, "variant": v["variant"], "algorithm": v["algorithm"], "n_episodes": v["n_episodes"],
                      "first500_reward": v["first500"]["avg_reward"], "first500_sr": v["first500"]["sr"],
                      "first500_latency_ms": v["first500"]["success_avg_single_step_latency_ms"],
                      "last500_reward": v["last500_reward_mean"], "last500_sr": v["last500_sr"],
                      "last500_latency_ms": v["last500"]["success_avg_single_step_latency_ms"],
                      "last1000_reward": v["last1000_reward_mean"], "last1000_sr": v["last1000_sr"],
                      "last1000_latency_ms": v["last1000"]["success_avg_single_step_latency_ms"],
                      "change_last500_minus_first500_reward": v["change_last500_minus_first500_reward"],
                      "last500_reward_std": v["last500_reward_std"], "last1000_reward_std": v["last1000_reward_std"],
                      "sr_fluctuation_last500_episode_std": v["sr_fluctuation_last500_episode_std"],
                      "m100_sr_last500_std": v["m100_sr_last500_std"],
                      "change_last500_minus_first500_latency_ms": v["change_last500_minus_first500_success_latency_ms"]})
    write_csv(DATA / "k11a_training_stats.csv", crows)
    write_csv(DATA / "k11a_training_m100_curves.csv", stats["m100_curves"])
    return stats


def pareto(rows):
    pts = []
    def addp(pid, label, cat, strategy, algo, ep, alpha, r):
        if not r or r.get("sr") is None or r.get("success_avg_single_step_latency_ms") is None: return
        pts.append({"point_id": pid, "label": label, "category": cat, "strategy": strategy, "algorithm": algo,
                    "checkpoint_episode": ep, "alpha": alpha, "sr": r["sr"],
                    "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                    "avg_reward": r["avg_reward"], "success_avg_cumulative_latency_ms": r["success_avg_cumulative_latency_ms"],
                    "lcsr_120": r["lcsr_120"], "n": r["n"]})
    for a in ALPHAS:
        tag = f"{a:.1f}"; m = [r for r in rows if r["group"] == "k11d_val_seen" and r["strategy"] == f"weighted_alpha_{tag}"]
        if m: addp(f"weighted_a{tag}", f"Weighted alpha={tag}", "weighted", f"weighted_alpha_{tag}", "", None, a, m[0])
    for a in ALGOS5:
        m = [r for r in rows if r["group"] == "k10a_five_val_seen" and r["strategy"] == a]
        if m: addp(f"K10A_{a}", f"K10-A {a.upper()} (ep{m[0]['checkpoint_episode']})", "K10-A", a, a, m[0]["checkpoint_episode"], None, m[0])
    for a in ALGOS5:
        m = [r for r in rows if r["group"] == "k11a_five_val_seen" and r["strategy"] == a]
        if m: addp(f"K11A_{a}", f"K11-A {a.upper()} (ep{m[0]['checkpoint_episode']})", "K11-A", a, a, m[0]["checkpoint_episode"], None, m[0])
    m = [r for r in rows if r["group"] == "ext_heuristic_val_seen" and r["strategy"] == "raga"]
    if m: addp("RAGA", "RAGA (raw Q_SR, fixed 400ms)", "RAGA", "raga", "", None, None, m[0])
    m = [r for r in rows if r["group"] == "ext_heuristic_val_seen" and r["strategy"] == "max_quality_sr"]
    if m: addp("MaxQualitySR", "Max-Quality-SR (random tie)", "heuristic_reference", "max_quality_sr", "", None, None, m[0])
    for p in pts:
        dom = False
        for q in pts:
            if q is p: continue
            if q["sr"] >= p["sr"] and q["success_avg_single_step_latency_ms"] <= p["success_avg_single_step_latency_ms"] and (
                    q["sr"] > p["sr"] or q["success_avg_single_step_latency_ms"] < p["success_avg_single_step_latency_ms"]):
                dom = True; break
        p["pareto_nondominated"] = not dom
        p["key_mark"] = ""
        if p["point_id"] == "weighted_a0.0": p["key_mark"] = "Min-Latency equivalent"
        elif p["point_id"] == "weighted_a0.1": p["key_mark"] = "Weighted01-SR"
        elif p["point_id"] == "weighted_a0.3": p["key_mark"] = "Weighted03-SR"
        elif p["point_id"] == "weighted_a0.5": p["key_mark"] = "Weighted05-SR"
        elif p["point_id"] == "weighted_a1.0": p["key_mark"] = "alpha=1.0 deterministic tie"
    drl = [p for p in pts if p["category"] in ("K10-A", "K11-A")]
    best = sorted(drl, key=lambda p: (-p["sr"], p["success_avg_single_step_latency_ms"]))[0] if drl else None
    if best:
        best["key_mark"] = (best["key_mark"] + "; " if best["key_mark"] else "") + "Best DRL by SR"
    # dominance / beating summaries
    def pt(pid): return next((p for p in pts if p["point_id"] == pid), None)
    raga = pt("RAGA"); w01 = pt("weighted_a0.1"); w05 = pt("weighted_a0.5")
    def beats(drl_list, ref):
        if not ref: return []
        return [p["point_id"] for p in drl_list if p["sr"] > ref["sr"] and p["success_avg_single_step_latency_ms"] < ref["success_avg_single_step_latency_ms"]]
    weak_beats = []
    out = {"generated_at": now(), "points": pts,
           "nondominated_point_ids": [p["point_id"] for p in pts if p["pareto_nondominated"]],
           "nondominated_labels": [p["label"] for p in pts if p["pareto_nondominated"]],
           "drl_nondominated": [p["point_id"] for p in drl if p["pareto_nondominated"]],
           "best_drl_by_sr_then_latency": best,
           "drl_strictly_beating_RAGA_both_metrics": beats(drl, raga),
           "drl_strictly_beating_Weighted01_both_metrics": beats(drl, w01),
           "drl_strictly_beating_Weighted05_both_metrics": beats(drl, w05),
           "drl_dominated_by_any_heuristic": [p["point_id"] for p in drl if any(q["category"] not in ("K10-A", "K11-A") and q["sr"] >= p["sr"] and q["success_avg_single_step_latency_ms"] <= p["success_avg_single_step_latency_ms"] and (q["sr"] > p["sr"] or q["success_avg_single_step_latency_ms"] < p["success_avg_single_step_latency_ms"]) for q in pts)],
           "RAGA_point": raga, "Weighted01_point": w01, "Weighted05_point": w05}
    (DATA / "k11a_pareto.json").write_text(json.dumps(out, indent=2) + "\n")
    write_csv(DATA / "k11a_pareto_points.csv", pts)
    return out


def main():
    tasks_cache = {"dev300": load_tasks("dev300"), "val_seen": load_tasks("val_seen")}
    rows, curves, raw, k10a_c1 = collect(tasks_cache)
    write_csv(EXT / "K11A_EXTENSION_ALL_METRICS.csv", rows)
    (EXT / "K11A_EXTENSION_ALL_METRICS.json").write_text(json.dumps({"generated_at": now(), "rows": rows}, indent=2) + "\n")
    # LCSR curves for Val-Seen selected 11 strategies + all curves in data
    keep = [c for c in curves if c["split"] == "val_seen" and (c["group"] in ("k10a_five_val_seen", "k11a_five_val_seen", "ext_heuristic_val_seen", "k11d_val_seen"))]
    write_csv(EXT / "K11A_EXTENSION_LCSR_CURVES.csv", keep)
    write_csv(DATA / "k11a_ext_all_lcsr_curves.csv", curves)
    write_csv(DATA / "k11a_ext_val_seen_lcsr_curves.csv", keep)
    c1_rows, c1_summary = build_c1_table(rows)
    paired = build_paired(raw, rows)
    expert, raga_cf = expert_analysis(raw, rows)
    cmp5 = five_algorithm_comparison(rows)
    tstats = training_stats()
    par = pareto(rows)
    # Weight sensitivity summary for extension report (from K11-D rows)
    ws = []
    for r in rows:
        if r["group"] == "k11d_val_seen" or r["group"] == "k11d_dev300":
            ws.append({"split": r["split"], "alpha": r["alpha"], "strategy": r["strategy"], "avg_reward": r["avg_reward"],
                       "sr": r["sr"], "success_avg_single_step_latency_ms": r["success_avg_single_step_latency_ms"],
                       "success_avg_cumulative_latency_ms": r["success_avg_cumulative_latency_ms"],
                       "lcsr_100": r["lcsr_100"], "lcsr_120": r["lcsr_120"], "lcsr_150": r["lcsr_150"], "lcsr_200": r["lcsr_200"],
                       "reuse_status": r["reuse_status"]})
    write_csv(DATA / "k11a_ext_weight_sensitivity.csv", sorted(ws, key=lambda x: (x["split"], float(x["alpha"]))))
    summary = {"generated_at": now(), "n_metric_rows": len(rows), "all_audit_pass": all(r["audit_pass"] for r in rows),
               "c1_selection": c1_summary, "five_algorithm_comparison": cmp5, "raga_counterfactual": raga_cf,
               "pareto_nondominated": par["nondominated_point_ids"],
               "expert_rows": len(expert), "paired_rows": len(paired), "training_runs": len(tstats["runs"]),
               "all_lcsr_curve_rows": len(curves)}
    (DATA / "k11a_final_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # console summary
    print("ANALYSIS rows", len(rows), "audit", summary["all_audit_pass"], "paired", len(paired), "expert", len(expert),
          "pareto_nondom", par["nondominated_point_ids"], "best_drl", (par["best_drl_by_sr_then_latency"] or {}).get("label"))
    for a in ALGOS5:
        r = [x for x in rows if x["group"] == "k11a_five_val_seen" and x["strategy"] == a][0]
        print("K11A VAL", a, r["checkpoint_episode"], round(r["avg_reward"], 6), round(r["sr"], 4), round(r["success_avg_single_step_latency_ms"], 2), round(r["lcsr_120"], 4))
    for r in rows:
        if r["group"] == "ext_heuristic_val_seen":
            print("HEUR", r["strategy"], round(r["avg_reward"], 6), round(r["sr"], 4), round(r["success_avg_single_step_latency_ms"], 2), round(r["lcsr_120"], 4))


if __name__ == "__main__":
    main()
