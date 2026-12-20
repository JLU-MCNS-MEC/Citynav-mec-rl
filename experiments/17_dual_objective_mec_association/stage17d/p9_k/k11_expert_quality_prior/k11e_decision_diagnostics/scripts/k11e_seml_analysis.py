#!/usr/bin/env python3
"""Per-algorithm SEML vs baseline paired analysis, success transitions, correction
stats, first trajectory divergence from step logs, and task-level bootstrap CIs."""
from __future__ import annotations
import gzip, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11e_common as kd
sys.path.insert(0, str(kd.K11_ROOT / "scripts"))
import k11_analysis as k11an
ROOT = kd.ROOT; DATA = ROOT / "data"
ALGO = None


def read_journal(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def first_difference_analysis(algo):
    bp = ROOT / "baseline" / algo / "step_log.jsonl.gz"
    sp = ROOT / "same_expert_correction" / f"{algo}_seml" / "step_log.jsonl.gz"
    # streams grouped by task order_idx
    def group_iter(fp):
        cur = None; buf = []
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for ln in f:
                try: r = json.loads(ln)
                except Exception: continue
                oi = int(r.get("order_idx", -1))
                if cur is None: cur = oi
                if oi != cur:
                    yield cur, buf; buf = []; cur = oi
                buf.append(r)
            if cur is not None: yield cur, buf
    itb = group_iter(bp); its = group_iter(sp)
    tasks = 0; div = {"mec_node": 0, "expert_type": 0, "nav_action": 0, "uav_state": 0}
    first = {k: [] for k in div}
    first_mec_equals_correction = 0; mec_div_tasks = 0; correction_tasks = 0; tasks_seen = 0
    extra_divergence_after_first_mec = 0
    while True:
        try: bi, brow = next(itb)
        except StopIteration: break
        try: si, srow = next(its)
        except StopIteration: break
        # advance if needed (should be aligned order)
        while si < bi:
            try: si, srow = next(its)
            except StopIteration: srow = []; break
        if bi != si: continue
        tasks_seen += 1
        # map by step_index for policy-call steps
        bmap = {int(r["step_index"]): r for r in brow if r.get("policy_called")}
        smap = {int(r["step_index"]): r for r in srow if r.get("policy_called")}
        idxs = sorted(set(bmap) & set(smap))
        found = {k: None for k in div}
        any_corr = any(bool(r.get("seml_corrected")) for r in srow if r.get("policy_called"))
        if any_corr: correction_tasks += 1
        # correction step in seml is first selected node != raw_selected_node in SEML trajectory;
        # compare executed node baseline vs seml per step index
        for idx in idxs:
            b = bmap[idx]; s = smap[idx]
            if found["mec_node"] is None and int(b["selected_node"]) != int(s["selected_node"]):
                found["mec_node"] = idx
            if found["expert_type"] is None and str(b["selected_expert"]) != str(s["selected_expert"]):
                found["expert_type"] = idx
            if found["nav_action"] is None and int(b["executed_navigation_action"]) != int(s["executed_navigation_action"]):
                found["nav_action"] = idx
            bp2 = b.get("uav_position"); sp2 = s.get("uav_position")
            if found["uav_state"] is None and (bp2 is not None and sp2 is not None and (abs(bp2[0]-sp2[0]) > 1e-9 or abs(bp2[1]-sp2[1]) > 1e-9 or abs(float(b["uav_heading"]) - float(s["uav_heading"])) > 1e-9)):
                found["uav_state"] = idx
        for k, v in found.items():
            if v is not None:
                div[k] += 1; first[k].append(v)
        if found["mec_node"] is not None:
            mec_div_tasks += 1
            # verify first mec divergence equals first SEML correction step index among srow raw vs selected
            corr_steps = [int(r["step_index"]) for r in srow if r.get("policy_called") and r.get("seml_corrected")]
            if corr_steps and min(corr_steps) == found["mec_node"]:
                first_mec_equals_correction += 1
            # count if additional differences later beyond correction
            if found["nav_action"] is not None or found["uav_state"] is not None:
                extra_divergence_after_first_mec += 1
    def q(xs):
        if not xs: return {"n": 0}
        a = np.asarray(xs, float)
        return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)), "min": float(a.min()), "max": float(a.max()), "p90": float(np.percentile(a, 90))}
    return {"tasks_compared": tasks_seen,
            "tasks_with_correction": correction_tasks,
            "tasks_with_mec_node_divergence": mec_div_tasks,
            "first_mec_divergence_equals_first_seml_correction_tasks": first_mec_equals_correction,
            "tasks_with_expert_type_divergence": div["expert_type"],
            "tasks_with_nav_action_divergence": div["nav_action"],
            "tasks_with_uav_state_divergence": div["uav_state"],
            "first_divergence_step_index_stats": {k: q(v) for k, v in first.items()},
            "tasks_with_nav_or_uav_divergence_after_first_mec": extra_divergence_after_first_mec}


def paired_stats_for(algo):
    bj = read_journal(ROOT / "baseline" / algo / "journal.jsonl")
    sj = read_journal(ROOT / "same_expert_correction" / f"{algo}_seml" / "journal.jsonl")
    mb = {str(r["task_id"]): r for r in bj}; ms = {str(r["task_id"]): r for r in sj}
    ids = sorted(mb.keys()); A = [mb[i] for i in ids]; B = [ms[i] for i in ids]
    maps = [str(r.get("map", "")) for r in A]
    sa = np.array([1.0 if r["success"] else 0.0 for r in A]); sb = np.array([1.0 if r["success"] else 0.0 for r in B])
    both = (sa > .5) & (sb > .5); ao = (sa > .5) & (sb < .5); bo = (sa < .5) & (sb > .5); bf = (sa < .5) & (sb < .5)
    ra = np.array([float(r["actual_episode_reward"]) for r in A]); rb = np.array([float(r["actual_episode_reward"]) for r in B])
    def boot(ya, yb, seed):
        return k11an.bootstrap_diff(ya, yb, maps=maps, n_boot=2000, seed=seed, cluster=True)
    sr_b = boot(sb, sa, 201); rew_b = boot(rb, ra, 202)  # SEML minus baseline
    cidx = [i for i in range(len(ids)) if both[i]]
    cmaps = [maps[i] for i in cidx]
    la = np.array([float(A[i]["cumulative_e2e_ms"]) / int(A[i]["valid_mec_service_count"]) for i in cidx])
    lb = np.array([float(B[i]["cumulative_e2e_ms"]) / int(B[i]["valid_mec_service_count"]) for i in cidx])
    da = np.array([float(A[i]["cumulative_e2e_ms"]) for i in cidx]); db = np.array([float(B[i]["cumulative_e2e_ms"]) for i in cidx])
    lat_b = k11an.bootstrap_diff(lb, la, maps=cmaps, n_boot=2000, seed=203, cluster=True)  # SEML - baseline (negative = improvement)
    cum_b = k11an.bootstrap_diff(db, da, maps=cmaps, n_boot=2000, seed=204, cluster=True)
    # common-success latency using SEML as A minus baseline as B
    return {"algorithm": algo, "n_tasks": len(ids), "both_success": int(both.sum()), "only_baseline_success": int(ao.sum()),
            "only_seml_success": int(bo.sum()), "both_fail": int(bf.sum()),
            "sr_baseline": float(sa.mean()), "sr_seml": float(sb.mean()), "sr_diff_seml_minus_baseline": float(sr_b["mean_diff"]),
            "sr_diff_ci95_task": [sr_b["ci_task_low"], sr_b["ci_task_high"]],
            "sr_diff_ci95_map": [sr_b["ci_map_low"], sr_b["ci_map_high"]],
            "avg_reward_baseline": float(ra.mean()), "avg_reward_seml": float(rb.mean()),
            "avg_reward_diff_seml_minus_baseline": float(rew_b["mean_diff"]),
            "avg_reward_diff_ci95_task": [rew_b["ci_task_low"], rew_b["ci_task_high"]],
            "avg_reward_diff_ci95_map": [rew_b["ci_map_low"], rew_b["ci_map_high"]],
            "common_success_n": len(cidx),
            "common_success_latency_baseline_ms": float(la.mean()) if len(la) else None,
            "common_success_latency_seml_ms": float(lb.mean()) if len(lb) else None,
            "common_success_latency_diff_seml_minus_baseline_ms": float(lat_b["mean_diff"]) if len(la) else None,
            "common_success_latency_diff_ci95_task": [lat_b["ci_task_low"], lat_b["ci_task_high"]] if len(la) else None,
            "common_success_latency_diff_ci95_map": [lat_b["ci_map_low"], lat_b["ci_map_high"]] if len(la) else None,
            "common_success_cumulative_diff_seml_minus_baseline_ms": float(cum_b["mean_diff"]) if len(da) else None,
            "common_success_cumulative_diff_ci95_task": [cum_b["ci_task_low"], cum_b["ci_task_high"]] if len(da) else None,
            "common_success_cumulative_diff_ci95_map": [cum_b["ci_map_low"], cum_b["ci_map_high"]] if len(da) else None,
            "seml_lower_latency_ratio_on_common_success": float(np.mean(lb < la)) if len(la) else None,
            "n_map_clusters": sr_b.get("n_map_clusters")}


def main():
    algo = sys.argv[1]
    cb = json.loads((ROOT / "baseline" / algo / "complete.json").read_text())
    cs = json.loads((ROOT / "same_expert_correction" / f"{algo}_seml" / "complete.json").read_text())
    mb, ms = cb["metrics"], cs["metrics"]
    keys = ["avg_reward", "sr", "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
            "success_avg_cumulative_latency_s", "lcsr_100", "lcsr_120", "lcsr_150", "lcsr_200"]
    delta = {k: (float(ms[k]) - float(mb[k]) if (mb.get(k) is not None and ms.get(k) is not None) else None) for k in keys}
    delta["sr_pp"] = (float(ms["sr"]) - float(mb["sr"])) * 100.0
    delta["lcsr_120_pp"] = (float(ms["lcsr_120"]) - float(mb["lcsr_120"])) * 100.0 if mb.get("lcsr_120") is not None else None
    cand_b = sum(int(r["correction_count"]) for r in read_journal(ROOT / "baseline" / algo / "journal.jsonl") if False)  # baseline no corrections
    seml_j = read_journal(ROOT / "same_expert_correction" / f"{algo}_seml" / "journal.jsonl")
    corr_total = int(sum(int(r.get("correction_count", 0)) for r in seml_j))
    corr_tasks = sum(1 for r in seml_j if int(r.get("correction_count", 0)) > 0)
    out = {"algorithm": algo, "checkpoint_episode": cb.get("checkpoint_episode"), "checkpoint_sha256": cb.get("checkpoint_sha256"),
           "baseline_audit_pass": cb.get("audit_pass"), "seml_audit_pass": cs.get("audit_pass"),
           "baseline_metrics": mb, "seml_metrics": ms, "delta_seml_minus_baseline": delta,
           "correction_total": corr_total, "correction_tasks": corr_tasks,
           "correction_avg_per_task": corr_total / max(len(seml_j), 1),
           "pairing": paired_stats_for(algo),
           "first_divergence": first_difference_analysis(algo),
           "step_log_sha256_baseline": cb.get("step_log_sha256"), "step_log_sha256_seml": cs.get("step_log_sha256")}
    (DATA / f"partial_seml_{algo}.json").write_text(json.dumps(out, indent=2) + "\n")
    print("SEML_ANALYSIS_DONE", algo, "corr", corr_total, "delta_reward", delta["avg_reward"], "delta_sr_pp", delta["sr_pp"], "delta_lat", delta["success_avg_single_step_latency_ms"], flush=True)


if __name__ == "__main__":
    main()
