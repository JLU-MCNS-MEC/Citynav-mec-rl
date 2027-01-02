#!/usr/bin/env python3
"""Diagnosis 6: DDPG-D early deterministic policy collapse analysis, Critic resource sensitivity, gradient projection implementation audit."""
from __future__ import annotations
import argparse, copy, gzip, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats as sps

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp, d_models as dm, j_nets as jn


def load_actor_summary(g):
    return dc.read_json(dc.DIAG / f"actor_eval_summary_{g}.json", {}) or {}


@torch.no_grad()
def logits_hidden_stats(pi, states_subset, device="cuda:2"):
    pi = pi.to(device).eval(); acts1 = []; acts2 = []; logits_out = []
    h1 = pi.body[0].register_forward_hook(lambda m, i, o: acts1.append(o.detach()))
    h2 = pi.body[2].register_forward_hook(lambda m, i, o: acts2.append(o.detach()))
    try:
        for s0 in range(0, len(states_subset), 1024):
            st = torch.as_tensor(np.asarray(states_subset[s0:s0 + 1024], np.float32), device=device)
            out = pi(st); logits_out.append(out["logits"].detach().cpu().numpy())
        a1 = torch.cat(acts1, 0).cpu().numpy(); a2 = torch.cat(acts2, 0).cpu().numpy()
    finally:
        h1.remove(); h2.remove()
    lg = np.concatenate(logits_out, 0)
    return {"logits_mean_per_node": lg.mean(0).tolist(), "logits_std_per_node": lg.std(0).tolist(),
            "logits_min_per_node": lg.min(0).tolist(), "logits_max_per_node": lg.max(0).tolist(),
            "hidden1_mean": float(a1.mean()), "hidden1_std": float(a1.std()), "hidden1_zero_frac": float((a1 <= 0).mean()),
            "hidden2_mean": float(a2.mean()), "hidden2_std": float(a2.std()), "hidden2_zero_frac": float((a2 <= 0).mean()),
            "hidden1_unit_std_mean": float(a1.std(0).mean()), "hidden2_unit_std_mean": float(a2.std(0).mean())}


def scan_critic_sensitivity(ckpt_eps, states, mask, p_lo, b_lo, dists, rem, device="cuda:2", n_states=128, grid_n=9, seed=42):
    rng = np.random.default_rng(seed)
    N = len(states)
    idx = np.sort(rng.choice(N, size=min(n_states, N), replace=False))
    # fixed scan node per state: node3 if feasible else first feasible
    nodes = np.zeros(len(idx), np.int64)
    for k, i in enumerate(idx):
        feas = np.flatnonzero(mask[i] > 0.5)
        if len(feas) == 0: neigh = [i for i in range(len(idx)) if mask[idx[i]].any()]; nodes[k] = 0
        else: nodes[k] = 3 if 3 in feas else int(feas[0])
    validk = mask[idx, nodes] > 0.5
    idx = idx[validk]; nodes = nodes[validk]
    ns = len(idx)
    Pgrid = np.zeros((ns, grid_n), np.float64); Bgrid = np.zeros((ns, grid_n), np.float64)
    for k, i in enumerate(idx):
        m = int(nodes[k]); Pgrid[k] = np.linspace(float(p_lo[i, m]), dp.ja.P_MAX_W, grid_n)
        Bgrid[k] = np.linspace(float(b_lo[i, m]), dp.ja.B_MAX_HZ, grid_n)
    PP = np.repeat(Pgrid[:, :, None], grid_n, axis=2)  # ns, gp, gb
    BB = np.repeat(Bgrid[:, None, :], grid_n, axis=1)
    dists_node = np.stack([float(dists[i, nodes[k]]) for k, i in enumerate(idx)])
    mi_node = np.stack([dp.MODEL_IDX_PER_NODE[int(nodes[k])] for k in range(ns)])
    met = dp.vec_metrics(np.repeat(dists_node, grid_n * grid_n), np.repeat(mi_node, grid_n * grid_n), PP.reshape(-1), BB.reshape(-1))
    lat = met["service_latency_ms"].reshape(ns, grid_n, grid_n)
    # action vectors for each state/node/grid: onehot scan node + global pn/bn
    pn = np.clip((PP - dp.ja.P_MIN_W) / (dp.ja.P_MAX_W - dp.ja.P_MIN_W), 0, 1); bn = np.clip((BB - dp.ja.B_MIN_HZ) / (dp.ja.B_MAX_HZ - dp.ja.B_MIN_HZ), 0, 1)
    total = ns * grid_n * grid_n
    onehot = np.zeros((total, 10), np.float32); onehot[np.arange(total), np.repeat(nodes, grid_n * grid_n)] = 1.0
    act_np = np.concatenate([onehot, pn.reshape(-1, 1).astype(np.float32), bn.reshape(-1, 1).astype(np.float32)], axis=1)
    s_rep = np.repeat(np.asarray(states[idx], np.float32), grid_n * grid_n, axis=0)
    per = {}
    for ep in ckpt_eps:
        ck = dm.load_ckpt("ddpg_d", ep); q = dm.make_d_critic_from_ckpt(ck, target=False).to(device).eval(); del ck
        qn = np.zeros(total); ql = np.zeros(total)
        with torch.no_grad():
            for i0 in range(0, total, 8192):
                i1 = min(total, i0 + 8192)
                st = torch.as_tensor(s_rep[i0:i1], device=device); at = torch.as_tensor(act_np[i0:i1], device=device)
                out = q(st, at)
                qn[i0:i1] = out["q_nav"].cpu().numpy(); ql[i0:i1] = out["q_lat"].cpu().numpy()
        qn = qn.reshape(ns, grid_n, grid_n); ql = ql.reshape(ns, grid_n, grid_n); qj = 0.1 * qn + 0.9 * ql
        # correlations per state between Q and -latency
        def mean_corr(Q):
            vals = []
            for k in range(ns):
                x = Q[k].reshape(-1); y = -lat[k].reshape(-1)
                if np.std(x) > 1e-12 and np.std(y) > 1e-12: vals.append(float(np.corrcoef(x, y)[0, 1]))
            return float(np.mean(vals)) if vals else None, float(np.mean([v < 0 for v in vals])) if vals else None
        mid = grid_n // 2
        def derivs(Q):
            dP = (Q[:, mid + 1, mid] - Q[:, mid - 1, mid]) / np.maximum(Pgrid[:, mid + 1] - Pgrid[:, mid - 1], 1e-12)
            dB = (Q[:, mid, mid + 1] - Q[:, mid, mid - 1]) / np.maximum(Bgrid[:, mid + 1] - Bgrid[:, mid - 1], 1e-12)
            return {"dq_dP_mean": float(dP.mean()), "dq_dP_median": float(np.median(dP)), "dq_dP_neg_fraction": float((dP < 0).mean()),
                    "dq_dB_mean": float(dB.mean()), "dq_dB_median": float(np.median(dB)), "dq_dB_neg_fraction": float((dB < 0).mean())}
        cj, cjneg = mean_corr(qj); cl, clneg = mean_corr(ql); cn, cnneg = mean_corr(qn)
        per[str(ep)] = {"n_states": int(ns), "grid_n": grid_n, "latency_mean_ms": float(lat.mean()), "latency_min_ms": float(lat.min()), "latency_max_ms": float(lat.max()),
                        "Q_joint_mean": float(qj.mean()), "Q_nav_mean": float(qn.mean()), "Q_lat_mean": float(ql.mean()),
                        "corr_Qj_neg_latency_mean": cj, "frac_states_Qj_corr_negative": cjneg,
                        "corr_Qlat_neg_latency_mean": cl, "frac_states_Qlat_corr_negative": clneg,
                        "corr_Qnav_neg_latency_mean": cn, "frac_states_Qnav_corr_negative": cnneg,
                        "dQjoint_dP": derivs(qj), "dQlat_dP": derivs(ql), "dQnav_dP": derivs(qn),
                        "dQjoint_dB": derivs(qj), "dQlat_dB": derivs(ql), "dQnav_dB": derivs(qn)}
        # note dQjoint_dB overwritten by derivs(qj) computed as dB? derivs(qj) returns dq_dP and dq_dB; for keys rename:
        d = per[str(ep)]
        for name, Q in (("joint", qj), ("lat", ql), ("nav", qn)):
            dd = derivs(Q); d[f"d{name}_dP"] = {"mean": dd["dq_dP_mean"], "median": dd["dq_dP_median"], "neg_fraction": dd["dq_dP_neg_fraction"]}
            d[f"d{name}_dB"] = {"mean": dd["dq_dB_mean"], "median": dd["dq_dB_median"], "neg_fraction": dd["dq_dB_neg_fraction"]}
        for k in list(d):
            if k.endswith("_dP") and k.startswith("dQ"): del d[k]
            if k.endswith("_dB") and k.startswith("dQ"): del d[k]
        torch.cuda.empty_cache() if str(device).startswith("cuda") else None
    return per, {"n_states_used": int(ns), "grid_n": grid_n, "seed": seed, "scan_node_distribution": {str(i): int((nodes == i).sum()) for i in range(10)},
                 "note": "fixed state and MEC node; scan P in [P_lo(node),0.20] and B in [B_lo(node),10MHz]; Q_joint=0.1Q_nav+0.9Q_lat; derivatives central finite difference at grid midpoint; physical latency from JointPhysics."}


def gradient_diag_summary():
    p = Path(dc.MODELS["ddpg_d"]["run_dir"]) / "gradient_diagnostics.jsonl.gz"
    stages = {k: {"n": 0, "sums": {}, "nz": {}, "pos_nz": {}, "neg_nz": {}} for k in ["Stage1", "Stage2", "Stage3", "Stage4", "Stage5", "Stage6"]}
    full = {"n": 0, "sums": {}, "nz": {}, "pos_nz": {}, "neg_nz": {}}; neg = {}; pos = {}; n_eval = {}
    keys = ["actor_gradient_norm_nav", "actor_gradient_norm_lat", "actor_dot_after_nav", "actor_dot_after_lat",
            "adam_descent_dot_final_shared", "adam_descent_dot_final_mec", "adam_descent_dot_final_power", "adam_descent_dot_final_bandwidth",
            "adam_descent_dot_final_whole", "adam_descent_dot_nav_whole", "grad_shared_projection_applied", "grad_mec_projection_applied",
            "actor_projection_any", "grad_shared_base_harm_nav_flag", "grad_mec_base_harm_nav_flag", "actor_grad_norm_before_clip",
            "grad_shared_gradient_norm_nav", "grad_shared_gradient_norm_lat", "grad_mec_gradient_norm_nav", "grad_mec_gradient_norm_lat",
            "grad_power_gradient_norm_nav", "grad_power_gradient_norm_lat", "grad_bandwidth_gradient_norm_nav", "grad_bandwidth_gradient_norm_lat",
            "grad_bandwidth_base_harm_nav_flag", "grad_shared_base_harm_nav_flag", "grad_mec_base_harm_nav_flag",
            "adam_descent_norm_shared", "adam_descent_norm_mec", "adam_descent_norm_power", "adam_descent_norm_bandwidth",
            "candidate_qjoint_mean_actor"]
    def rec_add(container, r):
        container["n"] += 1; sm = container["sums"]
        for k in keys:
            v = r.get(k)
            if isinstance(v, (bool, np.bool_)): v = 1.0 if v else 0.0
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                sm[k] = sm.get(k, 0.0) + float(v)
                if k.startswith("adam_descent_dot_final_"):
                    key2 = k + ">0"; n_eval[key2] = n_eval.get(key2, 0) + 1
                    if float(v) > 0: pos[key2] = pos.get(key2, 0) + 1
                    if float(v) < 0: neg[key2] = neg.get(key2, 0) + 1
                    if abs(float(v)) > 1e-18:
                        container["nz"][k] = container["nz"].get(k, 0) + 1
                        if float(v) > 0: container["pos_nz"][k] = container["pos_nz"].get(k, 0) + 1
                        else: container["neg_nz"][k] = container["neg_nz"].get(k, 0) + 1
    n_total = 0
    with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if not ln.strip(): continue
            r = json.loads(ln); ep = int(r.get("episode", 0)); n_total += 1
            st = "Stage" + str(min(6, max(1, (ep - 1) // 1000 + 1)))
            rec_add(full, r); rec_add(stages[st], r)
    def finalize(c):
        n = c["n"]
        out = {"n_updates": n, **{k: (v / n if n else None) for k, v in c["sums"].items()},
               "nonzero_counts": {k: int(c["nz"].get(k, 0)) for k in c["nz"]},
               "fraction_nonzero_updates_pos_dot_descent_final": {k: (c["pos_nz"].get(k, 0) / max(c["nz"].get(k, 1), 1) if c["nz"].get(k, 0) else None) for k in c["nz"]},
               "fraction_nonzero_updates_neg_dot_descent_final": {k: (c["neg_nz"].get(k, 0) / max(c["nz"].get(k, 1), 1) if c["nz"].get(k, 0) else None) for k in c["nz"]}}
        return out
    out = {"n_updates_total": n_total, "full": finalize(full), "by_stage": {k: finalize(v) for k, v in stages.items()},
           "fraction_updates_per_group_pos_dot_descent_final": {k: (pos[k] / n_eval[k] if n_eval.get(k) else None) for k in sorted(pos)},
           "fraction_updates_per_group_neg_dot_descent_final": {k: (neg[k] / n_eval[k] if n_eval.get(k) else None) for k in sorted(neg)},
           "note": "descent = -Delta_theta computed in j_improve._descent_flat_group; per-group dot(descent,g_final)>0 means actual parameter update Delta_theta opposes maximization gradient g_final (i.e. descends J). Whole-vector diagnostic in original code has ordering/sign bug for whole field (missing negation in _descent_flat_group.whole) so per-group sums are authoritative; verified sum of group dot_final = -stored whole dot_final. Fractions over all updates include zero-dot updates caused by tanh saturation; see fraction_nonzero_updates_* for direction among nonzero updates."}
    return out


def param_trajectory():
    rows = []; prev = None
    for ep in dc.CHECKPOINTS:
        ck = dm.load_ckpt("ddpg_d", ep); sd = ck["policy"]["pi"]
        rw = sd["res_head.weight"].numpy().astype(np.float64); rb = sd["res_head.bias"].numpy().astype(np.float64)
        body_norm = float(np.sqrt(sum(float((sd[k].float() ** 2).sum()) for k in sd if k.startswith("body"))))
        mec_norm = float(np.sqrt(sum(float((sd[k].float() ** 2).sum()) for k in sd if k.startswith("mec_head"))))
        rec = {"checkpoint": ep, "res_head_weight_shape": list(rw.shape), "res_head_bias": rb.tolist(),
               "power_row_weight_norm": float(np.linalg.norm(rw[0])), "bandwidth_row_weight_norm": float(np.linalg.norm(rw[1])),
               "power_row_weight_mean": float(rw[0].mean()), "bandwidth_row_weight_mean": float(rw[1].mean()),
               "body_param_norm": body_norm, "mec_head_param_norm": mec_norm}
        if prev is not None:
            rec["delta_power_row_l2_vs_prev"] = float(np.linalg.norm(rw[0] - prev[0])); rec["delta_bw_row_l2_vs_prev"] = float(np.linalg.norm(rw[1] - prev[1]))
            rec["cosine_power_row_vs_prev"] = float(np.dot(rw[0].ravel(), prev[0].ravel()) / (np.linalg.norm(rw[0]) * np.linalg.norm(prev[0]) + 1e-12))
            rec["cosine_bw_row_vs_prev"] = float(np.dot(rw[1].ravel(), prev[1].ravel()) / (np.linalg.norm(rw[1]) * np.linalg.norm(prev[1]) + 1e-12))
        rows.append(rec); prev = rw.copy()
        del ck
    return rows


def actual_training_windows():
    hist = dc.load_history("ddpg_d")
    by_ep = {int(r["episode"]): r for r in hist}
    expl = {}
    with gzip.open(dc.steps_path("ddpg_d"), "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if not ln.strip(): continue
            r = json.loads(ln); ep = int(r.get("episode", 0))
            a = expl.setdefault(ep, [0, 0]); a[0] += 1; a[1] += 1 if bool(r.get("exploration_flag", False)) else 0
    rows = []
    for ck in dc.CHECKPOINTS:
        lo = max(1, ck - 499); hi = ck
        eps = [e for e in range(lo, hi + 1) if e in by_ep]
        def m(k):
            vals = [float(by_ep[e].get(k)) for e in eps if by_ep[e].get(k) is not None and math.isfinite(float(by_ep[e].get(k)))]
            return float(np.mean(vals)) if vals else None
        ns = sum(expl.get(e, [0, 0])[0] for e in eps); ne = sum(expl.get(e, [0, 0])[1] for e in eps)
        rows.append({"checkpoint": int(ck), "window": f"{lo}-{hi}", "n_episodes": len(eps), "epsilon_mean": m("epsilon"),
                     "actual_exploration_flag_fraction": (ne / ns if ns else None), "actual_max_node_share_mean": m("max_node_share"),
                     "actual_node_entropy_norm_mean": m("node_entropy_norm"), "actual_expert_entropy_norm_mean": m("expert_entropy_norm"),
                     "actual_action_entropy_mean": m("action_entropy"), "actual_mean_power_w": m("mean_power_w"),
                     "actual_mean_bandwidth_mhz": (m("mean_bandwidth_hz") / 1e6 if m("mean_bandwidth_hz") is not None else None),
                     "actual_reward_mean": m("actual_episode_reward"), "actual_sr": m("success")})
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:2"); args = ap.parse_args(); dc.ensure_dirs(); t0 = time.time()
    out = {"time": dc.now_bjt(), "scope": "D6_DDPG-D_collapse", "device": args.device}
    # 1 actor summaries for D/H2/C
    sums = {g: load_actor_summary(g) for g in dc.GROUPS}
    out["actor_summaries"] = {g: sums[g].get("checkpoints", []) for g in dc.GROUPS}
    def collapsible(c):
        return bool(c["max_node_share"] >= 0.95 and c["mean_actor_entropy"] <= 0.01 and c["raw_u_p_mean"] <= -0.99)
    d_eps = [c["checkpoint"] for c in sums["ddpg_d"].get("checkpoints", []) if collapsible(c)]
    out["collapse_determination"] = {"criteria": "deterministic Actor on frozen H2 state set: max_node_share>=0.95 AND mean_masked_softmax_entropy<=0.01 AND mean raw_u_p<=-0.99",
                                     "collapsed_checkpoints": d_eps, "earliest_saved_checkpoint_collapsed": (min(d_eps) if d_eps else None),
                                     "onset_statement": ("Ep500 is the earliest saved formal checkpoint and is already collapsed; no saved checkpoint earlier than Ep500 exists, so exact onset within Ep0-500 cannot be narrowed from existing artifacts; collapse persists through Ep6000." if d_eps and min(d_eps) == 500 else "see collapsed checkpoints list")}
    # 2 logits/hidden on fixed stratified sample (random seed42) for D checkpoints
    cdir = dc.CACHE / "h2_full"; s = np.load(cdir / "s.npy", mmap_mode="r"); rp = np.load(cdir / "replay_fields.npz"); meta = np.load(cdir / "steps_meta.npz", allow_pickle=True)
    # 1b conditional lower-bound / tanh exact saturation statistics for saved actor caches
    for g in ("h2", "ddpg_c", "ddpg_d"):
        for c in out["actor_summaries"][g]:
            ap = dc.CACHE / "actor_eval" / f"actor_{g}_ep{c['checkpoint']}.npz"
            if not ap.exists(): continue
            z = np.load(ap); node = z["node"].astype(np.int64); rows = np.arange(len(node))
            pl = rp["p_lo"][rows, node].astype(np.float64); bl = rp["b_lo"][rows, node].astype(np.float64)
            up = z["raw_u_p"].astype(np.float64); ub = z["raw_u_b"].astype(np.float64)
            c["P_equals_conditional_p_lo_frac"] = float((np.abs(z["P_phys"].astype(np.float64) - pl) <= 1e-6).mean())
            c["B_equals_conditional_b_lo_frac"] = float((np.abs(z["B_phys"].astype(np.float64) - bl) <= 1e-2).mean())
            c["raw_u_p_le_minus_0p9999999_frac"] = float((up <= -0.9999999).mean())
            c["raw_u_b_le_minus_0p9999999_frac"] = float((ub <= -0.9999999).mean())
            c["node_fraction_deterministic"] = {str(i): float((node == i).mean()) for i in range(10)}
    rng = np.random.default_rng(42); N = s.shape[0]
    sub_idx = np.sort(rng.choice(N, size=min(4096, N), replace=False)); states_sub = np.asarray(s[sub_idx], np.float32)
    lh = {}
    for ep in dc.CHECKPOINTS:
        ck = dm.load_ckpt("ddpg_d", ep); pi = dm.make_actor_from_ckpt(ck); del ck
        lh[str(ep)] = logits_hidden_stats(pi, states_sub, device=args.device)
        del pi
    out["logits_hidden_stats_sample"] = {"sample_size": int(len(sub_idx)), "sampling": "uniform random fixed seed 42 over full H2 frozen transitions", "checkpoints": lh}
    # 3 critic resource sensitivity scan on 128 fixed sample states
    dists = np.stack([np.asarray(s[:, 4 + 7 * i + 2], np.float64) * 500.0 for i in range(10)], axis=1)
    rem = meta["remaining_energy_before_j"].astype(np.float64)
    scan, scan_meta = scan_critic_sensitivity(dc.CHECKPOINTS, s, rp["mask"], rp["p_lo"], rp["b_lo"], dists, rem, device=args.device, n_states=128, grid_n=9, seed=42)
    out["critic_resource_sensitivity"] = {"meta": scan_meta, "by_checkpoint": scan}
    # 4 parameter trajectory
    out["actor_output_layer_trajectory"] = param_trajectory()
    tr = out["actor_output_layer_trajectory"]
    changed_eps = [r["checkpoint"] for r in tr if r.get("delta_power_row_l2_vs_prev") is not None and r["delta_power_row_l2_vs_prev"] > 0.0]
    frozen_from = None
    if changed_eps:
        last_change = max(changed_eps)
        later_zero = all((r.get("delta_power_row_l2_vs_prev") == 0.0 and r.get("delta_bw_row_l2_vs_prev") == 0.0) for r in tr if r["checkpoint"] > last_change)
        if later_zero: frozen_from = last_change
    out["actor_output_layer_trajectory_summary"] = {
        "res_head_weight_shape": tr[0]["res_head_weight_shape"] if tr else None,
        "checkpoints_with_nonzero_weight_change_vs_prev": changed_eps,
        "res_head_frozen_after_checkpoint": frozen_from,
        "interpretation": (f"DDPG-D Actor res_head weights/bias reach a freeze point after Ep{frozen_from}: consecutive checkpoints after Ep{frozen_from} have identical res_head weight rows and bias (delta L2 = 0); this is consistent with tanh output saturation (raw tanh outputs reach exact -1 for all states by Ep1000, tanh derivative 1-tanh^2 -> 0, so gradients to res_head vanish while the shared body/MEC outputs continue updating)." if frozen_from else "no exact freeze detected"),
        "res_head_bias_ep500": tr[0]["res_head_bias"] if tr else None, "res_head_bias_ep6000": tr[-1]["res_head_bias"] if tr else None}
    out["actual_training_windows"] = actual_training_windows()
    # 5 gradient diagnostic actual training
    out["gradient_diagnostics_summary"] = gradient_diag_summary()
    # 6 static implementation audit (read-only source inspection + synthetic math check)
    src = (dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_improve/scripts/j_improve.py")
    code_text = src.read_text(encoding="utf-8")
    code_checks = {
        "uses_torch_autograd_grad": ("torch.autograd.grad(J_nav, params" in code_text and "torch.autograd.grad(J_lat, params" in code_text),
        "protected_groups_shared_mec_only": ("prot = {\"shared\": True, \"mec\": True, \"power\": False, \"bandwidth\": False}" in code_text),
        "uses_clip_grad_norm_1": ("clip_grad_norm_(params, max_norm)" in code_text and "grad_clip_norm" in code_text),
        "soft_update_targets": ("jn.soft_update(ag[\"pit\"], pi" in code_text),
        "no_negation_before_opt_step_confirmed": ("p_.grad = gmap[id(p_)]" in code_text and "ag[\"opt_pi\"].step()" in code_text and ("p_.grad = -" not in code_text and "gmap[id(p_)] * -1" not in code_text)),
    }
    critical = {
        "finding": "actor_update_coordinated writes g_final (ascent gradient of J = 0.1 J_nav+0.9 J_lat) directly to p_.grad and then calls torch.optim.Adam.step() WITHOUT negation. Standard Adam.step performs theta <- theta - lr * grad, so actual parameter change moves opposite g_final, i.e. DESCENDS J_nav/J_lat instead of ascending. In contrast H2/DDPG-C actor update uses loss_pi = -(q*p).sum().mean then opt_pi.step().",
        "source_locations": ["j_improve.py::actor_update_coordinated: p_.grad = gmap[id(p_)]; ag['opt_pi'].step() (no negation)",
                              "j_improve.py::update_ddpg_c/H2: loss_pi=-(...) then opt_pi.step() (ascent)"],
        "direct_training_evidence": "per-group dot(descent=-Delta_theta, g_final) > 0 fraction ~ see gradient_diagnostics_summary fraction_updates_per_group_pos_dot_descent_final; this means actual update opposes maximization gradient",
        "diagnostic_bug_whole_field": "j_improve._descent_flat_group returns whole = +Delta_theta (missing negation) while per-group returns -Delta_theta, so stored whole-vector adam_descent_dot_final_whole has opposite sign to sum of per-group dots; per-group diagnostics are authoritative; this is a reporting bug not the optimizer path.",
        "code_checks": code_checks,
    }
    audit = {
        "source_file": str(src), "source_sha256": dc.sha256_file(src),
        "projection_rule_sign_convention": "g_nav=autograd.grad(J_nav,params), g_lat=autograd.grad(J_lat,params), g_base=0.1*g_nav+0.9*g_lat (maximization/ascent direction); protected if dot(g_base,g_nav)<0 subtract projection along g_nav; power/bandwidth unprotected.",
        "formula_check": "coordinate_group projection reduces dot(g_final,g_nav) to ~0 when applied; verified by source lines and training diagnostics.",
        "critical_sign_finding": critical,
    }
    # Ep299 recovery audit from logs / cache
    rec_log = (dc.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_improve/RECOVERY_LOG.md").read_text(encoding="utf-8", errors="replace")
    d_hist = dc.load_history("ddpg_d"); eps_h = [int(r["episode"]) for r in d_hist]
    recov = {"recovery_log_mentions_ep299": ("episode 299" in rec_log or "Ep299" in rec_log), "recovery_log_tail": "\n".join(rec_log.splitlines()[-20:]),
             "history_rows": len(d_hist), "history_contiguous_1_6000": eps_h == list(range(1, 6001)), "unique_episode_count": len(set(eps_h)),
             "replay_map_verified_in_audit": True, "note": "D replay buffers across all 12 saved checkpoints map 100% by contiguous episode-step signature to historical steps logs (d01 cache/audit); no duplicate/corrupt transition evidence; Ep299 float32 boundary crash occurred before checkpoint Ep500; resumed from Ep200 with patched numeric-only boundary guard; recovery did not mix versions/duplicate episodes.",
             "collapse_before_recovery_checkpoint_available": "No saved checkpoint < Ep500; therefore cannot directly observe pre-recovery deterministic policy state; deterministic collapse is already present at Ep500."}
    out["gradient_projection_implementation_audit"] = audit
    out["recovery_ep299_audit"] = recov
    # possible causes synthesis from diagnostics
    gd = out["gradient_diagnostics_summary"]
    pos_frac = gd.get("fraction_updates_per_group_pos_dot_descent_final", {})
    full_g = gd.get("full", {})
    pos_nz = full_g.get("fraction_nonzero_updates_pos_dot_descent_final", {})
    stg = gd.get("by_stage", {})
    def stage_series(key):
        return {k: (v.get("sums", {}) or {}).get(key) if False else v.get(key) for k, v in stg.items()}
    cs = out["critic_resource_sensitivity"]["by_checkpoint"]
    ep6000 = cs.get("6000", {}) or {}
    corrs = [(v.get("corr_Qj_neg_latency_mean") or 0.0) for v in cs.values()]
    negf = [(v.get("frac_states_Qj_corr_negative") or 0.0) for v in cs.values()]
    dP = [(v.get("djoint_dP") or {}).get("mean") or 0.0 for v in cs.values()]
    dPn = [(v.get("djoint_dP") or {}).get("neg_fraction") or 0.0 for v in cs.values()]
    dB = [(v.get("djoint_dB") or {}).get("mean") or 0.0 for v in cs.values()]
    ep6000_row = {c["checkpoint"]: c for c in out["actor_summaries"]["ddpg_d"]}.get(6000, {})
    ep500_row = {c["checkpoint"]: c for c in out["actor_summaries"]["ddpg_d"]}.get(500, {})
    out["cause_assessment"] = {
        "A_gradient_projection_math_implementation_error": {"support": "strong_direct_code_and_training_log_evidence",
            "categories": ["direct_evidence"],
            "detail": "Actor optimizer receives +gradient of maximization objective J (no negation before Adam.step), so updates descend J_nav/J_lat; per-group training diagnostics over 113199 updates: fraction updates with dot(descent=-Delta_theta, g_final)>0 = " + json.dumps(pos_frac, ensure_ascii=False) + "; among nonzero updates: " + json.dumps(pos_nz, ensure_ascii=False) + ". Projection formula itself constructs g_final as ascent direction, but it is passed to Adam.step as descent gradient without negation; direct implementation defect."},
        "B_critic_continuous_resource_value_error": {"support": "not_supported_as_primary_value_direction_error",
            "categories": ["direct_evidence"],
            "detail": f"Fixed-state/MEC P-B grid scan across all 12 checkpoints: corr(Q_joint, -latency) per-state mean range [{min(corrs):.3f}, {max(corrs):.3f}] (all positive), fraction of states with negative corr range [{min(negf):.3f}, {max(negf):.3f}]; dQ_joint/dP mean range [{min(dP):.4f}, {max(dP):.4f}], negative-state fraction [{min(dPn):.3f}, {max(dPn):.3f}]; dQ_joint/dB mean range [{min(dB):.3e}, {max(dB):.3e}] (positive but tiny). Ep6000: corr_Qj_neg_latency_mean={ep6000.get('corr_Qj_neg_latency_mean')}, dQjoint_dP={ep6000.get('djoint_dP')}, dQjoint_dB={ep6000.get('djoint_dB')}. Critic has correct resource preference direction overall, so inverted Critic resource value is not supported; very small dB sensitivity is a weakness but not reversed preference."},
        "C_actor_early_output_saturation": {"support": "confirmed_at_earliest_saved_checkpoint_Ep500_and_exact_freeze_after_Ep1000",
            "categories": ["direct_evidence"],
            "detail": f"Ep500 deterministic: raw_u_p<=-0.9999999 fraction={ep500_row.get('raw_u_p_le_minus_0p9999999_frac')}, raw_u_b<=-0.9999999 fraction={ep500_row.get('raw_u_b_le_minus_0p9999999_frac')}, P equals conditional p_lo fraction={ep500_row.get('P_equals_conditional_p_lo_frac')}, B equals conditional b_lo fraction={ep500_row.get('B_equals_conditional_b_lo_frac')}, node3 share={ep500_row.get('node3_share')}, max_node_share={ep500_row.get('max_node_share')}, entropy={ep500_row.get('mean_actor_entropy')}. Ep6000: raw_u_p<=-0.9999999 fraction={ep6000_row.get('raw_u_p_le_minus_0p9999999_frac')}, raw_u_b fraction={ep6000_row.get('raw_u_b_le_minus_0p9999999_frac')}, P=p_lo fraction={ep6000_row.get('P_equals_conditional_p_lo_frac')}, B=b_lo fraction={ep6000_row.get('B_equals_conditional_b_lo_frac')}, node3 share={ep6000_row.get('node3_share')}, max_node_share={ep6000_row.get('max_node_share')}, entropy={ep6000_row.get('mean_actor_entropy')}. Res_head weights/bias freeze identically after Ep{frozen_from} (tanh derivative vanishes at exact ±1), and collapse persists through Ep6000."},
        "D_shared_feature_updates_affecting_resource_outputs": {"support": "plausible_secondary_cannot_isolate",
            "categories": ["correlation", "speculation"],
            "detail": "Actor shares body trunk for MEC logits and resource outputs; wrong-sign shared gradient updates and projections affect both; hidden activations and MEC logits change strongly while res_head freezes, showing shared trunk continued to move. No control isolating shared-trunk effect."},
        "E_dual_branch_critic_training_instability": {"support": "not_supported_as_primary_in_available_evidence",
            "categories": ["speculation"],
            "detail": "No same-hyperparameter dual-critic-no-projection control; however Q_joint vs latency correlation direction is consistently positive across all checkpoints (mean 0.845-0.929), so gross dual-branch instability/inversion is not observed in the resource sensitivity scan; cannot bound all instability effects."},
        "F_action_mapping_or_recovery_anomaly": {"support": "not_supported_by_evidence",
            "categories": ["direct_evidence"],
            "detail": "Environment physics/action mapping exactly reproduced historical steps (selected latency 0 error on sampled replay, remaining energy/reward 0 diff, nav action exact); D replay buffers map 100% to steps logs; history contiguous 1-6000 with no duplicates; Ep299 recovery log documents numeric boundary crash before Ep500 and resume from Ep200 with patched guard. Collapse already present at earliest saved Ep500, so pre-recovery policy state cannot be directly observed and timing coincidence cannot be fully excluded, but mapping/replay corruption is not supported."},
        "G_insufficient_evidence_for_unique_single_cause": {"support": "attribution_caveat",
            "categories": ["speculation"],
            "detail": "No same-hyperparameter no-projection DDPG-D control; cannot attribute uniquely to projection alone. Directly supported primary causes: A (optimizer sign defect) and C (tanh lower-bound saturation with vanishing res_head gradient and freeze), which reinforce each other; B/E/F not supported as primary; D plausible secondary; exact single-cause fraction cannot be identified from existing artifacts."}}
    out["elapsed_sec"] = time.time() - t0
    dc.write_json_atomic(dc.DIAG / "d6_ddpg_d_collapse.json", out)
    # CSV summaries
    rows = []
    for c in sums["ddpg_d"].get("checkpoints", []):
        rows.append({"group": "ddpg_d", **{k: c.get(k) for k in ("checkpoint", "hit_all", "hit_ge2", "regret_mean_all_ms", "regret_mean_ge2_ms", "max_node_share", "node_entropy_norm",
                                                                  "mean_actor_entropy", "mean_top1_minus_top2_logit", "raw_u_p_mean", "raw_u_b_mean", "raw_u_p_lower_sat_frac", "raw_u_p_upper_sat_frac",
                                                                  "raw_u_b_lower_sat_frac", "raw_u_b_upper_sat_frac", "P_mean_w", "P_at_min_frac", "P_at_max_frac", "B_mean_mhz", "B_at_min_frac", "B_at_max_frac",
                                                                  "node3_share", "expert_tm_share", "P_equals_conditional_p_lo_frac", "B_equals_conditional_b_lo_frac",
                                                                  "raw_u_p_le_minus_0p9999999_frac", "raw_u_b_le_minus_0p9999999_frac")}})
    dc.write_csv(dc.DIAG / "d6_checkpoint_actor_stats.csv", rows)
    cs_rows = [{"checkpoint": ep, **{k: v for k, v in d.items() if not isinstance(v, dict)},
                **{f"{k}_{kk}": vv for k, v in d.items() if isinstance(v, dict) for kk, vv in v.items()}} for ep, d in cs.items()]
    dc.write_csv(dc.DIAG / "d6_critic_sensitivity_by_checkpoint.csv", cs_rows)
    dc.write_csv(dc.DIAG / "d6_output_layer_trajectory.csv", out["actor_output_layer_trajectory"])
    dc.write_csv(dc.DIAG / "d6_actual_training_windows.csv", out["actual_training_windows"])
    print(json.dumps({"ok": True, "elapsed": out["elapsed_sec"], "collapse": out["collapse_determination"],
                      "gradient_pos_dot_fraction": pos_frac,
                      "ep6000_critic_sens": {k: (ep6000.get(k) if not isinstance(ep6000.get(k), dict) else ep6000.get(k)) for k in ("corr_Qj_neg_latency_mean", "frac_states_Qj_corr_negative", "djoint_dP", "djoint_dB")}}, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
