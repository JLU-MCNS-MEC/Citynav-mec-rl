#!/usr/bin/env python3
"""K12-Joint-E necessary offline diagnostics.

- SAC-Hybrid vs SAC-Original first4000: alpha/clamp/entropy/gap/resource/TD/SR/latency.
- DDQN-Branch vs DDQN-Original Ep1000/2000/3000/4000 on K12-B-Diagnostic public states:
  BW/Power Q ranking accuracy, Spearman(Q,-latency), min/max BW highest-Q rates, same-MEC latency regret,
  TD-error improvement, resource slot distributions, action entropies.
- DDPG-A: per-checkpoint/per-window per-node resource outputs, differences, selected node, Q/prob-rank consistency,
  saturation, branch gradients/losses/TD.
- DDPG-B: dual values, losses, TD errors, decomposition error, every-100-update gradient diagnostics.
Outputs under data/ and source CSVs under plots/source/ for Figures 7-10.
"""
from __future__ import annotations
import argparse, csv, gzip, json, math, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); import j_common as jc
import j_action as ja
import j_nets as jn
import e_train as et
from train17c import load_config as base_load_config
from compute17 import uav_compute_ms
from multimodal17 import calculate_uplink_payload_bits

PRIORITY = ["sac_hybrid", "ddqn_branch", "ddpg_a", "ddpg_b"]
PUBLIC_NPZ = Path("/data/citynav_mec/runs/p9_k/k12_joint_b_diagnostic/data/d2_public_states.npz")
BASE_RUN = {
    "sac_original": Path("/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-SAC-Original"),
    "ddqn_original": Path("/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-DDQN-Original"),
    "ddpg_2x256": Path("/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256"),
}
E_RUN = {a: Path(jc.CONFIG["algorithms"][a]["run_dir"]) for a in PRIORITY}


def load_hist(path):
    rows = []
    p = Path(path)
    if p.exists():
        with open(p, encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                try: rows.append(json.loads(ln))
                except Exception: continue
    return rows


def window_mean(rows, lo, hi, key, success_only=False):
    vals = []
    for r in rows:
        e = int(r.get("episode", 0))
        if lo <= e <= hi:
            if success_only and not r.get("success"): continue
            v = r.get(key)
            if isinstance(v, (int, float)) and math.isfinite(float(v)): vals.append(float(v))
    return float(np.mean(vals)) if vals else None


def bool_rate(rows, lo, hi, key):
    vals = []
    for r in rows:
        e = int(r.get("episode", 0))
        if lo <= e <= hi and r.get(key) is not None:
            vals.append(1.0 if r.get(key) else 0.0)
    return float(np.mean(vals)) if vals else None


def blocks500(rows, keys, target=4000):
    out = []
    for start in range(1, target + 1, 500):
        end = start + 499
        b = {"block": start // 500, "start": start, "end": end}
        for k in keys: b[k] = window_mean(rows, start, end, k)
        for k in ("success", "alpha_clamp_high", "alpha_clamp_low"):
            if k == "success": b["sr"] = bool_rate(rows, start, end, "success")
            else: b[k + "_rate"] = bool_rate(rows, start, end, k)
        out.append(b)
    return out


def diagnostics_sac(outdir, srcdir):
    keys = ["sac_alpha", "entropy", "mec_entropy", "power_entropy", "bandwidth_entropy", "entropy_gap", "sac_target_entropy",
            "td_error", "critic_td_error", "loss_q", "loss_pi", "mean_q", "mean_q1", "mean_q2", "mean_power_w", "mean_bandwidth_hz",
            "power_sat95", "bandwidth_sat95", "joint_sat95", "mean_power_exact_max", "mean_bandwidth_exact_max", "max_node_share",
            "avg_single_step_latency_ms"]
    res = {"candidate": {}, "baseline": {}}
    for name, rows, run in [("candidate", load_hist(E_RUN["sac_hybrid"] / "history.jsonl"), E_RUN["sac_hybrid"]),
                            ("baseline", load_hist(BASE_RUN["sac_original"] / "history.jsonl"), BASE_RUN["sac_original"])]:
        if not rows: res[name] = {"n": 0}; continue
        b = blocks500(rows, keys, 4000)
        # entropy gap baseline: entropy - target when gap missing
        for bb in b:
            if bb.get("entropy_gap") is None and bb.get("entropy") is not None and bb.get("sac_target_entropy") is not None:
                bb["entropy_gap"] = bb["entropy"] - bb["sac_target_entropy"]
        res[name] = {"n": len(rows), "blocks": b,
                     "last500": {k: window_mean(rows, 3501, 4000, k) for k in keys},
                     "last500_clamp_high_rate": bool_rate(rows, 3501, 4000, "alpha_clamp_high"),
                     "last500_clamp_low_rate": bool_rate(rows, 3501, 4000, "alpha_clamp_low"),
                     "first500_clamp_high_rate": bool_rate(rows, 1, 500, "alpha_clamp_high"),
                     "last500_sr": bool_rate(rows, 3501, 4000, "success"),
                     "last500_latency_success": window_mean(rows, 3501, 4000, "avg_single_step_latency_ms", success_only=True)}
    jc.write_json_atomic(outdir / "diagnostics_sac.json", res)
    # source csv for figure 7 (blocks)
    rows_csv = []
    for name in ("candidate", "baseline"):
        for bb in res[name].get("blocks", []):
            rows_csv.append({"series": name, "label": "SAC-Hybrid" if name == "candidate" else "SAC-Original",
                             **{k: bb.get(k) for k in ["block", "start", "end", "sac_alpha", "alpha_clamp_high_rate", "alpha_clamp_low_rate",
                                "entropy", "mec_entropy", "power_entropy", "bandwidth_entropy", "entropy_gap", "sac_target_entropy",
                                "td_error", "critic_td_error", "loss_q", "loss_pi", "mean_power_w", "mean_bandwidth_hz", "power_sat95",
                                "bandwidth_sat95", "joint_sat95", "sr", "avg_single_step_latency_ms"]}})
    if rows_csv: jc.write_csv(srcdir / "fig7_sac_diagnostics_source.csv", rows_csv, fieldnames=list(rows_csv[0].keys()))
    return res


# ---------------- DDQN public-state metrics ----------------
def latency_matrices(env_cfg_path):
    z = np.load(PUBLIC_NPZ, allow_pickle=True)
    S = z["s"].astype(np.float32); M = (z["m"] > 0).astype(np.uint8)
    cfg = base_load_config(str(env_cfg_path))
    d_uav = float(uav_compute_ms(cfg)["d_uav_total_ms"])
    payload = float(calculate_uplink_payload_bits(cfg)["uplink_payload_bits"])
    extra = float(ja.EXTRA_UAV_MS)
    N = S.shape[0]; s = S.astype(np.float64)
    Lref = s[:, 77:87] * 400.0
    inf = np.stack([s[:, 8 + 7 * i] * 25.0 for i in range(10)], axis=1)
    up_ref = Lref - d_uav - inf - extra
    valid = (up_ref > 1e-9) & (Lref < 399.999)
    rate_ref = payload / (np.maximum(up_ref, 1e-12) / 1000.0)
    snr_ref = np.power(2.0, np.minimum(rate_ref / 5e6, 60.0)) - 1.0
    noise_ref = ja.noise_power_w(5e6, cfg)
    g = np.where(valid, np.maximum(snr_ref, 0.0) * noise_ref / 0.1, 0.0)
    inf = np.where(valid, inf, 0.0)
    L = np.full((N, 240), np.inf, np.float32); LU = np.full((N, 240), np.inf, np.float32)
    for p_i, P in enumerate(ja.P_SET_W):
        for b_i, B in enumerate(ja.B_SET_HZ):
            noise = ja.noise_power_w(B, cfg)
            snr = P * g / max(noise, 1e-18)
            rate = np.maximum(B * np.log2(1.0 + np.maximum(snr, 0.0)), 1e-15)
            d_up = payload / rate * 1000.0
            Lc = d_uav + d_up + inf + extra
            for m in range(10):
                a = m * 24 + p_i * 6 + b_i
                L[:, a] = Lc[:, m]; LU[:, a] = d_up[:, m]
    Mbool = M > 0
    # validate reconstructed reference action latency against state reference column
    a_ref = [ja.encode_joint_action(m, 1, 2) for m in range(10)]  # P=0.1, B=5MHz
    err = []
    for m in range(10):
        a = a_ref[m]; ok = valid[:, m] & Mbool[:, a]
        if ok.any(): err.append(float(np.max(np.abs(L[ok, a] - Lref[ok, m]))))
    return S, M, L, LU, Mbool, (max(err) if err else None)


def _rankdata(x):
    order = np.argsort(x, kind="mergesort"); ranks = np.empty(len(x), dtype=np.float64)
    xs = x[order]; i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]: j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12: return None
    rx = _rankdata(x); ry = _rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def pairwise_rank_acc(Q3, L3, feas3, axis):
    """Within each line along axis (feasible elements), concordance of Q ordering with -latency."""
    Qs = Q3; Ls = L3
    if axis == 2:  # power: shape [N,10,4,6] -> iterate p pairs per [N,10,6]
        Qs = np.moveaxis(Q3, 2, -1); Ls = np.moveaxis(L3, 2, -1); fs = np.moveaxis(feas3, 2, -1)  # [N,10,6,4]
    elif axis == 3:  # bw -> [N,10,4,6]
        Qs = Q3; Ls = L3; fs = feas3
    else:
        raise ValueError(axis)
    n = Qs.shape[-1]; conc = 0; disc = 0; ties_l = 0
    for i in range(n):
        for j in range(i + 1, n):
            valid = fs[..., i] & fs[..., j] & np.isfinite(Ls[..., i]) & np.isfinite(Ls[..., j]) & np.isfinite(Qs[..., i]) & np.isfinite(Qs[..., j])
            if not valid.any(): continue
            dq = (Qs[..., j] - Qs[..., i])[valid]
            dl = (Ls[..., j] - Ls[..., i])[valid]
            m = np.abs(dl) > 1e-6
            ties_l += int((~m).sum())
            if m.any():
                dq_m = dq[m]; dl_m = dl[m]
                conc += int(np.sum((dq_m * dl_m) < 0))  # lower latency (<0 dl when j faster) should have higher Q (dq>0): product<0
                disc += int(np.sum((dq_m * dl_m) > 0))
    tot = conc + disc
    return {"pairs_compared": int(tot), "concordant": int(conc), "discordant": int(disc),
            "ranking_accuracy": (float(conc / tot) if tot else None), "latency_equal_ignored": int(ties_l)}


def dqn_metrics(Q, QT, L, M):
    N = Q.shape[0]; Q = np.asarray(Q, np.float32); QT = np.asarray(QT, np.float32)
    M = M.astype(bool); Qm = np.where(M, Q, -np.inf); QTm = np.where(M, QT, -np.inf)
    a_g = np.argmax(Qm, axis=1); a_t = np.argmax(QTm, axis=1)
    Lg = L[np.arange(N), a_g]; Lbest = np.min(np.where(M, L, np.inf), axis=1)
    reg = Lg - Lbest
    m_g = a_g // 24
    Lmin_m = np.min(np.where(M.reshape(N, 10, 24), L.reshape(N, 10, 24), np.inf), axis=2)
    Lmin_gm = Lmin_m[np.arange(N), m_g]
    rr = Lg - Lmin_gm
    Q3 = np.where(M.reshape(N, 10, 4, 6), Q.reshape(N, 10, 4, 6), np.nan)
    L3 = np.where(M.reshape(N, 10, 4, 6), L.reshape(N, 10, 4, 6), np.inf)
    f3 = M.reshape(N, 10, 4, 6)
    # monotonicity adjacent (as K12-B diagnostic)
    def adj(axis):
        if axis == "b":
            ml = f3[:, :, :, :-1] & f3[:, :, :, 1:]
            ql = np.where(ml, Q.reshape(N, 10, 4, 6)[:, :, :, :-1], np.nan); qh = np.where(ml, Q.reshape(N, 10, 4, 6)[:, :, :, 1:], np.nan)
        else:
            ml = f3[:, :, :-1, :] & f3[:, :, 1:, :]
            ql = np.where(ml, Q.reshape(N, 10, 4, 6)[:, :, :-1, :], np.nan); qh = np.where(ml, Q.reshape(N, 10, 4, 6)[:, :, 1:, :], np.nan)
        v = np.isfinite(ql) & np.isfinite(qh); d = qh - ql
        return {"n": int(v.sum()), "nondecreasing_rate": float(np.mean(d[v] >= 0)) if v.any() else None,
                "strict_increase_rate": float(np.mean(d[v] > 0)) if v.any() else None}
    def choice(axis, idx):
        Qr = np.where(f3, Q.reshape(N, 10, 4, 6), -np.inf); sel = np.argmax(Qr, axis=axis)
        if axis == 3:
            ft = f3[:, :, :, idx]; ok = (sel == idx) & ft
        else:
            ft = f3[:, :, idx, :]; ok = (sel == idx) & ft
        return {"n": int(ft.sum()), "hit": int(ok.sum()), "rate": float(ok.sum() / ft.sum()) if ft.any() else None}
    sp = []
    rng = np.random.default_rng(42)
    idxs = rng.choice(N, size=min(1000, N), replace=False)
    for i in idxs:
        ii = np.flatnonzero(M[i])
        if len(ii) >= 3:
            r = spearman(Q[i, ii], -L[i, ii])
            if r is not None: sp.append(r)
    # slot distributions & entropies
    pp = a_g % 24 // 6; bb = a_g % 6
    def dist(vals, n):
        p = np.array([np.mean(vals == i) for i in range(n)])
        ent = float(-sum(x * math.log(x) for x in p if x > 0))
        return {str(i): float(p[i]) for i in range(n)}, ent
    pdist, pent = dist(pp, 4); bdist, bent = dist(bb, 6); mdist, ment = dist(m_g, 10)
    od = (Q - QT)[M]
    return {"n_states": int(N), "n_feasible_actions": int(M.sum()),
            "bandwidth_ranking_accuracy": pairwise_rank_acc(Q.reshape(N, 10, 4, 6), L3, f3, 3),
            "power_ranking_accuracy": pairwise_rank_acc(Q.reshape(N, 10, 4, 6), L3, f3, 2),
            "bandwidth_monotonicity": adj("b"), "power_monotonicity": adj("p"),
            "spearman_Q_vs_neg_service_latency": {"mean": float(np.mean(sp)) if sp else None, "median": float(np.median(sp)) if sp else None, "n": len(sp)},
            "max_bandwidth_highest_q_rate": choice(3, 5), "min_bandwidth_highest_q_rate": choice(3, 0),
            "max_power_highest_q_rate": choice(2, 3), "min_power_highest_q_rate": choice(2, 0),
            "same_mec_latency_regret_ms": {"mean": float(np.nanmean(rr)) if np.isfinite(rr).any() else None, "median": float(np.nanmedian(rr)) if np.isfinite(rr).any() else None,
                                           "p90": float(np.nanpercentile(rr, 90)) if np.isfinite(rr).any() else None, "n": int(np.isfinite(rr).sum())},
            "global_latency_regret_ms": {"mean": float(np.nanmean(reg)) if np.isfinite(reg).any() else None, "median": float(np.nanmedian(reg)) if np.isfinite(reg).any() else None},
            "online_target_mean_abs_diff": {"feasible": float(np.mean(np.abs(od))) if od.size else None, "selected": float(np.mean(np.abs(Q[np.arange(N), a_g] - QT[np.arange(N), a_g]))),
                                             "greedy_agreement": float(np.mean(a_g == a_t))},
            "power_slot_distribution": pdist, "bandwidth_slot_distribution": bdist, "mec_node_distribution": mdist,
            "power_slot_entropy": pent, "bandwidth_slot_entropy": bent, "mec_node_entropy": ment}


def eval_q_branch(model, S, device, bs=2048):
    out = np.empty((S.shape[0], 240), np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, S.shape[0], bs):
            x = torch.from_numpy(S[i:i + bs]).to(device)
            out[i:i + bs] = model(x).detach().cpu().numpy()
    return out


class BaselineDQNet(torch.nn.Module):
    def __init__(self, state_dim=159, hidden=(256, 256), n_act=240):
        super().__init__()
        layers = []; inp = state_dim
        for h in hidden: layers += [torch.nn.Linear(inp, h), torch.nn.ReLU()]; inp = h
        layers.append(torch.nn.Linear(inp, n_act)); self.net = torch.nn.Sequential(*layers)
    def forward(self, x): return self.net(x)


def diagnostics_ddqn(outdir, srcdir, device="cuda:0"):
    S, M, L, LU, Mb, lat_err = latency_matrices(jc.CONFIG["training_data"]["env_config"])
    ckpts = [1000, 2000, 3000, 4000]
    rows_csv = []; res = {"public_states": {"n": int(S.shape[0]), "latency_reference_max_error_ms": lat_err}, "candidate": {}, "baseline": {}}
    hist_c = load_hist(E_RUN["ddqn_branch"] / "history.jsonl"); hist_b = load_hist(BASE_RUN["ddqn_original"] / "history.jsonl")
    def hist_win(rows, ep, key, win=200):
        vals = []
        for r in rows:
            e = int(r.get("episode", 0))
            if ep - win + 1 <= e <= ep and r.get(key) is not None:
                v = float(r[key])
                if math.isfinite(v): vals.append(v)
        return float(np.mean(vals)) if vals else None
    cfg = jc.CONFIG["algorithms"]["ddqn_branch"]
    for ep in ckpts:
        # candidate checkpoint
        cpath = E_RUN["ddqn_branch"] / f"stage_{ep}.pt"
        rec = {"episode": ep, "candidate_checkpoint_exists": cpath.exists()}
        if cpath.exists():
            ck = torch.load(cpath, map_location="cpu", weights_only=False)
            q = jn.BranchQNet(159, [256, 256], n_mec=10, n_power=4, n_bw=6).to(device)
            qt = jn.BranchQNet(159, [256, 256], n_mec=10, n_power=4, n_bw=6).to(device)
            q.load_state_dict(ck["policy"]["q"]); qt.load_state_dict(ck["policy"]["qt"])
            Q = eval_q_branch(q, S, device); QT = eval_q_branch(qt, S, device)
            mc = dqn_metrics(Q, QT, L, Mb)
            # branch parts on a subset for figure diagnostics
            with torch.no_grad():
                x = torch.from_numpy(S[:min(512, S.shape[0])]).to(device)
                parts = q.raw_parts(x)
                mc["branch_head_stats"] = {k: {"mean": float(parts[k].mean().cpu()), "std": float(parts[k].std(unbiased=False).cpu())}
                                           for k in ("v", "a_m", "a_p", "a_b")}
                mc["q240_distribution_subset"] = {"mean": float(parts["q240"].mean().cpu()), "std": float(parts["q240"].std(unbiased=False).cpu()),
                                                  "min": float(parts["q240"].min().cpu()), "max": float(parts["q240"].max().cpu()),
                                                  "abs_max": float(parts["q240"].abs().max().cpu())}
            mc["train_td_error_mean_200ep"] = hist_win(hist_c, ep, "td_error")
            mc["train_loss_q_mean_200ep"] = hist_win(hist_c, ep, "loss_q")
            res["candidate"][str(ep)] = mc
            rows_csv.append({"series": "DDQN-Branch", "episode": ep,
                "bw_ranking_accuracy": mc["bandwidth_ranking_accuracy"]["ranking_accuracy"], "power_ranking_accuracy": mc["power_ranking_accuracy"]["ranking_accuracy"],
                "bw_monotonic_nondecreasing_rate": mc["bandwidth_monotonicity"]["nondecreasing_rate"], "power_monotonic_nondecreasing_rate": mc["power_monotonicity"]["nondecreasing_rate"],
                "spearman_q_neg_latency_mean": mc["spearman_Q_vs_neg_service_latency"]["mean"],
                "max_bw_highest_q_rate": mc["max_bandwidth_highest_q_rate"]["rate"], "min_bw_highest_q_rate": mc["min_bandwidth_highest_q_rate"]["rate"],
                "same_mec_latency_regret_mean_ms": mc["same_mec_latency_regret_ms"]["mean"],
                "td_error_mean_200ep": mc["train_td_error_mean_200ep"], "online_target_mae_feasible": mc["online_target_mean_abs_diff"]["feasible"],
                "power_slot_entropy": mc["power_slot_entropy"], "bandwidth_slot_entropy": mc["bandwidth_slot_entropy"],
                "mec_node_entropy": mc["mec_node_entropy"], "q_std": mc["q240_distribution_subset"]["std"]})
        # baseline checkpoint
        bpath = BASE_RUN["ddqn_original"] / f"stage_{ep}.pt"
        brec = {"episode": ep, "baseline_checkpoint_exists": bpath.exists()}
        if bpath.exists():
            ckb = torch.load(bpath, map_location="cpu", weights_only=False)
            qb = BaselineDQNet().to(device); qtb = BaselineDQNet().to(device)
            qb.load_state_dict(ckb["policy"]["q"]); qtb.load_state_dict(ckb["policy"]["qt"])
            Qb = eval_q_branch(qb, S, device); QTb = eval_q_branch(qtb, S, device)
            mb = dqn_metrics(Qb, QTb, L, Mb)
            mb["train_td_error_mean_200ep"] = hist_win(hist_b, ep, "td_error")
            mb["train_loss_q_mean_200ep"] = hist_win(hist_b, ep, "loss_q")
            res["baseline"][str(ep)] = mb
            rows_csv.append({"series": "DDQN-Original", "episode": ep,
                "bw_ranking_accuracy": mb["bandwidth_ranking_accuracy"]["ranking_accuracy"], "power_ranking_accuracy": mb["power_ranking_accuracy"]["ranking_accuracy"],
                "bw_monotonic_nondecreasing_rate": mb["bandwidth_monotonicity"]["nondecreasing_rate"], "power_monotonic_nondecreasing_rate": mb["power_monotonicity"]["nondecreasing_rate"],
                "spearman_q_neg_latency_mean": mb["spearman_Q_vs_neg_service_latency"]["mean"],
                "max_bw_highest_q_rate": mb["max_bandwidth_highest_q_rate"]["rate"], "min_bw_highest_q_rate": mb["min_bandwidth_highest_q_rate"]["rate"],
                "same_mec_latency_regret_mean_ms": mb["same_mec_latency_regret_ms"]["mean"],
                "td_error_mean_200ep": mb["train_td_error_mean_200ep"], "online_target_mae_feasible": mb["online_target_mean_abs_diff"]["feasible"],
                "power_slot_entropy": mb["power_slot_entropy"], "bandwidth_slot_entropy": mb["bandwidth_slot_entropy"],
                "mec_node_entropy": mb["mec_node_entropy"], "q_std": None})
        print("DDQN diag ep", ep, "cand_ready", cpath.exists(), "base_ready", bpath.exists(), flush=True)
    jc.write_json_atomic(outdir / "diagnostics_ddqn.json", res)
    if rows_csv:
        jc.write_csv(srcdir / "fig8_ddqn_diagnostics_source.csv", rows_csv, fieldnames=list(rows_csv[0].keys()))
    # slot distribution CSV
    slot_rows = []
    for series, dct in [("DDQN-Branch", res["candidate"]), ("DDQN-Original", res["baseline"])]:
        for ep, m in dct.items():
            for p, v in m["power_slot_distribution"].items(): slot_rows.append({"series": series, "episode": int(ep), "kind": "power", "slot": p, "fraction": v})
            for b, v in m["bandwidth_slot_distribution"].items(): slot_rows.append({"series": series, "episode": int(ep), "kind": "bandwidth", "slot": b, "fraction": v})
            for mm, v in m["mec_node_distribution"].items(): slot_rows.append({"series": series, "episode": int(ep), "kind": "mec", "slot": mm, "fraction": v})
    if slot_rows: jc.write_csv(srcdir / "fig8_ddqn_slot_distributions_source.csv", slot_rows)
    return res


def diagnostics_ddpg_a(outdir, srcdir, device="cuda:0"):
    rows = load_hist(E_RUN["ddpg_a"] / "history.jsonl")
    keys = ["node_power_range_mean", "node_bandwidth_range_mean", "selected_node_power_mean", "selected_node_bandwidth_mean",
            "selected_node_q_mean", "prob_q_spearman", "prob_q_top1_agreement", "conditional_node_power_sat95",
            "conditional_node_bandwidth_sat95", "conditional_node_joint_sat95", "grad_power_head", "grad_bw_head", "grad_mec_head",
            "grad_q", "grad_pi", "loss_q", "loss_pi", "td_error", "mean_power_w", "mean_bandwidth_hz", "power_sat95",
            "bandwidth_sat95", "joint_sat95", "max_node_share", "avg_single_step_latency_ms"]
    bl = blocks500(rows, keys, 6000)
    res = {"n": len(rows), "blocks500": bl, "checkpoint_eval": {}}
    # checkpoint eval on own offline states (contains p_lo/b_lo/node_mask/state)
    off_rows = []
    offp = E_RUN["ddpg_a"] / "offline_states.jsonl"
    if offp.exists():
        for ln in open(offp, encoding="utf-8", errors="replace"):
            ln = ln.strip()
            if not ln: continue
            try: off_rows.append(json.loads(ln))
            except Exception: continue
    ckpts = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000]
    ck_rows = []
    for ep in ckpts:
        cpath = E_RUN["ddpg_a"] / f"stage_{ep}.pt"
        if not (cpath.exists() and off_rows):
            res["checkpoint_eval"][str(ep)] = {"exists": cpath.exists(), "offline_states": len(off_rows)}; continue
        ck = torch.load(cpath, map_location="cpu", weights_only=False)
        pi = jn.JointActorConditional(159, [256, 256], n_mec=10).to(device)
        pi.load_state_dict(ck["policy"]["pi"])
        q = jn.JointCritic(159, [256, 256], n_mec=10).to(device); q.load_state_dict(ck["policy"]["q"])
        sel = off_rows[:min(len(off_rows), 400)]
        S = np.asarray([r["state"] for r in sel], np.float32)
        NM = np.asarray([r["node_mask"] for r in sel], np.float32)
        p_lo = np.asarray([r["p_lo"] for r in sel], np.float32); b_lo = np.asarray([r["b_lo"] for r in sel], np.float32)
        with torch.no_grad():
            x = torch.from_numpy(S).to(device)
            o = pi(x)
            p = jn.masked_softmax(o["logits"], torch.from_numpy(NM).to(device))
            uP = o["raw_u_p_nodes"]; uB = o["raw_u_b_nodes"]
            plo = torch.from_numpy(p_lo).to(device); blo = torch.from_numpy(b_lo).to(device)
            Pn = plo + 0.5 * (uP + 1.0) * (ja.P_MAX_W - plo)
            Bn = blo + 0.5 * (uB + 1.0) * (ja.B_MAX_HZ - blo)
            qa, _, _, _, _ = et.q_all_mec_conditional(q, x, plo, blo, uP, uB)
            feas = torch.from_numpy(NM).to(device) > 0.5
            a_sel = torch.argmax(p, 1)
            selP = Pn.gather(1, a_sel[:, None]).squeeze(1); selB = Bn.gather(1, a_sel[:, None]).squeeze(1); selQ = qa.gather(1, a_sel[:, None]).squeeze(1)
            # per-node stats over feasible entries
            pmeans = []; pstds = []; bmeans = []; bstds = []
            for m_i in range(10):
                mv = feas[:, m_i]
                if mv.any():
                    pmeans.append(float(Pn[mv, m_i].mean().cpu())); pstds.append(float(Pn[mv, m_i].std(unbiased=False).cpu()))
                    bmeans.append(float(Bn[mv, m_i].mean().cpu())); bstds.append(float(Bn[mv, m_i].std(unbiased=False).cpu()))
                else: pmeans.append(None); pstds.append(None); bmeans.append(None); bstds.append(None)
            cntf = feas.sum(1)
            prange = (torch.where(feas, Pn, torch.full_like(Pn, -1e9)).max(1).values - torch.where(feas, Pn, torch.full_like(Pn, 1e9)).min(1).values)[cntf >= 1]
            brange = (torch.where(feas, Bn, torch.full_like(Bn, -1e9)).max(1).values - torch.where(feas, Bn, torch.full_like(Bn, 1e9)).min(1).values)[cntf >= 1]
            selm = a_sel.cpu().numpy()
            sel_dist = {str(i): float(np.mean(selm == i)) for i in range(10)}
            # probability vs Q rank
            sps = []; agree = 0; nv = 0
            p_np = p.cpu().numpy(); q_np = qa.cpu().numpy(); f_np = feas.cpu().numpy()
            for bi in range(len(sel)):
                idx = np.flatnonzero(f_np[bi])
                if len(idx) < 2: continue
                rr = spearman(p_np[bi, idx], q_np[bi, idx])
                if rr is not None: sps.append(rr)
                agree += int(idx[np.argmax(p_np[bi, idx])] == idx[np.argmax(q_np[bi, idx])]); nv += 1
            allP = Pn[feas]; allB = Bn[feas]
            rec = {"exists": True, "n_states": len(sel), "node_power_means": pmeans, "node_power_stds": pstds,
                   "node_bandwidth_means": bmeans, "node_bandwidth_stds": bstds,
                   "node_power_range_mean": float(prange.mean().cpu()) if prange.numel() else None,
                   "node_bandwidth_range_mean": float(brange.mean().cpu()) if brange.numel() else None,
                   "selected_node_power_mean": float(selP.mean().cpu()), "selected_node_bandwidth_mean": float(selB.mean().cpu()),
                   "selected_node_q_mean": float(selQ.mean().cpu()), "selected_node_distribution": sel_dist,
                   "prob_q_spearman_mean": float(np.mean(sps)) if sps else None, "prob_q_top1_agreement": agree / nv if nv else None,
                   "conditional_power_sat95": float((allP >= 0.95 * ja.P_MAX_W).float().mean().cpu()) if allP.numel() else None,
                   "conditional_bandwidth_sat95": float((allB >= 0.95 * ja.B_MAX_HZ).float().mean().cpu()) if allB.numel() else None}
        res["checkpoint_eval"][str(ep)] = rec
        ck_rows.append({"episode": ep, **{k: rec[k] for k in ["node_power_range_mean", "node_bandwidth_range_mean", "selected_node_power_mean",
                                                               "selected_node_bandwidth_mean", "prob_q_spearman_mean", "prob_q_top1_agreement"]},
                        "conditional_power_sat95": rec["conditional_power_sat95"], "conditional_bandwidth_sat95": rec["conditional_bandwidth_sat95"]})
    jc.write_json_atomic(outdir / "diagnostics_ddpg_a.json", res)
    # source CSVs
    if bl:
        jc.write_csv(srcdir / "fig9_ddpg_a_blocks_source.csv", [{"algorithm": "DDPG-A", **{k: b.get(k) for k in b}} for b in bl])
    if ck_rows: jc.write_csv(srcdir / "fig9_ddpg_a_checkpoint_source.csv", ck_rows, fieldnames=list(ck_rows[0].keys()))
    return res


def diagnostics_ddpg_b(outdir, srcdir):
    rows = load_hist(E_RUN["ddpg_b"] / "history.jsonl")
    keys = ["mean_q_nav", "mean_q_lat", "mean_q_joint", "mean_target_q_nav", "mean_target_q_lat", "td_error_nav", "td_error_lat",
            "loss_nav", "loss_lat", "loss_critic", "loss_pi", "grad_q", "grad_pi", "mean_r_nav", "mean_r_lat",
            "reward_decomposition_error_max", "reward_decomposition_episode_max_error", "td_error", "critic_shared_trunk_grad_norm",
            "critic_q_nav_head_grad_norm", "critic_q_lat_head_grad_norm", "diag_nav_grad_norm", "diag_lat_grad_norm",
            "diag_joint_grad_norm", "diag_weighted_combo_grad_norm", "diag_weighted_over_0.1nav_plus_0.9lat",
            "diag_nav_lat_grad_cosine", "diag_nav_lat_grad_conflict_element_fraction", "diag_actor_shared_trunk_grad_norm_nav",
            "diag_actor_shared_trunk_grad_norm_lat", "diag_actor_shared_trunk_grad_norm_joint"]
    bl = blocks500(rows, keys, 6000)
    # extract every-100-update diagnostic rows from updates log
    diag_rows = []
    up = E_RUN["ddpg_b"] / "updates.jsonl.gz"
    if up.exists():
        with gzip.open(up, "rt", encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                try: r = json.loads(ln)
                except Exception: continue
                if r.get("diag_nav_grad_norm") is not None:
                    diag_rows.append({"update_id": r.get("update_id"), "episode": r.get("episode"),
                        **{k: r.get(k) for k in ["diag_nav_grad_norm", "diag_lat_grad_norm", "diag_joint_grad_norm",
                           "diag_weighted_combo_grad_norm", "diag_unweighted_sum_grad_norm", "diag_weighted_over_0.1nav_plus_0.9lat",
                           "diag_weighted_over_unweighted_sum", "diag_nav_lat_grad_cosine", "diag_nav_lat_grad_conflict_element_fraction",
                           "diag_actor_shared_trunk_grad_norm_nav", "diag_actor_shared_trunk_grad_norm_lat", "diag_actor_shared_trunk_grad_norm_joint",
                           "td_error_nav", "td_error_lat", "loss_nav", "loss_lat"]},
                        "stage_value_errors": r.get("diag_stage_value_errors")})
    res = {"n": len(rows), "blocks500": bl, "diag_every100_updates": diag_rows, "n_diag_rows": len(diag_rows),
           "decomposition_max_error": max([abs(float(r.get("reward_decomposition_error_max") or 0)) for r in rows if r.get("reward_decomposition_error_max") is not None] + [abs(float(r.get("reward_decomposition_episode_max_error") or 0)) for r in rows if r.get("reward_decomposition_episode_max_error") is not None] + [0.0]),
           "td_error_nav_mean": float(np.mean([r["td_error_nav"] for r in rows if isinstance(r.get("td_error_nav"), (int, float))])) if any(isinstance(r.get("td_error_nav"), (int, float)) for r in rows) else None,
           "td_error_lat_mean": float(np.mean([r["td_error_lat"] for r in rows if isinstance(r.get("td_error_lat"), (int, float))])) if any(isinstance(r.get("td_error_lat"), (int, float)) for r in rows) else None}
    jc.write_json_atomic(outdir / "diagnostics_ddpg_b.json", res)
    if bl:
        jc.write_csv(srcdir / "fig10_ddpg_b_blocks_source.csv", [{"algorithm": "DDPG-B", **{k: b.get(k) for k in b}} for b in bl])
    if diag_rows:
        flat = []
        for r in diag_rows:
            rr = {k: v for k, v in r.items() if k != "stage_value_errors"}
            flat.append(rr)
        jc.write_csv(srcdir / "fig10_ddpg_b_grad_diag_source.csv", flat, fieldnames=list(flat[0].keys()))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--skip-dqn-public", action="store_true")
    args = ap.parse_args()
    outdir = jc.DATA; srcdir = jc.SRC; outdir.mkdir(parents=True, exist_ok=True); srcdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    summary = {"time": jc.now_bjt(), "experiment": jc.EXP}
    summary["sac"] = diagnostics_sac(outdir, srcdir)
    if not args.skip_dqn_public and PUBLIC_NPZ.exists() and (E_RUN["ddqn_branch"] / "stage_4000.pt").exists():
        summary["ddqn"] = diagnostics_ddqn(outdir, srcdir, args.device)
    else:
        summary["ddqn"] = {"skipped": True, "reason": "public states or stage_4000 checkpoint unavailable"}
    summary["ddpg_a"] = diagnostics_ddpg_a(outdir, srcdir, args.device)
    summary["ddpg_b"] = diagnostics_ddpg_b(outdir, srcdir)
    jc.write_json_atomic(outdir / "diagnostics_summary.json", summary)
    print(json.dumps({"ok": True, "summary": str(outdir / "diagnostics_summary.json"),
                      "sac_n": summary["sac"]["candidate"].get("n"), "ddpg_b_diag_rows": summary["ddpg_b"]["n_diag_rows"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
