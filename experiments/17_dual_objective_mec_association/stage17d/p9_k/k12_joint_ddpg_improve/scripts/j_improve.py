#!/usr/bin/env python3
"""DDPG-C Expert-Shared Structured Critic and DDPG-D Dual-Objective Gradient Coordination.

Implements exact K10-A reward decomposition (verbatim from validated K12-Joint-E
DDPG-B `decompose_k10a_step`), critic updates, actor candidate Q evaluation and
the DDPG-D protected-gradient projection with per-update diagnostics.
"""
from __future__ import annotations
import math
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F

import j_common as jc
import j_action as ja
import j_nets as jn

EPS_COS = 1e-12
EPS_NORM = 1e-12
EPS_PROJ = 1e-12
EXPERT_INDICES = [int(x) for x in jc.CONFIG["common"]["node_expert_indices"]]


def _param_grad_norm(params):
    tot = 0.0
    for p in params:
        if p.grad is not None:
            tot += float(p.grad.detach().pow(2).sum())
    return math.sqrt(tot)


def decompose_k10a_step(r_original, rl, term, done, success, T):
    """Unweighted K10-A decomposition: r_original = 0.1*r_nav + 0.9*r_lat.

    Verbatim copy of validated K12-Joint-E DDPG-B implementation:
    r_nav = 1[done & success & T>0];
    r_lat = r_lat_raw / 0.9 + 1[done & T>0];
    zero-service terminal: both 0. Raises if identity error > 1e-7.
    """
    D = bool(done); S = bool(success); T = int(T); r0 = float(r_original); rl = float(rl)
    if D and T <= 0:
        rn = 0.0; rla = 0.0
    else:
        rn = 1.0 if (D and S and T > 0) else 0.0
        rla = rl / 0.9 + (1.0 if (D and T > 0) else 0.0)
    exp_term = (0.9 + 0.1 * (1.0 if S else 0.0)) if (D and T > 0) else 0.0
    weighted = 0.1 * rn + 0.9 * rla
    err = max(abs((rl + exp_term) - r0), abs(weighted - r0))
    if err > 1e-7:
        raise RuntimeError(f"reward decomposition identity failed err={err} r0={r0} rl={rl} term={exp_term} D={D} S={S} T={T} rn={rn} rla={rla}")
    return rn, rla, err


def expert_tensor(device):
    return torch.as_tensor(EXPERT_INDICES, dtype=torch.long, device=device)


def _make_action_vec(mec, pn, bn):
    return jn.make_action_vector_onehot(mec, pn, bn)


def _candidate_action_vectors(s, p_lo, b_lo, u_p, u_b):
    Bsz = s.shape[0]
    P = p_lo + 0.5 * (u_p[:, None] + 1.0) * (ja.P_MAX_W - p_lo)
    Bw = b_lo + 0.5 * (u_b[:, None] + 1.0) * (ja.B_MAX_HZ - b_lo)
    pn = torch.clamp((P - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W), 0.0, 1.0)
    bn = torch.clamp((Bw - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ), 0.0, 1.0)
    s_exp = s[:, None, :].expand(Bsz, 10, s.shape[1]).reshape(Bsz * 10, s.shape[1])
    act = torch.zeros(Bsz * 10, 12, device=s.device, dtype=torch.float32)
    act[:, :10] = torch.eye(10, device=s.device, dtype=torch.float32).repeat(Bsz, 1)
    act[:, 10] = pn.reshape(-1); act[:, 11] = bn.reshape(-1)
    return P, Bw, pn, bn, s_exp, act


def q_all_mec_expert(qnet, s, p_lo, b_lo, u_p, u_b, expert_idx=None):
    """DDPG-C candidate values for all 10 MEC nodes. Returns q_nav[B,10], q_lat[B,10], P[B,10], Bw[B,10]."""
    Bsz = s.shape[0]
    if expert_idx is None: expert_idx = expert_tensor(s.device)
    P, Bw, pn, bn, s_exp, act = _candidate_action_vectors(s, p_lo, b_lo, u_p, u_b)
    e = torch.as_tensor(expert_idx, dtype=torch.long, device=s.device)
    e_exp = e[None, :].expand(Bsz, 10).reshape(-1)
    out = qnet(s_exp, e_exp, act)
    return out["q_nav"].reshape(Bsz, 10), out["q_lat"].reshape(Bsz, 10), P, Bw


def q_all_mec_dual(qnet, s, p_lo, b_lo, u_p, u_b):
    """DDPG-D/dual-critic candidate values for all 10 MEC nodes (full action input to both branches)."""
    Bsz = s.shape[0]
    P, Bw, pn, bn, s_exp, act = _candidate_action_vectors(s, p_lo, b_lo, u_p, u_b)
    out = qnet(s_exp, act)
    return out["q_nav"].reshape(Bsz, 10), out["q_lat"].reshape(Bsz, 10), P, Bw


def same_expert_q_diagnostics(q_nav_m, q_lat_m, mask):
    """Compare critic candidate values for node pairs sharing the same expert (0-5,1-6,2-7,3-8,4-9)."""
    pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
    qn = q_nav_m.detach(); ql = q_lat_m.detach(); mk = mask.detach() > 0.5
    nav_diffs = []; lat_diffs = []; lat_ranges = []
    for a, b in pairs:
        nav_diffs.append((qn[:, a] - qn[:, b]).abs())
        both = mk[:, a] & mk[:, b]
        if bool(both.any()):
            da = (ql[both, a] - ql[both, b]).abs()
            lat_diffs.append(da)
            lat_ranges.append(torch.maximum(ql[both, a], ql[both, b]) - torch.minimum(ql[both, a], ql[both, b]))
    out = {
        "c_same_expert_qnav_absdiff_mean": float(torch.cat(nav_diffs).mean()) if nav_diffs else None,
        "c_same_expert_qnav_absdiff_max": float(torch.cat(nav_diffs).max()) if nav_diffs else None,
        "c_same_expert_qlat_absdiff_mean": float(torch.cat(lat_diffs).mean()) if lat_diffs else None,
        "c_same_expert_qlat_absdiff_max": float(torch.cat(lat_diffs).max()) if lat_diffs else None,
        "c_same_expert_qlat_range_mean": float(torch.cat(lat_ranges).mean()) if lat_ranges else None,
        "c_same_expert_pair_samples": int(sum(len(x) for x in lat_diffs)),
    }
    return out


def _group_slices(pi):
    """Actor parameter group layout for H2 12-d actor (body, mec_head, res_head)."""
    body_ps = list(pi.body.parameters()); mec_ps = list(pi.mec_head.parameters())
    res_w = pi.res_head.weight; res_b = pi.res_head.bias
    all_ps = list(pi.parameters())
    ids = {id(p) for p in all_ps}
    if any(id(p) not in ids for p in body_ps + mec_ps + [res_w, res_b]):
        raise ValueError("unexpected actor parameter structure")
    if len(all_ps) != len(body_ps) + len(mec_ps) + 2:
        raise ValueError("actor must have exactly body + mec_head + res_head parameters for group gradient coordination")
    in_dim = res_w.shape[1]
    return {"body_ps": body_ps, "mec_ps": mec_ps, "res_w": res_w, "res_b": res_b, "in_dim": in_dim, "all_ps": all_ps}


def _flat_group(glist, layout):
    """Extract flatten vectors per group from a list of per-param gradients (same order as pi.parameters())."""
    all_ps = layout["all_ps"]; id_to_g = {id(p): g for p, g in zip(all_ps, glist)}
    def cat(ps):
        vs = [id_to_g[id(p)].reshape(-1) for p in ps]
        return torch.cat(vs) if vs else torch.zeros(0, device=all_ps[0].device)
    res_w_g = id_to_g[id(layout["res_w"])]; res_b_g = id_to_g[id(layout["res_b"])]
    power = torch.cat([res_w_g[0].reshape(-1), res_b_g[0:1].reshape(-1)])
    bw = torch.cat([res_w_g[1].reshape(-1), res_b_g[1:2].reshape(-1)])
    whole = torch.cat([getattr_reshape(id_to_g[id(p)]) for p in all_ps])
    return {"shared": cat(layout["body_ps"]), "mec": cat(layout["mec_ps"]), "power": power,
            "bandwidth": bw, "whole": whole}


def getattr_reshape(t):
    return t.reshape(-1)


def _descent_flat_group(delta_params, layout):
    """Flatten actual parameter change delta (theta_after - theta_before) per group (descent direction = -delta).

    delta_params must be ordered exactly as layout['all_ps'] (body params, mec params, res_head.weight, res_head.bias).
    """
    nb = len(layout["body_ps"]); nm = len(layout["mec_ps"])
    body_d = [-delta_params[i] for i in range(nb)]
    mec_d = [-delta_params[nb + i] for i in range(nm)]
    res_w_d = (-delta_params[nb + nm]).reshape(layout["res_w"].shape)
    res_b_d = (-delta_params[nb + nm + 1]).reshape(layout["res_b"].shape)
    shared = torch.cat(body_d) if body_d else torch.zeros(0, device=layout["all_ps"][0].device)
    mec = torch.cat(mec_d) if mec_d else torch.zeros(0, device=layout["all_ps"][0].device)
    power = torch.cat([res_w_d[0].reshape(-1), res_b_d[0:1].reshape(-1)])
    bw = torch.cat([res_w_d[1].reshape(-1), res_b_d[1:2].reshape(-1)])
    whole = torch.cat([t.reshape(-1) for t in delta_params])
    return {"shared": shared, "mec": mec, "power": power, "bandwidth": bw, "whole": whole}


def coordinate_group(g_nav, g_lat, protected, eps_proj=EPS_PROJ, eps_cos=EPS_COS, eps_norm=EPS_NORM):
    """Gradient coordination for one parameter group (maximization direction convention)."""
    nn = float(g_nav.norm()); nl = float(g_lat.norm())
    g_base = 0.1 * g_nav + 0.9 * g_lat
    nb = float(g_base.norm())
    dot_nl = float(torch.dot(g_nav, g_lat))
    valid = (nn > eps_norm) and (nl > eps_norm)
    cos = dot_nl / (nn * nl + eps_cos) if valid else None
    conflict_flag = bool(valid and dot_nl < 0.0)
    elem_conf = float(((g_nav * g_lat) < 0).float().mean()) if g_nav.numel() > 0 else None
    dot_bn = float(torch.dot(g_base, g_nav))
    base_harm = bool(dot_bn < 0.0)
    applied = False; coef = 0.0; g_final = g_base.clone()
    if bool(protected) and base_harm and nn > eps_norm:
        coef = dot_bn / (nn * nn + eps_proj)
        g_final = g_base - coef * g_nav
        applied = True
    nf = float(g_final.norm())
    dot_fn = float(torch.dot(g_final, g_nav)); dot_fl = float(torch.dot(g_final, g_lat))
    dot_before_lat = float(torch.dot(g_base, g_lat)); dot_after_lat = float(torch.dot(g_final, g_lat))
    diff = g_final - g_base
    corr_norm = float(diff.norm()); corr_rel = corr_norm / (nb + eps_proj)
    return {"gradient_norm_nav": nn, "gradient_norm_lat": nl,
            "weighted_gradient_norm_nav": 0.1 * nn, "weighted_gradient_norm_lat": 0.9 * nl,
            "gradient_dot_product": dot_nl, "cosine_similarity": cos,
            "conflict_flag_nav_lat": conflict_flag, "conflict_element_fraction": elem_conf,
            "gradient_norm_base": nb, "dot_base_nav": dot_bn, "base_harm_nav_flag": base_harm,
            "projection_applied": applied, "projection_coefficient": float(coef),
            "gradient_norm_before_projection": nb, "gradient_norm_after_projection": nf,
            "dot_before_nav": dot_bn, "dot_after_nav": dot_fn,
            "dot_before_lat": dot_before_lat, "dot_after_lat": dot_after_lat,
            "correction_norm": corr_norm, "correction_relative": corr_rel,
            "g_final": g_final, "g_base": g_base, "g_nav": g_nav, "g_lat": g_lat}


def _scatter_group_grads(layout, finals):
    all_ps = layout["all_ps"]; body_ps = layout["body_ps"]; mec_ps = layout["mec_ps"]
    in_dim = layout["in_dim"]; res_w = layout["res_w"]; res_b = layout["res_b"]
    gmap = {}
    off = 0
    for p in body_ps:
        n = p.numel(); gmap[id(p)] = finals["shared"][off:off + n].reshape(p.shape).clone(); off += n
    off = 0
    for p in mec_ps:
        n = p.numel(); gmap[id(p)] = finals["mec"][off:off + n].reshape(p.shape).clone(); off += n
    pw = finals["power"]; bw = finals["bandwidth"]
    gmap[id(res_w)] = torch.stack([pw[:in_dim].reshape(res_w[0].shape), bw[:in_dim].reshape(res_w[1].shape)], dim=0).clone()
    gmap[id(res_b)] = torch.stack([pw[in_dim:in_dim + 1].reshape(()), bw[in_dim:in_dim + 1].reshape(())], dim=0).clone()
    return gmap


def actor_update_coordinated(ag, s, mask, p_lo, b_lo, cfg, step=True):
    """DDPG-D actor update with protected shared/MEC gradient projection.

    Returns (metrics, diag). Does not touch critic parameters or critic gradients;
    writes final actor gradients, clips global actor gradient norm and steps Adam.
    """
    pi = ag["pi"]; q = ag["q"]
    out = pi(s)
    p = jn.masked_softmax(out["logits"], mask)
    u_p = out["raw_u_p"]; u_b = out["raw_u_b"]
    qnav_m, qlat_m, P_nodes, B_nodes = q_all_mec_dual(q, s, p_lo, b_lo, u_p, u_b)
    J_nav = (p * qnav_m).sum(1).mean()
    J_lat = (p * qlat_m).sum(1).mean()
    J_base = 0.1 * J_nav + 0.9 * J_lat
    params = list(pi.parameters())
    g_nav_raw = torch.autograd.grad(J_nav, params, retain_graph=True, allow_unused=True)
    g_lat_raw = torch.autograd.grad(J_lat, params, retain_graph=True, allow_unused=True)
    g_nav_list = [g if g is not None else torch.zeros_like(p_) for p_, g in zip(params, g_nav_raw)]
    g_lat_list = [g if g is not None else torch.zeros_like(p_) for p_, g in zip(params, g_lat_raw)]
    layout = _group_slices(pi)
    gv_nav = _flat_group(g_nav_list, layout); gv_lat = _flat_group(g_lat_list, layout)
    prot = {"shared": True, "mec": True, "power": False, "bandwidth": False}
    stats = {}; finals = {}
    for g in ("shared", "mec", "power", "bandwidth"):
        st = coordinate_group(gv_nav[g], gv_lat[g], prot[g])
        finals[g] = st.pop("g_final")
        for _tk in ("g_base", "g_nav", "g_lat"): st.pop(_tk, None)
        stats[g] = st
    # whole-vector raw statistics (before projection), then actual final vector statistics
    gbase_whole = 0.1 * gv_nav["whole"] + 0.9 * gv_lat["whole"]
    _in = layout["in_dim"]
    gfinal_whole = torch.cat([finals["shared"], finals["mec"],
                              finals["power"][:_in].reshape(-1), finals["bandwidth"][:_in].reshape(-1),
                              finals["power"][_in:_in + 1].reshape(-1), finals["bandwidth"][_in:_in + 1].reshape(-1)])
    nn_w = float(gv_nav["whole"].norm()); nl_w = float(gv_lat["whole"].norm())
    dot_nl_w = float(torch.dot(gv_nav["whole"], gv_lat["whole"]))
    nb_w = float(gbase_whole.norm()); nf_w = float(gfinal_whole.norm())
    dot_bn_w = float(torch.dot(gbase_whole, gv_nav["whole"]))
    dot_fn_w = float(torch.dot(gfinal_whole, gv_nav["whole"]))
    dot_fl_w = float(torch.dot(gfinal_whole, gv_lat["whole"]))
    valid_w = (nn_w > EPS_NORM and nl_w > EPS_NORM)
    whole = {
        "actor_gradient_norm_nav": nn_w, "actor_gradient_norm_lat": nl_w,
        "actor_weighted_gradient_norm_nav": 0.1 * nn_w, "actor_weighted_gradient_norm_lat": 0.9 * nl_w,
        "actor_gradient_dot_product": dot_nl_w,
        "actor_cosine_similarity": (dot_nl_w / (nn_w * nl_w + EPS_COS)) if valid_w else None,
        "actor_conflict_flag_nav_lat": bool(valid_w and dot_nl_w < 0.0),
        "actor_conflict_element_fraction": float(((gv_nav["whole"] * gv_lat["whole"]) < 0).float().mean()) if gv_nav["whole"].numel() else None,
        "actor_base_gradient_norm": nb_w, "actor_dot_base_nav": dot_bn_w,
        "actor_base_harm_nav_flag": bool(dot_bn_w < 0.0),
        "actor_projection_any": bool(stats["shared"]["projection_applied"] or stats["mec"]["projection_applied"]),
        "actor_gradient_norm_before_projection": nb_w, "actor_gradient_norm_after_projection": nf_w,
        "actor_dot_before_nav": dot_bn_w, "actor_dot_after_nav": dot_fn_w,
        "actor_dot_before_lat": float(torch.dot(gbase_whole, gv_lat["whole"])),
        "actor_dot_after_lat": dot_fl_w,
        "actor_correction_norm": float((gfinal_whole - gbase_whole).norm()),
        "actor_correction_relative": float((gfinal_whole - gbase_whole).norm()) / (nb_w + EPS_PROJ),
    }
    # write final gradients to actor parameters only
    gmap = _scatter_group_grads(layout, finals)
    for p_ in params:
        if id(p_) not in gmap: raise RuntimeError("missing actor gradient in scatter")
        p_.grad = gmap[id(p_)]
    # clip and step
    max_norm = float(cfg.get("grad_clip_norm", 1.0))
    theta_before = [p_.detach().clone().reshape(-1) for p_ in params]
    total_norm = float(torch.nn.utils.clip_grad_norm_(params, max_norm))
    clip_ratio = min(1.0, max_norm / (total_norm + EPS_NORM)) if total_norm > 0 else 1.0
    clip_applied = bool(total_norm > max_norm)
    if not math.isfinite(total_norm): raise FloatingPointError("nonfinite DDPG-D coordinated actor grad")
    if step:
        ag["opt_pi"].step()
        ag["actor_updates"] = int(ag.get("actor_updates", 0)) + 1
        jn.soft_update(ag["pit"], pi, float(cfg["tau"]))
        ag["target_updates"] = int(ag.get("target_updates", 0)) + 1
    theta_after = [p_.detach().reshape(-1) for p_ in params]
    delta = [a - b for a, b in zip(theta_after, theta_before)]
    descent = _descent_flat_group([(a - b) for a, b in zip(theta_after, theta_before)], layout)
    adam = {}
    for g in ("shared", "mec", "power", "bandwidth"):
        d_norm = float(descent[g].norm()); n_norm = float(gv_nav[g].norm())
        dot_dn = float(torch.dot(descent[g], gv_nav[g]))
        dot_df = float(torch.dot(descent[g], finals[g]))
        adam[f"adam_descent_norm_{g}"] = d_norm
        adam[f"adam_descent_dot_nav_{g}"] = dot_dn
        adam[f"adam_descent_cos_nav_{g}"] = (dot_dn / (d_norm * n_norm + EPS_COS)) if (d_norm > EPS_NORM and n_norm > EPS_NORM) else None
        adam[f"adam_descent_dot_final_{g}"] = dot_df
    d_norm_w = float(descent["whole"].norm()); n_norm_w = float(gv_nav["whole"].norm())
    dot_dn_w = float(torch.dot(descent["whole"], gv_nav["whole"]))
    adam.update({
        "adam_descent_norm_whole": d_norm_w,
        "adam_descent_dot_nav_whole": dot_dn_w,
        "adam_descent_cos_nav_whole": (dot_dn_w / (d_norm_w * n_norm_w + EPS_COS)) if (d_norm_w > EPS_NORM and n_norm_w > EPS_NORM) else None,
        "adam_descent_dot_final_whole": float(torch.dot(descent["whole"], gfinal_whole)),
    })
    diag = {"eps_cos": EPS_COS, "eps_norm": EPS_NORM, "eps_proj": EPS_PROJ,
            "actor_grad_norm_before_clip": total_norm, "actor_grad_norm_after_clip": min(total_norm, max_norm) if total_norm > 0 else 0.0,
            "grad_clip_applied": clip_applied, "grad_clip_ratio": clip_ratio}
    for g, st in stats.items():
        for k, v in st.items(): diag[f"grad_{g}_{k}"] = v
    diag.update(whole); diag.update(adam)
    metrics = {
        "loss_pi": float(-J_base.detach()), "loss_actor": float(-J_base.detach()),
        "loss_nav_actor": float(-J_nav.detach()), "loss_lat_actor": float(-J_lat.detach()),
        "grad_pi": total_norm, "grad_pi_raw_before_clip": total_norm,
        "mean_q_nav_actor": float(qnav_m.detach().mean()), "mean_q_lat_actor": float(qlat_m.detach().mean()),
        "actor_max_prob": float(p.detach().max(1).values.mean()),
        "actor_entropy": float(-(p.detach() * torch.log(p.detach() + 1e-12)).sum(1).mean()),
        "actor_updates": int(ag.get("actor_updates", 0)),
        "target_updates": int(ag.get("target_updates", 0)),
    }
    # selected fields also copied at top-level of grad diag for convenience
    diag["candidate_qjoint_mean_actor"] = float((0.1 * qnav_m.detach() + 0.9 * qlat_m.detach()).mean())
    return metrics, diag


def update_ddpg_c(ag, batch, device, cfg):
    """DDPG-C critic/actor update (expert-shared Q_nav + full-action Q_lat)."""
    s = batch["s"]; mask = batch["mask"]; mec = batch["mec"]; pn = batch["pn"]; bn = batch["bn"]
    p_lo = batch["p_lo"]; b_lo = batch["b_lo"]
    s2 = batch["s2"]; mask2 = batch["mask2"]; p_lo2 = batch["p_lo2"]; b_lo2 = batch["b_lo2"]
    r = batch["r"]; rn = batch["r_nav"]; rl = batch["r_lat"]; d = batch["d"]
    gamma = float(cfg["gamma"]); tau = float(cfg["tau"]); clip = float(cfg.get("grad_clip_norm", 1.0))
    et = expert_tensor(device)
    with torch.no_grad():
        out2 = ag["pit"](s2)
        p2 = jn.masked_softmax(out2["logits"], mask2)
        a2 = torch.argmax(p2, 1)
        p_lo_sel = p_lo2.gather(1, a2[:, None]).squeeze(1); b_lo_sel = b_lo2.gather(1, a2[:, None]).squeeze(1)
        P2 = p_lo_sel + 0.5 * (out2["raw_u_p"] + 1.0) * (ja.P_MAX_W - p_lo_sel)
        B2 = b_lo_sel + 0.5 * (out2["raw_u_b"] + 1.0) * (ja.B_MAX_HZ - b_lo_sel)
        pn2 = torch.clamp((P2 - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W), 0.0, 1.0)
        bn2 = torch.clamp((B2 - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ), 0.0, 1.0)
        act2 = _make_action_vec(a2, pn2, bn2)
        t2 = ag["qt"](s2, et[a2], act2)
        live = (d < 0.5) & (mask2.sum(1) > 0.5)
        y_nav = rn + gamma * torch.where(live, t2["q_nav"], torch.zeros_like(t2["q_nav"]))
        y_lat = rl + gamma * torch.where(live, t2["q_lat"], torch.zeros_like(t2["q_lat"]))
    act_vec = _make_action_vec(mec, pn, bn)
    qout = ag["q"](s, et[mec], act_vec)
    lq_nav = F.smooth_l1_loss(qout["q_nav"], y_nav)
    lq_lat = F.smooth_l1_loss(qout["q_lat"], y_lat)
    loss_q = 0.5 * (lq_nav + lq_lat)
    ag["opt_q"].zero_grad(); loss_q.backward()
    gn_q = _param_grad_norm(ag["q"].parameters())
    gn_shared = _param_grad_norm(ag["q"].state_enc.parameters())
    gn_qnav_head = _param_grad_norm(ag["q"].nav_head.parameters())
    gn_qlat_head = _param_grad_norm(ag["q"].lat_head.parameters())
    if not math.isfinite(gn_q): raise FloatingPointError("nonfinite DDPG-C critic grad")
    torch.nn.utils.clip_grad_norm_(ag["q"].parameters(), clip); ag["opt_q"].step()
    # actor objective: E[sum_m pi_m(s) * (0.1 Q_nav(s,e_m) + 0.9 Q_lat(s,m,p_m,b_m))]
    out = ag["pi"](s); p = jn.masked_softmax(out["logits"], mask)
    qnav_m, qlat_m, P_nodes, B_nodes = q_all_mec_expert(ag["q"], s, p_lo, b_lo, out["raw_u_p"], out["raw_u_b"], et)
    qjoint_m = 0.1 * qnav_m + 0.9 * qlat_m
    loss_pi = -(p * qjoint_m).sum(1).mean()
    ag["opt_pi"].zero_grad(); loss_pi.backward()
    gn_pi = _param_grad_norm(ag["pi"].parameters())
    if not math.isfinite(gn_pi): raise FloatingPointError("nonfinite DDPG-C actor grad")
    torch.nn.utils.clip_grad_norm_(ag["pi"].parameters(), clip); ag["opt_pi"].step()
    jn.soft_update(ag["qt"], ag["q"], tau); jn.soft_update(ag["pit"], ag["pi"], tau)
    ag["critic_updates"] = int(ag.get("critic_updates", 0)) + 1
    ag["actor_updates"] = int(ag.get("actor_updates", 0)) + 1
    ag["target_updates"] = int(ag.get("target_updates", 0)) + 1
    dec_err = float(torch.max(torch.abs(r - (0.1 * rn + 0.9 * rl))).detach()) if r.numel() else 0.0
    qjoint_cur = qout["q_joint"]; tgt_joint = 0.1 * y_nav + 0.9 * y_lat
    cdiag = same_expert_q_diagnostics(qnav_m, qlat_m, mask)
    outm = {
        "loss_q": float(loss_q.detach()), "loss_critic": float(loss_q.detach()),
        "loss_nav": float(lq_nav.detach()), "loss_lat": float(lq_lat.detach()),
        "loss_pi": float(loss_pi.detach()), "loss_actor": float(loss_pi.detach()),
        "grad_q": float(gn_q), "grad_pi": float(gn_pi),
        "critic_shared_trunk_grad_norm": float(gn_shared),
        "critic_q_nav_head_grad_norm": float(gn_qnav_head), "critic_q_lat_head_grad_norm": float(gn_qlat_head),
        "mean_q": float(qjoint_cur.detach().mean()), "mean_target_q": float(tgt_joint.mean()),
        "mean_q_nav": float(qout["q_nav"].detach().mean()), "mean_q_lat": float(qout["q_lat"].detach().mean()),
        "mean_q_joint": float(qjoint_cur.detach().mean()),
        "mean_target_q_nav": float(y_nav.mean()), "mean_target_q_lat": float(y_lat.mean()),
        "td_error": float((qjoint_cur.detach() - tgt_joint).abs().mean()),
        "td_error_abs_mean": float((qjoint_cur.detach() - tgt_joint).abs().mean()),
        "td_error_signed_mean": float((qjoint_cur.detach() - tgt_joint).mean()),
        "td_error_nav": float((qout["q_nav"].detach() - y_nav).abs().mean()),
        "td_error_lat": float((qout["q_lat"].detach() - y_lat).abs().mean()),
        "td_error_joint": float((qjoint_cur.detach() - tgt_joint).abs().mean()),
        "td_error_signed_nav": float((qout["q_nav"].detach() - y_nav).mean()),
        "td_error_signed_lat": float((qout["q_lat"].detach() - y_lat).mean()),
        "mean_r_nav": float(rn.mean()), "mean_r_lat": float(rl.mean()),
        "reward_decomposition_error_max": dec_err,
        "actor_max_prob": float(p.detach().max(1).values.mean()),
        "actor_entropy": float(-(p.detach() * torch.log(p.detach() + 1e-12)).sum(1).mean()),
        "batch_size_actual": int(s.shape[0]),
        "critic_updates": int(ag["critic_updates"]), "actor_updates": int(ag["actor_updates"]),
        "target_updates": int(ag["target_updates"]),
        **cdiag,
    }
    return outm


def update_ddpg_d(ag, batch, device, cfg):
    """DDPG-D update: dual-objective critic (DDPG-B) + coordinated actor gradient update."""
    s = batch["s"]; mask = batch["mask"]; mec = batch["mec"]; pn = batch["pn"]; bn = batch["bn"]
    p_lo = batch["p_lo"]; b_lo = batch["b_lo"]
    s2 = batch["s2"]; mask2 = batch["mask2"]; p_lo2 = batch["p_lo2"]; b_lo2 = batch["b_lo2"]
    r = batch["r"]; rn = batch["r_nav"]; rl = batch["r_lat"]; d = batch["d"]
    gamma = float(cfg["gamma"]); clip = float(cfg.get("grad_clip_norm", 1.0))
    with torch.no_grad():
        out2 = ag["pit"](s2)
        p2 = jn.masked_softmax(out2["logits"], mask2)
        a2 = torch.argmax(p2, 1)
        p_lo_sel = p_lo2.gather(1, a2[:, None]).squeeze(1); b_lo_sel = b_lo2.gather(1, a2[:, None]).squeeze(1)
        P2 = p_lo_sel + 0.5 * (out2["raw_u_p"] + 1.0) * (ja.P_MAX_W - p_lo_sel)
        B2 = b_lo_sel + 0.5 * (out2["raw_u_b"] + 1.0) * (ja.B_MAX_HZ - b_lo_sel)
        pn2 = torch.clamp((P2 - ja.P_MIN_W) / (ja.P_MAX_W - ja.P_MIN_W), 0.0, 1.0)
        bn2 = torch.clamp((B2 - ja.B_MIN_HZ) / (ja.B_MAX_HZ - ja.B_MIN_HZ), 0.0, 1.0)
        act2 = _make_action_vec(a2, pn2, bn2)
        t2 = ag["qt"](s2, act2)
        live = (d < 0.5) & (mask2.sum(1) > 0.5)
        y_nav = rn + gamma * torch.where(live, t2["q_nav"], torch.zeros_like(t2["q_nav"]))
        y_lat = rl + gamma * torch.where(live, t2["q_lat"], torch.zeros_like(t2["q_lat"]))
    act_vec = _make_action_vec(mec, pn, bn)
    qout = ag["q"](s, act_vec)
    lq_nav = F.smooth_l1_loss(qout["q_nav"], y_nav)
    lq_lat = F.smooth_l1_loss(qout["q_lat"], y_lat)
    loss_q = 0.5 * (lq_nav + lq_lat)
    ag["opt_q"].zero_grad(); loss_q.backward()
    gn_q = _param_grad_norm(ag["q"].parameters())
    gn_shared = _param_grad_norm(ag["q"].body.parameters())
    gn_qnav_head = _param_grad_norm(ag["q"].q_nav_head.parameters())
    gn_qlat_head = _param_grad_norm(ag["q"].q_lat_head.parameters())
    if not math.isfinite(gn_q): raise FloatingPointError("nonfinite DDPG-D critic grad")
    torch.nn.utils.clip_grad_norm_(ag["q"].parameters(), clip); ag["opt_q"].step()
    ag["critic_updates"] = int(ag.get("critic_updates", 0)) + 1
    am, gdiag = actor_update_coordinated(ag, s, mask, p_lo, b_lo, cfg, step=True)
    dec_err = float(torch.max(torch.abs(r - (0.1 * rn + 0.9 * rl))).detach()) if r.numel() else 0.0
    qjoint_cur = 0.1 * qout["q_nav"] + 0.9 * qout["q_lat"]
    tgt_joint = 0.1 * y_nav + 0.9 * y_lat
    outm = {
        "loss_q": float(loss_q.detach()), "loss_critic": float(loss_q.detach()),
        "loss_nav": float(lq_nav.detach()), "loss_lat": float(lq_lat.detach()),
        "grad_q": float(gn_q),
        "critic_shared_trunk_grad_norm": float(gn_shared),
        "critic_q_nav_head_grad_norm": float(gn_qnav_head), "critic_q_lat_head_grad_norm": float(gn_qlat_head),
        "mean_q": float(qjoint_cur.detach().mean()), "mean_target_q": float(tgt_joint.mean()),
        "mean_q_nav": float(qout["q_nav"].detach().mean()), "mean_q_lat": float(qout["q_lat"].detach().mean()),
        "mean_q_joint": float(qjoint_cur.detach().mean()),
        "mean_target_q_nav": float(y_nav.mean()), "mean_target_q_lat": float(y_lat.mean()),
        "td_error": float((qjoint_cur.detach() - tgt_joint).abs().mean()),
        "td_error_abs_mean": float((qjoint_cur.detach() - tgt_joint).abs().mean()),
        "td_error_signed_mean": float((qjoint_cur.detach() - tgt_joint).mean()),
        "td_error_nav": float((qout["q_nav"].detach() - y_nav).abs().mean()),
        "td_error_lat": float((qout["q_lat"].detach() - y_lat).abs().mean()),
        "td_error_joint": float((qjoint_cur.detach() - tgt_joint).abs().mean()),
        "td_error_signed_nav": float((qout["q_nav"].detach() - y_nav).mean()),
        "td_error_signed_lat": float((qout["q_lat"].detach() - y_lat).mean()),
        "mean_r_nav": float(rn.mean()), "mean_r_lat": float(rl.mean()),
        "reward_decomposition_error_max": dec_err,
        "batch_size_actual": int(s.shape[0]),
        "critic_updates": int(ag["critic_updates"]), "actor_updates": int(ag["actor_updates"]),
        "target_updates": int(ag["target_updates"]),
        **am,
        "_grad_diag": gdiag,
    }
    return outm


def c_step_same_expert_diagnostics(env, meta, act):
    """DDPG-C same-expert candidate diagnostics for one executed service step (no projection mixed in).

    Effective candidates: same expert as selected node, currently feasible, and same executed
    (P*, B*) satisfies candidate's own conditional feasible lower bounds (P* >= P_lo, B* >= B_lo).
    """
    info = meta["joint_info"]; mask = np.asarray(info["node_mask"], np.float64)
    p_lo = np.asarray(info["p_lo"], np.float64); b_lo = np.asarray(info["b_lo"], np.float64)
    dists = np.asarray(info["distances_m"], np.float64); models = list(info["model_types"])
    m = int(act["mec"]); P = float(act["P"]); B = float(act["B"])
    ei = EXPERT_INDICES[m]
    same_feas = [j for j in range(10) if EXPERT_INDICES[j] == ei and mask[j] > 0.5]
    eff = [j for j in same_feas if P >= p_lo[j] - 1e-6 and B >= b_lo[j] - 1e-3]
    if m not in eff: eff = [m] + eff
    lat_all = {}
    for j in same_feas:
        lat_all[j] = float(env.phys.metrics(float(dists[j]), models[j], P, B)["service_latency_ms"])
    lat_eff = {j: lat_all[j] for j in eff}
    L_sel = lat_eff[m]
    min_eff = min(lat_eff.values()); min_node = min(lat_eff, key=lambda j: (lat_eff[j], j))
    regret = max(0.0, L_sel - min_eff)
    is_min = bool(regret <= 1e-9)
    out = {
        "c_same_expert_name": jc.CONFIG["common"]["expert_order"][ei],
        "c_same_expert_feasible_nodes": same_feas,
        "c_same_expert_effective_nodes": eff,
        "c_n_same_expert_feasible": int(len(same_feas)),
        "c_n_same_expert_effective": int(len(eff)),
        "c_same_expert_selected_is_min_latency": bool(is_min),
        "c_same_expert_latency_regret_ms": float(regret),
        "c_same_expert_selected_latency_ms": float(L_sel),
        "c_same_expert_min_latency_ms": float(min_eff),
        "c_same_expert_min_latency_node": int(min_node),
        "c_same_expert_effective_range_ms": (float(max(lat_eff.values()) - min_eff) if len(eff) >= 2 else None),
        "c_same_expert_feasible_range_ms": (float(max(lat_all.values()) - min(lat_all.values())) if len(same_feas) >= 2 else None),
        "c_same_expert_resources_kept_fixed": True,
        "c_same_expert_resource_projection_excluded": True,
    }
    return out


def c_sampled_critic_diagnostics(ag, env, s, meta, device):
    """DDPG-C sampled-state critic diagnostics: same-expert Q_nav/Q_lat differences & Q_joint vs physical latency correlation."""
    info = meta["joint_info"]; mask_np = np.asarray(info["node_mask"], np.float32)
    if not np.any(mask_np > 0.5): return None
    p_lo_np = np.asarray(info["p_lo"], np.float32); b_lo_np = np.asarray(info["b_lo"], np.float32)
    dists = np.asarray(info["distances_m"], np.float64); models = list(info["model_types"])
    st = torch.as_tensor(s[None], dtype=torch.float32, device=device)
    mk = torch.as_tensor(mask_np[None], dtype=torch.float32, device=device)
    p_lo = torch.as_tensor(p_lo_np[None], dtype=torch.float32, device=device)
    b_lo = torch.as_tensor(b_lo_np[None], dtype=torch.float32, device=device)
    with torch.no_grad():
        out = ag["pi"](st); p = jn.masked_softmax(out["logits"], mk)
        qnav_m, qlat_m, P_nodes, B_nodes = q_all_mec_expert(ag["q"], st, p_lo, b_lo, out["raw_u_p"], out["raw_u_b"], expert_tensor(device))
        sel_m = int(torch.argmax(p[0]).item())
    qjoint_m = (0.1 * qnav_m + 0.9 * qlat_m).detach().cpu().numpy()[0]
    qnav_np = qnav_m.detach().cpu().numpy()[0]; qlat_np = qlat_m.detach().cpu().numpy()[0]
    Pnp = P_nodes.detach().cpu().numpy()[0]; Bnp = B_nodes.detach().cpu().numpy()[0]
    feas = [j for j in range(10) if mask_np[j] > 0.5]
    lats = {}; qjs = []; ljs = []
    for j in feas:
        L = float(env.phys.metrics(float(dists[j]), models[j], float(Pnp[j]), float(Bnp[j]))["service_latency_ms"])
        lats[j] = L; qjs.append(float(qjoint_m[j])); ljs.append(L)
    # correlations across feasible candidates for this state
    def _corr(a, b, rank=False):
        if len(a) < 2: return None
        a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
        if np.std(a) < 1e-12 or np.std(b) < 1e-12: return None
        if rank:
            a = np.argsort(np.argsort(a)).astype(np.float64); b = np.argsort(np.argsort(b)).astype(np.float64)
        return float(np.corrcoef(a, b)[0, 1])
    same_exp = {j: [k for k in feas if EXPERT_INDICES[k] == EXPERT_INDICES[j]] for j in feas}
    qnav_diffs = []; qlat_diffs = []
    for j in feas:
        for k in same_exp[j]:
            if k > j:
                qnav_diffs.append(abs(qnav_np[j] - qnav_np[k])); qlat_diffs.append(abs(qlat_np[j] - qlat_np[k]))
    return {
        "n_feasible": int(len(feas)),
        "selected_mec_greedy": int(sel_m),
        "c_same_expert_qnav_absdiff_mean": float(np.mean(qnav_diffs)) if qnav_diffs else None,
        "c_same_expert_qlat_absdiff_mean": float(np.mean(qlat_diffs)) if qlat_diffs else None,
        "c_joint_q_latency_pearson": _corr(qjs, ljs, False),
        "c_joint_q_latency_spearman": _corr(qjs, ljs, True),
        "c_joint_q_neg_latency_pearson": _corr(qjs, [-x for x in ljs], False),
        "qjoint_by_node": [float(x) for x in qjoint_m],
        "latency_by_node_service_ms": {str(j): float(lats[j]) for j in feas},
        "P_by_node_w": [float(x) for x in Pnp],
        "B_by_node_mhz": [float(x) / 1e6 for x in Bnp],
    }
