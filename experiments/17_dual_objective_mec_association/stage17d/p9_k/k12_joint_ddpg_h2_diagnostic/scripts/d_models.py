#!/usr/bin/env python3
"""Read-only model loading and frozen deterministic evaluation helpers (no parameter updates)."""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc, d_physics as dp
import j_nets as jn


def load_ckpt(g, ep):
    """Load checkpoint read-only on CPU. ep may be int or 'last'."""
    p = dc.last_pt(g) if str(ep) == "last" else dc.ckpt_path(g, int(ep))
    return torch.load(p, map_location="cpu", weights_only=False)


def make_actor_from_ckpt(ck):
    pi = jn.JointActorCritic(159, [256, 256], n_mec=10, stochastic=False, with_value=False)
    pi.load_state_dict(ck["policy"]["pi"])
    for p in pi.parameters(): p.requires_grad_(False)
    pi.eval()
    return pi


def make_h2_critic_from_ckpt(ck, target=False):
    q = jn.JointCritic(159, [256, 256], n_mec=10)
    q.load_state_dict(ck["policy"]["qt" if target else "q"])
    for p in q.parameters(): p.requires_grad_(False)
    q.eval()
    return q


def make_d_critic_from_ckpt(ck, target=False):
    q = jn.DualCritic(159, [256, 256], n_mec=10)
    q.load_state_dict(ck["policy"]["qt" if target else "q"])
    for p in q.parameters(): p.requires_grad_(False)
    q.eval()
    return q


@torch.no_grad()
def eval_actor_deterministic(pi, states, mask, p_lo, b_lo, device="cuda:1", batch=4096, need_logits=False):
    """Deterministic actor forward on frozen states. Returns node/logits/probs/raw outputs and mapped physical P,B.
    Physical mapping matches original trainer execute_action_continuous with conditional bounds p_lo[m], b_lo[m]."""
    N = len(states); dev = torch.device(device)
    pi = pi.to(dev).eval()
    node = np.zeros(N, np.int8); raw_u_p = np.zeros(N, np.float64); raw_u_b = np.zeros(N, np.float64)
    P = np.zeros(N, np.float64); B = np.zeros(N, np.float64)
    maxp = np.zeros(N, np.float64); ent = np.zeros(N, np.float64); gap = np.zeros(N, np.float64)
    logits_all = np.zeros((N, 10), np.float16) if need_logits else None
    for s0 in range(0, N, batch):
        s1 = min(N, s0 + batch)
        st = torch.as_tensor(np.asarray(states[s0:s1], np.float32), device=dev)
        mk = torch.as_tensor(np.asarray(mask[s0:s1], np.float32), device=dev)
        out = pi(st)
        logits = out["logits"]
        p = jn.masked_softmax(logits, mk)
        m = torch.argmax(p, 1).cpu().numpy()
        up = out["raw_u_p"].cpu().numpy().astype(np.float64); ub = out["raw_u_b"].cpu().numpy().astype(np.float64)
        pp = p.cpu().numpy(); lg = logits.cpu().numpy()
        node[s0:s1] = m.astype(np.int8); raw_u_p[s0:s1] = up; raw_u_b[s0:s1] = ub
        maxp[s0:s1] = pp.max(1); ent[s0:s1] = -(pp * np.log(pp + 1e-12)).sum(1)
        # top1-top2 gap among feasible mask (masked logits)
        feas = (mk.cpu().numpy() > 0.5)
        masked_lg = np.where(feas, lg, -1e30)
        part = np.partition(masked_lg, -2, axis=1) if masked_lg.shape[1] >= 2 else masked_lg
        top1 = part[:, -1]; top2 = part[:, -2] if masked_lg.shape[1] >= 2 else np.full(len(part), -1e30)
        gap[s0:s1] = np.where(feas.sum(1) >= 2, top1 - top2, np.nan)
        if need_logits: logits_all[s0:s1] = lg.astype(np.float16)
        # conditional physical mapping for chosen node
        rows = np.arange(s1 - s0); pl = p_lo[s0:s1][rows, m].astype(np.float64); bl = b_lo[s0:s1][rows, m].astype(np.float64)
        P[s0:s1] = pl + 0.5 * (up + 1.0) * (dp.ja.P_MAX_W - pl)
        B[s0:s1] = bl + 0.5 * (ub + 1.0) * (dp.ja.B_MAX_HZ - bl)
        P[s0:s1] = np.clip(P[s0:s1], dp.ja.P_MIN_W, dp.ja.P_MAX_W); B[s0:s1] = np.clip(B[s0:s1], dp.ja.B_MIN_HZ, dp.ja.B_MAX_HZ)
    return {"node": node, "raw_u_p": raw_u_p, "raw_u_b": raw_u_b, "P_phys": P, "B_phys": B,
            "max_prob": maxp, "entropy": ent, "top1_minus_top2": gap, "logits": logits_all}


def eval_actor_checkpoint_full(g, ep, device="cuda:1", save=True, need_logits=False):
    """Evaluate deterministic actor checkpoint on the full frozen H2 state set, compute same-expert protocol-B stats."""
    cache_dir = dc.CACHE / "actor_eval"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"actor_{g}_ep{ep}.npz"
    cdir = dc.CACHE / "h2_full"
    s = np.load(cdir / "s.npy", mmap_mode="r"); rp = np.load(cdir / "replay_fields.npz")
    meta = np.load(cdir / "steps_meta.npz", allow_pickle=True)
    N = s.shape[0]; t0 = time.time()
    ck = load_ckpt(g, ep); pi = make_actor_from_ckpt(ck); del ck
    res = eval_actor_deterministic(pi, s, rp["mask"], rp["p_lo"], rp["b_lo"], device=device, batch=4096, need_logits=need_logits)
    # physics pair at deterministic actor's own mapped physical P,B and same expert as actor node
    rem = meta["remaining_energy_before_j"].astype(np.float64)
    info = dp.pair_fixed_resource_info(np.asarray(s, np.float32), rem, res["P_phys"], res["B_phys"], res["node"].astype(np.int64),
                                       rp["mask"], rp["p_lo"], rp["b_lo"])
    hr = dp.expert_hit_regret_from_pair(info)
    res["hit"] = hr["hit"].astype(np.uint8); res["regret_ms"] = hr["regret_ms"].astype(np.float32)
    res["n_eff"] = hr["n_eff"]; res["valid"] = hr["valid"].astype(np.uint8)
    res["anchor_latency_ms"] = hr["anchor_latency_ms"].astype(np.float32); res["min_latency_ms"] = hr["min_latency_ms"].astype(np.float32)
    res["random_hit_prob"] = hr["rand_hit_prob"].astype(np.float32)
    if save:
        np.savez_compressed(out_path, **{k: v for k, v in res.items() if k != "logits"},
                            **({"logits": res["logits"]} if need_logits else {}))
    from torch import cuda as _cuda
    if str(device).startswith("cuda"):
        try: torch.cuda.empty_cache()
        except Exception: pass
    return res, {"elapsed": time.time() - t0, "cache": str(out_path) if save else None, "N": N}
