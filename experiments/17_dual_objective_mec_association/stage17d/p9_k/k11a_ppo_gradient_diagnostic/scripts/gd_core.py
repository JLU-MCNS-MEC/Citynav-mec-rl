#!/usr/bin/env python3
"""Core gradient-diagnostic utilities for K11-A-PPO-Gradient-Diagnostic.

Read-only diagnostics wrapped around an exact copy of original K10/A PPO update
semantics (updates_p9.ppo_update_p9). Diagnostics never write .grad of the real
model and never consume torch RNG; actual model updates are performed by the
original operation sequence: loss.backward -> grad_norm -> clip_grad_norm_(1.0)
-> Adam.step().
"""
from __future__ import annotations

import copy
import csv
import gzip
import json
import math
import os
import sys
from pathlib import Path

# Must be set before any CityNav pipeline module is imported (pipeline.DATA reads env at import).
os.environ.setdefault("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gd_common as gd

REPO = gd.REPO
for _p in [
    str(HERE),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d/p6"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17c"),
    str(REPO / "experiments/17_dual_objective_mec_association/stage17d"),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import train17c as base  # noqa: E402
from nets17 import ActorCritic17, masked_softmax  # noqa: E402
from k10_ext_common import K10PpoBuffer  # noqa: E402

ALPHA = 0.1
BETA = 0.9
ZERO_THRESHOLDS = [1e-12, 1e-10, 1e-8, 1e-6]
DEFAULT_ZERO_THR = 1e-8

try:
    from torch.func import functional_call as _functional_call
except Exception:  # pragma: no cover
    _functional_call = None


def fnum(x):
    try:
        if x is None:
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _cos(a, b):
    na = float(torch.linalg.vector_norm(a))
    nb = float(torch.linalg.vector_norm(b))
    if na <= 0.0 or nb <= 0.0:
        return None, na, nb
    return float(torch.dot(a, b) / (na * nb)), na, nb


def _flat_vec(t):
    return t.reshape(-1)


def _clone_sd(x):
    if torch.is_tensor(x):
        return x.detach().clone()
    if isinstance(x, dict):
        return {k: _clone_sd(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clone_sd(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_clone_sd(v) for v in x)
    return copy.deepcopy(x)


class SuccessValueProxy:
    """Causal cross-fitted offline ridge regression proxy for V_S(s).

    Completed episodes only; fold = task_index % n_folds; for rows whose task is
    in fold f, the model is fit on all completed episodes from folds != f.
    Early updates with insufficient training samples use fallback 0.0 baseline
    (logged; alternative zero-baseline decomposition is also computed).
    """

    def __init__(self, state_dim=159, n_folds=5, lam=10.0, min_samples=100,
                 clip_unit=True, order=None):
        self.state_dim = int(state_dim)
        self.n_folds = int(n_folds)
        self.lam = float(lam)
        self.min_samples = int(min_samples)
        self.clip_unit = bool(clip_unit)
        self.d = self.state_dim + 1  # append bias
        self.XtX = [np.zeros((self.d, self.d), np.float64) for _ in range(self.n_folds)]
        self.Xty = [np.zeros(self.d, np.float64) for _ in range(self.n_folds)]
        self.ysum = [0.0] * self.n_folds
        self.n = [0] * self.n_folds
        self.total_episodes = 0
        self.total_transitions = 0
        self.order = order

    def state_dict(self):
        return {"state_dim": self.state_dim, "n_folds": self.n_folds, "lam": self.lam,
                "min_samples": self.min_samples, "clip_unit": self.clip_unit,
                "XtX": [x.copy() for x in self.XtX], "Xty": [v.copy() for v in self.Xty],
                "ysum": list(self.ysum), "n": list(self.n),
                "total_episodes": self.total_episodes, "total_transitions": self.total_transitions}

    def load_state_dict(self, sd):
        if not sd:
            return
        self.state_dim = int(sd.get("state_dim", self.state_dim))
        self.n_folds = int(sd.get("n_folds", self.n_folds))
        self.d = self.state_dim + 1
        self.XtX = [np.asarray(x, np.float64).copy() for x in sd.get("XtX", self.XtX)]
        self.Xty = [np.asarray(v, np.float64).copy() for v in sd.get("Xty", self.Xty)]
        self.ysum = list(sd.get("ysum", self.ysum))
        self.n = list(sd.get("n", self.n))
        self.total_episodes = int(sd.get("total_episodes", 0))
        self.total_transitions = int(sd.get("total_transitions", 0))

    def add_episode(self, states, success, task_index):
        if states is None or len(states) == 0:
            return
        S = np.asarray(states, np.float32)
        if S.ndim != 2 or S.shape[1] != self.state_dim:
            raise ValueError(f"trace states shape {S.shape} != (*,{self.state_dim})")
        fold = int(task_index) % self.n_folds
        X = np.empty((S.shape[0], self.d), np.float64)
        X[:, :-1] = S
        X[:, -1] = 1.0
        y = 1.0 if success else 0.0
        self.XtX[fold] += X.T @ X
        self.Xty[fold] += X.sum(axis=0) * y
        self.ysum[fold] += y * S.shape[0]
        self.n[fold] += S.shape[0]
        self.total_episodes += 1
        self.total_transitions += S.shape[0]

    def build_coefs(self):
        tot_XtX = sum(self.XtX)
        tot_Xty = sum(self.Xty)
        tot_n = int(sum(self.n))
        tot_y = float(sum(self.ysum))
        coefs = {}
        info = {"n_total": tot_n, "n_by_fold": list(self.n), "fallback_folds": [],
                "clip_frac": 0.0, "ridge_lambda": self.lam, "prior_mean": None}
        if tot_n > 0:
            info["prior_mean"] = tot_y / tot_n
        reg = np.eye(self.d, dtype=np.float64) * self.lam
        reg[-1, -1] = 0.0  # do not regularize intercept
        for f in range(self.n_folds):
            A = tot_XtX - self.XtX[f] + reg
            b = tot_Xty - self.Xty[f]
            nt = tot_n - self.n[f]
            if nt < self.min_samples:
                coefs[f] = None
                info["fallback_folds"].append(f)
            else:
                try:
                    coefs[f] = np.linalg.solve(A, b)
                except np.linalg.LinAlgError:
                    coefs[f] = np.linalg.lstsq(A, b, rcond=None)[0]
        # fallback coefs: use prior mean if available else 0
        if tot_n > 0:
            coef_fb = np.zeros(self.d, np.float64)
            coef_fb[-1] = float(info["prior_mean"] or 0.0)
        else:
            coef_fb = np.zeros(self.d, np.float64)
        coefs["fallback"] = coef_fb
        info["n_folds_fitted"] = sum(1 for f in range(self.n_folds) if coefs[f] is not None)
        return coefs, info

    def predict_with_coefs(self, states, task_indices, coefs):
        S = np.asarray(states, np.float32)
        n = S.shape[0]
        pred = np.zeros(n, np.float64)
        ti = np.asarray(task_indices, np.int64)
        info = {"n": int(n), "fallback_rows": 0, "clipped_rows": 0}
        for f in range(self.n_folds):
            mask = ((ti % self.n_folds) == f) if np.ndim(ti) > 0 else (np.full(n, False))
            if not np.any(mask):
                continue
            cf = coefs.get(f)
            if cf is None:
                cf = coefs["fallback"]
                info["fallback_rows"] += int(mask.sum())
            X = np.empty((int(mask.sum()), self.d), np.float64)
            X[:, :-1] = S[mask]
            X[:, -1] = 1.0
            pr = X @ cf
            if self.clip_unit:
                bad = (pr < 0.0) | (pr > 1.0)
                info["clipped_rows"] += int(bad.sum())
                pr = np.clip(pr, 0.0, 1.0)
            pred[mask] = pr
        return pred.astype(np.float32), info

    def predict(self, states, task_indices):
        coefs, info = self.build_coefs()
        pred, pinfo = self.predict_with_coefs(states, task_indices, coefs)
        info.update(pinfo)
        return pred, info


class DiagPpoBuffer(K10PpoBuffer):
    """K10PpoBuffer with a parallel diagnostic metadata list (original rows unchanged)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.meta = []
        self.ctx = {}
        self.identity_max_err = 0.0
        self.reward_check_count = 0

    def add(self, s, m, a, delay_ms, r_latency, terminal_comp, success_term, done,
            reward, logp, val, s2, m2, d_cum_ms=0.0, n_service=0, denominator=None):
        super().add(s, m, a, delay_ms, r_latency, terminal_comp, success_term, done,
                    reward, logp, val, s2, m2, d_cum_ms=d_cum_ms, n_service=n_service,
                    denominator=denominator)
        rw = float(reward)
        rl = float(r_latency)
        tc = float(terminal_comp)
        done_b = bool(done)
        succ = bool(success_term) and done_b
        T = int(n_service)
        r_S = 1.0 if (done_b and succ and T > 0) else 0.0
        r_L = (rw - ALPHA * r_S) / BETA
        err = abs((ALPHA * r_S + BETA * r_L) - rw)
        self.identity_max_err = max(self.identity_max_err, err)
        self.reward_check_count += 1
        if err > 1e-7:
            raise ValueError(f"reward decomposition identity failed: {rw} vs {ALPHA*r_S+BETA*r_L}")
        ctx = dict(self.ctx or {})
        self.meta.append({
            "episode": int(ctx.get("episode", -1)),
            "task_index": int(ctx.get("task_index", -1)),
            "task_id": str(ctx.get("task_id", "")),
            "decision_step_in_episode": int(ctx.get("decision_step", -1)),
            "nav_step": int(ctx.get("nav_step", -1)),
            "global_env_step": int(ctx.get("global_step", -1)),
            "r_S_unit": float(r_S), "r_L_scaled": float(r_L), "reward": rw,
            "r_latency": rl, "terminal_comp": tc, "n_service": T, "done": done_b,
            "success_terminal": succ, "d_cum_ms": float(d_cum_ms),
            "denominator": float(denominator) if denominator is not None else float(self.d_ref),
        })

    def clear(self):
        super().clear()
        self.meta = []

    def state_dict(self):
        d = super().state_dict()
        d["diag_meta"] = copy.deepcopy(self.meta)
        d["diag_identity_max_err"] = float(self.identity_max_err)
        d["diag_reward_check_count"] = int(self.reward_check_count)
        return d

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.meta = copy.deepcopy(sd.get("diag_meta", []))
        self.identity_max_err = float(sd.get("diag_identity_max_err", 0.0))
        self.reward_check_count = int(sd.get("diag_reward_check_count", 0))
        if len(self.meta) != len(self.rows_raw):
            # historical/external buffer without diag meta: synthesize minimal meta
            self.meta = []
            ep = 0
            for r in self.rows_raw:
                rw = float(r.get("reward", 0.0)); done = bool(r.get("terminal", False))
                succ = bool(r.get("success", False)) and done
                T = int(r.get("n_service", 0))
                rS = 1.0 if (succ and T > 0) else 0.0
                rL = (rw - ALPHA * rS) / BETA
                self.meta.append({"episode": ep, "task_index": -1, "task_id": "",
                                  "decision_step_in_episode": -1, "nav_step": -1,
                                  "global_env_step": -1, "r_S_unit": rS, "r_L_scaled": rL,
                                  "reward": rw, "r_latency": float(r.get("r_latency", 0.0)),
                                  "terminal_comp": float(r.get("terminal_comp", 0.0)),
                                  "n_service": T, "done": done, "success_terminal": succ,
                                  "d_cum_ms": float(r.get("d_cum_ms", 0.0)),
                                  "denominator": float(r.get("denominator", 400.0))})
                if done:
                    ep += 1


def param_layout(ac):
    items = []
    off = 0
    for name, p in ac.named_parameters():
        n = int(p.numel())
        items.append({"name": name, "shape": tuple(p.shape), "start": off, "end": off + n,
                      "numel": n})
        off += n
    groups = {
        "shared_body": [x for x in items if x["name"].startswith("body.")],
        "actor_head": [x for x in items if x["name"].startswith("pi.")],
        "critic_head": [x for x in items if x["name"].startswith("v.")],
        "weights": [x for x in items if x["name"].endswith(".weight")],
        "biases": [x for x in items if x["name"].endswith(".bias")],
    }
    for x in items:
        groups[x["name"]] = [x]
    return items, groups, off


def _slice_norm(flat, group):
    if not group:
        return 0.0
    parts = [flat[x["start"]:x["end"]] for x in group]
    return float(torch.linalg.vector_norm(torch.cat(parts)))


def _slice_cos(a, b, group):
    if not group:
        return None
    pa = torch.cat([a[x["start"]:x["end"]] for x in group])
    pb = torch.cat([b[x["start"]:x["end"]] for x in group])
    c, na, nb = _cos(pa, pb)
    return c


def _flat_grad_of(obj, params, retain_graph=True):
    grads = torch.autograd.grad(obj, params, retain_graph=retain_graph, allow_unused=True, create_graph=False)
    parts = []
    for g, p in zip(grads, params):
        if g is None:
            parts.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            parts.append(g.detach().reshape(-1).to(torch.float32))
    return torch.cat(parts)


def _assign_grads_from_flat(params, flat):
    off = 0
    for p in params:
        n = p.numel()
        g = flat[off:off + n].reshape(p.shape)
        if p.grad is None:
            p.grad = g.clone()
        else:
            p.grad.copy_(g)
        off += n


def _flatten_params(params):
    return torch.cat([p.detach().reshape(-1).to(torch.float32) for p in params])


def _build_shadow(opt, theta_before, state_before):
    shadow_params = [t.detach().clone().requires_grad_(True) for t in theta_before]
    lr = float(opt.param_groups[0]["lr"])
    defaults = opt.defaults
    sh = torch.optim.Adam(shadow_params, lr=lr,
                          betas=tuple(defaults.get("betas", (0.9, 0.999))),
                          eps=float(defaults.get("eps", 1e-8)),
                          weight_decay=float(defaults.get("weight_decay", 0.0)),
                          amsgrad=bool(defaults.get("amsgrad", False)))
    if state_before is not None:
        sd = _clone_sd(state_before)
        # ensure param_groups structure corresponds to the shadow params
        if "param_groups" in sd:
            pg = sd["param_groups"][0]
            pg.update({"lr": lr, "params": list(range(len(shadow_params)))})
        sh.load_state_dict(sd)
    return sh, shadow_params


def _shadow_step(sh, params, descent_flat):
    sh.zero_grad()
    _assign_grads_from_flat(params, descent_flat)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    sh.step()
    return [p.detach().clone() for p in params]


def _state_dict_from_flat(layout_items, flat, device):
    out = {}
    for it in layout_items:
        out[it["name"]] = flat[it["start"]:it["end"]].reshape(it["shape"]).to(device)
    return out


def _surrogate_on_rows(ac_eval, state_dict, S, M, A, LOGP, adv, clip):
    """Evaluate policy surrogate for held-out rows under given parameter dict."""
    if _functional_call is None:
        return None
    with torch.no_grad():
        logits, _ = _functional_call(ac_eval, state_dict, (S,))
        p = masked_softmax(logits, M)
        logp = torch.log(p.gather(1, A[:, None]).squeeze(1) + 1e-12)
        ratio = torch.exp(torch.clamp(logp - LOGP, -20.0, 20.0))
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
        return float(torch.min(surr1, surr2).mean())


def ppo_update_diag(ag, buf, device, cfg, gamma, gae_lambda, logger, update_ctx):
    """Exact original ppo_update_p9 operation order + read-only diagnostics.

    Actual update executes the original forward/loss/backward/normalization/
    grad_norm/clip/Adam.step sequence. Diagnostics use torch.autograd.grad on
    sub-objectives of the same forward graph (never touching .grad) and a
    separate shadow Adam optimizer built from cloned theta_before/state_before.
    """
    rows = buf.rows
    meta = list(getattr(buf, "meta", []))
    n = len(rows)
    if len(meta) != n:
        # fallback synthesized meta if needed (e.g. smoke with historical buffer)
        tmpbuf = DiagPpoBuffer()
        tmpbuf.load_state_dict(buf.state_dict() if hasattr(buf, "state_dict") else {"rows_raw": buf.rows_raw})
        meta = tmpbuf.meta
    S = torch.as_tensor(np.asarray([r[0] for r in rows]), dtype=torch.float32, device=device)
    M = torch.as_tensor(np.asarray([r[1] for r in rows]), dtype=torch.float32, device=device)
    A = torch.as_tensor(np.asarray([r[2] for r in rows]), dtype=torch.long, device=device)
    R = np.asarray([r[3] for r in rows], np.float32)
    TERM = np.asarray([1.0 if r[4] else 0.0 for r in rows], np.float32)
    TRUNC = np.asarray([1.0 if r[5] else 0.0 for r in rows], np.float32)
    LOGP = torch.as_tensor(np.asarray([r[6] for r in rows]), dtype=torch.float32, device=device)
    VAL = np.asarray([r[7] for r in rows], np.float32)
    S2 = np.asarray([r[8] for r in rows], np.float32)
    R_S = np.asarray([float(m.get("r_S_unit", 0.0)) for m in meta], np.float32)
    R_L = np.asarray([float(m.get("r_L_scaled", 0.0)) for m in meta], np.float32)
    task_idx = np.asarray([int(m.get("task_index", -1)) for m in meta], np.int64)
    episode_arr = np.asarray([int(m.get("episode", -1)) for m in meta], np.int64)

    # ---- original chunks / GAE (identical structure) ----
    chunks, start = [], 0
    for i in range(1, n + 1):
        if i == n or rows[i - 1][4] or rows[i - 1][5]:
            chunks.append((start, i))
            start = i

    def _vnext_total():
        vn = np.zeros(n, np.float32)
        acc = {}
        for a0, a1 in chunks:
            for t in range(a1 - 1, a0 - 1, -1):
                if TERM[t] > 0.5:
                    vn[t] = 0.0
                elif t == a1 - 1:
                    s2f = torch.as_tensor(rows[t][8][None], dtype=torch.float32, device=device)
                    with torch.no_grad():
                        _, v_next = ag["ac"](s2f)
                    vn[t] = float(v_next[0])
                else:
                    vn[t] = float(VAL[t + 1])
        return vn

    vnext_tot = _vnext_total()

    def _gae(r_vec, val_arr, vnext_arr):
        adv = np.zeros(n, np.float32)
        for a0, a1 in chunks:
            last_gae = 0.0
            for t in range(a1 - 1, a0 - 1, -1):
                delta = r_vec[t] + gamma * (1.0 - TERM[t]) * float(vnext_arr[t]) - float(val_arr[t])
                last_gae = delta + gamma * gae_lambda * (1.0 - TERM[t]) * last_gae
                adv[t] = last_gae
        return adv

    adv_total_raw = _gae(R, VAL, vnext_tot)
    if not (np.isfinite(R).all() and np.isfinite(VAL).all()
            and np.isfinite(LOGP.cpu().numpy()).all() and np.isfinite(adv_total_raw).all()):
        raise FloatingPointError("nonfinite PPO rollout")
    if not np.isfinite(adv_total_raw + VAL).all():
        raise FloatingPointError("nonfinite PPO return")

    # ---- value decomposition proxy V_S (cross-fitted, causal) ----
    vp = getattr(logger, "value_proxy", None)
    use_proxy = vp is not None and np.all(task_idx >= 0)
    if use_proxy:
        coefs, vp_info = vp.build_coefs()
        vS_row, pinfo = vp.predict_with_coefs(S.cpu().numpy() if torch.is_tensor(S) else S, task_idx, coefs)
        vp_info.update(pinfo)
        # bootstrap s2 predictions for incomplete chunk tails
        vS_next_total = np.zeros(n, np.float32)
        s2_rows_idx, s2_tasks = [], []
        for a0, a1 in chunks:
            t = a1 - 1
            if TERM[t] <= 0.5 and TRUNC[t] <= 0.5:
                # last row of chunk, nonterminal: original bootstrap path
                s2_rows_idx.append(t); s2_tasks.append(task_idx[t])
        if s2_rows_idx:
            preds, _ = vp.predict_with_coefs(S2[s2_rows_idx], np.asarray(s2_tasks, np.int64), coefs)
            for k, t in enumerate(s2_rows_idx):
                vS_next_total[t] = float(preds[k])
    else:
        vp_info = {"method": "fallback_zero_no_meta", "n": n, "fallback_rows": n,
                   "n_folds_fitted": 0, "clipped_rows": 0}
        vS_row = np.zeros(n, np.float32)
        vS_next_total = np.zeros(n, np.float32)
    vL_row = ((VAL.astype(np.float64) - ALPHA * vS_row.astype(np.float64)) / BETA).astype(np.float32)
    # bootstrap next values for total/sub decomposition
    vS_boot = np.zeros(n, np.float32)
    vL_boot = np.zeros(n, np.float32)
    for a0, a1 in chunks:
        t = a1 - 1
        if TERM[t] <= 0.5 and TRUNC[t] <= 0.5:
            vS_boot[t] = vS_next_total[t]
            vL_boot[t] = float((vnext_tot[t] - ALPHA * vS_next_total[t]) / BETA)

    def _gae_with_sub(r_vec, val_sub, vsub_row, vsub_boot, use_boot):
        adv = np.zeros(n, np.float32)
        for a0, a1 in chunks:
            last_gae = 0.0
            for t in range(a1 - 1, a0 - 1, -1):
                if TERM[t] > 0.5:
                    vn = 0.0
                elif t == a1 - 1:
                    vn = float(vsub_boot[t]) if use_boot else float(vnext_tot[t])
                else:
                    vn = float(vsub_row[t + 1])
                delta = r_vec[t] + gamma * (1.0 - TERM[t]) * vn - float(val_sub[t])
                last_gae = delta + gamma * gae_lambda * (1.0 - TERM[t]) * last_gae
                adv[t] = last_gae
        return adv

    adv_S_raw = _gae_with_sub(R_S, vS_row, vS_row, vS_boot, True)
    adv_L_raw = _gae_with_sub(R_L, vL_row, vL_row, vL_boot, True)
    # Alternative M2: V_S=0, V_L=V_total/0.9
    vS2_row = np.zeros(n, np.float32)
    vL2_row = (VAL.astype(np.float64) / BETA).astype(np.float32)
    vS2_boot = np.zeros(n, np.float32)
    vL2_boot = np.zeros(n, np.float32)
    for a0, a1 in chunks:
        t = a1 - 1
        if TERM[t] <= 0.5 and TRUNC[t] <= 0.5:
            vL2_boot[t] = float(vnext_tot[t] / BETA)
    adv_S2_raw = _gae_with_sub(R_S, vS2_row, vS2_row, vS2_boot, True)
    adv_L2_raw = _gae_with_sub(R_L, vL2_row, vL2_row, vL2_boot, True)

    # decomposition raw identity check
    err_adv_raw_1 = float(np.max(np.abs(adv_total_raw - (ALPHA * adv_S_raw + BETA * adv_L_raw))))
    err_adv_raw_2 = float(np.max(np.abs(adv_total_raw - (ALPHA * adv_S2_raw + BETA * adv_L2_raw))))
    err_val_pointwise = float(np.max(np.abs(VAL - (ALPHA * vS_row + BETA * vL_row))))
    err_reward_row = float(np.max(np.abs(R - (ALPHA * R_S + BETA * R_L))))

    # ---- original normalization / clamp (in torch, exact original ops) ----
    returns = torch.as_tensor(adv_total_raw + VAL, dtype=torch.float32, device=device)
    adv_raw_t = torch.as_tensor(adv_total_raw, dtype=torch.float32, device=device)
    adv_mean = float(adv_raw_t.mean())
    adv_std = float(adv_raw_t.std(unbiased=False))
    denom_norm = adv_raw_t.std(unbiased=False) + 1e-8
    adv_pre = (adv_raw_t - adv_raw_t.mean()) / denom_norm
    adv_t = torch.clamp(adv_pre, -10.0, 10.0)
    if not torch.isfinite(adv_t).all():
        raise FloatingPointError("nonfinite normalized advantage")
    clamp_scale = torch.where(adv_pre.abs() > 10.0, 10.0 / adv_pre.abs().clamp(min=1e-12),
                              torch.ones_like(adv_pre))

    def _norm_sub(raw_np):
        rt = torch.as_tensor(raw_np, dtype=torch.float32, device=device)
        centered = (rt - rt.mean()) / denom_norm
        return centered * clamp_scale

    A_S_used = _norm_sub(adv_S_raw)
    A_L_used = _norm_sub(adv_L_raw)
    A_S2_used = _norm_sub(adv_S2_raw)
    A_L2_used = _norm_sub(adv_L2_raw)
    err_adv_used_1 = float((ALPHA * A_S_used + BETA * A_L_used - adv_t).abs().max())
    err_adv_used_2 = float((ALPHA * A_S2_used + BETA * A_L2_used - adv_t).abs().max())
    clamp_fraction = float((adv_pre.abs() > 10.0).float().mean())

    # ---- parameter layout ----
    items, groups, nparams = param_layout(ag["ac"])
    params = [p for _, p in ag["ac"].named_parameters()]

    # transition diagnostic rows (post-hoc progress/remaining only; not model input)
    trans_rows = []
    chunk_of = np.full(n, -1, np.int64)
    prog_bin_label = lambda p: ("0-20%" if p <= 0.2 else "20-40%" if p <= 0.4 else
                                "40-60%" if p <= 0.6 else "60-80%" if p <= 0.8 else "80-100%")
    rem_bin_label = lambda r: ("1-10" if r <= 10 else "11-25" if r <= 25 else
                               "26-50" if r <= 50 else "51-100" if r <= 100 else "100+")
    for ci, (a0, a1) in enumerate(chunks):
        L = a1 - a0
        complete = bool(rows[a1 - 1][4]) and TERM[a1 - 1] > 0.5
        ep_success = -1
        if complete:
            ep_success = 1 if bool(meta[a1 - 1].get("success_terminal", False)) else 0
        for j in range(a0, a1):
            pos = j - a0 + 1
            if complete:
                progress = pos / float(L)
                remaining = L - pos + 1
                pbin = prog_bin_label(progress); rbin = rem_bin_label(remaining)
            else:
                progress = -1.0; remaining = -1; pbin = "incomplete"; rbin = "incomplete"
            trans_rows.append({
                "update_id": int(update_ctx.get("update_id", -1)),
                "global_env_step": int(update_ctx.get("global_env_step", -1)),
                "row_in_buffer": int(j),
                "episode": int(meta[j].get("episode", -1)),
                "task_index": int(meta[j].get("task_index", -1)),
                "decision_step_in_episode": int(meta[j].get("decision_step_in_episode", -1)),
                "transition_index_in_chunk": int(pos),
                "chunk_len": int(L),
                "chunk_complete": bool(complete),
                "episode_success": int(ep_success),
                "progress": float(progress), "progress_bin": pbin,
                "remaining_steps": int(remaining), "remaining_bin": rbin,
                "done": bool(meta[j].get("done", False)),
                "n_service": int(meta[j].get("n_service", 0)),
                "r_total": float(R[j]), "r_S": float(R_S[j]), "r_L": float(R_L[j]),
                "r_latency": float(meta[j].get("r_latency", 0.0)),
                "terminal_comp": float(meta[j].get("terminal_comp", 0.0)),
                "val_total": float(VAL[j]), "vS_proxy": float(vS_row[j]), "vL_proxy": float(vL_row[j]),
                "adv_total_raw": float(adv_total_raw[j]),
                "adv_S_raw_m1": float(adv_S_raw[j]), "adv_L_raw_m1": float(adv_L_raw[j]),
                "adv_S_raw_m2": float(adv_S2_raw[j]), "adv_L_raw_m2": float(adv_L2_raw[j]),
                "adv_total_used": float(adv_t[j]), "adv_S_used_m1": float(A_S_used[j]),
                "adv_L_used_m1": float(A_L_used[j]), "adv_S_used_m2": float(A_S2_used[j]),
                "adv_L_used_m2": float(A_L2_used[j]),
            })
    # transition reward identity check
    r_err_trans = 0.0
    for tr in trans_rows:
        r_err_trans = max(r_err_trans, abs(ALPHA * tr["r_S"] + BETA * tr["r_L"] - tr["r_total"]))

    mb_records = []
    layer_records = []
    n_mb_total = 0
    n_mb_skipped = 0
    max_grad_identity_err_1 = 0.0
    max_grad_identity_err_2 = 0.0
    max_grad_recon_err = 0.0
    max_shadow_err = 0.0
    mb_size = int(cfg.get("ppo_minibatch", 128))
    clip = float(cfg.get("ppo_clip", 0.2))
    ent_coef = float(cfg.get("ppo_entropy", 0.001))
    last = {}
    update_out = {}
    for epoch in range(int(cfg.get("ppo_epochs", 4))):
        perm = torch.randperm(n, device=device)
        kls, losses = [], []
        for i in range(0, n, mb_size):
            idx = perm[i:i + mb_size]
            n_mb_total += 1
            mb_local = i // mb_size
            idx_cpu = idx.detach().cpu().numpy()
            logits, val = ag["ac"](S[idx])
            p = masked_softmax(logits, M[idx])
            logp = torch.log(p.gather(1, A[idx, None]).squeeze(1) + 1e-12)
            ratio = torch.exp(torch.clamp(logp - LOGP[idx], -20.0, 20.0))
            surr1 = ratio * adv_t[idx]
            ratio_clip = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
            surr2 = ratio_clip * adv_t[idx]
            surr_min = torch.min(surr1, surr2)
            ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
            loss_pi = -surr_min.mean() - ent_coef * ent
            loss_v = F.mse_loss(val, returns[idx])
            loss = loss_pi + 0.5 * loss_v
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PPO loss or gradient")
            branch = (surr1 <= surr2).detach()
            with torch.no_grad():
                kl = ((ratio - 1) - torch.log(ratio)).mean()
                clip_frac = ((ratio - 1).abs() > clip).float().mean()
                active_clipped_frac = (~branch).float().mean()
                ratio_mean = ratio.mean()
                ratio_std = ratio.std(unbiased=False)
                ent_val = ent.detach()
                loss_pi_val = float(loss_pi.detach())
                loss_v_val = float(loss_v.detach())
                loss_surrogate_val = float(-surr_min.mean().detach())
                adv_std_mb = adv_t[idx].std(unbiased=False) if idx.numel() > 1 else torch.tensor(0.0)
                adv_mean_mb = adv_t[idx].mean()
                adv_absmax_mb = adv_t[idx].abs().max()
            # ---- diagnostic gradients on same forward graph (do not touch .grad) ----
            J_pol = surr_min.mean()
            surr_S = torch.where(branch, ratio * A_S_used[idx], ratio_clip * A_S_used[idx])
            surr_L = torch.where(branch, ratio * A_L_used[idx], ratio_clip * A_L_used[idx])
            surr_S2 = torch.where(branch, ratio * A_S2_used[idx], ratio_clip * A_S2_used[idx])
            surr_L2 = torch.where(branch, ratio * A_L2_used[idx], ratio_clip * A_L2_used[idx])
            J_S = surr_S.mean(); J_L = surr_L.mean()
            J_S2 = surr_S2.mean(); J_L2 = surr_L2.mean()
            scalar_id_err_1 = abs((ALPHA * float(J_S.detach()) + BETA * float(J_L.detach())) - float(J_pol.detach()))
            scalar_id_err_2 = abs((ALPHA * float(J_S2.detach()) + BETA * float(J_L2.detach())) - float(J_pol.detach()))
            g_pol = _flat_grad_of(J_pol, params, retain_graph=True)
            g_S = _flat_grad_of(J_S, params, retain_graph=True)
            g_L = _flat_grad_of(J_L, params, retain_graph=True)
            g_S2 = _flat_grad_of(J_S2, params, retain_graph=True)
            g_L2 = _flat_grad_of(J_L2, params, retain_graph=True)
            g_ent_raw = _flat_grad_of(ent, params, retain_graph=True)
            g_ent = g_ent_raw * ent_coef
            g_val = _flat_grad_of(-0.5 * loss_v, params, retain_graph=True)
            g_loss_check = _flat_grad_of(loss, params, retain_graph=True)
            g_pol_subs = ALPHA * g_S + BETA * g_L
            g_pol_subs2 = ALPHA * g_S2 + BETA * g_L2
            err_g1 = float(torch.linalg.vector_norm(g_pol - g_pol_subs))
            err_g2 = float(torch.linalg.vector_norm(g_pol - g_pol_subs2))
            gn_pol = float(torch.linalg.vector_norm(g_pol))
            rel_g1 = err_g1 / (gn_pol + 1e-12)
            rel_g2 = err_g2 / (gn_pol + 1e-12)
            max_grad_identity_err_1 = max(max_grad_identity_err_1, err_g1)
            max_grad_identity_err_2 = max(max_grad_identity_err_2, err_g2)
            g_total_comp = g_pol + g_ent + g_val
            g_recon_err = float(torch.linalg.vector_norm(g_total_comp - (-g_loss_check)))
            max_grad_recon_err = max(max_grad_recon_err, g_recon_err)
            # gradient norms / cosines for main M1 and alt M2
            dot_SL = float(torch.dot(g_S, g_L))
            cos_SL, normS, normL = _cos(g_S, g_L)
            angle_SL = math.acos(max(-1.0, min(1.0, cos_SL))) if cos_SL is not None else None
            weighted_normS = ALPHA * normS
            weighted_normL = BETA * normL
            norm_joint_subs = float(torch.linalg.vector_norm(g_pol_subs))
            cancellation = norm_joint_subs / (weighted_normS + weighted_normL) if (weighted_normS + weighted_normL) > 0 else None
            R_grad = weighted_normL / weighted_normS if weighted_normS > 0 else None
            R_grad_unw = normL / normS if normS > 0 else None
            cos_S_joint = (_cos(g_S, g_pol)[0] if norm_joint_subs > 0 else None)
            cos_L_joint = (_cos(g_L, g_pol)[0] if norm_joint_subs > 0 else None)
            # M2 sensitivity
            cos_SL_m2, normS_m2, normL_m2 = _cos(g_S2, g_L2)
            norm_joint_m2 = float(torch.linalg.vector_norm(g_pol_subs2))
            weighted_normS2 = ALPHA * normS_m2; weighted_normL2 = BETA * normL_m2
            R_grad_m2 = weighted_normL2 / weighted_normS2 if weighted_normS2 > 0 else None
            cancellation_m2 = norm_joint_m2 / (weighted_normS2 + weighted_normL2) if (weighted_normS2 + weighted_normL2) > 0 else None
            # zero/near-zero flags at multiple thresholds
            zero_flags = {}
            for thr in ZERO_THRESHOLDS:
                zero_flags[f"zero_S_{thr:g}"] = bool(normS <= thr)
                zero_flags[f"zero_L_{thr:g}"] = bool(normL <= thr)
            zeroS = bool(normS <= DEFAULT_ZERO_THR)
            zeroL = bool(normL <= DEFAULT_ZERO_THR)
            conflict = bool(cos_SL is not None and cos_SL < 0.0 and not zeroS and not zeroL)
            strong_conflict = bool(cos_SL is not None and cos_SL < -0.5 and not zeroS and not zeroL)
            weak_conflict = bool(conflict and not strong_conflict)
            aligned = bool(cos_SL is not None and cos_SL >= 0.0 and not zeroS and not zeroL)
            weak_aligned = bool(aligned and cos_SL < 0.5)
            strong_aligned = bool(aligned and cos_SL >= 0.5)
            # shared/critic/entropy gradients
            norm_ent = float(torch.linalg.vector_norm(g_ent))
            norm_val = float(torch.linalg.vector_norm(g_val))
            cos_pol_val, _, _ = _cos(g_pol, g_val)
            cos_S_val, _, _ = _cos(g_S, g_val)
            cos_L_val, _, _ = _cos(g_L, g_val)
            cos_pol_ent, _, _ = _cos(g_pol, g_ent)
            cos_S_ent, _, _ = _cos(g_S, g_ent)
            cos_L_ent, _, _ = _cos(g_L, g_ent)
            critic_grad_norm = norm_val
            actor_grad_norm = norm_joint_subs + norm_ent
            ratio_critic_actor = (norm_val / actor_grad_norm) if actor_grad_norm > 0 else None
            # per-layer/group stats
            def _gcos(a, b, gname):
                c = _slice_cos(a, b, groups[gname])
                return c
            shared_cos = _gcos(g_S, g_L, "shared_body")
            actor_head_cos = _gcos(g_S, g_L, "actor_head")
            critic_cos = _gcos(g_S, g_L, "critic_head")
            normS_shared = _slice_norm(g_S, groups["shared_body"])
            normL_shared = _slice_norm(g_L, groups["shared_body"])
            normS_actor = _slice_norm(g_S, groups["actor_head"])
            normL_actor = _slice_norm(g_L, groups["actor_head"])
            normS_critic = _slice_norm(g_S, groups["critic_head"])
            normL_critic = _slice_norm(g_L, groups["critic_head"])
            layer_stat_list = []
            for it in items:
                gS_seg = g_S[it["start"]:it["end"]]
                gL_seg = g_L[it["start"]:it["end"]]
                nS = float(torch.linalg.vector_norm(gS_seg))
                nL = float(torch.linalg.vector_norm(gL_seg))
                cS, _, _ = _cos(gS_seg, gL_seg)
                layer_stat_list.append({"layer": it["name"], "norm_gS": nS, "norm_gL": nL,
                                        "cos_SL": cS, "dot_SL": float(torch.dot(gS_seg, gL_seg)),
                                        "weighted_norm_gS": ALPHA * nS, "weighted_norm_gL": BETA * nL})
            # ---- actual original update sequence (capture theta_before/state_before) ----
            # Clone optimizer state BEFORE backward? backward does not modify opt state; clone now.
            theta_before = [p.detach().clone() for p in params]
            opt_state_before = _clone_sd(ag["opt"].state_dict())
            lr_now = float(ag["opt"].param_groups[0]["lr"])
            ag["opt"].zero_grad()
            loss.backward()
            gn = base.grad_norm(ag["ac"].parameters())
            skipped = False
            if not np.isfinite(gn):
                ag["opt"].zero_grad()
                skipped = True
            else:
                actual_grad_flat = _flat_vec(torch.cat([(p.grad.detach().reshape(-1).to(torch.float32)
                                                         if p.grad is not None else torch.zeros(p.numel(), device=p.device))
                                                        for p in params]))
                recon_vs_actual = float(torch.linalg.vector_norm(g_total_comp - (-actual_grad_flat)))
                max_grad_recon_err = max(max_grad_recon_err, recon_vs_actual)
                torch.nn.utils.clip_grad_norm_(ag["ac"].parameters(), 1.0)
                ag["opt"].step()
            theta_after = [p.detach().clone() for p in params]
            delta_actual = _flatten_params(theta_after) - _flatten_params(theta_before)
            norm_delta = float(torch.linalg.vector_norm(delta_actual))

            # ---- actual-update direction diagnostics ----
            dot_S_actual = float(torch.dot(g_S, delta_actual))
            dot_L_actual = float(torch.dot(g_L, delta_actual))
            dot_J_actual = float(torch.dot(g_pol, delta_actual))
            cosS_delta = (_cos(g_S, delta_actual)[0] if norm_delta > 0 and normS > 0 else None)
            cosL_delta = (_cos(g_L, delta_actual)[0] if norm_delta > 0 and normL > 0 else None)
            cosJ_delta = (_cos(g_pol, delta_actual)[0] if norm_delta > 0 and norm_joint_subs > 0 else None)
            # classify update type (raw signs; near-zero based on dot tolerance)
            dot_scale = max(1.0, normS * norm_delta, normL * norm_delta)
            near_tol = 1e-12 * dot_scale
            if skipped or norm_delta <= 0:
                update_type = "near_zero_or_skipped"
            elif zeroS or zeroL:
                update_type = "near_zero_gradient"
            elif abs(dot_S_actual) <= near_tol or abs(dot_L_actual) <= near_tol:
                update_type = "near_zero_dot"
            elif dot_S_actual > 0 and dot_L_actual > 0:
                update_type = "Type_I_good_both"
            elif dot_S_actual > 0 and dot_L_actual < 0:
                update_type = "Type_II_success_up_latency_down"
            elif dot_S_actual < 0 and dot_L_actual > 0:
                update_type = "Type_III_latency_up_success_down"
            else:
                update_type = "Type_IV_bad_both"
            # ---- projection offline simulation ----
            eps_proj = 1e-12
            projection_triggered = bool(conflict and dot_SL < 0 and normS > DEFAULT_ZERO_THR)
            projection_reason = ("none" if not projection_triggered else
                                 ("success_grad_near_zero" if zeroS else "conflict_dot_negative"))
            if projection_triggered:
                coeff = float(torch.dot(g_L, g_S)) / (float(torch.dot(g_S, g_S)) + eps_proj)
                g_L_proj = g_L - coeff * g_S
                g_proj = ALPHA * g_S + BETA * g_L_proj
                proj_grad_change_norm = float(torch.linalg.vector_norm(g_proj - g_pol))
                proj_grad_change_ratio = proj_grad_change_norm / (norm_joint_subs + 1e-12)
                norm_before = norm_joint_subs
                norm_after = float(torch.linalg.vector_norm(g_proj))
                angle_before = math.acos(max(-1.0, min(1.0, cos_SL))) if cos_SL is not None else None
                cos_SL_after, _, _ = _cos(g_S, g_L_proj)
                angle_after = math.acos(max(-1.0, min(1.0, cos_SL_after))) if cos_SL_after is not None else None
                cos_S_joint_before = cos_S_joint
                cos_L_joint_before = cos_L_joint
                cos_S_joint_after = _cos(g_S, g_proj)[0]
                cos_L_joint_after = _cos(g_L, g_proj)[0]
            else:
                g_proj = g_pol
                proj_grad_change_norm = 0.0; proj_grad_change_ratio = 0.0
                norm_before = norm_joint_subs; norm_after = norm_joint_subs
                angle_before = math.acos(max(-1.0, min(1.0, cos_SL))) if cos_SL is not None else None
                angle_after = angle_before
                cos_SL_after = cos_SL
                cos_S_joint_before = cos_S_joint; cos_L_joint_before = cos_L_joint
                cos_S_joint_after = cos_S_joint; cos_L_joint_after = cos_L_joint
            # ---- shadow optimizer: verify original, simulate projected ----
            shadow_orig_err_abs = None; shadow_orig_err_rel = None; shadow_orig_cos = None
            shadow_proj_available = False
            I_S_shadow_orig = None; I_L_shadow_orig = None; I_J_shadow_orig = None
            I_S_proj = None; I_L_proj = None; I_J_proj = None
            proj_norm_delta = None
            try:
                sh0, p0 = _build_shadow(ag["opt"], theta_before, opt_state_before)
                descent_comp = -g_total_comp
                th_sh0 = _shadow_step(sh0, p0, descent_comp)
                delta_sh0 = _flatten_params(th_sh0) - _flatten_params(theta_before)
                if norm_delta > 0:
                    shadow_orig_err_abs = float(torch.max(torch.abs(delta_sh0 - delta_actual)))
                    shadow_orig_err_rel = float(torch.linalg.vector_norm(delta_sh0 - delta_actual) / (norm_delta + 1e-12))
                    shadow_orig_cos = _cos(delta_sh0, delta_actual)[0]
                else:
                    shadow_orig_err_abs = float(torch.max(torch.abs(delta_sh0)))
                    shadow_orig_err_rel = float(torch.linalg.vector_norm(delta_sh0) / 1e-12)
                    shadow_orig_cos = None
                max_shadow_err = max(max_shadow_err, shadow_orig_err_rel or 0.0)
                I_S_shadow_orig = float(torch.dot(g_S, delta_sh0))
                I_L_shadow_orig = float(torch.dot(g_L, delta_sh0))
                I_J_shadow_orig = float(torch.dot(g_pol, delta_sh0))
                if projection_triggered:
                    sh1, p1 = _build_shadow(ag["opt"], theta_before, opt_state_before)
                    descent_proj = -(g_proj + g_ent + g_val)
                    th_sh1 = _shadow_step(sh1, p1, descent_proj)
                    delta_sh1 = _flatten_params(th_sh1) - _flatten_params(theta_before)
                    shadow_proj_available = True
                    proj_norm_delta = float(torch.linalg.vector_norm(delta_sh1))
                    I_S_proj = float(torch.dot(g_S, delta_sh1))
                    I_L_proj = float(torch.dot(g_L, delta_sh1))
                    I_J_proj = float(torch.dot(g_pol, delta_sh1))
                else:
                    delta_sh1 = delta_sh0
                    proj_norm_delta = float(torch.linalg.vector_norm(delta_sh0))
                    I_S_proj = I_S_shadow_orig; I_L_proj = I_L_shadow_orig; I_J_proj = I_J_shadow_orig
            except Exception as e:
                # diagnostic shadow failure must not change actual update; log error
                shadow_orig_err_abs = None; shadow_orig_err_rel = None
                proj_norm_delta = None
                update_ctx.setdefault("shadow_errors", []).append(f"{type(e).__name__}: {e}")
            projected_success_improvement = (I_S_proj - I_S_shadow_orig) if (I_S_proj is not None and I_S_shadow_orig is not None) else None
            projected_latency_change = (I_L_proj - I_L_shadow_orig) if (I_L_proj is not None and I_L_shadow_orig is not None) else None
            projected_joint_change = (I_J_proj - I_J_shadow_orig) if (I_J_proj is not None and I_J_shadow_orig is not None) else None
            # ---- optional independent heldout proxy validation on same rollout (triggered only) ----
            heldout_info = {}
            if projection_triggered and _functional_call is not None and shadow_proj_available and idx_cpu.size > 0:
                try:
                    mb_eps = set(int(e) for e in episode_arr[idx_cpu] if int(e) >= 0)
                    cand = np.array([j for j in range(n) if j not in set(int(x) for x in idx_cpu)
                                     and (int(episode_arr[j]) not in mb_eps) and int(episode_arr[j]) >= 0], dtype=np.int64)
                    if cand.size >= 16:
                        take = cand[:min(128, cand.size)]
                        Sh = S[take]; Mh = M[take]; Ah = A[take]; LOGPh = LOGP[take]
                        AS_h = A_S_used[take]; AL_h = A_L_used[take]; AT_h = adv_t[take]
                        th_before_flat = _flatten_params(theta_before)
                        th_sh1_flat = _flatten_params(th_sh1)
                        sd_before = _state_dict_from_flat(items, th_before_flat, device)
                        sd_proj = _state_dict_from_flat(items, th_sh1_flat, device)
                        J_S_b = _surrogate_on_rows(ag["ac"], sd_before, Sh, Mh, Ah, LOGPh, AS_h, clip)
                        J_L_b = _surrogate_on_rows(ag["ac"], sd_before, Sh, Mh, Ah, LOGPh, AL_h, clip)
                        J_T_b = _surrogate_on_rows(ag["ac"], sd_before, Sh, Mh, Ah, LOGPh, AT_h, clip)
                        J_S_p = _surrogate_on_rows(ag["ac"], sd_proj, Sh, Mh, Ah, LOGPh, AS_h, clip)
                        J_L_p = _surrogate_on_rows(ag["ac"], sd_proj, Sh, Mh, Ah, LOGPh, AL_h, clip)
                        J_T_p = _surrogate_on_rows(ag["ac"], sd_proj, Sh, Mh, Ah, LOGPh, AT_h, clip)
                        heldout_info = {"heldout_n": int(len(take)),
                                        "heldout_success_change": (J_S_p - J_S_b) if None not in (J_S_p, J_S_b) else None,
                                        "heldout_latency_change": (J_L_p - J_L_b) if None not in (J_L_p, J_L_b) else None,
                                        "heldout_joint_change": (J_T_p - J_T_b) if None not in (J_T_p, J_T_b) else None}
                    else:
                        heldout_info = {"heldout_unavailable_reason": "no_independent_task_rows_in_same_rollout", "heldout_n": 0}
                except Exception as e:
                    heldout_info = {"heldout_unavailable_reason": f"{type(e).__name__}: {e}", "heldout_n": 0}
            # ---- epoch stop bookkeeping (same as original) ----
            kls.append(float(kl)); losses.append(float(loss.detach()))
            last = {"loss_pi": float(loss_pi.detach()),
                    "loss_v": float(loss_v.detach()),
                    "grad_pi": float(gn),
                    "approx_kl": float(kl),
                    "clip_frac": float(clip_frac),
                    "policy_entropy": float(ent.detach())}
            # record minibatch diagnostics
            rec = {
                "update_id": int(update_ctx.get("update_id", -1)),
                "rollout_id": int(update_ctx.get("rollout_id", -1)),
                "global_env_step": int(update_ctx.get("global_env_step", -1)),
                "episode_start": int(update_ctx.get("episode_start", -1)),
                "episode_end": int(update_ctx.get("episode_end", -1)),
                "ppo_epoch": int(epoch + 1),
                "minibatch_in_epoch": int(mb_local),
                "minibatch_id": int(n_mb_total),
                "minibatch_size": int(idx.numel()),
                "learning_rate": float(lr_now),
                "reward_mean": float(np.mean(R[idx_cpu])) if idx_cpu.size else None,
                "success_fraction": float(np.mean([1.0 if meta[j].get("success_terminal", False) else 0.0 for j in idx_cpu])) if idx_cpu.size else None,
                "advantage_mean": float(adv_mean_mb),
                "advantage_std": float(adv_std_mb),
                "advantage_absmax": float(adv_absmax_mb),
                "normalized_advantage_global_mean": float(adv_mean),
                "normalized_advantage_global_std": float(adv_std),
                "clamp_fraction_global": float(clamp_fraction),
                "policy_loss": float(loss_pi_val),
                "policy_surrogate_loss": float(loss_surrogate_val),
                "value_loss": float(loss_v_val),
                "entropy": float(ent_val),
                "approx_kl": float(kl),
                "clip_fraction": float(clip_frac),
                "active_clipped_branch_fraction": float(active_clipped_frac),
                "ratio_mean": float(ratio_mean),
                "ratio_std": float(ratio_std),
                "gradient_clip_triggered": bool(float(gn) > 1.0),
                "grad_norm_original_task": float(gn),
                "update_skipped_nonfinite_grad": bool(skipped),
                "norm_gS": float(normS), "norm_gL": float(normL),
                "weighted_norm_gS": float(weighted_normS), "weighted_norm_gL": float(weighted_normL),
                "norm_joint": float(norm_joint_subs),
                "cos_SL": cos_SL, "angle_SL": angle_SL, "dot_SL": float(dot_SL),
                "conflict_flag": bool(conflict), "strong_conflict_flag": bool(strong_conflict),
                "weak_conflict_flag": bool(weak_conflict),
                "weak_aligned_flag": bool(weak_aligned), "strong_aligned_flag": bool(strong_aligned),
                "conflict_cat": ("strong_conflict" if strong_conflict else "weak_conflict" if weak_conflict
                                 else "weak_aligned" if weak_aligned else "strong_aligned" if strong_aligned
                                 else "invalid_or_zero_gradient"),
                "zero_success_grad_flag": bool(zeroS), "zero_latency_grad_flag": bool(zeroL),
                "both_zero_grad_flag": bool(zeroS and zeroL),
                "both_nonzero_grad_flag": bool(not zeroS and not zeroL),
                "cancellation_ratio": cancellation,
                "cos_S_joint": cos_S_joint, "cos_L_joint": cos_L_joint,
                "norm_value_grad": float(norm_val), "norm_entropy_grad": float(norm_ent),
                "policy_critic_cos": cos_pol_val, "success_critic_cos": cos_S_val,
                "latency_critic_cos": cos_L_val, "policy_entropy_cos": cos_pol_ent,
                "success_entropy_cos": cos_S_ent, "latency_entropy_cos": cos_L_ent,
                "actor_grad_norm": float(actor_grad_norm), "critic_actor_norm_ratio": ratio_critic_actor,
                "norm_actual_parameter_update": float(norm_delta),
                "dot_success_actual_update": float(dot_S_actual),
                "dot_latency_actual_update": float(dot_L_actual),
                "dot_joint_actual_update": float(dot_J_actual),
                "cos_S_delta": cosS_delta, "cos_L_delta": cosL_delta, "cos_J_delta": cosJ_delta,
                "actual_update_type": update_type,
                "actual_update_near_tol": float(near_tol),
                "projection_triggered": bool(projection_triggered),
                "projection_reason": projection_reason,
                "projected_gradient_norm": float(norm_after),
                "projection_grad_change_norm": float(proj_grad_change_norm),
                "projection_grad_change_ratio": float(proj_grad_change_ratio),
                "cos_SL_after_projection": cos_SL_after,
                "angle_SL_before_projection": angle_before, "angle_SL_after_projection": angle_after,
                "cos_S_joint_before_projection": cos_S_joint_before,
                "cos_L_joint_before_projection": cos_L_joint_before,
                "cos_S_joint_after_projection": cos_S_joint_after,
                "cos_L_joint_after_projection": cos_L_joint_after,
                "shadow_original_max_abs_err": shadow_orig_err_abs,
                "shadow_original_rel_err": shadow_orig_err_rel,
                "shadow_original_cos": shadow_orig_cos,
                "shadow_proj_norm_update": proj_norm_delta,
                "dot_success_shadow_orig": I_S_shadow_orig,
                "dot_latency_shadow_orig": I_L_shadow_orig,
                "dot_joint_shadow_orig": I_J_shadow_orig,
                "dot_success_shadow_projected": I_S_proj,
                "dot_latency_shadow_projected": I_L_proj,
                "dot_joint_shadow_projected": I_J_proj,
                "projected_success_improvement": projected_success_improvement,
                "projected_latency_change": projected_latency_change,
                "projected_joint_change": projected_joint_change,
                "grad_identity_err_m1": float(err_g1), "grad_identity_rel_err_m1": float(rel_g1),
                "grad_identity_err_m2": float(err_g2), "grad_identity_rel_err_m2": float(rel_g2),
                "scalar_policy_identity_err_m1": float(scalar_id_err_1),
                "scalar_policy_identity_err_m2": float(scalar_id_err_2),
                "grad_recon_total_err": float(recon_vs_actual) if not skipped else None,
                "cos_SL_m2": cos_SL_m2, "norm_gS_m2": float(normS_m2), "norm_gL_m2": float(normL_m2),
                "weighted_norm_gS_m2": float(weighted_normS2), "weighted_norm_gL_m2": float(weighted_normL2),
                "norm_joint_m2": float(norm_joint_m2),
                "R_grad_m2": R_grad_m2, "cancellation_m2": cancellation_m2,
                "R_grad": R_grad, "R_grad_unweighted": R_grad_unw,
                "shared_cos_SL": shared_cos, "actor_head_cos_SL": actor_head_cos,
                "critic_head_cos_SL": critic_cos,
                "norm_gS_shared_body": float(normS_shared), "norm_gL_shared_body": float(normL_shared),
                "norm_gS_actor_head": float(normS_actor), "norm_gL_actor_head": float(normL_actor),
                "norm_gS_critic_head": float(normS_critic), "norm_gL_critic_head": float(normL_critic),
                "vS_proxy_mean": float(np.mean(vS_row[idx_cpu])) if idx_cpu.size else None,
                "episode_min": int(np.min(episode_arr[idx_cpu])) if idx_cpu.size and np.any(episode_arr[idx_cpu] >= 0) else -1,
                "episode_max": int(np.max(episode_arr[idx_cpu])) if idx_cpu.size and np.any(episode_arr[idx_cpu] >= 0) else -1,
                "task_ids_in_minibatch": sorted(set(int(task_idx[j]) for j in idx_cpu if int(task_idx[j]) >= 0)),
            }
            rec.update(zero_flags)
            rec.update(heldout_info)
            mb_records.append(rec)
            for lst in layer_stat_list:
                lr_rec = dict(lst)
                lr_rec.update({"update_id": int(update_ctx.get("update_id", -1)),
                               "ppo_epoch": int(epoch + 1), "minibatch_id": int(n_mb_total),
                               "episode_start": int(update_ctx.get("episode_start", -1)),
                               "episode_end": int(update_ctx.get("episode_end", -1))})
                layer_records.append(lr_rec)
        if float(np.mean(kls)) > 1.5 * float(cfg.get("ppo_target_kl", 0.02)):
            last["ppo_epochs_done"] = epoch + 1
            update_out["ppo_epochs_done"] = epoch + 1
            update_out["early_stopped_target_kl"] = True
            break
        last["ppo_epochs_done"] = epoch + 1
        update_out["ppo_epochs_done"] = epoch + 1
    update_out["early_stopped_target_kl"] = False
    # clear buffer exactly as original at end
    buf.clear()
    # write update artifacts via logger
    update_info = {
        "update_id": int(update_ctx.get("update_id", -1)),
        "rollout_id": int(update_ctx.get("rollout_id", -1)),
        "global_env_step": int(update_ctx.get("global_env_step", -1)),
        "episode_start": int(update_ctx.get("episode_start", -1)),
        "episode_end": int(update_ctx.get("episode_end", -1)),
        "n_rows": int(n), "n_minibatches": int(n_mb_total),
        "ppo_epochs_done": int(update_out.get("ppo_epochs_done", 0)),
        "early_stopped_target_kl": bool(update_out.get("early_stopped_target_kl", False)),
        "reward_row_identity_max_err": float(err_reward_row),
        "reward_transition_identity_max_err": float(r_err_trans),
        "val_pointwise_identity_max_err": float(err_val_pointwise),
        "adv_raw_identity_max_err_m1": float(err_adv_raw_1),
        "adv_raw_identity_max_err_m2": float(err_adv_raw_2),
        "adv_used_identity_max_err_m1": float(err_adv_used_1),
        "adv_used_identity_max_err_m2": float(err_adv_used_2),
        "clamp_fraction": float(clamp_fraction),
        "value_proxy_info": vp_info,
        "grad_identity_max_err_m1": float(max_grad_identity_err_1),
        "grad_identity_max_err_m2": float(max_grad_identity_err_2),
        "grad_total_reconstruction_max_err": float(max_grad_recon_err),
        "shadow_original_max_rel_err": float(max_shadow_err),
        "n_mb_skipped": int(n_mb_skipped),
        "update_out": update_out,
        "last": last,
        "episode_min": int(np.min(episode_arr[episode_arr >= 0])) if np.any(episode_arr >= 0) else -1,
        "episode_max": int(np.max(episode_arr)) if n else -1,
        "task_ids": sorted(set(int(x) for x in task_idx if x >= 0)),
        "shadow_errors": update_ctx.get("shadow_errors", []),
        "done_flag": bool(update_ctx.get("done_flag", False)),
    }
    logger.write_update(update_info, mb_records, layer_records, trans_rows)
    return last


class DiagLogger:
    def __init__(self, log_dir, value_proxy=None):
        self.log_dir = Path(log_dir)
        (self.log_dir / "updates").mkdir(parents=True, exist_ok=True)
        (self.log_dir / "transitions").mkdir(parents=True, exist_ok=True)
        self.value_proxy = value_proxy
        self.update_files = []

    def write_update(self, update_info, mb_records, layer_records, trans_rows):
        uid = int(update_info["update_id"])
        p = self.log_dir / "updates" / f"update_{uid:04d}.json"
        gd.write_json_atomic(p, {"update": update_info, "minibatches": mb_records,
                                 "layers": layer_records})
        tp = self.log_dir / "transitions" / f"update_{uid:04d}_transitions.csv.gz"
        if trans_rows:
            tmp = tp.with_suffix(".gz.tmp")
            with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(trans_rows[0].keys()))
                w.writeheader()
                w.writerows(trans_rows)
            os.replace(tmp, tp)
        self.update_files.append(str(p))

    def truncate_after_update(self, max_update_id):
        """Delete update/transition logs with update_id > max_update_id (for resume consistency)."""
        removed = []
        for p in sorted((self.log_dir / "updates").glob("update_*.json")):
            try:
                uid = int(p.stem.split("_")[1])
            except Exception:
                continue
            if uid > max_update_id:
                p.unlink(); removed.append(str(p))
                tp = self.log_dir / "transitions" / f"update_{uid:04d}_transitions.csv.gz"
                if tp.exists():
                    tp.unlink(); removed.append(str(tp))
        return removed

    def load_existing(self):
        ups = []
        for p in sorted((self.log_dir / "updates").glob("update_*.json")):
            d = gd.read_json(p, None)
            if d:
                ups.append(d)
        return ups
