#!/usr/bin/env python3
"""P9-K shared components: predictors, 159-d state, SR constraint, replays."""
from __future__ import annotations

import json
import os
import sys
from collections import deque
from pathlib import Path

os.environ.setdefault("CITYNAV_DATA",
                      "/data/citynav_mec/datasets/citynav_data")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9K = HERE.parent
STAGE17D = P9K.parent
ASSOC = STAGE17D.parent
REPO = ASSOC.parents[1]
P9J = STAGE17D / "p9_j"
P9G = STAGE17D / "p9_g_revised"
for p in [HERE, P9J / "scripts", P9G / "scripts", P9G / "rewards",
          ASSOC / "src", ASSOC / "stage17c", ASSOC / "stage17d",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p9/scripts",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p6",
          REPO / "experiments/17_dual_objective_mec_association/stage17d/p7"]:
    sys.path.insert(0, str(p))

import train17c as base                               # noqa: E402
import j0_common as jc                                # noqa: E402
import j1_data as jd                                  # noqa: E402
from train_predictor import ActionNet, AgreeNet       # noqa: E402
from reward_p9g_linear import P9GLinearBudgetReward   # noqa: E402

TYPES = ("small", "medium", "ts", "tm", "large")
AGREE_TYPES = ("small", "medium", "tm", "large")
NORM = json.loads((jd.DATA / "norm_stats.json").read_text())
PRED_DIR_A = P9J / "j1_predictors/action_prediction/J1A_M"
PRED_DIR_B = P9J / "j1_predictors/disagreement_detection/J1BC_M"
EXTRA_UAV_MS = 0.00365          # ~5.4 MFLOPs / 1.5 TFLOPS, incl. feature cost
P_ENC_W = 15.0                  # UAV compute power proxy (config p_enc_w)
EXTRA_ENERGY_J = P_ENC_W * EXTRA_UAV_MS / 1000.0
SUIT_DIR = P9K / "k4_predictor_enhancement/architecture_ablation"
SUIT_CKPT = Path("/data/citynav_mec/runs/p9_k/k4d/suit_model_cond/best.pt")


class SRWeightedReward:
    """G = a*S + b*(1 - D/(U*SR_est)); no Lagrangian constraint."""

    def __init__(self, success_weight=0.01, delay_weight=0.99,
                 d_upper_ms=80000.0, window=100):
        from collections import deque
        self.a = float(success_weight); self.b = float(delay_weight)
        self.d_upper = float(d_upper_ms); self.window = int(window)
        self.hist = deque(maxlen=self.window)
        self.sr_base = 0.5; self.sr_est = 0.5; self.scale = self.d_upper * 0.5
        self.d_prev = 0.0

    def begin_episode(self):
        prior = 20.0
        self.sr_base = float((sum(self.hist) + 0.5 * prior)
                             / (len(self.hist) + prior))
        self.sr_est = float(np.clip(self.sr_base, 0.2, 1.0))
        self.scale = self.d_upper * self.sr_est
        self.d_prev = 0.0
        return self.sr_base

    def end_episode(self, success):
        self.hist.append(1 if success else 0)

    def F(self, d_ms):
        return self.b * (1.0 - float(d_ms) / self.scale)

    def step(self, d_new, done, success):
        d = float(d_new)
        f = self.b * (1.0 - d / self.scale)
        fp = self.b * (1.0 - self.d_prev / self.scale)
        r = f - fp
        self.d_prev = d
        term = (self.b + self.a * (1.0 if success else 0.0)) if done else 0.0
        return r + term, r, self.a * (1.0 if success else 0.0), term


class SuitCtx:
    """M2 action/agreement + K4-D CondNet -> five suitability outputs."""

    def __init__(self, device="cuda"):
        self.device = device
        import hashlib
        sys.path.insert(0, str(P9K / "k4_predictor_enhancement"))
        from architecture_ablation import k4_models as km
        sys.path.insert(0, str(P9K / "k4_predictor_enhancement/expert_suitability"))
        from train_suitability_cond import CondNet
        self.ma = km.build("action", "M2", 4786, 256, False).to(device)
        self.ma.load_state_dict(torch.load(SUIT_DIR / "M2_action/best.pt",
                                           map_location=device,
                                           weights_only=False)["model"])
        self.mb = km.build("agreement", "M2", 4786, 256, True).to(device)
        self.mb.load_state_dict(torch.load(SUIT_DIR / "M2_agree/best.pt",
                                           map_location=device,
                                           weights_only=False)["model"])
        self.ms = CondNet().to(device)
        self.ms.load_state_dict(torch.load(SUIT_CKPT, map_location=device,
                                           weights_only=False)["model"])
        for m in (self.ma, self.mb, self.ms):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        self.sha = {}
        for name, f in (("M2_action", SUIT_DIR / "M2_action/best.pt"),
                        ("M2_agree", SUIT_DIR / "M2_agree/best.pt"),
                        ("suit", SUIT_CKPT)):
            self.sha[name] = hashlib.sha256(Path(f).read_bytes()).hexdigest()

    @torch.no_grad()
    def predict(self, x):
        xb = torch.as_tensor(x[None], device=self.device)
        p = torch.softmax(self.ma(xb), -1).flatten(1)
        o, d = self.mb(xb)
        z = torch.cat([p, torch.sigmoid(o), torch.sigmoid(d)[:, None]], 1)
        return self.ms(torch.cat([xb, z], 1))[0].cpu().numpy().astype(np.float32)



class PredictorCtx:
    def __init__(self, device="cuda", pool=None):
        self.device = device
        ca = json.loads((PRED_DIR_A / "config.json").read_text())
        cb = json.loads((PRED_DIR_B / "config.json").read_text())
        self.model_a = ActionNet(ca["d_in"], ca["hidden"]).to(device)
        ck = torch.load(PRED_DIR_A / "best.pt", map_location=device,
                        weights_only=False)
        self.model_a.load_state_dict(ck["model"])
        self.model_b = AgreeNet(cb["d_in"], cb["hidden"],
                                cb.get("disagree_head", False)).to(device)
        ck = torch.load(PRED_DIR_B / "best.pt", map_location=device,
                        weights_only=False)
        self.model_b.load_state_dict(ck["model"])
        for m in (self.model_a, self.model_b):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        self.quality = np.asarray([pool.quality[t] for t in TYPES],
                                  np.float32) if pool is not None else np.zeros(5, np.float32)
        self.sha = {}
        import hashlib
        for name, d in (("J1A_M", PRED_DIR_A), ("J1BC_M", PRED_DIR_B)):
            h = hashlib.sha256((d / "best.pt").read_bytes()).hexdigest()
            self.sha[name] = h

    def featurize(self, feat):
        parts = []
        for name, f in (("state129", feat["state129"]),
                        ("cur_pool", feat["cur_pool"]),
                        ("target", feat["target"]),
                        ("hist_vis", feat["hist_vis"]),
                        ("belief", feat["belief"]), ("match", feat["match"]),
                        ("landmarks", feat["landmarks"]), ("uav", feat["uav"]),
                        ("hist_pose", feat["hist_pose"]),
                        ("hist_act", feat["hist_act"])):
            st = NORM[name]
            mean = np.asarray(st["mean"], np.float32)
            std = np.asarray(st["std"], np.float32)
            parts.append((np.asarray(f, np.float32) - mean) / np.maximum(std, 1e-6))
        return np.concatenate(parts)

    @torch.no_grad()
    def predict(self, x):
        xb = torch.as_tensor(x[None], device=self.device)
        P = torch.softmax(self.model_a(xb), -1)[0].cpu().numpy()  # 5,4
        o, d = self.model_b(xb)
        agree = torch.sigmoid(o)[0].cpu().numpy()                  # 4
        dis = float(torch.sigmoid(d)[0])
        return P.reshape(-1), agree, dis


class K2Env(base.EpisodeEnv17):
    """Env with one-step percept cache and predictor-cost accounting."""

    _percept_cache = None

    def __init__(self, *a, extra_uav_ms=EXTRA_UAV_MS,
                 extra_energy_j=EXTRA_ENERGY_J, **kw):
        super().__init__(*a, **kw)
        self.extra_uav_ms = float(extra_uav_ms)
        self.extra_energy_j = float(extra_energy_j)

    def clear_cache(self):
        self._percept_cache = None

    def start(self, task):
        # The cache must never leak across episodes: otherwise the first
        # decision of a new episode reuses the previous episode's percept
        # (stale belief/view) for both state features and env.step().
        self._percept_cache = None
        super().start(task)

    def prepare(self, percept):
        self._percept_cache = percept

    def perceive(self):
        if self._percept_cache is not None:
            return self._percept_cache
        return super().perceive()

    def candidate_table(self):
        rows = super().candidate_table()
        if self.extra_uav_ms > 0:
            c = self.cfg
            for r in rows:
                r["latency"] = dict(r["latency"])
                r["latency"]["d_coll_ms"] += self.extra_uav_ms
                r["service_energy_j"] += self.extra_energy_j
                r["deadline_valid"] = (r["latency"]["d_coll_ms"]
                                       <= c.d_max_ms) if c.enforce_deadline else True
                r["energy_valid"] = (r["service_energy_j"]
                                     <= self.remaining_energy_j) if c.enforce_energy else True
                r["feasible"] = (r["coverage_valid"] and r["deadline_valid"]
                                 and r["energy_valid"])
        return rows

    def step(self, node):
        out = super().step(node)
        if (self.extra_energy_j > 0 and isinstance(out[2], dict)
                and out[2].get("d_coll_ms") is not None):
            self.cumulative_energy_j += self.extra_energy_j
            self.remaining_energy_j -= self.extra_energy_j
        return out


def build_state(env, cfg, reward, percept, ctx, mode, suit=None):
    v, meta = base.build_state17(env, cfg)
    s129 = np.concatenate([v, np.asarray(
        [env.cumulative_coll_latency_ms / 10000.0, reward.sr_base],
        np.float32)]).astype(np.float32)
    if mode == "base":
        return s129, meta
    feat = jc.extract_features(env, percept, s129)
    x = ctx.featurize(feat)
    probs, agree, dis = ctx.predict(x)
    extra = np.concatenate([probs.astype(np.float32),
                            agree.astype(np.float32),
                            np.asarray([dis], np.float32),
                            ctx.quality.astype(np.float32)])
    s159 = np.concatenate([s129, extra]).astype(np.float32)
    if mode == "suit164":
        q = suit.predict(x)
        return np.concatenate([s159, q]).astype(np.float32), meta
    return s159, meta


class ReplayK(base.Replay17):
    """Replay storing base rewards + terminal success; resamples with mu."""

    def __init__(self, state_dim, n_act, cap, seed):
        super().__init__(state_dim, n_act, cap, seed)
        self.succ = np.zeros(cap, np.float32)
        self.mu = 0.0

    def add_k(self, s, m, a, r, s2, m2, d, succ):
        i = self.ptr
        self.s[i], self.m[i], self.a[i], self.r[i] = s, m, a, r
        self.s2[i], self.m2[i], self.d[i] = s2, m2, d
        self.succ[i] = succ
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, bs, device):
        idx = self.rng.integers(0, self.size, size=bs)
        r = self.r[idx] + (self.mu * (self.succ[idx] - 0.5) * self.d[idx])
        t = lambda v: torch.as_tensor(v, device=device)  # noqa: E731
        return (t(self.s[idx]), t(self.m[idx]), t(self.a[idx]), t(r),
                t(self.s2[idx]), t(self.m2[idx]), t(self.d[idx]))


class NStepK:
    def __init__(self, n, replay):
        self.n, self.replay = n, replay
        self.buf = deque()

    def add(self, s, m, a, r, terminal, s2, m2, success):
        self.buf.append((s, m, a, r, s2, m2, 1.0 if success else 0.0))
        if terminal:
            while self.buf:
                rsum = sum(x[3] for x in self.buf)
                first, last = self.buf[0], self.buf[-1]
                self.replay.add_k(first[0], first[1], first[2], rsum,
                                  last[4], last[5], 1.0, last[6])
                self.buf.popleft()
        elif len(self.buf) >= self.n:
            rsum = sum(x[3] for x in list(self.buf)[:self.n])
            first = self.buf[0]
            last = list(self.buf)[self.n - 1]
            self.replay.add_k(first[0], first[1], first[2], rsum,
                              last[4], last[5], 0.0, 0.0)
            self.buf.popleft()

    def flush(self, terminal):
        while self.buf:
            rsum = sum(x[3] for x in self.buf)
            first, last = self.buf[0], self.buf[-1]
            self.replay.add_k(first[0], first[1], first[2], rsum,
                              last[4], last[5],
                              1.0 if terminal else 0.0, 0.0)
            self.buf.popleft()


class MuController:
    def __init__(self, init=0.0, eta=0.05, window=100):
        self.mu = float(init)
        self.eta = float(eta)
        self.window = int(window)
        self.win = deque(maxlen=self.window)
        self.last_update_ep = 0
        self.history = []

    def observe(self, success):
        self.win.append(1.0 if success else 0.0)

    def sr_est(self):
        return float(np.mean(self.win)) if self.win else None

    def maybe_update(self, ep, can_update=True):
        if not can_update or len(self.win) < self.window:
            return None
        if ep - self.last_update_ep < self.window:
            return None
        sr = float(np.mean(self.win))
        delta = self.eta * (0.50 - sr)
        old = self.mu
        self.mu = max(0.0, self.mu + delta)
        self.last_update_ep = ep
        self.history.append({"episode": int(ep), "sr": sr, "delta": delta,
                             "mu": self.mu})
        return {"episode": ep, "sr": sr, "delta": delta, "mu": self.mu,
                "old": old}
