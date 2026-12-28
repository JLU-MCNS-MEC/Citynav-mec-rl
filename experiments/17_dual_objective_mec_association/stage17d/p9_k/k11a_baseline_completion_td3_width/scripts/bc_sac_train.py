#!/usr/bin/env python3
"""K11-A SAC entropy sensitivity trainer (K11-A-SAC-Entropy03 / Entropy07).

Derived from K11-A-NetDepth-FixedLR trainer; SAC math identical except sac_eta (0.3/0.7),
4,000 episodes, batch=128, fixed LR=1e-4 all optimizers, seed42, fresh Ep0.

Trains true DDQN (Double DQN target: online q selects a*, target qt evaluates),
DDPG, TD3, SAC for exactly 5000 episodes (initial 4000 design extended by user instruction 2026-12-26; all else unchanged) with ALL optimizer learning rates
fixed at 1e-4 including SAC alpha optimizer (no LR decay/scheduler), original
epsilon schedule, environment, reward, frozen experts/predictors, task order
and all other hyperparameters unchanged. Structural change: hidden_dims =
[256,256,256] with ReLU (three hidden layers).

Independent network classes (nd_nets.py) and independent output dir;
historical/shared scripts are imported read-only and never modified.
Reward is strictly the unchanged K10-A reward implementation (K10Reward).
Fresh runs always initialize networks randomly at Episode 0; resume only accepts
a checkpoint from this same K11-A-NetDepth-FixedLR task/algo/hidden_dims.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path

os.environ.setdefault("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")
os.environ.setdefault("MEC_POSITIONS_FILE", "/home/zhangty/workspaces/Citynav-mec-rl/experiments/mec_deployment_feasibility/results/mec_positions_k10.json")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = HERE.parents[5]
_ORIG_EXT_SCRIPTS = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/k11a_extension/scripts"
_ORIG_SCRIPTS = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts"
_STAGE17D = REPO / "experiments/17_dual_objective_mec_association/stage17d"
for _p in (str(HERE), str(_ORIG_EXT_SCRIPTS), str(_ORIG_SCRIPTS),
           str(_STAGE17D / "stage17c"), str(_STAGE17D / "p6"), str(_STAGE17D / "p7"), str(_STAGE17D / "p9" / "scripts")):
    if _p not in sys.path: sys.path.insert(0, _p)
from k11_common import *  # noqa: E402,F403
import k_common as kc
import train17c as base
from pool17 import load_pool
from train_p6 import epsilon
from updates_p9 import act_p9, make_agents_p9, dqn_update_p9, ppo_update_p9, sac_update_p9
from bc_nets_netdepth import (QNetNetDepth, ActorCriticNetDepth, N_ACT, STATE_DIM,
                     make_agents_netdepth, validate_hidden_dims)
import bc_updates_sac as hp_updates
from bc_updates_sac import sac_update_diag
from k10_common import K10Replay, K10NStep, run_episode_k10, K10_ALPHA, K10_BETA, ref_k10a, ref_k9a, ref_k9c, D_REF_MS
from k10_ext_common import K10PpoBuffer, run_episode_k10_ext

SCHEDULE = 4000
UPDATE_EVERY = 4
TYPES = kc.TYPES
EXP_NAME = "K11-A-Baseline-Completion-TD3-Width"
SOURCE_EXP_NAME = "K11-A-TD3-SAC-Hyperparam"
SOURCE_TASK_NAME = "K11-A-SAC-S3-Eta03-AlphaMax003"
FIXED_LR = 1e-4
SAC_ALPHA_LR = 1e-4
FORMAL_EPISODES = 4000


def _opt_lrs(opt):
    return [float(g["lr"]) for g in opt.param_groups]


def expected_lrs(algo, ep, schedule):
    """FixedLR requirement: all optimizer LRs exactly 1e-4 at every episode.

    No dependence on ep or schedule (no linear/cosine decay/warmup). SAC alpha
    optimizer LR is also 1e-4; alpha itself remains auto-tuned.
    """
    alpha = SAC_ALPHA_LR if algo == "sac" else None
    return float(FIXED_LR), float(FIXED_LR), alpha


def apply_lr_schedule(ag, algo, ep, schedule):
    """Enforce fixed 1e-4 on all actor/critic/ddqn and SAC alpha optimizers."""
    actor_lr, critic_lr, alpha_lr = expected_lrs(algo, ep, schedule)
    for key, opt in ag.items():
        if key.startswith("opt"):
            target_lr = alpha_lr if key == "opt_alpha" else (actor_lr if key == "opt_pi" else critic_lr)
            if target_lr is None:
                raise RuntimeError(f"{algo}: unexpected optimizer {key}")
            for g in opt.param_groups:
                g["lr"] = float(target_lr)
    if algo == "sac":
        if "opt_alpha" not in ag:
            raise RuntimeError("SAC missing opt_alpha")
    elif "opt_alpha" in ag:
        raise RuntimeError(f"{algo}: unexpected opt_alpha")
    return actor_lr, critic_lr, alpha_lr


def lr_report(ag, algo, ep, schedule):
    """Return actual optimizer LR values and verify fixed 1e-4 at this episode."""
    exp_a, exp_c, exp_al = expected_lrs(algo, ep, schedule)
    actor_opt = ag["opt_pi"] if "opt_pi" in ag else ag["opt"]
    critic_opts = [ag[k] for k in ("opt_q", "opt") if k in ag]
    a_lrs = _opt_lrs(actor_opt)
    c_lrs = [x for opt in critic_opts for x in _opt_lrs(opt)]
    al_lrs = _opt_lrs(ag["opt_alpha"]) if algo == "sac" and "opt_alpha" in ag else []
    def stats(v):
        return {"min": min(v) if v else None, "max": max(v) if v else None,
                "mean": (sum(v) / len(v)) if v else None, "n_groups": len(v)}
    rep = {"algorithm": algo, "episode": int(ep), "schedule": int(schedule),
           "actor_lr": a_lrs[0] if a_lrs else None, "critic_lr": c_lrs[0] if c_lrs else None,
           "alpha_lr": al_lrs[0] if al_lrs else None,
           "expected_actor_lr": exp_a, "expected_critic_lr": exp_c, "expected_alpha_lr": exp_al,
           "actor_lr_stats": stats(a_lrs), "critic_lr_stats": stats(c_lrs),
           "alpha_lr_stats": stats(al_lrs),
           "lr_schedule": "fixed_1e-4_no_decay"}
    ok_a = bool(a_lrs) and all(abs(x - exp_a) < 1e-12 for x in a_lrs)
    ok_c = bool(c_lrs) and all(abs(x - exp_c) < 1e-12 for x in c_lrs)
    ok_al = (algo != "sac") or (bool(al_lrs) and all(abs(x - exp_al) < 1e-12 for x in al_lrs))
    rep["actor_lr_ok"] = ok_a; rep["critic_lr_ok"] = ok_c; rep["alpha_lr_ok"] = ok_al
    rep["ok"] = bool(ok_a and ok_c and ok_al)
    return rep


class DiagReplayProxy:
    """Forward replay operations while recording the last sampled batch for diagnostics only."""
    def __init__(self, replay):
        self.replay = replay
        self.last = None
    def sample(self, *a, **k):
        b = self.replay.sample(*a, **k)
        self.last = b
        return b
    def __getattr__(self, name):
        return getattr(self.replay, name)


def probe_diagnostics(ag, algo, batch, device):
    """Post-update no-grad diagnostics on the last sampled batch; no RNG consumed."""
    if batch is None:
        return {}
    s, m, a, r, s2, m2, d = batch
    with torch.no_grad():
        out = {}
        if algo == "ddpg":
            q = ag["q"](s).gather(1, a[:, None]).squeeze(1)
            lg2, _ = ag["pit"](s2)
            p2 = base.masked_softmax(lg2, m2)
            a2 = p2.argmax(1)
            qn = ag["qt"](s2).gather(1, a2[:, None]).squeeze(1)
            live = (m2.sum(1) > 0.5) & (d < 0.5)
            tgt = r + torch.where(live, qn, torch.zeros_like(qn))
            lg, _ = ag["pi"](s)
            p = base.masked_softmax(lg, m)
            lm = lg.masked_fill(m < 0.5, -1e18)
            out.update({"mean_q": float(q.mean()), "mean_target_q": float(tgt.mean()),
                        "td_error": float((q - tgt).abs().mean()),
                        "critic_q_values": float(q.mean()),
                        "actor_logits_range": float((lm.max(1).values - lm.min(1).values).mean()),
                        "actor_logits_std": float(lg.std()),
                        "actor_entropy": float(-(p * torch.log(p + 1e-12)).sum(1).mean()),
                        "actor_max_prob": float(p.max(1).values.mean())})
        elif algo == "td3":
            q1 = ag["q1"](s).gather(1, a[:, None]).squeeze(1)
            q2 = ag["q2"](s).gather(1, a[:, None]).squeeze(1)
            qmin = torch.min(q1, q2)
            lg, _ = ag["pi"](s)
            p = base.masked_softmax(lg, m)
            lm = lg.masked_fill(m < 0.5, -1e18)
            out.update({"critic_q_values": float(qmin.mean()), "mean_q1": float(q1.mean()),
                        "mean_q2": float(q2.mean()), "q_action_range": float(q1.std()) if q1.numel() else None,
                        "actor_logits_range": float((lm.max(1).values - lm.min(1).values).mean()),
                        "actor_logits_std": float(lg.std()),
                        "actor_entropy": float(-(p * torch.log(p + 1e-12)).sum(1).mean()),
                        "actor_max_prob": float(p.max(1).values.mean())})
        elif algo == "sac":
            lg, _ = ag["ac"](s)
            p = base.masked_softmax(lg, m)
            lm = lg.masked_fill(m < 0.5, -1e18)
            q1 = ag["q1"](s).gather(1, a[:, None]).squeeze(1)
            q2 = ag["q2"](s).gather(1, a[:, None]).squeeze(1)
            out.update({"critic_q_values": float(torch.min(q1, q2).mean()),
                        "actor_logits_range": float((lm.max(1).values - lm.min(1).values).mean()),
                        "actor_logits_std": float(lg.std()),
                        "actor_entropy": float(-(p * torch.log(p + 1e-12)).sum(1).mean()),
                        "actor_max_prob": float(p.max(1).values.mean())})
        return {k: (None if v is None or not math.isfinite(float(v)) else float(v)) for k, v in out.items()}


def load_norm_file(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["standardized"]
    return {k: (np.asarray(raw[k]["mean"], np.float32), np.asarray(raw[k]["std"], np.float32))
            for k in ("belief", "match", "history_pose")}


def shares(env):
    ex = {k: 0 for k in TYPES}
    for i, v in enumerate(env.model_selection):
        ex[env.nodes[i]["model_type"]] += int(v)
    return ex, env.model_selection.astype(int).tolist()


def save_ckpt(path, algo, variant, ag, cfg, ep, global_step, updates, perm, ptr, rng, perm_rng,
              replay, ppo_buf, hist_sr, state_mode, state_dim, pred_sha, q_meta,
              hidden_dims=None, task_name=None):
    _base_algo = "dqn" if algo == "ddqn" else algo
    d = {
        "p9": True, "p9k": True, "k11": True, "k11_variant": variant,
        "k11a_extension": (algo in ("td3", "sac")), "k11_netsize": False, "netsize_experiment": False,
        "k11_netdepth_fixedlr": True, "netdepth_experiment": True, "fixed_lr_experiment": True,
        "k11a_hp_experiment": True, "hp_experiment": True, "sac_eta_experiment": True,
        "sac_eta": float(cfg.get("sac_eta")), "sac_alpha_max": float(cfg.get("sac_alpha_max")),
        "task_key": cfg.get("task_key"), "fixed_lr_value": float(FIXED_LR),
        "experiment_name": EXP_NAME, "task_name": task_name,
        "hidden_dims": list(hidden_dims or []), "base_algorithm": _base_algo,
        "k10": False, "k10_ext": False, "k9c": False, "k9": False, "k8c": False, "k8b": False, "k8a": False,
        "experiment": EXP_NAME, "config_name": EXP_NAME, "reward_family": "K10",
        "reward_mechanism": "K10-A-Fixed-Additive-Single-Step-Latency (unchanged in K11)",
        "k10_config": "K10-A",
        "alpha": float(K10_ALPHA), "beta": float(K10_BETA), "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0, "algorithm": algo, "episode": int(ep),
        "global_step": int(global_step), "updates": int(updates),
        "critic_updates": int(ag.get("critic_updates", 0)),
        "actor_updates": int(ag.get("actor_updates", 0)),
        "target_updates": int(ag.get("target_updates", 0)),
        "config": cfg, "policy": base.policy_state(_base_algo, ag), "optimizers": base.optimizer_state(_base_algo, ag),
        "state": {"perm": perm.tolist(), "ptr": int(ptr), "np_rng": rng.bit_generator.state,
                  "perm_rng": perm_rng.bit_generator.state},
        "rng": {"torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "numpy": np.random.get_state(), "python": random.getstate()},
        "hist_sr": list(hist_sr), "state_mode": state_mode, "state_dim": int(state_dim),
        "predictor_sha": pred_sha,
        "q_meta": q_meta,
        "replay": (replay.state_dict() if replay is not None else None),
        "ppo_buf": (ppo_buf.state_dict() if ppo_buf is not None else None),
    }
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(d, tmp)
    os.replace(tmp, path)


def load_ckpt(path, algo, variant, ag, state_dim, hidden_dims=None, task_name=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    allowed_exps = {EXP_NAME, SOURCE_EXP_NAME}
    if ck.get("k11_netdepth_fixedlr") is not True or ck.get("experiment_name") not in allowed_exps or ck.get("k11a_hp_experiment") is not True:
        raise SystemExit(f"resume requires own new checkpoint or authorized historical S3 checkpoint; got exp={ck.get('experiment_name')} task={ck.get('task_name')}")
    if ck.get("fixed_lr_experiment") is not True:
        raise SystemExit("resume requires fixed_lr_experiment=True in K11-A-NetDepth-FixedLR")
    if not ck.get("k11") or ck.get("k11_variant") != variant:
        raise SystemExit(f"K11-A-NetDepth-FixedLR resume requires same K11 variant ({variant})")
    if ck.get("k10") is True:
        raise SystemExit("refusing K10 checkpoint in K11 training")
    if ck.get("algorithm") != algo:
        raise SystemExit(f"checkpoint algorithm mismatch: {ck.get('algorithm')} vs {algo}")
    if int(ck.get("state_dim", -1)) != int(state_dim):
        raise SystemExit(f"state_dim mismatch {ck.get('state_dim')} vs {state_dim}")
    if ck.get("state_mode") != "pred":
        raise SystemExit("state_mode mismatch")
    if hidden_dims is not None and [int(x) for x in ck.get("hidden_dims", [])] != [int(x) for x in hidden_dims]:
        raise SystemExit(f"checkpoint hidden_dims mismatch: {ck.get('hidden_dims')} vs {hidden_dims}")
    allowed_tasks={task_name, SOURCE_TASK_NAME}
    if ck.get("experiment_name")==EXP_NAME: allowed_tasks={task_name}
    if task_name is not None and ck.get("task_name") not in allowed_tasks:
        raise SystemExit(f"checkpoint task_name mismatch: {ck.get('task_name')} vs {task_name} allowed={sorted(allowed_tasks)}")
    if ck.get("experiment_name")==SOURCE_EXP_NAME and ck.get("task_name")==SOURCE_TASK_NAME:
        c=ck.get("config") or {}
        for k,want in (("sac_eta",0.3),("sac_alpha_max",0.003),("batch",128),("warmup",2000),("replay_cap",50000),("target_sync_steps",200),("update_every",4),("tau",0.005),("gamma",1.0),("seed",42)):
            v=c.get(k)
            if v is None or abs(float(v)-float(want))>1e-12:
                raise SystemExit(f"authorized source S3 config mismatch {k}={v} want={want}")
        for k,want in (("lr_actor",1e-4),("lr_critic",1e-4),("lr_alpha",1e-4)):
            if abs(float(c.get(k,-1))-want)>1e-15:
                raise SystemExit(f"authorized source S3 {k} mismatch")
        if int(ck.get("episode",-1))!=4000:
            raise SystemExit(f"authorized source S3 must be episode4000, got {ck.get('episode')}")
        if set((ck.get("policy") or {}).keys())!={"q1","q2","q1t","q2t","ac","log_alpha"}:
            raise SystemExit("authorized source S3 policy keys mismatch")
        if set((ck.get("optimizers") or {}).keys())!={"opt_q","opt_pi","opt_alpha"}:
            raise SystemExit("authorized source S3 optimizer keys mismatch")
        if ck.get("replay") is None or ck.get("state") is None or ck.get("rng") is None:
            raise SystemExit("authorized source S3 missing replay/state/rng")
    for k, v in ck["policy"].items():
        if k in ag:
            if isinstance(ag[k], torch.Tensor):
                ag[k].data.copy_(v.to(ag[k].device))
            else:
                ag[k].load_state_dict(v)
    for k, v in ck["optimizers"].items():
        if k in ag:
            ag[k].load_state_dict(v)
    ag["critic_updates"] = int(ck.get("critic_updates", 0))
    ag["actor_updates"] = int(ck.get("actor_updates", 0))
    ag["target_updates"] = int(ck.get("target_updates", 0))
    return ck


def prepare_history_resume(out, start_ep, starting_fresh):
    hist_p = out / "history.jsonl"
    if starting_fresh:
        if hist_p.exists() and hist_p.stat().st_size > 0:
            raise SystemExit(f"fresh K11 run but {hist_p} exists non-empty; refusing duplicate logs")
        return [], hist_p
    if not hist_p.exists():
        if start_ep == 0:
            return [], hist_p
        raise SystemExit(f"resume ep={start_ep} but history.jsonl missing")
    rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
    eps = [int(r["episode"]) for r in rows]
    if len(set(eps)) != len(eps):
        raise SystemExit("duplicate episodes in history before resume")
    if any(e > start_ep for e in eps):
        bak = out / f"history.jsonl.truncated_bak_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy2(hist_p, bak)
        kept = sorted([r for r in rows if int(r["episode"]) <= start_ep], key=lambda r: int(r["episode"]))
        hist_p.write_text("".join(json.dumps(r) + "\n" for r in kept))
        rows = kept
        eps = [int(r["episode"]) for r in rows]
        print(f"[resume] backed up and truncated history to {len(rows)} rows (<= {start_ep})", flush=True)
    if eps != list(range(1, start_ep + 1)):
        raise SystemExit(f"resume history episodes not contiguous 1..{start_ep}: n={len(eps)}")
    return rows, hist_p


def stage_stats(rows, variant, algo):
    def agg(sub):
        if not sub:
            return None
        n = len(sub)
        succ = [r for r in sub if r["success"]]
        fail = [r for r in sub if not r["success"]]
        valid = [r for r in sub if int(r.get("valid_mec_service_count", r.get("T_i", 0))) > 0]
        Lsucc = [float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None]
        Lall = [float(r["avg_single_step_latency_ms"]) for r in valid if r.get("avg_single_step_latency_ms") is not None]
        Lfail = [float(r["avg_single_step_latency_ms"]) for r in fail if r.get("avg_single_step_latency_ms") is not None]
        nzero = sum(1 for r in sub if int(r.get("valid_mec_service_count", r.get("T_i", 0))) == 0)
        return {
            "n": n, "n_success": len(succ), "n_failure": len(fail),
            "sr": len(succ) / n if n else 0.0,
            "actual_reward_mean": float(np.mean([float(r["actual_episode_reward"]) for r in sub])),
            "success_single_step_avg_ms": float(np.mean(Lsucc)) if len(Lsucc) == len(succ) and succ else None,
            "success_D_avg_ms": float(np.mean([float(r["cumulative_e2e_ms"]) for r in succ])) if succ else None,
            "failure_single_step_avg_ms": float(np.mean(Lfail)) if len(Lfail) == len(fail) and fail else None,
            "all_task_single_step_avg_ms": float(np.mean(Lall)) if len(Lall) == len(valid) and valid else None,
            "zero_service_count": nzero,
        }
    return {"episode": len(rows), "variant": variant, "algorithm": algo,
            "first500": agg(rows[:500]), "last500": agg(rows[-500:]),
            "last1000": agg(rows[-1000:]), "last100": agg(rows[-100:]),
            "first1000": agg(rows[:1000]), "all_to_date": agg(rows)}


def num_or_none(x):
    return float(x) if isinstance(x, (int, float, np.floating)) and math.isfinite(float(x)) else None


def build_training_cfg(algo, episodes, seed, hidden_dims, warmup=0, batch=0, schedule=4000, sac_eta=0.5, alpha_max=1e-3):
    """Build exact K11-A-NetDepth-FixedLR effective cfg from original K11-A defaults."""
    hidden_dims = validate_hidden_dims(hidden_dims)
    cfg = base.resolve_config({"episodes": int(episodes), "seed": int(seed), "eval_every": 500}, TRAIN_CONFIG)
    cfg.update({"sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": float(alpha_max),
                "sac_eta": float(sac_eta), "sac_auto_alpha": True, "target_sync_steps": 200,
                "update_every": UPDATE_EVERY})
    if algo == "td3":
        # exact original K11-A extension TD3 effective config parity
        cfg.update({"ppo_minibatch": 128, "ppo_entropy": 0.001, "ppo_target_kl": 0.02,
                    "ppo_gae_lambda": 0.99, "policy_delay": 2})
    cfg["netsize_experiment"] = False
    cfg["netdepth_experiment"] = True
    cfg["fixed_lr_experiment"] = True
    cfg["hidden_dims"] = list(hidden_dims)
    cfg["hidden"] = list(hidden_dims)
    cfg["hidden_single_original_k11a"] = 256
    cfg["hidden_dims_original_k11a"] = [256, 256]
    cfg["lr_schedule"] = "disabled_fixed_1e-4_all_episodes"
    cfg["sac_eta_fixed"] = float(sac_eta)
    cfg["sac_eta_experiment"] = True
    cfg["lr_schedule_episodes"] = int(schedule)
    cfg["lr_actor"] = FIXED_LR
    cfg["lr_critic"] = FIXED_LR
    cfg["lr_dqn"] = FIXED_LR
    cfg["lr_alpha"] = FIXED_LR
    cfg["lr_init_actor_critic"] = FIXED_LR
    cfg["lr_final_actor_critic"] = FIXED_LR
    cfg["lr_schedule_original_k11a_actor"] = "3e-4 -> 1e-4 linear decay over 4000"
    cfg["sac_alpha_optimizer_lr"] = SAC_ALPHA_LR if algo == "sac" else None
    cfg["fixed_lr"] = {"enabled": True, "actor_lr": FIXED_LR, "critic_lr": FIXED_LR,
                       "ddqn_q_lr": FIXED_LR,
                       "sac_alpha_optimizer_lr": SAC_ALPHA_LR if algo == "sac" else None,
                       "no_lr_scheduler": True,
                       "note": "LR schedule disabled; epsilon decay remains over 4000 episodes"}
    cfg["episodes"] = int(episodes)
    if warmup:
        cfg["warmup"] = int(warmup)
    if batch:
        cfg["batch"] = int(batch)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=K11_VARIANTS, required=True)
    ap.add_argument("--algorithm", choices=["ddqn", "ddpg", "td3", "sac"], required=True)
    ap.add_argument("--hidden-dims", default="256,256,256", help="three hidden layer widths; this experiment requires 256,256,256")
    ap.add_argument("--task-name", default="", help="formal task name, e.g. K11-A-NetDepth-FixedLR-DDQN")
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="")
    ap.add_argument("--state-mode", choices=["pred"], default="pred")
    ap.add_argument("--pool-version", default="stage14r")
    ap.add_argument("--norm-file", default=str(NORM_FILE))
    ap.add_argument("--schedule", type=int, default=SCHEDULE)
    ap.add_argument("--ppo-rollout", type=int, default=2048)
    ap.add_argument("--tasks-file", default="")
    ap.add_argument("--orders-file", default="")
    ap.add_argument("--warmup", type=int, default=0, help="smoke override only")
    ap.add_argument("--batch", type=int, default=0, help="smoke override only")
    ap.add_argument("--sac-eta", type=float, required=True, help="SAC target entropy coefficient sac_eta (formal 0.3 for S3/S4)")
    ap.add_argument("--alpha-max", type=float, required=True, help="SAC automatic temperature upper bound (S3=0.003, S4=0.010; S1 reference=0.001)")
    ap.add_argument("--smoke", action="store_true", help="short smoke run under server smoke root; never formal training")
    args = ap.parse_args()
    variant = args.variant
    algo = args.algorithm
    if algo != "sac":
        raise SystemExit("SAC entropy experiment supports algorithm=sac only")
    if not args.sac_eta or args.sac_eta <= 0:
        raise SystemExit("--sac-eta must be positive")
    if not args.alpha_max or args.alpha_max <= 0:
        raise SystemExit("--alpha-max must be positive")
    if not args.smoke:
        if str(args.out) and not str(args.out).startswith("/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/"):
            raise SystemExit(f"formal out must be under own runs root, got {args.out}")
        if float(args.sac_eta) != 0.3:
            raise SystemExit(f"formal S3 resume requires sac_eta=0.3, got {args.sac_eta}")
        if int(args.episodes) != 6000:
            raise SystemExit(f"SAC-S3 resume formal requires target episodes=6000, got {args.episodes}")
        if int(args.schedule) != 4000:
            raise SystemExit(f"schedule must be inherited 4000, got {args.schedule}")
        if int(args.seed) != 42:
            raise SystemExit(f"seed must be inherited 42, got {args.seed}")
        if args.warmup not in (0, 2000):
            raise SystemExit(f"formal warmup must be inherited (2000); got override {args.warmup}")
        if args.batch not in (0, 128):
            raise SystemExit(f"formal batch must be inherited 128; got override {args.batch}")
        if args.task_name != "K11-A-SAC-S3-Eta03-AlphaMax003-6000":
            raise SystemExit(f"unknown formal task_name {args.task_name}; expected K11-A-SAC-S3-Eta03-AlphaMax003-6000")
        if abs(float(args.alpha_max) - 0.003) > 1e-15:
            raise SystemExit("SAC S3 resume alpha_max must be 0.003")
        if not args.resume:
            raise SystemExit("SAC-S3 resume formal requires --resume from authorized Episode-4000 S3 checkpoint")
    else:
        if not str(args.out).startswith("/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/smoke"):
            raise SystemExit("smoke out must be under own server smoke root")
        if int(args.episodes) > 5:
            raise SystemExit("smoke episodes must be <=5")
        if not args.task_name: args.task_name = "SMOKE-SAC"
    hidden_dims = validate_hidden_dims(args.hidden_dims)
    if hidden_dims != [256, 256, 256]:
        raise SystemExit(f"K11-A-TD3-SAC-Hyperparam requires hidden_dims=[256,256,256], got {hidden_dims}")
    task_name = args.task_name or "SMOKE-SAC"
    run_algo = "dqn" if algo == "ddqn" else algo
    state_dim = state_dim_for(variant)
    if state_dim != 159:
        raise SystemExit(f"K11-A-NetDepth-FixedLR requires state_dim=159, got {state_dim}")
    cfg = build_training_cfg(algo, args.episodes, args.seed, hidden_dims, args.warmup, args.batch, args.schedule, args.sac_eta, args.alpha_max)
    cfg["task_key"] = task_name
    cfg["hp_experiment"] = True
    cfg["experiment_name"] = EXP_NAME
    cfg["task_name"] = task_name
    cfg["experiment_name"] = EXP_NAME
    cfg["task_name"] = task_name
    if not args.smoke:
        if int(cfg.get("batch", -1)) != 128: raise SystemExit(f"formal batch must be 128, got {cfg.get('batch')}")
        if int(cfg.get("warmup", -1)) != 2000: raise SystemExit(f"formal warmup must be 2000, got {cfg.get('warmup')}")
        if int(cfg.get("replay_cap", -1)) != 50000: raise SystemExit(f"replay_cap must be 50000, got {cfg.get('replay_cap')}")
        if abs(float(cfg.get("gamma", -1)) - 1.0) > 1e-12: raise SystemExit("gamma must be 1.0")
        if abs(float(cfg.get("tau", -1)) - 0.005) > 1e-12: raise SystemExit("tau must be 0.005")
        if int(cfg.get("target_sync_steps", -1)) != 200: raise SystemExit("target_sync_steps must be 200")
        if int(cfg.get("update_every", -1)) != 4: raise SystemExit("update_every must be 4")
        if not (abs(float(cfg.get("sac_alpha_init"))-3e-4)<1e-15 and abs(float(cfg.get("sac_alpha_min"))-1e-5)<1e-15 and abs(float(cfg.get("sac_alpha_max"))-float(args.alpha_max))<1e-15 and bool(cfg.get("sac_auto_alpha"))):
            raise SystemExit("SAC alpha config mismatch")
        if int(cfg.get("batch",-1)) != 128: raise SystemExit(f"batch must be 128, got {cfg.get('batch')}")
        if int(cfg.get("warmup",-1)) != 2000: raise SystemExit(f"warmup must be 2000, got {cfg.get('warmup')}")
        if int(cfg.get("replay_cap",-1)) != 50000: raise SystemExit("replay_cap must be 50000")
        if abs(float(cfg.get("gamma",-1))-1.0)>1e-12: raise SystemExit("gamma must be 1.0")
        if abs(float(cfg.get("tau",-1))-0.005)>1e-12: raise SystemExit("tau must be 0.005")
        if int(cfg.get("target_sync_steps",-1)) != 200: raise SystemExit("target_sync_steps must be 200")
        if int(cfg.get("update_every",-1)) != 4: raise SystemExit("update_every must be 4")
        if abs(float(cfg.get("lr_actor"))-1e-4)>1e-15 or abs(float(cfg.get("lr_critic"))-1e-4)>1e-15 or abs(float(cfg.get("lr_alpha"))-1e-4)>1e-15:
            raise SystemExit("SAC fixed LR mismatch")
        if abs(float(cfg.get("sac_eta")) - float(args.sac_eta)) > 1e-15:
            raise SystemExit("sac_eta config mismatch")
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.out)
    if not args.resume:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"fresh K11 run requires empty out dir; {out} non-empty")
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        (out / "fresh_origin.json").write_text(json.dumps({
            "task_name": task_name, "algorithm": algo, "base_algorithm": run_algo,
            "hidden_dims": list(hidden_dims), "episodes": int(args.episodes), "seed": int(args.seed),
            "initialization": "random from Episode 0; no historical/K10/K11/NetSize/FixedLR/other-task weights or replay loaded",
            "argv": sys.argv, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    qt = load_expert_quality_tables()
    q_sr = qt["q_sr"]; q_f1 = qt["q_f1"]
    pool = load_pool_k11(args.pool_version, args.device)
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    # Verify pool quality matches Macro-F1 table and prior expert checkpoint SHAs match loaded pool.
    pool_q = np.asarray([pool.quality[k] for k in EXPERT_ORDER], np.float32)
    if not np.allclose(pool_q, q_f1, atol=1e-7, rtol=0):
        raise SystemExit(f"pool quality vs K11 q_f1 mismatch: {pool_q} vs {q_f1}")
    for k in EXPERT_ORDER:
        if getattr(pool, "sha256", {}).get(k) and pool.sha256[k] != qt["expert_checks"][k]["checkpoint_sha256"]:
            raise SystemExit(f"loaded expert SHA mismatch for {k}")
    cfg["_pool"] = {"version": pool.version, "sha256": dict(pool.sha256), "checkpoints": dict(pool.checkpoints)}
    env_cfg = base.load_config(str(ENV_CONFIG_PATH))
    tasks_path = Path(args.tasks_file) if args.tasks_file else TRAIN_TASKS
    orders_path = Path(args.orders_file) if args.orders_file else ROUND_ORDERS
    train_tasks = json.load(open(tasks_path))
    orders = json.load(open(orders_path))["orders"]
    round_size = len(orders[0]); assert len(train_tasks) == round_size
    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest()
    orders_sha = hashlib.sha256(orders_path.read_bytes()).hexdigest()
    ctx = kc.PredictorCtx(args.device, pool)
    env = kc.K2Env(base.build_deployment_by_map(), args.device, pool.models,
                   load_norm_file(args.norm_file), env_cfg, flops_map=pool.flops,
                   state_e2e_from_pool=True, step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ag = make_agents_netdepth(algo, args.device, cfg, state_dim, hidden_dims)
    apply_lr_schedule(ag, algo, 1, args.schedule)
    _lr0 = lr_report(ag, algo, 1, args.schedule)
    if not _lr0["ok"]:
        raise SystemExit(f"NetDepth init LR check failed: {_lr0}")
    reward = make_k11_reward()
    replay = K10Replay(state_dim, base.N_ACT, int(cfg["replay_cap"]), args.seed,
                       alpha=K10_ALPHA, beta=K10_BETA, d_ref=D_REF_MS, lambda_hist=0.0)
    nstep = K10NStep(5, replay) if algo == "ddqn" else None
    ppo_buf = None
    replay_diag = DiagReplayProxy(replay)
    rng = np.random.default_rng(args.seed); perm_rng = np.random.default_rng(args.seed)
    perm = np.zeros(round_size, dtype=np.int64); ptr = 0; global_step = 0; start_ep = 0; updates = 0
    pred_sha = dict(ctx.sha)
    formula = ("K10-A fixed additive single-step latency reward: G_i=0.1*S_i+0.9*(1-L_i/400), L_i=D_i/T_i, T_i>0; "
               "zero-service T_i=0 failure -> G_i=0; c_t=C_t/(N_t*400); r_latency,t=-0.9*(c_t-c_{t-1}); "
               "nonterminal r_t=r_latency,t; terminal(T>0) r_t=r_latency,t+0.9+0.1*S_i; gamma=1; unchanged in K11")
    p11 = {
        "variant": variant, "state_mechanism": ("K11-A closed-loop SR replaces Macro-F1 at indices 154:159" if variant == "K11-A"
                                                else "K11-B appends closed-loop SR at indices 159:164 after original 159-d K10-A state"),
        "base_experiment": "K10-A", "reward_formula": formula, "reward_family": "K10",
        "k10_reward_unchanged": True, "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0,
        "d_ref_ms": D_REF_MS, "gamma": 1.0, "state_dim": state_dim, "state_mode": args.state_mode,
        "predictor_sha": pred_sha, "expert_pool": "stage14r",
        "expert_order": EXPERT_ORDER,
        "expert_closed_loop_sr_prior": {"path": qt["prior_path"], "sha256": qt["prior_sha256"],
                                        "frozen": True, "no_val_seen_or_val_unseen_used": True,
                                        "values": {k: float(v) for k, v in zip(EXPERT_ORDER, q_sr)}},
        "expert_macro_f1_values": {k: float(v) for k, v in zip(EXPERT_ORDER, q_f1)},
        "expert_checks": qt["expert_checks"],
        "history_sr_feature_in_state": "reward.sr_base = H_raw (unclipped, identical K10-A state index 128; independent of expert SR)",
        "history_sr_window": 100, "history_sr_prior_mean": 0.5, "history_sr_prior_weight": 20.0,
        "zero_service_rule": "T_i=0 failure -> G_i=0, L_i=null; included in mean reward/SR; excluded from avg single-step latency",
        "schedule": args.schedule, "extra_uav_ms": kc.EXTRA_UAV_MS, "extra_energy_j": kc.EXTRA_ENERGY_J,
        "initialization": "from Episode 0 random initialization; no K10/K11/historical weights loaded",
        "save_frequency": {"last_every": args.save_every, "stage_every": 500, "milestone_every": 1000},
        "seed": args.seed,
        "netdepth_fixedlr": {"experiment_name": EXP_NAME, "task_name": task_name,
                             "hidden_dims": list(hidden_dims), "hidden_dims_original": [256, 256],
                             "fixed_lr": FIXED_LR, "lr_schedule": "none_fixed_1e-4",
                             "sac_eta": float(args.sac_eta), "sac_eta_experiment": True,
                             "epsilon_schedule": "linear 1.0->0.05 over 4000 (unchanged)",
                             "double_dqn_implementation": ("online q selects argmax next action; target qt evaluates selected action" if algo == "ddqn" else None)},
        "initialization": "from Episode 0 random initialization; no K10/K11/historical weights loaded",
    }
    cfg["p11"] = p11
    cfg["p9d"] = {"state_dim": state_dim, "train_tasks": len(train_tasks), "rounds": len(orders), "round_size": round_size,
                  "tasks_file": str(tasks_path), "orders_file": str(orders_path),
                  "tasks_sha256": tasks_sha, "orders_sha256": orders_sha}
    if args.resume:
        ck = load_ckpt(args.resume, algo, variant, ag, state_dim, hidden_dims, task_name)
        if ck.get("predictor_sha") and pred_sha and ck["predictor_sha"] != pred_sha:
            raise SystemExit("predictor SHA mismatch")
        if ck.get("config", {}).get("seed") != args.seed:
            raise SystemExit("seed mismatch")
        if abs(float((ck.get("config") or {}).get("sac_eta", -1)) - float(args.sac_eta)) > 1e-15:
            raise SystemExit(f"sac_eta mismatch on resume: {ck.get('config',{}).get('sac_eta')} vs {args.sac_eta}")
        if abs(float((ck.get("config") or {}).get("sac_alpha_max", -1)) - float(args.alpha_max)) > 1e-15:
            raise SystemExit(f"sac_alpha_max mismatch on resume: {ck.get('config',{}).get('sac_alpha_max')} vs {args.alpha_max}")
        src_old=bool(ck.get("experiment_name")==SOURCE_EXP_NAME)
        if src_old:
            if ck.get("task_name") != SOURCE_TASK_NAME or ck.get("task_key") != SOURCE_TASK_NAME:
                raise SystemExit("resume source S3 task mismatch")
            if int(ck.get("episode",-1)) != 4000:
                raise SystemExit(f"resume source S3 episode must be 4000, got {ck.get('episode')}")
            if int((ck.get("config") or {}).get("episodes",-1)) != 4000:
                raise SystemExit(f"resume source S3 config episodes must be 4000, got {(ck.get('config') or {}).get('episodes')}")
            if abs(float(ck.get("sac_alpha_max",-1))-0.003)>1e-15 or abs(float((ck.get("config") or {}).get("sac_alpha_max",-1))-0.003)>1e-15:
                raise SystemExit("resume source S3 alpha_max != 0.003")
            if abs(float(ck.get("sac_eta",-1))-0.3)>1e-15 or abs(float((ck.get("config") or {}).get("sac_eta",-1))-0.3)>1e-15:
                raise SystemExit("resume source S3 eta != 0.3")
        else:
            if ck.get("task_name") != task_name or ck.get("task_key") != task_name:
                raise SystemExit("resume task mismatch")
        if int((ck.get("config") or {}).get("batch", -1)) != int(cfg.get("batch")):
            raise SystemExit("resume batch mismatch")
        # Target episodes may be 6000 while source checkpoint config has 4000; episode continuity is enforced by start_ep + history.
        if ck.get("config", {}).get("p9d", {}).get("tasks_sha256") not in (None, tasks_sha):
            raise SystemExit("tasks SHA mismatch")
        if ck.get("config", {}).get("p9d", {}).get("orders_sha256") not in (None, orders_sha):
            raise SystemExit("orders SHA mismatch")
        st = ck["state"]; perm = np.asarray(st["perm"], np.int64); ptr = int(st["ptr"])
        rng.bit_generator.state = st["np_rng"]; perm_rng.bit_generator.state = st["perm_rng"]
        torch.set_rng_state(ck["rng"]["torch"])
        if ck["rng"].get("cuda"): torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        np.random.set_state(ck["rng"]["numpy"]); random.setstate(ck["rng"]["python"])
        global_step = int(ck.get("global_step", 0)); start_ep = int(ck.get("episode", 0)); updates = int(ck.get("updates", 0))
        reward.hist.clear(); reward.hist.extend(ck.get("hist_sr", []))
        if replay is not None: replay.load_state_dict(ck["replay"])
        if ppo_buf is not None:
            if ck.get("ppo_buf") is None:
                raise SystemExit("PPO resume missing ppo_buf")
            ppo_buf.load_state_dict(ck["ppo_buf"])
        apply_lr_schedule(ag, algo, start_ep + 1, args.schedule)
        _lr_r = lr_report(ag, algo, start_ep + 1, args.schedule)
        if not _lr_r["ok"]:
            raise SystemExit(f"NetDepth resume LR check failed: {_lr_r}")
        print(f"[resume] variant={variant} algo={algo} ep={start_ep} step={global_step} updates={updates} hist_len={len(reward.hist)}", flush=True)
        source_sha=hashlib.sha256(Path(args.resume).read_bytes()).hexdigest()
        resume_origin={
            "task_name": task_name, "new_experiment_name": EXP_NAME, "algorithm": algo,
            "source_experiment_name": ck.get("experiment_name"), "source_task_name": ck.get("task_name"),
            "source_checkpoint_path": str(Path(args.resume).resolve()), "source_checkpoint_sha256": source_sha,
            "source_episode": int(ck.get("episode")), "source_global_step": int(ck.get("global_step",0)),
            "source_updates": int(ck.get("updates",0)), "target_episodes": int(args.episodes),
            "first_new_episode": int(start_ep)+1, "last_new_episode": int(args.episodes),
            "source_history_episodes": 4000, "source_history_rows_in_output_at_resume": len(rows_prev) if 'rows_prev' in locals() else None,
            "policy_keys": sorted(ck.get("policy",{}).keys()), "optimizer_keys": sorted(ck.get("optimizers",{}).keys()),
            "replay_present": ck.get("replay") is not None, "replay_size": int((ck.get("replay") or {}).get("size",0)),
            "replay_ptr": int((ck.get("replay") or {}).get("ptr",0)),
            "state_perm_len": len((ck.get("state") or {}).get("perm",[])), "state_ptr": int((ck.get("state") or {}).get("ptr",0)),
            "rng_keys": sorted((ck.get("rng") or {}).keys()), "hist_sr_len": len(ck.get("hist_sr",[])),
            "alpha_log_alpha_restored": float(torch.exp(ag["log_alpha"].detach()).cpu().item()),
            "resume_restore_warmup_reset": False, "replay_reset": False, "optimizer_reset": False, "alpha_reset": False,
            "reward_function_changed": False, "restored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (out / "resume_origin.json").write_text(json.dumps(resume_origin,indent=2)+"\n")
        # verify loaded tensors equal checkpoint exactly
        loads_ok=True
        for k,v in ck["policy"].items():
            if k in ag:
                cur=ag[k].detach().cpu() if isinstance(ag[k],torch.Tensor) else None
                if cur is not None and not torch.equal(cur, v.detach().cpu()): loads_ok=False
                elif cur is None and isinstance(v,dict):
                    if not all(torch.equal(ag[k].state_dict()[n].cpu(), vv.cpu()) for n,vv in v.items()): loads_ok=False
        verify={"resume_checkpoint_sha256":source_sha,"episode":int(ck.get("episode")),"start_episode":int(start_ep),
                "global_step":int(global_step),"updates":int(updates),"hist_sr_len":len(reward.hist),
                "replay_size":int(replay.size),"replay_ptr":int(replay.ptr),
                "optimizer_states":{k:len(v.get("state",{})) for k,v in ck.get("optimizers",{}).items()},
                "alpha_restored":float(torch.exp(ag["log_alpha"].detach()).cpu().item()),
                "log_alpha_restored":float(ag["log_alpha"].detach().cpu().item()),
                "policy_tensor_exact_match":bool(loads_ok),"cuda_rng_restored":bool(len(ck.get("rng",{}).get("cuda",[]))>0),
                "verified_at":time.strftime("%Y-%m-%d %H:%M:%S")}
        (out / "resume_load_verification.json").write_text(json.dumps(verify,indent=2)+"\n")
        if not loads_ok: raise SystemExit("resume policy exact-match verification failed")
    rows_prev, hist_p = prepare_history_resume(out, start_ep, args.resume == "")
    eff = {
        "k11a_extension": True,
        "experiment": EXP_NAME, "experiment_name": EXP_NAME, "base_experiment": "K11-A",
        "variant": variant, "algorithm": algo, "config_name": EXP_NAME,
        "state_mode": args.state_mode, "state_dim": state_dim, "episodes": args.episodes,
        "schedule": args.schedule, "seed": args.seed, "reward_family": "K10", "k10_config": "K10-A",
        "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0, "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "reward_formula": formula, "state_mechanism": p11["state_mechanism"],
        "expert_sr_prior": p11["expert_closed_loop_sr_prior"], "expert_macro_f1": p11["expert_macro_f1_values"],
        "predictor_sha": pred_sha, "tasks_file": str(tasks_path), "orders_file": str(orders_path),
        "tasks_sha256": tasks_sha, "orders_sha256": orders_sha,
        "extra_uav_ms": kc.EXTRA_UAV_MS, "extra_energy_j": kc.EXTRA_ENERGY_J,
        "env_d_max_ms": env_cfg.d_max_ms, "config": cfg,
        "ppo_rollout": args.ppo_rollout if algo == "ppo" else None,
        "q_meta": {"order": EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                   "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
        "k11a_extension": (algo in ("td3", "sac")),
        "netdepth_experiment": True,
        "fixed_lr_experiment": True,
        "k11a_hp_experiment": True, "hp_experiment": True, "sac_eta": float(args.sac_eta), "sac_eta_experiment": True,
        "sac_alpha_max": float(args.alpha_max),
        "resume_source": ({"checkpoint":str(Path(args.resume).resolve()),"experiment_name":ck.get("experiment_name"),"task_name":ck.get("task_name"),"episode":int(ck.get("episode",0))} if args.resume else None),
        "task_key": cfg.get("task_key"),
        "task_name": task_name,
        "algorithm": algo, "base_algorithm": run_algo,
        "hidden_dims": list(hidden_dims),
        "double_dqn": bool(algo == "ddqn"),
        "netdepth_fixedlr": {"experiment_name": EXP_NAME, "task_name": task_name,
                             "hidden_dims": list(hidden_dims), "hidden_dims_original": [256, 256],
                             "episodes": int(args.episodes), "schedule": int(args.schedule),
                             "double_dqn_implementation": ("online q selects argmax next action; target qt evaluates selected action" if algo == "ddqn" else None),
                             "lr_schedule": "none_fixed_1e-4_all_optimizers_including_sac_alpha",
                             "sac_alpha_max": float(args.alpha_max),
                             "epsilon_schedule": "linear 1.0->0.05 over 4000 episodes (unchanged train_p6.epsilon; constant 0.05 after 4000)"},
        "episode_extension": {"enabled": False, "initial_design_episodes": None, "official_training_episodes": int(args.episodes), "all_other_config_unchanged": True},
        "fixed_lr": {"enabled": True, "actor_lr": FIXED_LR, "critic_lr": FIXED_LR,
                     "ddqn_q_lr": FIXED_LR, "sac_alpha_optimizer_lr": (SAC_ALPHA_LR if algo == "sac" else None),
                     "lr_schedule": "none_fixed_1e-4_all_4000_episodes",
                     "sac_alpha_init": 3e-4, "sac_alpha_min": 1e-5, "sac_alpha_max": float(args.alpha_max),
                     "sac_eta": float(args.sac_eta), "sac_auto_alpha": True},
    }
    (out / "effective_config.json").write_text(json.dumps(eff, indent=2, default=str))
    (out / "training_command.txt").write_text(" ".join(sys.argv) + "\n")
    _old_rm = {}
    if args.resume and (out / "run_meta.json").exists():
        try:
            _old_rm = json.loads((out / "run_meta.json").read_text())
        except Exception:
            _old_rm = {}
    _meta0 = dict(_old_rm) if _old_rm else {
        "experiment_name": EXP_NAME, "task_name": task_name, "algorithm": algo,
        "base_algorithm": run_algo, "hidden_dims": list(hidden_dims),
        "seed": args.seed, "device_arg": args.device, "argv": sys.argv,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "started_epoch": time.time(),
        "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_name": (torch.cuda.get_device_name(0) if str(args.device).startswith("cuda") and torch.cuda.is_available() else "cpu"),
        "network_params": {k: int(sum(pp.numel() for pp in v.parameters())) for k, v in ag.items() if isinstance(v, torch.nn.Module)},
    }
    _meta0.update({"episodes": int(args.episodes), "schedule": int(args.schedule), "status": "running"})
    if args.resume:
        _meta0.update({"resume": True, "resumed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "resumed_from_episode": int(start_ep), "resume_argv": sys.argv,
                       "initial_design_episodes": 4000 if int(args.episodes) == 5000 else None,
                       "episode_extension_to_5000": bool(int(args.episodes) == 5000),
                       "episode_extension_note": ("Extended from initial 4000 to 5000 episodes by user instruction 2026-12-26; all other config/diagnostics unchanged; epsilon schedule remains 4000 episodes and fixed LR remains 1e-4." if int(args.episodes) == 5000 else None)})
        ext = {"experiment_name": EXP_NAME, "task_name": task_name, "algorithm": algo,
               "initial_design_episodes": 4000 if int(args.episodes) == 5000 else None,
               "official_training_episodes": int(args.episodes), "resumed_from_episode": int(start_ep),
               "resumed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "all_other_config_unchanged": True,
               "hidden_dims": list(hidden_dims), "fixed_lr": 1e-4, "epsilon_schedule_episodes": int(args.schedule),
               "authorization": "user instruction 2026-12-26: extend K11-A-NetDepth-FixedLR to 5000 episodes"}
        (out / "episode_extension.json").write_text(json.dumps(ext, indent=2))
    (out / "run_meta.json").write_text(json.dumps(_meta0, indent=2))
    hist = hist_p.open("a")
    upd_f = open(out / "updates_diag.jsonl", "a", encoding="utf-8")
    max_identity_err = 0.0; max_step_identity_err = 0.0; zero_service_count = 0
    last_actor_loss_seen = None
    run_t0 = time.time()
    actor_updates = int(ag.get("actor_updates", 0))
    critic_updates = int(ag.get("critic_updates", 0))
    target_updates = int(ag.get("target_updates", 0))
    for ep in range(start_ep + 1, args.episodes + 1):
        apply_lr_schedule(ag, algo, ep, args.schedule)
        lr_ep = lr_report(ag, algo, ep, args.schedule)
        if not lr_ep["ok"]:
            (out / "LR_FAILURE.json").write_text(json.dumps({"episode": ep, "lr_report": lr_ep}, indent=2))
            raise SystemExit(f"NetDepth fixed-LR consistency failure ep={ep}: {lr_ep}")
        round_cycle = (ep - 1) // round_size; round_idx = round_cycle % len(orders); round_pos = (ep - 1) % round_size
        order_pos = int(orders[round_idx][round_pos]); task = train_tasks[order_pos]; ptr = round_pos + 1
        env.start(task)
        sr_base = reward.begin_episode()
        hist_raw = float(reward.history_sr_raw); hist_clipped = float(reward.history_sr_clipped)
        hist_eff = float(reward.history_sr_effective); B_i = float(reward.latency_denominator_ms)
        percept = env.perceive()
        s, meta = build_state_k11(env, env_cfg, reward, percept, ctx, variant, q_sr, q_f1=q_f1)
        if s.shape[0] != state_dim:
            raise RuntimeError(f"expected {state_dim}-d state, got {s.shape}")
        env.prepare(percept)
        def _agent_fn(s_cur, meta_cur):
            return act_p9(run_algo, ag, s_cur, meta_cur["feasible_mec_mask"], args.device, rng, ep, explore=True)
        def _next_state(env_, percept_):
            return build_state_k11(env_, env_cfg, reward, percept_, ctx, variant, q_sr, q_f1=q_f1)
        ep_t0 = time.time(); last = {}
        ep_acc = {"n":0,"loss_alpha_sum":0.0,"loss_alpha_n":0,"alpha_pre_sum":0.0,"entropy_sum":0.0,"htarget_sum":0.0,
                  "loss_q1_sum":0.0,"loss_q2_sum":0.0,"q1_sum":0.0,"q2_sum":0.0,"tgt_sum":0.0,"td1_sum":0.0,"td2_sum":0.0,
                  "actor_max_prob_sum":0.0,"feas_k_mean_sum":0.0,"clamp_low":0,"clamp_high":0,"valid":0,"clamped_events":0,
                  "alpha_post_sum":0.0,"log_alpha_post_sum":0.0,"entropy_gap_sum":0.0,"entropy_reg_sum":0.0,
                  "q_action_range_sum":0.0,"q1q2_diff_sum":0.0,"actor_logits_std_sum":0.0,"alpha_loss_abs_sum":0.0}
        def _on_transition():
            nonlocal global_step, updates, last, actor_updates, critic_updates, target_updates
            global_step += 1
            if replay is not None and replay.size >= int(cfg["warmup"]) and global_step % UPDATE_EVERY == 0:
                if algo == "sac":
                    last = sac_update_diag(ag, replay_diag, args.device, 1.0, cfg)
                    updates += 1
                    actor_updates += 1
                    critic_updates = int(last.get("critic_updates", critic_updates))
                    ep_acc["n"] += 1
                    if last.get("loss_alpha") is not None:
                        ep_acc["loss_alpha_sum"] += float(last["loss_alpha"]); ep_acc["loss_alpha_n"] += 1
                    ep_acc["alpha_pre_sum"] += float(last["alpha_pre"])
                    ep_acc["entropy_sum"] += float(last["entropy"]); ep_acc["htarget_sum"] += float(last["sac_target_entropy"])
                    ep_acc["loss_q1_sum"] += float(last["loss_q1"]); ep_acc["loss_q2_sum"] += float(last["loss_q2"])
                    ep_acc["q1_sum"] += float(last["mean_q1"]); ep_acc["q2_sum"] += float(last["mean_q2"])
                    ep_acc["tgt_sum"] += float(last["mean_bellman_target"])
                    ep_acc["td1_sum"] += float(last["td_error_q1"]); ep_acc["td2_sum"] += float(last["td_error_q2"])
                    ep_acc["actor_max_prob_sum"] += float(last["actor_max_prob"])
                    ep_acc["feas_k_mean_sum"] += float(last["feasible_action_count_mean"])
                    ep_acc["alpha_post_sum"] += float(last.get("alpha", 0.0) or 0.0)
                    ep_acc["log_alpha_post_sum"] += float(last.get("log_alpha", 0.0) or 0.0)
                    ep_acc["entropy_gap_sum"] += float(last.get("entropy_gap", 0.0) or 0.0)
                    ep_acc["entropy_reg_sum"] += float(last.get("entropy_regularization_term", 0.0) or 0.0)
                    ep_acc["q_action_range_sum"] += float(last.get("q_action_range", 0.0) or 0.0)
                    ep_acc["q1q2_diff_sum"] += float(last.get("q1_q2_abs_diff_mean", 0.0) or 0.0)
                    ep_acc["actor_logits_std_sum"] += float(last.get("actor_logits_std", 0.0) or 0.0)
                    if last.get("loss_alpha") is not None: ep_acc["alpha_loss_abs_sum"] += abs(float(last["loss_alpha"]))
                    ep_acc["valid"] += 1
                    if last.get("alpha_clamp_low"): ep_acc["clamp_low"] += 1
                    if last.get("alpha_clamp_high"): ep_acc["clamp_high"] += 1
                    if last.get("alpha_bound_hit"): ep_acc["clamped_events"] += 1
                    upd_f.write(json.dumps({"experiment": EXP_NAME, "task_name": task_name, "episode": ep,
                                            "update_id": updates, "global_step": global_step, **last}, default=str) + "\n")
                elif algo == "td3":
                    last = base.update_offpolicy("td3", ag, replay_diag, args.device, 1.0, global_step, cfg)
                    updates += 1
                    critic_updates = int(last.get("critic_updates", critic_updates))
                    actor_updates = int(last.get("actor_updates", actor_updates))
                    target_updates = int(last.get("target_updates", target_updates))
                elif algo == "ddqn":
                    last = dqn_update_p9(ag, replay_diag, args.device, 1.0, cfg)
                    updates += 1
                    critic_updates = int(last.get("critic_updates", critic_updates))
                    target_updates = int(last.get("target_updates", target_updates))
                elif algo == "ddpg":
                    last = base.update_offpolicy("ddpg", ag, replay_diag, args.device, 1.0, global_step, cfg)
                    updates += 1
                    actor_updates += 1
                    critic_updates = int(last.get("critic_updates", critic_updates)) if last.get("critic_updates") is not None else critic_updates + 1
            if last and any(isinstance(v, (int, float, np.floating)) and not math.isfinite(float(v)) for v in last.values()):
                (out / "NUMERIC_FAILURE.json").write_text(json.dumps({"episode": ep, "step": global_step, "metrics": {k: str(v) for k, v in last.items()}}, indent=2))
                raise SystemExit("non-finite update; diagnostic saved")
        if algo == "td3":
            stats = run_episode_k10_ext(env, reward, "td3", s, meta, percept, _agent_fn, _next_state,
                                        on_transition=_on_transition, replay=replay, ppo_buf=None)
        else:
            stats = run_episode_k10(env, reward, run_algo, s, meta, percept, _agent_fn, _next_state,
                                    on_transition=_on_transition, nstep=nstep, replay=replay)
        ep_elapsed = time.time() - ep_t0
        if algo == "ddqn" and len(nstep.buf) > 0:
            raise RuntimeError("n-step buffer not empty after episode terminal")
        ep_r = stats["ep_r"]; r_lat_sum = stats["r_lat_sum"]; term_sum = stats["terminal_reward_sum"]
        D_now = float(env.cumulative_coll_latency_ms); T_now = int(env.completed_inference_count)
        success_now = bool(env.success); failure_now = env.failure
        L_now = (D_now / T_now) if T_now > 0 else None
        c_now = (D_now / (T_now * B_i)) if T_now > 0 else 0.0
        if T_now == 0 and success_now:
            raise SystemExit("success with T=0 invalid")
        if T_now != stats["n_service_events"]:
            raise SystemExit(f"MEC service count mismatch ep={ep}: env={T_now} events={stats['n_service_events']}")
        if T_now != stats["n_transitions"] - (0 if not stats["no_feasible_initial"] else 0):
            raise SystemExit(f"transition/service count mismatch ep={ep}: T={T_now} trans={stats['n_transitions']}")
        comp = reward.components(D_now, T_now, success_now)
        expected = comp["training_reward"]
        ref_a_val = ref_k10a(success_now, D_now, T_now)
        ref_9a_val = ref_k9a(success_now, D_now, T_now)
        ref_9c_val = ref_k9c(success_now, D_now, T_now)
        if abs(ref_a_val - comp["r_ref_A"]) > 1e-12 or abs(ref_9a_val - comp["r_ref_9A"]) > 1e-12 or abs(ref_9c_val - comp["r_ref_9C"]) > 1e-12:
            raise SystemExit("K10 reference formula mismatch")
        if abs(ep_r - expected) > 1e-6:
            raise SystemExit(f"K10 episode reward identity mismatch ep={ep}: {ep_r} vs {expected} (diff {ep_r-expected})")
        if T_now == 0 and abs(ep_r) > 1e-12:
            raise SystemExit(f"K10 zero-service reward nonzero ep={ep}: {ep_r}")
        if abs((r_lat_sum + term_sum) - ep_r) > 1e-8:
            raise SystemExit(f"K10 step-sum identity mismatch ep={ep}: {r_lat_sum}+{term_sum} vs {ep_r}")
        if stats["terminal_events"] != 1:
            raise SystemExit(f"K10 terminal events !=1 ep={ep}: {stats['terminal_events']}")
        if abs(term_sum - comp["terminal_reward_component"]) > 1e-8:
            raise SystemExit("K10 terminal reward mismatch")
        if abs(r_lat_sum - comp["step_latency_feedback_sum"]) > 1e-8:
            raise SystemExit("K10 latency feedback sum mismatch")
        if stats["n_transitions"] > 0:
            buf_ok = abs(stats["buffered_reward_sum"] - ep_r) < 1e-6
        else:
            buf_ok = bool(stats["no_feasible_initial"] and abs(ep_r) < 1e-10)
        if not buf_ok:
            raise SystemExit(f"K10 buffer reward consistency failed ep={ep}")
        id_err = abs(ep_r - expected); max_identity_err = max(max_identity_err, id_err)
        step_id_err = abs((r_lat_sum + term_sum) - ep_r); max_step_identity_err = max(max_step_identity_err, step_id_err)
        recs = list(getattr(env, "step_records", []) or [])
        sum_d_coll = sum(float(x.get("d_coll_ms", 0.0)) for x in recs)
        comm_ms = sum(float(x.get("d_up_ms", 0.0)) + float(x.get("d_down_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        inf_ms = sum(float(x.get("d_inf_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        uav_ms = sum(float(x.get("d_uav_total_ms", 0.0)) for x in recs if float(x.get("d_coll_ms", 0.0)) > 0)
        if T_now > 0 and abs(sum_d_coll - D_now) > 1e-4:
            raise SystemExit(f"latency breakdown mismatch ep={ep}: sum_records={sum_d_coll} env={D_now}")
        if T_now == 0:
            zero_service_count += 1
        reward.end_episode(success_now)
        sr_m100 = float(np.mean(reward.hist)) if len(reward.hist) else None
        ex, node_list = shares(env); tot_ex = sum(ex.values()) or 1; ex_ratio = {k: (v / tot_ex) for k, v in ex.items()}
        node_total = int(sum(node_list)); node_shares = [float(v) / node_total if node_total else 0.0 for v in node_list]
        task_id = f"{task.get('map','unknown')}:{int(task['index'])}"
        last_stats = {("update_" + k if k == "alpha" else k): v for k, v in last.items()}
        critic_loss = last.get("loss_q", last.get("critic_td_error", last.get("loss_critic", last.get("loss_v")))) if last else None
        if last and last.get("loss_pi") is not None:
            last_actor_loss_seen = last.get("loss_pi")
        actor_loss = last.get("loss_pi", last.get("actor_loss", last.get("loss_actor"))) if last else None
        if actor_loss is None:
            actor_loss = last_actor_loss_seen
        entropy_v = last.get("policy_entropy", last.get("entropy", last.get("mean_entropy_bonus"))) if last else None
        temp_v = last.get("alpha")
        eps_val = float(epsilon(ep, args.schedule)) if algo in ("ddqn", "ddpg", "td3") else None
        exploration_rate = eps_val if eps_val is not None else (float(ag["log_alpha"].detach().exp()) if algo == "sac" else None)
        exploration_noise = eps_val
        success_single_latency = float(L_now) if success_now and L_now is not None else None
        success_cum_latency = float(D_now) if success_now else None
        _gq = fnum = None
        try:
            _gq = float(last.get("grad_q")) if last and last.get("grad_q") is not None else None
            _gp = float(last.get("grad_pi")) if last and last.get("grad_pi") is not None else None
            if _gq is not None or _gp is not None:
                grad_norm = math.sqrt((_gq or 0.0) ** 2 + (_gp or 0.0) ** 2)
            else:
                grad_norm = None
        except Exception:
            grad_norm = None
        diag = probe_diagnostics(ag, algo, replay_diag.last, args.device)
        if algo == "ddqn":
            td_error = last.get("td_error") if last else None
            q_value = last.get("mean_q") if last else None
            target_q = last.get("mean_target_q") if last else None
            q_action_range = last.get("q_action_range") if last else None
            actor_logits_range = None; actor_entropy = None; actor_max_prob = None
            critic_q_values = q_value
            td_error_def = "mean_abs_td_error_from_double_dqn_target"
        elif algo == "ddpg":
            td_error = diag.get("td_error")
            q_value = diag.get("mean_q")
            target_q = diag.get("mean_target_q")
            q_action_range = last.get("q_action_range") if last else None
            actor_logits_range = diag.get("actor_logits_range")
            actor_entropy = diag.get("actor_entropy")
            actor_max_prob = diag.get("actor_max_prob")
            critic_q_values = diag.get("critic_q_values")
            td_error_def = "post_update_probe_mean_abs_q_minus_target"
        elif algo == "td3":
            td_error = float(last.get("loss_q")) if last and last.get("loss_q") is not None else None
            q_value = diag.get("critic_q_values")
            target_q = None
            q_action_range = diag.get("q_action_range")
            actor_logits_range = diag.get("actor_logits_range")
            actor_entropy = diag.get("actor_entropy")
            actor_max_prob = diag.get("actor_max_prob")
            critic_q_values = diag.get("critic_q_values")
            td_error_def = "smooth_l1_q_loss_of_twin_critics_from_original_update"
        else:
            td_error = last.get("critic_td_error") if last else None
            q_value = (last.get("mean_q1") if last else None)
            target_q = last.get("mean_bellman_target") if last else None
            q_action_range = last.get("q_action_range") if last else None
            actor_logits_range = diag.get("actor_logits_range")
            actor_entropy = last.get("entropy") if last else diag.get("actor_entropy")
            actor_max_prob = last.get("actor_max_prob") if last and last.get("actor_max_prob") is not None else diag.get("actor_max_prob")
            critic_q_values = diag.get("critic_q_values")
            td_error_def = "mean_abs_critic_td_error_from_original_update"
        sac_alpha_now = float(ag["log_alpha"].detach().exp()) if algo == "sac" else None
        rec = {
            "experiment": EXP_NAME, "experiment_id": EXP_NAME, "experiment_name": EXP_NAME,
            "task_name": task_name, "hidden_dims": list(hidden_dims),
            "base_algorithm": run_algo, "double_dqn": bool(algo == "ddqn"),
            "base_experiment": "K11-A", "episode": ep, "algorithm": algo,
            "config_name": EXP_NAME, "variant": variant, "seed": args.seed,
            "task_id": task_id, "task_index": int(task["index"]), "task_order": order_pos,
            "round": int(round_cycle + 1), "order_round": int(round_idx + 1), "round_pos": int(round_pos),
            "success": success_now, "failure": failure_now,
            "termination_reason": env.terminated_reason or failure_now or ("success" if success_now else "unknown"),
            "episode_reward": float(ep_r), "reward": float(ep_r), "actual_episode_reward": float(ep_r),
            "navigation_steps": int(env.step_idx), "nav_steps": int(env.step_idx), "steps": int(env.step_idx),
            "completed_inference_count": int(T_now), "valid_service_count": int(T_now), "T_i": int(T_now),
            "effective_mec_service_count": int(T_now), "service_count": int(T_now),
            "valid_mec_service_count": int(T_now), "valid_service_steps": int(T_now),
            "service_attempt_count": int(env.service_attempt_count),
            "no_feasible_mec_count": int(stats["no_feasible_events"]),
            "no_feasible_initial": bool(stats["no_feasible_initial"]),
            "no_feasible_after_action": bool(stats["no_feasible_after_action"]),
            "cumulative_e2e_ms": float(D_now), "cumulative_latency_ms": float(D_now),
            "D_i_ms": float(D_now), "d_sum_ms": float(D_now),
            "avg_single_step_latency_ms": L_now, "L_i_ms": L_now, "mean_step_latency_ms": L_now,
            "success_single_step_latency_ms": success_single_latency,
            "success_cumulative_e2e_ms": success_cum_latency,
            "remaining_energy": float(env.remaining_energy_j),
            "c_i": float(c_now),
            "communication_latency_ms": float(comm_ms), "inference_latency_ms": float(inf_ms),
            "uav_compute_latency_ms": float(uav_ms),
            "latency_regret_mean": float(np.mean(stats["regret"])) if stats["regret"] else None,
            "latency_min_mean": float(np.mean(stats["mins"])) if stats["mins"] else None,
            "training_reward": float(ep_r),
            "sum_step_rewards": float(r_lat_sum + term_sum), "step_reward_sum": float(r_lat_sum + term_sum),
            "formula_episode_reward": float(expected),
            "reward_consistency_error": float(ep_r - expected),
            "reward_identity_error": float(ep_r - expected),
            "reward_identity_expected": float(expected), "reward_identity_diff": float(ep_r - expected),
            "reward_identity_abs_err": float(id_err), "step_sum_identity_diff": float(step_id_err),
            "success_reward_component": float(comp["success_reward_component"]),
            "latency_reward_component": float(comp["latency_reward_component"]),
            "terminal_reward": float(term_sum), "terminal_reward_component": float(comp["terminal_reward_component"]),
            "step_latency_feedback_sum": float(r_lat_sum),
            "terminal_events": int(stats["terminal_events"]),
            "terminal_compensation_nonzero_count": int(stats["terminal_nonzero_events"]),
            "history_sr_raw": hist_raw, "history_sr_clipped": hist_clipped,
            "history_sr_effective": hist_eff, "latency_denominator_ms": float(B_i),
            "sr_base": float(sr_base), "sr_est_start": float(reward.sr_est), "historical_sr": float(sr_base),
            "history_len_before": int(reward.history_len),
            "alpha": float(K10_ALPHA), "beta": float(K10_BETA), "lambda_hist": 0.0,
            "d_ref_ms": D_REF_MS, "gamma": 1.0,
            "r_ref_A": float(ref_a_val), "r_ref_9A": float(ref_9a_val), "r_ref_9C": float(ref_9c_val),
            "k10_reference_reward": float(ref_a_val), "reference_k10a": float(ref_a_val),
            "r_ref_9A_k9a": float(ref_9a_val), "r_ref_9C_k9c": float(ref_9c_val),
            "zero_service_task": bool(T_now == 0),
            "zero_service_reason": (env.terminated_reason or failure_now) if T_now == 0 else None,
            "zero_service_latency_excluded": bool(T_now == 0),
            "learning_rate": lr_ep["actor_lr"],
            "lr": lr_ep["critic_lr"],
            "actor_lr": lr_ep["actor_lr"], "critic_lr": lr_ep["critic_lr"],
            "alpha_lr": lr_ep["alpha_lr"],
            "actor_lr_min": lr_ep["actor_lr_stats"]["min"], "actor_lr_max": lr_ep["actor_lr_stats"]["max"],
            "actor_lr_mean": lr_ep["actor_lr_stats"]["mean"],
            "critic_lr_min": lr_ep["critic_lr_stats"]["min"], "critic_lr_max": lr_ep["critic_lr_stats"]["max"],
            "critic_lr_mean": lr_ep["critic_lr_stats"]["mean"],
            "alpha_lr_min": lr_ep["alpha_lr_stats"]["min"], "alpha_lr_max": lr_ep["alpha_lr_stats"]["max"],
            "alpha_lr_mean": lr_ep["alpha_lr_stats"]["mean"],
            "lr_check_ok": bool(lr_ep["ok"]),
            "lr_expected_actor": lr_ep["expected_actor_lr"], "lr_expected_critic": lr_ep["expected_critic_lr"],
            "lr_expected_alpha": lr_ep["expected_alpha_lr"],
            "lr_schedule": "fixed_1e-4_no_decay", "lr_schedule_episodes": int(args.schedule),
            "epsilon": eps_val,
            "exploration_rate": exploration_rate,
            "exploration_noise": exploration_noise,
            "exploration_params": ({"type": "epsilon_greedy", "epsilon_schedule": f"linear 1.0->0.05 over {args.schedule} (train_p6.epsilon)"}
                                   if algo in ("ddqn", "ddpg", "td3") else
                                   ({"type": "stochastic_categorical_policy", "algorithm": "sac",
                                     "sac_eta": float(cfg.get("sac_eta", 0.5)), "sac_auto_alpha": bool(cfg.get("sac_auto_alpha", True)),
                                     "update_every": UPDATE_EVERY} if algo == "sac" else
                                    {"type": "stochastic_categorical_policy", "ppo_clip": float(cfg.get("ppo_clip", 0.2)),
                                     "ppo_entropy_coef": float(cfg.get("ppo_entropy", 0.001)), "ppo_epochs": int(cfg.get("ppo_epochs", 4)),
                                     "ppo_rollout": args.ppo_rollout})),
            "sac_alpha": sac_alpha_now, "temperature": sac_alpha_now,
            "alpha": float(K10_ALPHA), "reward_alpha": float(K10_ALPHA),
            "actual_entropy": (last.get("entropy") if (algo == "sac" and last) else None),
            "entropy_bonus": (last.get("mean_entropy_bonus") if (algo == "sac" and last) else None),
            "alpha_lr": lr_ep["alpha_lr"], "alpha_optimizer_lr": lr_ep["alpha_lr"],
            "target_entropy": (last.get("sac_target_entropy") if (algo == "sac" and last) else None),
            "target_entropy_coef": (float(cfg.get("sac_eta", 0.5)) if algo == "sac" else None),
            "alpha_min": (float(cfg.get("sac_alpha_min")) if algo == "sac" else None),
            "alpha_max": (float(cfg.get("sac_alpha_max")) if algo == "sac" else None),
            "sac_auto_alpha": (bool(cfg.get("sac_auto_alpha", True)) if algo == "sac" else None),
            "q_value": (last.get("mean_q1", last.get("mean_q")) if last else None),
            "actor_loss_value": num_or_none(actor_loss),
            "critic_loss_value": num_or_none(critic_loss),
            "entropy_value": num_or_none(entropy_v),
            "critic_loss": num_or_none(critic_loss), "actor_loss": num_or_none(actor_loss),
            "gradient_norm": num_or_none(grad_norm),
            "entropy": num_or_none(entropy_v), "entropy_alpha": num_or_none(temp_v),
            "replay_size": int(replay.size) if replay is not None else 0,
            "replay_buffer_size": int(replay.size) if replay is not None else 0,
            "rollout_buffer_size": int(len(ppo_buf)) if ppo_buf is not None else 0,
            "update_count": int(updates), "updates": int(updates),
            "actor_updates": int(actor_updates), "critic_updates": int(critic_updates),
            "target_updates": int(target_updates),
            "elapsed_time": float(ep_elapsed), "episode_time_sec": float(ep_elapsed),
            "training_time": float(ep_elapsed), "training_time_sec": float(ep_elapsed),
            "cumulative_training_time_sec": float(time.time() - run_t0),
            "global_step": int(global_step), "environment_steps": int(global_step),
            "gpu": str(args.device),
            "gpu_name": (torch.cuda.get_device_name(0) if str(args.device).startswith("cuda") and torch.cuda.is_available() else "cpu"),
            "action_distribution": node_shares,
            "selected_mec_counts": {str(i): int(v) for i, v in enumerate(node_list)},
            "selected_mec_count": int(node_total),
            "expert_selection": ex, "expert_selection_counts": ex,
            "expert_selection_ratio": ex_ratio, "model_selection": node_list,
            "feasible_mean": float(np.mean(stats["feas_counts"])) if stats["feas_counts"] else None,
            "feasible_min": int(min(stats["feas_counts"])) if stats["feas_counts"] else None,
            "coverage_mean": float(np.mean(stats["cov_counts"])) if stats["cov_counts"] else None,
            "energy_j": float(env.cumulative_energy_j),
            "buffered_reward_sum": float(stats["buffered_reward_sum"]),
            "n_learning_transitions": int(stats["n_transitions"]),
            "n_buffer_terminal": int(stats["n_buffer_terminal"]),
            "buffer_reward_matches_log": bool(buf_ok), "buffer_reward_consistency": bool(buf_ok),
            "buffer_reward_diff": float(stats["buffered_reward_sum"] - ep_r),
            "sr_m100": sr_m100, "m100_window_len": int(len(reward.hist)),
            "reward_mechanism": p11["reward_formula"], "state_mechanism": p11["state_mechanism"],
            "state_dim": state_dim, "variant": variant,
            "expert_quality_vector": (q_sr.tolist() if variant == "K11-A" else (q_f1.tolist() + q_sr.tolist())),
            "ppo_clip": float(cfg.get("ppo_clip", 0.2)), "ppo_entropy": float(cfg.get("ppo_entropy", 0.001)) if algo == "ppo" else None,
            "ppo_target_kl": float(cfg.get("ppo_target_kl", 0.02)) if algo == "ppo" else None,
            "ppo_gae_lambda": float(cfg.get("ppo_gae_lambda", 0.99)) if algo == "ppo" else None,
            "policy_delay": int(cfg.get("policy_delay", 2)) if algo in ("td3", "sac") else None,
            "target_sync_steps": int(cfg.get("target_sync_steps", 200)),
            "k11a_extension": (algo in ("td3", "sac")), "netsize_experiment": False,
            "netdepth_experiment": True, "fixed_lr_experiment": True,
            "global_environment_steps": int(global_step),
            "selected_expert_counts": ex, "selected_mec_counts": {str(i): int(v) for i, v in enumerate(node_list)},
            "epsilon": eps_val, "td_error": num_or_none(td_error), "td_error_definition": td_error_def,
            "q_value": num_or_none(q_value), "target_q": num_or_none(target_q),
            "q_action_range": num_or_none(q_action_range),
            "critic_q_values": num_or_none(critic_q_values),
            "actor_logits_range": num_or_none(actor_logits_range),
            "actor_logits_std": num_or_none(diag.get("actor_logits_std") if algo in ("ddpg", "td3", "sac") else None),
            "actor_entropy": num_or_none(actor_entropy), "actor_max_prob": num_or_none(actor_max_prob),
            "q_loss": num_or_none(critic_loss),
            "training_time": float(ep_elapsed), "training_time_sec": float(ep_elapsed),
            "tau": float(cfg.get("tau", 0.005)),
            **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in last_stats.items()},
        }
        # SAC entropy/diagnostic additions (per-episode values are real aggregates over updates in this episode)
        n_acc = max(1, int(ep_acc["n"]))
        pnodes = np.asarray(node_shares, dtype=np.float64) if node_shares else np.zeros(0)
        nz = pnodes[pnodes > 0]
        act_ent_raw = float(-(nz * np.log(nz)).sum()) if len(nz) else 0.0
        act_ent_norm = (act_ent_raw / math.log(10.0)) if len(nz) > 1 else 0.0
        feas_list = [int(x) for x in (stats.get("feas_counts") or [])]
        rec.update({
            "sac_eta": float(cfg.get("sac_eta")), "sac_target_entropy_coef": float(cfg.get("sac_eta")),
            "sac_eta_experiment": True, "batch_size": int(cfg.get("batch")), "configured_batch_size": int(cfg.get("batch")),
            "actual_batch_size": (int(cfg.get("batch")) if ep_acc["n"]>0 else None),
            "lr_check_ok": bool(lr_ep["ok"]), "hidden_dims": list(hidden_dims),
            "n_updates_this_episode": int(ep_acc["n"]),
            "actual_policy_entropy_mean_updates": (ep_acc["entropy_sum"] / n_acc) if ep_acc["n"] else None,
            "policy_entropy_mean_updates": (ep_acc["entropy_sum"] / n_acc) if ep_acc["n"] else None,
            "policy_entropy_last_update": num_or_none(last.get("entropy")) if last else None,
            "target_entropy_mean_updates": (ep_acc["htarget_sum"] / n_acc) if ep_acc["n"] else None,
            "sac_target_entropy": num_or_none(last.get("sac_target_entropy")) if last else None,
            "temperature_loss_mean": (ep_acc["loss_alpha_sum"] / ep_acc["loss_alpha_n"]) if ep_acc["loss_alpha_n"] else None,
            "loss_alpha_mean": (ep_acc["loss_alpha_sum"] / ep_acc["loss_alpha_n"]) if ep_acc["loss_alpha_n"] else None,
            "alpha_pre_mean_updates": (ep_acc["alpha_pre_sum"] / n_acc) if ep_acc["n"] else None,
            "alpha_post_last": float(ag["log_alpha"].detach().exp()),
            "alpha_valid_updates": int(ep_acc["valid"]),
            "alpha_clamp_low_updates": int(ep_acc["clamp_low"]),
            "alpha_clamp_high_updates": int(ep_acc["clamp_high"]),
            "alpha_bound_hit_updates": int(ep_acc["clamped_events"]),
            "alpha_clamp_low_ratio": (ep_acc["clamp_low"] / n_acc) if ep_acc["n"] else None,
            "alpha_clamp_high_ratio": (ep_acc["clamp_high"] / n_acc) if ep_acc["n"] else None,
            "alpha_bound_hit_ratio": (ep_acc["clamped_events"] / n_acc) if ep_acc["n"] else None,
            "loss_q1_mean_updates": (ep_acc["loss_q1_sum"] / n_acc) if ep_acc["n"] else None,
            "loss_q2_mean_updates": (ep_acc["loss_q2_sum"] / n_acc) if ep_acc["n"] else None,
            "q1_loss": num_or_none(last.get("loss_q1")) if last else None,
            "q2_loss": num_or_none(last.get("loss_q2")) if last else None,
            "q1_mean_updates": (ep_acc["q1_sum"] / n_acc) if ep_acc["n"] else None,
            "q2_mean_updates": (ep_acc["q2_sum"] / n_acc) if ep_acc["n"] else None,
            "target_q_mean_updates": (ep_acc["tgt_sum"] / n_acc) if ep_acc["n"] else None,
            "td_error_q1_mean_updates": (ep_acc["td1_sum"] / n_acc) if ep_acc["n"] else None,
            "td_error_q2_mean_updates": (ep_acc["td2_sum"] / n_acc) if ep_acc["n"] else None,
            "actor_max_prob_mean_updates": (ep_acc["actor_max_prob_sum"] / n_acc) if ep_acc["n"] else None,
            "feasible_action_count_mean_updates": (ep_acc["feas_k_mean_sum"] / n_acc) if ep_acc["n"] else None,
            "action_distribution_entropy": act_ent_norm,
            "action_distribution_entropy_raw": act_ent_raw,
            "mec_node_share_entropy": act_ent_norm,
            "max_node_share": (float(max(node_shares)) if node_shares else None),
            "feasible_counts_per_step": feas_list,
            "feasible_count_mean": (float(np.mean(feas_list)) if feas_list else None),
            "feasible_count_max": (int(max(feas_list)) if feas_list else None),
            "feasible_count_min": (int(min(feas_list)) if feas_list else None),
            "sac_alpha_min": float(cfg.get("sac_alpha_min")), "sac_alpha_max": float(cfg.get("sac_alpha_max")),
            "sac_auto_alpha": bool(cfg.get("sac_auto_alpha")),
            "actual_alpha": sac_alpha_now, "alpha_temperature": sac_alpha_now,
            "log_alpha": (num_or_none(last.get("log_alpha")) if last else (math.log(sac_alpha_now) if sac_alpha_now else None)),
            "alpha_post_mean_updates": (ep_acc["alpha_post_sum"] / n_acc) if ep_acc["n"] else None,
            "log_alpha_post_mean_updates": (ep_acc["log_alpha_post_sum"] / n_acc) if ep_acc["n"] else None,
            "entropy_gap_mean_updates": (ep_acc["entropy_gap_sum"] / n_acc) if ep_acc["n"] else None,
            "entropy_gap_last_update": num_or_none(last.get("entropy_gap")) if last else None,
            "alpha_loss_mean_updates": (ep_acc["loss_alpha_sum"] / ep_acc["loss_alpha_n"]) if ep_acc["loss_alpha_n"] else None,
            "alpha_loss": num_or_none(last.get("loss_alpha")) if last else None,
            "alpha_clamp_low_any": bool(ep_acc["clamp_low"] > 0), "alpha_clamp_high_any": bool(ep_acc["clamp_high"] > 0),
            "alpha_clamp_low": bool(last.get("alpha_clamp_low")) if last else False,
            "alpha_clamp_high": bool(last.get("alpha_clamp_high")) if last else False,
            "alpha_clamp_low_updates_episode": int(ep_acc["clamp_low"]),
            "alpha_clamp_high_updates_episode": int(ep_acc["clamp_high"]),
            "alpha_bound_hit_updates_episode": int(ep_acc["clamped_events"]),
            "actual_alpha_lr": lr_ep["alpha_lr"], "alpha_optimizer_lr_actual": lr_ep["alpha_lr"],
            "actor_max_probability": (ep_acc["actor_max_prob_sum"] / n_acc) if ep_acc["n"] else None,
            "q_action_range_mean_updates": (ep_acc["q_action_range_sum"] / n_acc) if ep_acc["n"] else None,
            "Q_action_range": (ep_acc["q_action_range_sum"] / n_acc) if ep_acc["n"] else None,
            "q1_q2_abs_diff_mean_updates": (ep_acc["q1q2_diff_sum"] / n_acc) if ep_acc["n"] else None,
            "actor_logits_std_mean_updates": (ep_acc["actor_logits_std_sum"] / n_acc) if ep_acc["n"] else None,
            "entropy_regularization_term_mean_updates": (ep_acc["entropy_reg_sum"] / n_acc) if ep_acc["n"] else None,
            "entropy_regularization_term": (ep_acc["entropy_reg_sum"] / n_acc) if ep_acc["n"] else None,
            "alpha_loss_abs_mean_updates": (ep_acc["alpha_loss_abs_sum"] / n_acc) if ep_acc["n"] else None,
            "normalized_action_entropy": act_ent_norm, "action_entropy": act_ent_norm,
            "selected_mec_counts": {str(i): int(v) for i, v in enumerate(node_list)},
            "selected_expert_counts": ex,
            "feasible_action_count_mean": (float(np.mean(feas_list)) if feas_list else None),
            "feasible_action_count_min": (int(min(feas_list)) if feas_list else None),
            "feasible_action_count_max": (int(max(feas_list)) if feas_list else None),
        })
        hist.write(json.dumps(rec, default=str) + "\n"); hist.flush()
        if ep % args.save_every == 0 or ep == args.episodes:
            upd_f.flush()
            save_ckpt(out / "last.pt", algo, variant, ag, cfg, ep, global_step, updates, perm, ptr,
                      rng, perm_rng, replay, ppo_buf, reward.hist, args.state_mode, state_dim, pred_sha,
                      {"order": EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                       "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
                      hidden_dims=hidden_dims, task_name=task_name)
            tmp_st = out / "training_state.json.tmp"
            tmp_st.write_text(json.dumps({
                "experiment": EXP_NAME, "task_name": task_name, "algorithm": algo,
                "hidden_dims": list(hidden_dims), "episode": ep,
                "global_step": global_step, "updates": updates,
                "critic_updates": int(ag.get("critic_updates", 0)),
                "actor_updates": int(ag.get("actor_updates", 0)),
                "target_updates": int(ag.get("target_updates", 0)),
                "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
                "max_reward_identity_diff": float(max_identity_err),
                "max_step_sum_identity_diff": float(max_step_identity_err),
                "zero_service_count": int(zero_service_count),
                "actor_lr": lr_ep["actor_lr"], "critic_lr": lr_ep["critic_lr"],
                "alpha_lr": lr_ep["alpha_lr"], "lr_check_ok": bool(lr_ep["ok"]),
                "lr_schedule": "fixed_1e-4_no_decay", "schedule": int(args.schedule)}, indent=2))
            os.replace(tmp_st, out / "training_state.json")
            def _atomic_copy(srcp, dstp):
                dstp = Path(dstp); tmp = dstp.with_name(dstp.name + f".tmp.{os.getpid()}")
                shutil.copy2(srcp, tmp); os.replace(tmp, dstp)
            if ep % 500 == 0:
                prev = out / "prev.pt"
                if prev.exists():
                    prev.unlink()
                _atomic_copy(out / "last.pt", prev)
                _atomic_copy(out / "last.pt", out / f"stage_{ep}.pt")
            if ep % 1000 == 0:
                mdir = out / "checkpoints"; mdir.mkdir(exist_ok=True)
                _atomic_copy(out / "last.pt", mdir / f"milestone_{ep}.pt")
                try:
                    all_rows = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]
                    (out / f"stage_stats_ep{ep}.json").write_text(json.dumps(stage_stats(all_rows, variant, algo), indent=2) + "\n")
                except Exception as e:
                    print(f"[stage_stats warning] {type(e).__name__}: {e}", flush=True)
    if algo == "ppo" and ppo_buf is not None and len(ppo_buf) > 0:
        last = ppo_update_p9(ag, ppo_buf, args.device, cfg, 1.0, float(cfg.get("ppo_gae_lambda", 0.99)))
        updates += 1
        (out / "final_residual_update.json").write_text(json.dumps({"episode": args.episodes, **{k: str(v) for k, v in last.items()}}, indent=2, default=str))
        save_ckpt(out / "last.pt", algo, variant, ag, cfg, args.episodes, global_step, updates, perm, ptr,
                  rng, perm_rng, replay, ppo_buf, reward.hist, args.state_mode, state_dim, pred_sha,
                  {"order": EXPERT_ORDER, "q_sr": q_sr.tolist(), "q_f1": q_f1.tolist(),
                   "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"]},
                  hidden_dims=hidden_dims, task_name=task_name)
        if (out / f"stage_{args.episodes}.pt").exists():
            shutil.copy2(out / "last.pt", out / f"stage_{args.episodes}.pt")
        if (out / "checkpoints" / f"milestone_{args.episodes}.pt").exists():
            shutil.copy2(out / "last.pt", out / "checkpoints" / f"milestone_{args.episodes}.pt")
        tmp_st = out / "training_state.json.tmp"
        tmp_st.write_text(json.dumps({
            "experiment": variant, "config_name": variant, "algorithm": algo,
            "episode": args.episodes, "global_step": global_step, "updates": updates,
            "critic_updates": int(ag.get("critic_updates", 0)),
            "sr_window": (float(np.mean(reward.hist)) if len(reward.hist) else None),
            "max_reward_identity_diff": float(max_identity_err),
            "max_step_sum_identity_diff": float(max_step_identity_err),
            "zero_service_count": int(zero_service_count), "final_residual_update": True}, indent=2))
        os.replace(tmp_st, out / "training_state.json")
    hist.close(); upd_f.close()
    final_audit = replay.audit() if replay is not None else ppo_buf.audit()
    (out / "final_buffer_audit.json").write_text(json.dumps(final_audit, indent=2))
    (out / "DONE").write_text("ok\n")
    _meta_end = dict(_meta0)
    _meta_end.update({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "finished_epoch": time.time(),
                      "total_training_time_sec": float(time.time() - _meta0["started_epoch"]),
                      "status": "done", "final_episode": int(args.episodes), "n_updates": int(updates),
                      "n_history_rows": sum(1 for ln in hist_p.read_text().splitlines() if ln.strip())})
    (out / "run_meta.json").write_text(json.dumps(_meta_end, indent=2))
    (out / "training_summary.json").write_text(json.dumps({
        "experiment": EXP_NAME, "experiment_name": EXP_NAME, "task_name": task_name,
        "base_experiment": "K11-A", "config_name": EXP_NAME, "variant": variant, "algorithm": algo,
        "base_algorithm": run_algo, "hidden_dims": list(hidden_dims), "double_dqn": bool(algo == "ddqn"),
        "netdepth_fixedlr": {"hidden_dims": list(hidden_dims), "lr_schedule": "fixed_1e-4_all_optimizers",
                             "epsilon_schedule": "linear 1.0->0.05 over 4000 episodes (unchanged)",
                             "train_episodes": int(args.episodes), "epsilon_schedule_post_4000": "constant 0.05 (unchanged)"},
        "episode_extension": {"enabled": False, "initial_design_episodes": None, "official_training_episodes": int(args.episodes), "all_other_config_unchanged": True},
        "episodes": args.episodes, "final_episode": args.episodes, "episode_extension": {"initial_design_episodes": 4000 if int(args.episodes) == 5000 else None, "official_training_episodes": int(args.episodes), "all_other_config_unchanged": True}, "reward_family": "K10",
        "alpha": K10_ALPHA, "beta": K10_BETA, "lambda_hist": 0.0, "d_ref_ms": D_REF_MS, "gamma": 1.0,
        "state_dim": state_dim, "state_mechanism": p11["state_mechanism"],
        "max_reward_identity_diff": float(max_identity_err),
        "max_step_sum_identity_diff": float(max_step_identity_err),
        "zero_service_count": int(zero_service_count), "seed": args.seed,
        "n_updates": int(updates), "final_buffer_audit": final_audit}, indent=2))
    print(f"DONE {variant} {algo} eps={args.episodes} max_identity_diff={max_identity_err} zero_service={zero_service_count}", flush=True)


if __name__ == "__main__":
    main()
