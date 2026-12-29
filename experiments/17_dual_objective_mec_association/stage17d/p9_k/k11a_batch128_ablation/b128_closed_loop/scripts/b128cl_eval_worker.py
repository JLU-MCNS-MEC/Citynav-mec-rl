#!/usr/bin/env python3
"""Closed-loop evaluation worker for K11-A-Baseline-Final NetDepth-FixedLR models.

One process = one checkpoint job = all tasks of the manifest in exact order
(Dev-300 = 300 tasks; Val-Seen = 2498 tasks). No task sharding, no online
learning, no predictor/replay updates. Deterministic evaluation exactly per
historical K11-A protocol:
  DDQN: epsilon off, masked argmax of online Q
  DDPG/TD3: exploration noise/epsilon off, masked argmax of actor pi logits
  SAC: original K11-A deterministic implementation via updates_p9.act_p9 ->
       train_p7.act -> train17c.act_policy(sac, explore=False) masked argmax
Reuses original environment, frozen stage14r pool, predictors, K11-A 159-d
state and K10-A reward implementation read-only. Journal is fsynced per task;
resume validates exact task order, checkpoint SHA, reward and history-SR
sequence.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TS_SCRIPTS = Path('/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_task_scale_1500_and_c1_6000/scripts')
if str(TS_SCRIPTS) not in sys.path: sys.path.insert(0, str(TS_SCRIPTS))
import ts_common as bl
EXP_NAME = 'K11-A-B128-Closed-Loop'
LABELS={"ppo":"PPO","ddqn":"DDQN","ddpg":"DDPG","dqn":"DQN","sac":"SAC","td3":"TD3"}
HIST_EVAL_SCRIPTS = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_6000_closed_loop_evaluation/scripts")
if str(HIST_EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(HIST_EVAL_SCRIPTS))
import co_common as cc  # noqa: E402
import co_eval_worker as cew  # noqa: E402
from bc_nets import make_agents_netdepth  # noqa: E402
from updates_p9 import act_p9  # noqa: E402
from k10_common import sr_estimate, HIST_WINDOW  # noqa: E402

ALGOS = ["ddqn", "ddpg", "dqn", "sac"]
EXPECTED_POLICY = {
    "ddqn": {"q", "qt"},
    "dqn": {"q", "qt"},
    "ddpg": {"q", "qt", "pi", "pit"},
    "td3": {"q1", "q2", "q1t", "q2t", "pi", "pit"},
    "sac": {"q1", "q2", "q1t", "q2t", "ac", "log_alpha"},
}


def now_bjt():
    return bl.now_bjt()


def load_tasks_checked(split):
    tasks, mpath, msha, ids_sha = cc.load_tasks(split)
    ep_cfg = bl.CONFIG["eval_protocol"][split]
    if int(len(tasks)) != int(ep_cfg["n_tasks"]):
        raise RuntimeError(f"{split} n_tasks {len(tasks)} != registered {ep_cfg['n_tasks']}")
    if msha != ep_cfg["manifest_sha256"]:
        raise RuntimeError(f"{split} manifest SHA mismatch vs Baseline-Final config")
    if ids_sha != ep_cfg["task_ids_sha256"]:
        raise RuntimeError(f"{split} task_ids SHA mismatch vs Baseline-Final config")
    return tasks, mpath, msha, ids_sha


def validate_checkpoint(ck, algo, ep, ctx, ck_path):
    errs = []
    if not isinstance(ck, dict):
        raise ValueError("checkpoint is not a dict")
    if ck.get("k11_netdepth_fixedlr") is not True or ck.get("fixed_lr_experiment") is not True or ck.get("netdepth_experiment") is not True:
        errs.append("not a K11-A NetDepth/FixedLR checkpoint")
    if ck.get("algorithm") != algo:
        errs.append(f"algorithm {ck.get('algorithm')} != {algo}")
    exp=ck.get("experiment_name"); task=ck.get("task_name")
    is_b128 = (exp=="K11-A-Batch128-Ablation")
    if is_b128:
        if algo=="ddqn":
            if task!="K11-A-DDQN-D3-B128": errs.append(f"b128 ddqn task mismatch task={task}")
        elif algo=="dqn":
            if task!="K11-A-DQN-B128": errs.append(f"b128 dqn task mismatch task={task}")
            if ck.get("double_dqn") is True: errs.append("b128 standard dqn double_dqn=true")
        else:
            errs.append(f"b128 closed-loop unsupported algo {algo}")
    else:
        if algo=="ddqn":
            if exp!="K11-A-DDQN-DDPG-B64-LR-Compare-6000" or task!="K11-A-DDQN-B64-LR1e3-6000": errs.append(f"ddqn family mismatch exp={exp} task={task}")
        elif algo=="ddpg":
            ok_ddpg=(exp=="K11-A-DDQN-DDPG-B64-LR-Compare-6000" and task in ("K11-A-DDPG-B64-LR5e5-6000","K11-A-DDPG-B64-LR5e5")) or (exp=="K11-A-DDQN-DDPG-B64-LR5e5" and task=="K11-A-DDPG-B64-LR5e5" and int(ep)<=5000)
            if not ok_ddpg: errs.append(f"ddpg family mismatch exp={exp} task={task} ep={ep}")
        elif algo=="dqn":
            if exp!="K11-A-Baseline-Completion-TD3-Width" or task!="K11-A-DQN-B64-LR1e3-6000": errs.append(f"dqn family mismatch exp={exp} task={task}")
        elif algo=="sac":
            allowed=[("K11-A-TD3-SAC-Hyperparam","K11-A-SAC-S3-Eta03-AlphaMax003",range(3500,4001)),
                     ("K11-A-Baseline-Completion-TD3-Width","K11-A-SAC-S3-Eta03-AlphaMax003-6000",range(4001,6001))]
            ok=False
            for ee,tt,rr in allowed:
                if exp==ee and task==tt and int(ep) in rr: ok=True
            if not ok: errs.append(f"sac S3 family mismatch exp={exp} task={task} ep={ep}")
        else:
            errs.append(f"unsupported eval algo {algo}")
    if ck.get("hidden_dims") != [256, 256, 256]:
        errs.append(f"hidden_dims={ck.get('hidden_dims')}")
    if int(ck.get("episode", -1)) != int(ep):
        errs.append(f"episode {ck.get('episode')} != requested {ep}")
    if ck.get("state_mode") != "pred" or int(ck.get("state_dim", -1)) != 159:
        errs.append("state_mode/state_dim mismatch")
    if ck.get("k11") is not True or ck.get("k11_variant") != "K11-A" or ck.get("k10") is True:
        errs.append("K11-A variant flags mismatch")
    if ck.get("predictor_sha") is None or dict(ck.get("predictor_sha")) != dict(ctx.sha):
        errs.append("predictor SHA mismatch")
    for k, want in (("alpha", 0.1), ("beta", 0.9), ("d_ref_ms", 400.0), ("gamma", 1.0)):
        if k in ck and abs(float(ck[k]) - want) > 1e-12:
            errs.append(f"reward {k}={ck[k]} != {want}")
    if abs(float(ck.get("lambda_hist", 0.0))) > 1e-12:
        errs.append("lambda_hist != 0")
    if ck.get("reward_family") not in (None, "K10") or ck.get("k10_config") not in (None, "K10-A"):
        errs.append("reward family mismatch")
    c = ck.get("config") or {}
    for k, want in (("warmup", 2000), ("replay_cap", 50000), ("gamma", 1.0), ("tau", 0.005), ("seed", 42), ("target_sync_steps", 200), ("update_every", 4)):
        if c.get(k) != want:
            errs.append(f"config[{k}]={c.get(k)} != {want}")
    if c.get("hidden_dims") != [256, 256, 256] or c.get("hidden") != [256, 256, 256]:
        errs.append("config hidden dims mismatch")
    want_batch={"ddqn":(128 if is_b128 else 64),"ddpg":64,"dqn":(128 if is_b128 else 64),"sac":128}[algo]
    if int(c.get("batch",-1))!=want_batch:
        errs.append(f"config batch {c.get('batch')} != {want_batch}")
    want_lrs={"ddqn":0.001,"ddpg":5e-5,"dqn":0.001,"sac":1e-4}[algo]
    for k in (["lr_actor","lr_critic","lr_dqn"] if algo in ("ddqn","ddpg","dqn") else ["lr_actor","lr_critic","lr_alpha"]):
        if abs(float(c.get(k,-1))-want_lrs)>1e-15:
            errs.append(f"config {k}={c.get(k)} != {want_lrs}")
    if int(c.get("episodes", -1)) < int(ep):
        errs.append(f"config episodes {c.get('episodes')} < checkpoint episode {ep}")
    if algo in ("ddqn","ddpg","dqn"):
        if abs(float(ck.get("fixed_lr_value", c.get("lr_dqn",-1)))-want_lrs)>1e-15:
            errs.append(f"fixed_lr_value {ck.get('fixed_lr_value')} != {want_lrs}")
    if algo=="ddqn":
        dd_impl=str((c.get("p11") or {}).get("netdepth_fixedlr",{}).get("double_dqn_implementation") or (ck.get("netdepth_fixedlr") or {}).get("double_dqn_implementation") or "")
        if ("online q selects" not in dd_impl) or ("target qt evaluates" not in dd_impl):
            errs.append(f"DDQN metadata missing true Double-DQN implementation: {dd_impl!r}")
    if algo=="dqn":
        if ck.get("double_dqn") is True: errs.append("standard DQN checkpoint double_dqn=true")
        std_impl=str((c.get("p11") or {}).get("netdepth_fixedlr",{}).get("standard_dqn_implementation") or (ck.get("netdepth_fixedlr") or {}).get("standard_dqn_implementation") or "")
        if "target qt selects and evaluates max feasible next action" not in std_impl:
            errs.append(f"DQN metadata missing standard target implementation: {std_impl!r}")
    if algo == "sac":
        if c.get("lr_alpha") != 1e-4 or c.get("sac_alpha_optimizer_lr") != 1e-4:
            errs.append("SAC alpha optimizer LR != 1e-4")
        if c.get("sac_alpha_init") != 3e-4 or c.get("sac_alpha_min") != 1e-5 or abs(float(c.get("sac_alpha_max",-1))-0.003)>1e-15:
            errs.append("SAC alpha bounds mismatch (expected S3 alpha_max=0.003)")
        if c.get("sac_auto_alpha") is not True or abs(float(c.get("sac_eta",-1))-0.3)>1e-15:
            errs.append("SAC auto-alpha/eta mismatch (expected eta=0.3)")
        if abs(float(ck.get("sac_alpha_max",-1))-0.003)>1e-15 or abs(float(ck.get("sac_eta",-1))-0.3)>1e-15:
            errs.append("SAC top-level alpha_max/eta mismatch (expected 0.003/0.3)")
    pol_keys = set((ck.get("policy") or {}).keys())
    if pol_keys != EXPECTED_POLICY[algo]:
        errs.append(f"policy keys {sorted(pol_keys)} != {sorted(EXPECTED_POLICY[algo])}")
    if errs:
        raise ValueError(f"checkpoint validation failed for {ck_path}: " + "; ".join(errs))
    return {
        "episode": int(ck.get("episode")), "algorithm": ck.get("algorithm"),
        "experiment_name": ck.get("experiment_name"), "task_name": ck.get("task_name"),
        "hidden_dims": list(ck.get("hidden_dims")), "state_dim": int(ck.get("state_dim")),
        "state_mode": ck.get("state_mode"), "policy_keys": sorted(pol_keys),
        "double_dqn": bool(ck.get("double_dqn", False)) if algo == "ddqn" else None,
        "standard_dqn": bool(algo=="dqn"), "fixed_lr": bool(ck.get("fixed_lr_experiment")),
        "batch_size": int(c.get("batch")), "fixed_lr_values": want_lrs,
        "sac_alpha_max": (float(ck.get("sac_alpha_max")) if algo=="sac" else None),
        "sac_eta": (float(ck.get("sac_eta")) if algo=="sac" else None),
        "checkpoint_path": str(ck_path),
    }

def build_agent(algo, ck, device):
    cfg = ck["config"]
    hd = [int(x) for x in ck.get("hidden_dims", [])]
    if hd != [256, 256, 256]:
        raise ValueError(f"eval requires hidden_dims [256,256,256], got {hd}")
    ag = make_agents_netdepth(algo, device, cfg, int(ck["state_dim"]), hd)
    loaded = []
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad():
                ag[k].copy_(v.to(ag[k].device))
            loaded.append(k)
        elif k in ag and isinstance(ag[k], torch.nn.Module):
            ag[k].load_state_dict(v)
            loaded.append(k)
    req = EXPECTED_POLICY[algo]
    if not req.issubset(set(loaded)):
        raise ValueError(f"missing policy keys for {algo}: {req - set(loaded)}")
    for v in ag.values():
        if isinstance(v, torch.nn.Module):
            v.eval()
            for p in v.parameters():
                p.requires_grad_(False)
    if "log_alpha" in ag:
        ag["log_alpha"].requires_grad_(False)
    return ag


def param_checksum(ag):
    h = hashlib.sha256()
    items = []
    for k in sorted(ag.keys()):
        v = ag[k]
        if isinstance(v, torch.nn.Module):
            sd = v.state_dict()
            for name in sorted(sd.keys()):
                t = sd[name].detach().cpu().contiguous()
                items.append((f"{k}.{name}", t))
        elif isinstance(v, torch.Tensor):
            items.append((k, v.detach().cpu().contiguous()))
    for name, t in items:
        h.update(name.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest(), len(items)


def eval_one_task(env, env_cfg, reward, ctx, ag, algo, device, task, rng, q_sr, q_f1):
    return cew.eval_one_task_drl(env, env_cfg, reward, ctx, ag, algo, "K11-A", device,
                                 task, rng, q_sr, q_f1)


def row_history_checks(rows, tasks, split, algo, ep, sha):
    hist = deque(maxlen=HIST_WINDOW)
    for i, r in enumerate(rows):
        t = tasks[i] if i < len(tasks) else None
        if t is not None:
            if int(r.get("order_idx", -1)) != i:
                raise ValueError(f"journal row {i} order_idx mismatch")
            if str(r.get("task_id")) != str(t["episode_id"]) or int(r.get("task_index", -1)) != int(t["index"]):
                raise ValueError(f"journal row {i} task identity mismatch")
        if r.get("strategy_key") != algo and r.get("algorithm") != algo:
            raise ValueError(f"journal row {i} algorithm mismatch")
        if ep is not None and int(r.get("checkpoint_episode", -1)) != int(ep):
            raise ValueError(f"journal row {i} episode mismatch")
        if sha is not None and r.get("checkpoint_sha256") != sha:
            raise ValueError(f"journal row {i} checkpoint sha mismatch")
        exp_before = float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_before", exp_before)) - exp_before) > 1e-9:
            raise ValueError(f"journal row {i} history_sr_before mismatch")
        hist.append(1 if bool(r.get("success")) else 0)
        exp_after = float(sr_estimate(hist)[0])
        if abs(float(r.get("history_sr_after", exp_after)) - exp_after) > 1e-9:
            raise ValueError(f"journal row {i} history_sr_after mismatch")
    return hist


def load_journal(path):
    p = Path(path)
    if not p.exists():
        return [], False
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = []
    truncated_tail = False
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            rows.append(json.loads(ln))
        except Exception:
            truncated_tail = True
            break
    if truncated_tail:
        bak = p.with_name(p.name + f".partial_bak.{bl.now_bjt_compact()}")
        p.replace(bak)
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows, truncated_tail


def archive_invalid(out, reason):
    bak = out / f"invalid_backup_{bl.now_bjt_compact()}"
    bak.mkdir(parents=True, exist_ok=True)
    for fn in ("journal.jsonl", "DONE", "complete.json", "state.json"):
        p = out / fn
        if p.exists():
            p.replace(bak / fn)
    (out / "invalid_reason.txt").write_text(reason + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev300", "val_seen"], required=True)
    ap.add_argument("--algorithm", choices=ALGOS, required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tasks", type=int, default=0)
    args = ap.parse_args()
    algo = args.algorithm
    ep = int(args.episode)
    split = args.split
    ck_path = Path(args.checkpoint)
    if not ck_path.exists():
        raise SystemExit(f"checkpoint missing: {ck_path}")
    ck_sha = bl.sha256_file(ck_path)
    if ck_sha != args.checkpoint_sha256:
        raise SystemExit(f"checkpoint SHA mismatch: {ck_sha} != {args.checkpoint_sha256}")
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "4")))
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tasks, mpath, msha, ids_sha = load_tasks_checked(split)
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lockf = open(out / "worker.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ANOTHER WORKER HOLDS LOCK {out}", flush=True)
        return 3
    jp = out / "journal.jsonl"; done_p = out / "DONE"; comp_p = out / "complete.json"
    rows, _ = load_journal(jp)
    if done_p.exists() and not args.max_tasks:
        try:
            if len(rows) == len(tasks):
                aud0 = cc.audit_rows(rows, tasks, split, checkpoint_episode=ep, checkpoint_sha256=ck_sha)
                if aud0["audit_pass"]:
                    print(f"ALREADY_DONE {split}:{algo}:ep{ep} n={len(rows)}", flush=True)
                    return 0
            archive_invalid(out, "existing DONE journal failed audit")
            rows = []
        except Exception as e:
            archive_invalid(out, f"existing DONE journal unreadable: {type(e).__name__}: {e}")
            rows = []
    else:
        try:
            if len(rows) > len(tasks):
                raise RuntimeError(f"journal rows {len(rows)} > tasks {len(tasks)}")
            hist = row_history_checks(rows, tasks, split, algo, ep, ck_sha)
        except Exception as e:
            archive_invalid(out, f"resume validation failed: {type(e).__name__}: {e}")
            rows = []
    start = len(rows)
    hist = deque(maxlen=HIST_WINDOW)
    for r in rows[:start]:
        hist.append(1 if bool(r.get("success")) else 0)
    meta = {
        "job_id": f"b128cl:{split}:{algo}:ep{ep}",
        "experiment": EXP_NAME,
        "source_training_experiment": "K11-A-Batch128-Ablation",
        "algorithm": algo, "strategy_key": algo, "strategy_name": LABELS[algo],
        "split": split, "checkpoint_episode": ep, "checkpoint_path": str(ck_path),
        "checkpoint_sha256": ck_sha, "device": args.device, "seed": args.seed,
        "n_tasks_expected": len(tasks), "manifest_path": str(mpath),
        "manifest_sha256": msha, "task_ids_sha256": ids_sha,
        "max_tasks_smoke": args.max_tasks or None,
        "deterministic_eval": (bl.CONFIG.get("eval_protocol",{}).get("deterministic_actions",{}) or {}).get(algo),
        "reward": {"config_name": "K10-A", "formula": "G_i=0.1*S_i+0.9*(1-L_i/400)",
                   "alpha": 0.1, "beta": 0.9, "lambda_hist": 0.0, "d_ref_ms": 400.0, "gamma": 1.0,
                   "implementation": "k10_common.K10Reward / ref_k10a (unchanged)"},
        "quality": {"state_last5": "frozen K7-D-SR expert closed-loop SR prior Q_SR", "prior_path": None, "prior_sha256": None},
        "env_config": bl.CONFIG.get("training_data",{}).get("env_config"),
        "env_config_sha256": None,
        "continuous_per_checkpoint": True, "sharding": False,
        "online_learning": False, "predictor_updates": False, "replay_updates": False,
        "started_or_resumed_at": now_bjt(),
    }
    rmp = out / "run_meta.json"
    if not rmp.exists():
        bl.write_json_atomic(rmp, meta)
    else:
        old = json.loads(rmp.read_text())
        for k in ("split", "algorithm", "checkpoint_episode", "checkpoint_sha256", "n_tasks_expected"):
            if str(old.get(k)) != str(meta.get(k)):
                raise SystemExit(f"run_meta mismatch {k}: {old.get(k)} vs {meta.get(k)}")
    t0 = time.time()
    # Load frozen env/pool and NetDepth checkpoint; strict validation.
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    # predictor SHA validated after env/ctx created; first build ctx pass None check.
    pool, env_cfg, env, ctx = cew.make_env("K11-A", args.device)
    ck_info = validate_checkpoint(ck, algo, ep, ctx, ck_path)
    # confirm original network parameter count
    param_count = int(sum(v.numel() for v in ck["policy"].values()
                          if isinstance(v, torch.Tensor))) + sum(
        int(t.numel()) for v in ck["policy"].values() if isinstance(v, dict) for t in v.values() if hasattr(t, "numel"))
    ag = build_agent(algo, ck, args.device)
    del ck
    torch.cuda.empty_cache()
    param_sha_start, param_n_tensors = param_checksum(ag)
    meta["checkpoint_validation"] = ck_info
    meta["checkpoint_param_count"] = param_count
    meta["model_param_sha256_at_start"] = param_sha_start
    meta["model_param_checksum_scope"] = "eval-mode policy/target parameters and log_alpha (not optimizer state), hashed before task loop"
    bl.write_json_atomic(rmp, meta)
    qtab = cc.__dict__.get("_quality_tables_cache")
    # Load frozen quality tables exactly as historical evaluator.
    import k11_common as k11c  # noqa: E402
    qtab2 = k11c.load_expert_quality_tables()
    q_sr = np.asarray(qtab2["q_sr"], np.float32)
    q_f1 = np.asarray(qtab2["q_f1"], np.float32)
    reward = cc.make_reward()
    reward.hist.clear()
    reward.hist.extend(list(hist))
    if start == len(tasks) and not args.max_tasks:
        aud = cc.audit_rows(rows, tasks, split, checkpoint_episode=ep, checkpoint_sha256=ck_sha)
        if not aud["audit_pass"]:
            archive_invalid(out, f"complete journal audit failed: {aud['errors'][:3]}")
            raise SystemExit("complete journal audit failed")
        met = cc.compute_extended_metrics(rows)
        comp = {"job_id": meta["job_id"], "experiment": EXP_NAME,
                "algorithm": algo, "strategy_key": algo, "strategy_name": LABELS[algo],
                "split": split, "checkpoint_episode": ep, "checkpoint_path": str(ck_path),
                "checkpoint_sha256": ck_sha, "checkpoint_validation": ck_info,
                "checkpoint_param_count": param_count,
                "model_param_sha256_at_start": param_sha_start,
                "model_param_sha256_at_end": param_sha_start,
                "model_params_unchanged": True, "n_rows": len(rows),
                "audit_pass": True, "metrics": met,
                "max_actual_formula_error": aud["max_actual_formula_error"],
                "max_sum_step_reward_error": aud["max_sum_step_reward_error"],
                "max_history_before_error": aud["max_history_before_error"],
                "max_history_after_error": aud["max_history_after_error"],
                "finished_at": now_bjt(), "elapsed_sec": 0.0}
        bl.write_json_atomic(comp_p, comp); done_p.write_text("ok\n")
        print(f"ALREADY_COMPLETE {meta['job_id']} n={len(rows)}", flush=True)
        return 0
    print(f"EVAL_START {meta['job_id']} start={start}/{len(tasks)} device={args.device} "
          f"ckpt_sha={ck_sha[:16]} params={param_count}", flush=True)
    n_new = 0
    with open(jp, "a", encoding="utf-8") as jf:
        for oi in range(start, len(tasks)):
            task = tasks[oi]
            res = eval_one_task(env, env_cfg, reward, ctx, ag, algo, args.device, task, rng, q_sr, q_f1)
            S = bool(res["success"])
            T = int(res.get("valid_mec_service_count", 0) or 0)
            D = float(res.get("cumulative_e2e_ms", 0.0) or 0.0)
            L = (D / T) if T > 0 else None
            R = float(res.get("actual_episode_reward", 0.0) or 0.0)
            term = str(res.get("termination_reason") or res.get("terminal_reason") or ("success" if S else "unknown"))
            row = {
                "split": split, "kind": "drl",
                "experiment": EXP_NAME,
                "source_training_experiment": "K11-A-Batch128-Ablation",
                "baseline_completion_experiment": EXP_NAME,
                "algorithm": algo, "algorithm_key": algo, "strategy_key": algo,
                "strategy": LABELS[algo], "strategy_name": LABELS[algo],
                "model_name": f"{LABELS[algo]}-C1" if split == "val_seen" else f"{LABELS[algo]}-ep{ep}",
                "checkpoint_episode": ep, "checkpoint_path": str(ck_path),
                "checkpoint_sha256": ck_sha,
                "task_index": int(task["index"]), "task_id": task["episode_id"],
                "order_idx": int(oi), "task_order": int(oi),
                "map": task["map"], "map_id": task["map"],
                **res,
                "reward": R, "cumulative_latency_ms": D, "valid_service_count": int(T),
                "failure_reason": "" if S else term,
                "mec_selection_counts": res.get("selected_mec_counts"),
                "expert_selection_counts": res.get("expert_selection_counts", res.get("selected_expert_counts")),
                "reward_success_component": (0.1 if S else 0.0),
                "reward_latency_component": (0.9 * (1.0 - L / 400.0) if T > 0 and L is not None else 0.0),
                "eval_deterministic": True, "exploration_off": True,
                "result_source": "k11a_b128_closed_loop_new_20261229",
                "timestamp": time.time(),
            }
            if abs((row["reward_success_component"] + row["reward_latency_component"]) - R) > 1e-9:
                raise RuntimeError(f"component sum mismatch task {row['task_id']}: {R}")
            jf.write(json.dumps(row, ensure_ascii=False) + "\n")
            jf.flush(); os.fsync(jf.fileno())
            rows.append(row); n_new += 1
            state_obj = {
                "job_id": meta["job_id"], "split": split, "algorithm": algo,
                "checkpoint_episode": ep, "checkpoint_sha256": ck_sha,
                "completed_tasks": len(rows), "n_tasks_expected": len(tasks),
                "last_completed_task_id": task["episode_id"],
                "history_sr_next_raw": float(sr_estimate(reward.hist)[0]),
                "history_len": int(len(reward.hist)),
                "history_sr_window": [int(x) for x in reward.hist],
                "task_order_manifest_sha256": msha, "task_ids_sha256": ids_sha,
                "done": len(rows) == len(tasks), "updated_at": now_bjt(),
            }
            bl.write_json_atomic(out / "state.json", state_obj)
            if n_new % 10 == 0 or oi + 1 == len(tasks):
                elapsed = time.time() - t0
                rate = n_new / max(elapsed, 1e-9)
                eta = (len(tasks) - oi - 1) / max(rate, 1e-9)
                print(f"[{split}/{LABELS[algo]}/ep{ep}] {oi+1}/{len(tasks)} "
                      f"rate={rate*60:.2f}/min eta={eta/60:.1f}min last={task['episode_id']}", flush=True)
    aud = cc.audit_rows(rows, tasks, split, checkpoint_episode=ep, checkpoint_sha256=ck_sha)
    if not aud["audit_pass"]:
        raise SystemExit(f"final journal audit FAILED: {aud['errors'][:10]}")
    param_sha_end, param_n_tensors_end = param_checksum(ag)
    if param_sha_end != param_sha_start or param_n_tensors_end != param_n_tensors:
        raise SystemExit("model parameters changed during evaluation")
    met = cc.compute_extended_metrics(rows)
    comp = {"job_id": meta["job_id"], "experiment": EXP_NAME,
            "source_training_experiment": meta.get("source_training_experiment"),
            "algorithm": algo, "strategy_key": algo, "strategy_name": LABELS[algo],
            "split": split, "checkpoint_episode": ep, "checkpoint_path": str(ck_path),
            "checkpoint_sha256": ck_sha, "checkpoint_validation": ck_info,
            "checkpoint_param_count": param_count,
            "model_param_sha256_at_start": param_sha_start,
            "model_param_sha256_at_end": param_sha_end,
            "model_params_unchanged": True, "n_rows": len(rows),
            "audit_pass": True, "metrics": met,
            "max_actual_formula_error": aud["max_actual_formula_error"],
            "max_sum_step_reward_error": aud["max_sum_step_reward_error"],
            "max_history_before_error": aud["max_history_before_error"],
            "max_history_after_error": aud["max_history_after_error"],
            "finished_at": now_bjt(), "elapsed_sec": time.time() - t0}
    bl.write_json_atomic(comp_p, comp)
    done_p.write_text("ok\n")
    print(f"DONE_EVAL {meta['job_id']} n={len(rows)} metrics={json.dumps({k: met.get(k) for k in ('avg_reward','sr','success_avg_single_step_latency_ms','swse','lcsr_120')})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
