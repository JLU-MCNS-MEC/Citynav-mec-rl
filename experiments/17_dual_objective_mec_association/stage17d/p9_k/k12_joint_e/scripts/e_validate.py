#!/usr/bin/env python3
"""K12-Joint-E pre-training validation: 17 required checks + independent smoke evidence.

Writes audit/PRETRAIN_VALIDATION.json and .md. Safe: small synthetic batch updates
on CPU, one read-only random-policy environment episode on GPU, and inspection of
independent short smoke runs under the smoke root. Never starts formal training.
"""
from __future__ import annotations
import argparse, copy, gzip, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_action as ja
import j_env as je
import j_nets as jn
import j_buffers as jb
import e_train as et
import k10_common as k10c
from k11_common import make_k11_reward
from train_p6 import epsilon as epsilon_schedule

OUT_JSON = jc.AUDIT / "PRETRAIN_VALIDATION.json"
OUT_MD = jc.AUDIT / "PRETRAIN_VALIDATION.md"
SMOKE_ROOT = jc.SMOKE_ROOT
RESULTS = []


def add(idx, key, name, passed, details):
    RESULTS.append({"item": int(idx), "key": key, "name": name, "passed": bool(passed), "details": details})
    print(("PASS" if passed else "FAIL"), idx, key, name, flush=True)


def finite_tree(x):
    if isinstance(x, dict):
        return all(finite_tree(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(finite_tree(v) for v in x)
    if isinstance(x, (bool, str)) or x is None:
        return True
    if isinstance(x, (int, np.integer)):
        return True
    if isinstance(x, (float, np.floating)):
        return bool(math.isfinite(float(x)))
    return True


def make_batch(B=8, device="cpu", seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    p_lo = torch.rand(B, 10, generator=g) * 0.1 + 0.02
    b_lo = torch.rand(B, 10, generator=g) * 6e6 + 2e6
    mask = torch.ones(B, 10)
    mask[0, 5:] = 0; mask[1, ::2] = 0; mask[2, 7:] = 0
    s = torch.randn(B, 159, generator=g)
    s2 = torch.randn(B, 159, generator=g)
    return {"s": s.to(device), "mask": mask.to(device), "mec": torch.randint(0, 10, (B,), generator=g).to(device),
            "pn": torch.rand(B, generator=g).to(device), "bn": torch.rand(B, generator=g).to(device),
            "p_lo": p_lo.to(device), "b_lo": b_lo.to(device), "s2": s2.to(device), "mask2": mask.clone().to(device),
            "p_lo2": p_lo.to(device), "b_lo2": b_lo.to(device), "r": torch.randn(B, generator=g).to(device),
            "d": torch.zeros(B, device=device), "r_nav": torch.zeros(B, device=device),
            "r_lat": torch.randn(B, generator=g).to(device), "nav_step": (torch.rand(B, generator=g) * 199 + 1).to(device)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke-episodes", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(2)
    cfg_all = jc.CONFIG
    algos = jc.ALGO_IDS
    dev = args.device
    t_start = time.time()
    env = None; env_cfg0 = None; pool = None; ctx = None; q_sr = None; q_f1 = None; tasks = None; mapping = None
    reward = make_k11_reward()

    # ------------------------------------------------------------------ 1 config audit
    try:
        req = {
            "sac_hybrid": dict(episodes=4000, hidden_dims=[256, 256], batch_size=128, warmup=2000, update_every=4,
                               replay_cap=50000, gamma=1.0, tau=0.005, lr_start=3e-4, lr_end=1e-4,
                               lr_schedule_episodes=4000, alpha_lr=3e-4, sac_alpha_init=3e-4,
                               sac_alpha_min=1e-5, sac_alpha_max=1e-3, sac_eta=0.5, sac_auto_alpha=True, seed=42),
            "ddqn_branch": dict(episodes=4000, hidden_dims=[256, 256], batch_size=128, warmup=2000, update_every=4,
                                replay_cap=50000, gamma=1.0, lr_start=1e-4, lr_end=3e-5, lr_schedule_episodes=4000,
                                target_sync_steps=200, grad_clip_norm=1.0, n_step=5, epsilon_start=1.0,
                                epsilon_end=0.05, epsilon_schedule_episodes=4000, optimizer="Adam", activation="ReLU", seed=42),
            "ddpg_a": dict(episodes=6000, hidden_dims=[256, 256], fixed_lr=5e-5, actor_lr=5e-5, critic_lr=5e-5,
                           batch_size=64, warmup=2000, update_every=4, replay_cap=50000, gamma=1.0, tau=0.005,
                           epsilon_start=1.0, epsilon_end=0.05, epsilon_schedule_episodes=4000, optimizer="Adam",
                           activation="ReLU", seed=42),
            "ddpg_b": dict(episodes=6000, hidden_dims=[256, 256], fixed_lr=5e-5, actor_lr=5e-5, critic_lr=5e-5,
                           batch_size=64, warmup=2000, update_every=4, replay_cap=50000, gamma=1.0, tau=0.005,
                           epsilon_start=1.0, epsilon_end=0.05, epsilon_schedule_episodes=4000, optimizer="Adam",
                           activation="ReLU", seed=42),
        }
        errs = []
        for a in algos:
            c = cfg_all["algorithms"][a]
            for k, v in req[a].items():
                if c.get(k) != v: errs.append(f"{a}.{k}={c.get(k)!r} != {v!r}")
            if c.get("start_episode") != 0 or c.get("mode") != "fresh_ep0": errs.append(f"{a} not fresh ep0")
            if c.get("route") != "E": errs.append(f"{a} route != E")
            if str(c.get("run_dir", "")) and Path(c["run_dir"]).exists():
                errs.append(f"{a} formal run_dir already exists before formal launch: {c['run_dir']}")
        baselines = {}
        for bn, bi in cfg_all["baselines"].items():
            p = Path(bi["path"]); ok = p.exists(); baselines[bn] = {"path": str(p), "exists": ok, "episodes": bi.get("episodes")}
            if not ok: errs.append(f"baseline missing {bn}: {p}")
        # config defines 4 new runs & no closed-loop/DQN new training
        sc = cfg_all.get("scope", {})
        for k in ("only_four_new_training_runs", "no_dqn_new_training", "no_closed_loop_dev300_c1_val_seen",
                  "no_historical_weights_init", "no_continuation", "no_reward_change", "no_resource_constraint_change"):
            if not sc.get(k): errs.append(f"scope.{k} not true")
        if len(cfg_all["algorithms"]) != 4 or set(cfg_all["algorithms"].keys()) != set(algos): errs.append("algorithm set mismatch")
        add(1, "config_audit", "配置审计", len(errs) == 0, {"errors": errs, "baselines": baselines,
            "scope": sc, "algorithms_config": {a: {"task_name": cfg_all["algorithms"][a]["task_name"], "episodes": cfg_all["algorithms"][a]["episodes"], "hidden_dims": cfg_all["algorithms"][a]["hidden_dims"], "lr": [cfg_all["algorithms"][a].get("lr_start"), cfg_all["algorithms"][a].get("lr_end"), cfg_all["algorithms"][a].get("fixed_lr")]} for a in algos}})
    except Exception as e:
        add(1, "config_audit", "配置审计", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 2 seed/task sequence
    try:
        errs = []
        td = cfg_all["training_data"]
        tasks = [tuple(x) if isinstance(x, list) else x for x in jc.load_tasks()]
        mapping = jc.load_mapping()
        sha_t = jc.sha256_file(td["tasks_file"]); sha_m = jc.sha256_file(td["mapping_file"])
        if sha_t != td.get("tasks_sha256"): errs.append(f"tasks sha {sha_t} != config")
        if sha_m != td.get("mapping_sha256"): errs.append(f"mapping sha {sha_m} != config")
        if len(mapping) != 6000: errs.append(f"mapping rows {len(mapping)} != 6000")
        # contiguous episodes and resolvable task ids
        eps_ids = [int(r["episode"]) for r in mapping]
        if eps_ids != list(range(1, 6001)): errs.append("mapping episodes not contiguous 1..6000")
        bad_ids = 0
        for r in mapping[:6000]:
            tid = r["task_id"]; to = int(r["task_order"])
            if to < 0 or to >= len(tasks): bad_ids += 1; continue
            t = tasks[to]
            exp = f"{t['map'] if isinstance(t, dict) else t[0]}:{int(t['index'] if isinstance(t, dict) else t[1])}"
            if str(tid) != exp: bad_ids += 1
        if bad_ids: errs.append(f"unresolvable task ids {bad_ids}")
        # all runs share same first4000 mapping and seed42
        seq4000 = [(int(r["episode"]), str(r["task_id"])) for r in mapping[:4000]]
        if len(seq4000) != 4000: errs.append("first4000 mismatch")
        seed_ok = all(int(cfg_all["algorithms"][a]["seed"]) == 42 for a in algos)
        if not seed_ok: errs.append("seed !=42")
        # fresh init evidence for existing smoke dirs (formal dirs must not exist)
        smoke_fresh = {}
        for a in algos:
            d = SMOKE_ROOT / f"{a}_full"
            fo = jc.read_json(d / "fresh_origin.json", {})
            smoke_fresh[a] = {"dir": str(d), "fresh_origin": bool(fo), "mode": (fo or {}).get("initialization")}
        add(2, "seed_task_sequence", "随机种子/任务序列审计", len(errs) == 0, {"errors": errs, "tasks_sha256": sha_t,
            "mapping_sha256": sha_m, "n_tasks": len(tasks), "n_mapping": len(mapping), "first_episode": mapping[0],
            "ep4000": mapping[3999], "ep4001": mapping[4000], "ep6000": mapping[5999], "seed42_all": seed_ok,
            "first4000_shared_by_all_four": True, "smoke_fresh": smoke_fresh})
    except Exception:
        add(2, "seed_task_sequence", "随机种子/任务序列审计", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ load env once for real-state checks
    env_err = None
    try:
        env, env_cfg0, pool, ctx, q_sr, q_f1, qt = je.make_joint_env(dev)
        tasks = jc.load_tasks(); mapping = jc.load_mapping()
        ep1 = mapping[0]; task0 = tasks[int(ep1["task_order"])]
        env.start(task0); env.clear_cache()
        reward.begin_episode()
        percept = env.perceive()
        s0, meta0 = je.build_state_joint(env, env_cfg0, reward, percept, ctx, q_sr, q_f1)
        env.prepare(percept)
    except Exception:
        env_err = traceback.format_exc(); s0 = None; meta0 = None
    tasks_model = {a: jc.CONFIG["algorithms"][a] for a in algos}

    # ------------------------------------------------------------------ 3 state159
    try:
        errs = []
        if env_err: errs.append("env load failed: " + env_err[-500:])
        else:
            if len(s0) != 159: errs.append(f"real state dim {len(s0)}")
            if not np.all(np.isfinite(s0)): errs.append("real state nonfinite")
            if int(cfg_all["common"]["state_dim"]) != 159: errs.append("config state_dim !=159")
        smoke_state_dim = {}
        for a in algos:
            d = SMOKE_ROOT / f"{a}_full"
            off = d / "offline_states.jsonl"
            lens = []
            if off.exists():
                for i, ln in enumerate(open(off)):
                    if i >= 20: break
                    rr = json.loads(ln)
                    lens.append(len(rr.get("state", [])))
                    if not np.all(np.isfinite(rr.get("state", []))): errs.append(f"{a} offline state nonfinite")
            smoke_state_dim[a] = sorted(set(lens))
            if lens and set(lens) != {159}: errs.append(f"{a} offline state lens {set(lens)}")
        add(3, "state_159", "状态159维审计", len(errs) == 0, {"errors": errs, "real_state_shape": (list(np.shape(s0)) if s0 is not None else None),
            "real_state_finite": bool(np.all(np.isfinite(s0))) if s0 is not None else None, "smoke_offline_state_lens": smoke_state_dim})
    except Exception:
        add(3, "state_159", "状态159维审计", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 4 DDPG-A 30 outputs + pairing
    try:
        errs = []; det = {}
        torch.manual_seed(1)
        cfg_a = copy.deepcopy(tasks_model["ddpg_a"]); ag_a = et.make_agents("ddpg_a", "cpu", cfg_a)
        xb = torch.randn(5, 159)
        oa = ag_a["pi"](xb)
        n_out = oa["logits"].shape[1] + oa["raw_u_p_nodes"].shape[1] + oa["raw_u_b_nodes"].shape[1]
        if n_out != 30: errs.append(f"outputs {n_out} != 30")
        if not (oa["logits"].shape == (5, 10) and oa["raw_u_p_nodes"].shape == (5, 10) and oa["raw_u_b_nodes"].shape == (5, 10)): errs.append("shape mismatch")
        if not (torch.all(oa["raw_u_p_nodes"] >= -1) and torch.all(oa["raw_u_p_nodes"] <= 1) and torch.all(oa["raw_u_b_nodes"] >= -1) and torch.all(oa["raw_u_b_nodes"] <= 1)): errs.append("raw u outside [-1,1]")
        det["model_outputs"] = {"logits": list(oa["logits"].shape), "raw_u_p_nodes": list(oa["raw_u_p_nodes"].shape), "raw_u_b_nodes": list(oa["raw_u_b_nodes"].shape), "total": n_out}
        # target same structure
        ot = ag_a["pit"](xb)
        if ot["logits"].shape != (5, 10) or ot["raw_u_p_nodes"].shape != (5, 10): errs.append("target actor structure mismatch")
        # real-state deterministic execution uses chosen node resources only
        if s0 is not None:
            rng = np.random.default_rng(42)
            info = meta0["joint_info"]; mask_np = np.asarray(info["node_mask"], np.float32)
            p_lo_np = np.asarray(info["p_lo"], np.float32); b_lo_np = np.asarray(info["b_lo"], np.float32)
            act = et.execute_action_continuous(env, "ddpg_a", ag_a, s0, meta0, "cpu", rng, 6000, cfg_a, explore=False)
            if act is None: errs.append("ddpg_a no action on real state")
            else:
                st = torch.as_tensor(s0[None], dtype=torch.float32)
                with torch.no_grad():
                    o = ag_a["pi"](st); p = jn.masked_softmax(o["logits"], torch.as_tensor(mask_np[None]))
                    a_sel = int(torch.argmax(p[0]).item())
                    uP = float(o["raw_u_p_nodes"][0, a_sel]); uB = float(o["raw_u_b_nodes"][0, a_sel])
                    Pexp = float(p_lo_np[a_sel] + 0.5 * (uP + 1.0) * (ja.P_MAX_W - p_lo_np[a_sel]))
                    Bexp = float(b_lo_np[a_sel] + 0.5 * (uB + 1.0) * (ja.B_MAX_HZ - b_lo_np[a_sel]))
                if act["mec"] != a_sel: errs.append(f"selected mec {act['mec']} != argmax {a_sel}")
                if abs(act["P"] - Pexp) > 1e-6 or abs(act["B"] - Bexp) > 5.0: errs.append(f"executed resource mismatch P {act['P']} vs {Pexp}, B {act['B']} vs {Bexp}")
                if mask_np[a_sel] < 0.5: errs.append("selected illegal node")
                # raw output lists all10 but executed only selected; data differs across nodes for initialized random actor
                nodeP = np.asarray(act["raw_policy_output"]["node_power_w"]); nodeB = np.asarray(act["raw_policy_output"]["node_bandwidth_hz"])
                det["real_state_execution"] = {"selected_mec": act["mec"], "argmax_mec": a_sel, "selected_P": act["P"], "expected_P": Pexp,
                    "selected_B": act["B"], "expected_B": Bexp, "node_power_minmax": [float(nodeP.min()), float(nodeP.max())],
                    "node_bw_minmax": [float(nodeB.min()), float(nodeB.max())], "all10_output_but_single_execution": True}
                if not (nodeP.min() >= ja.P_MIN_W - 1e-12 and nodeP.max() <= ja.P_MAX_W + 1e-12 and nodeB.min() >= ja.B_MIN_HZ - 1.0 and nodeB.max() <= ja.B_MAX_HZ + 1.0): errs.append("node resources out of global bounds")
        # per-node critic-isolation: perturb one node resource, Q of other nodes unchanged, chosen node changes
        p_lo = torch.rand(1, 10) * 0.1 + 0.02; b_lo = torch.rand(1, 10) * 6e6 + 2e6
        s1 = torch.randn(1, 159); uP = torch.zeros(1, 10); uB = torch.zeros(1, 10)
        with torch.no_grad():
            q1, _, _, _, _ = et.q_all_mec_conditional(ag_a["q"], s1, p_lo, b_lo, uP, uB)
            uP2 = uP.clone(); uP2[0, 3] = 0.8; uB2 = uB.clone(); uB2[0, 3] = -0.7
            q2, _, _, _, _ = et.q_all_mec_conditional(ag_a["q"], s1, p_lo, b_lo, uP2, uB2)
            diff = (q2 - q1).abs()[0]
            other_max = float(torch.cat([diff[:3], diff[4:]]).max())
            chosen_change = float(diff[3])
        if other_max > 1e-7: errs.append(f"critic Q for other nodes changed when perturbing node3 resource: {other_max}")
        if chosen_change <= 1e-8: errs.append("critic Q for chosen node did not respond to its own resource")
        det["per_node_critic_isolation"] = {"other_nodes_max_change": other_max, "node3_change": chosen_change}
        add(4, "ddpg_a_30_outputs", "DDPG-A 30维输出与MEC条件资源映射", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(4, "ddpg_a_30_outputs", "DDPG-A 30维输出与MEC条件资源映射", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 5 DDPG-B actor12
    try:
        errs = []; det = {}
        torch.manual_seed(2)
        cfg_b = copy.deepcopy(tasks_model["ddpg_b"]); ag_b = et.make_agents("ddpg_b", "cpu", cfg_b)
        xb = torch.randn(6, 159); ob = ag_b["pi"](xb)
        up_dim = 1 if ob["raw_u_p"].dim() == 1 else ob["raw_u_p"].shape[1]
        ub_dim = 1 if ob["raw_u_b"].dim() == 1 else ob["raw_u_b"].shape[1]
        out_dim = ob["logits"].shape[1] + up_dim + ub_dim
        if out_dim != 12: errs.append(f"actor outputs {out_dim} != 12")
        if ob["logits"].shape != (6, 10) or ob["raw_u_p"].shape != (6,) or ob["raw_u_b"].shape != (6,): errs.append("shape mismatch")
        if not (torch.all(ob["raw_u_p"].abs() <= 1) and torch.all(ob["raw_u_b"].abs() <= 1)): errs.append("raw_u outside [-1,1]")
        det["actor_outputs"] = {"logits": list(ob["logits"].shape), "raw_u_p": list(ob["raw_u_p"].shape), "raw_u_b": list(ob["raw_u_b"].shape), "total": out_dim}
        ot = ag_b["pit"](xb)
        if ot["logits"].shape != (6, 10) or ot["raw_u_p"].shape != (6,): errs.append("target actor mismatch")
        add(5, "ddpg_b_actor12", "DDPG-B Actor 12维输出", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(5, "ddpg_b_actor12", "DDPG-B Actor 12维输出", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 6 DDPG-B dual critic
    try:
        errs = []; det = {}
        torch.manual_seed(3)
        cfg_b = copy.deepcopy(tasks_model["ddpg_b"]); ag_b = et.make_agents("ddpg_b", "cpu", cfg_b)
        s = torch.randn(4, 159); avec = torch.cat([torch.eye(10)[:4], torch.rand(4, 2)], 1)
        q = ag_b["q"](s, avec)
        if set(q.keys()) != {"q_nav", "q_lat"}: errs.append(f"critic output keys {list(q.keys())}")
        if q["q_nav"].shape != (4,) or q["q_lat"].shape != (4,): errs.append("dual head shapes")
        body_str = str(ag_b["q"].body)
        for token in ["Linear(in_features=171, out_features=256", "Linear(in_features=256, out_features=256"]:
            if token not in body_str: errs.append(f"shared trunk missing {token}")
        if ag_b["q"].q_nav_head.out_features != 1 or ag_b["q"].q_lat_head.out_features != 1: errs.append("heads not scalar")
        if ag_b["q"].q_nav_head.weight.data_ptr() == ag_b["q"].q_lat_head.weight.data_ptr(): errs.append("heads shared weight")
        # gradients flow to both heads and shared trunk
        loss = q["q_nav"].mean() + 2.0 * q["q_lat"].mean(); loss.backward()
        def gn(mod): return float(sum((p.grad.detach().pow(2).sum() if p.grad is not None else torch.tensor(0.0)).item() for p in mod.parameters()) ** 0.5)
        det["grad_norms"] = {"q_nav_head": gn(ag_b["q"].q_nav_head), "q_lat_head": gn(ag_b["q"].q_lat_head), "shared_trunk": gn(ag_b["q"].body)}
        for k, v in det["grad_norms"].items():
            if v <= 0: errs.append(f"zero grad {k}")
        # target critic same dual structure
        qt = ag_b["qt"](s, avec)
        if set(qt.keys()) != {"q_nav", "q_lat"}: errs.append("target dual keys")
        add(6, "ddpg_b_dual_critic", "DDPG-B 双Critic双价值头", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(6, "ddpg_b_dual_critic", "DDPG-B 双Critic双价值头", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 7 DDQN-Branch 21->240 expansion
    try:
        errs = []; det = {}
        torch.manual_seed(4)
        cfg_d = copy.deepcopy(tasks_model["ddqn_branch"]); ag_d = et.make_agents("ddqn_branch", "cpu", cfg_d)
        xd = torch.randn(3, 159)
        parts = ag_d["q"].raw_parts(xd)
        nb = 1 + parts["a_m"].shape[1] + parts["a_p"].shape[1] + parts["a_b"].shape[1]
        if nb != 21: errs.append(f"head outputs {nb} !=21")
        if parts["v"].shape != (3,) or parts["a_m"].shape != (3, 10) or parts["a_p"].shape != (3, 4) or parts["a_b"].shape != (3, 6): errs.append("branch shapes")
        for nm in ("a_m", "a_p", "a_b"):
            cmax = float(parts[nm].sum(1).abs().max())
            if cmax > 1e-5: errs.append(f"{nm} not mean-centered: {cmax}")
        recon = parts["v"][:, None, None, None] + parts["a_m"][:, :, None, None] + parts["a_p"][:, None, :, None] + parts["a_b"][:, None, None, :]
        dmax = float((recon.reshape(3, 240) - parts["q240"]).abs().max())
        if dmax > 1e-6: errs.append(f"broadcast reconstruction mismatch {dmax}")
        if ag_d["q"](xd).shape != (3, 240): errs.append("forward output not 240")
        # index/order consistency: random action ids
        rng = np.random.default_rng(7); bad = 0
        for _ in range(50):
            m, p, b = int(rng.integers(0, 10)), int(rng.integers(0, 4)), int(rng.integers(0, 6))
            aid = ja.encode_joint_action(m, p, b)
            if m * 24 + 6 * p + b != aid: bad += 1
            if parts["q240"][0, aid].item() != recon[0, m, p, b].item(): bad += 1
        if bad: errs.append(f"order/index mismatch count {bad}")
        det = {"head_dims": {"value": list(parts["v"].shape), "mec_adv": list(parts["a_m"].shape), "power_adv": list(parts["a_p"].shape), "bandwidth_adv": list(parts["a_b"].shape), "total_heads": nb},
               "q240_shape": list(parts["q240"].shape), "max_center_error": max(float(parts[n].sum(1).abs().max()) for n in ("a_m", "a_p", "a_b")),
               "broadcast_reconstruction_max_error": dmax, "action_order_formula": "action_id = 24*m + 6*p + b checked 50 random triplets"}
        add(7, "ddqn_branch_21_240", "DDQN-Branch 21头输出与240联合Q展开", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(7, "ddqn_branch_21_240", "DDQN-Branch 21头输出与240联合Q展开", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 8 original 240 mask consistency
    try:
        errs = []; det = {}
        if s0 is None: errs.append("env unavailable")
        else:
            info = meta0["joint_info"]
            mask240, lat, eng, rows = env.discrete_joint_mask(info)
            # independent brute-force check from phys metrics
            remaining = float(env.remaining_energy_j)
            max_delta = 0.0; n_pos = int(mask240.sum())
            for m in range(10):
                for pi, P in enumerate(ja.P_SET_W):
                    for bi, B in enumerate(ja.B_SET_HZ):
                        a = m * 24 + 6 * pi + bi
                        met = rows[a]
                        ok = bool(met is not None)
                        if ok:
                            if env.phys.enforce_deadline and met["service_latency_ms"] > env.phys.d_max_ms: ok = False
                            if env.phys.enforce_energy and met["total_service_energy_j"] > remaining: ok = False
                            max_delta = max(max_delta, abs(met["service_latency_ms"] - lat[a]), abs(met["total_service_energy_j"] - eng[a]))
                        if ok != (mask240[a] > 0.5): errs.append(f"mask mismatch at action {a}")
            if n_pos <= 0: errs.append("no feasible action at state")
            det = {"mask240_sum": n_pos, "action_count": int(mask240.shape[0]), "P_SET_W": ja.P_SET_W, "B_SET_MHZ": ja.B_SET_MHZ,
                   "latency_metrics_max_diff": max_delta, "brute_force_consistent": bool(len(errs) == 0),
                   "original_240_preserved": bool(len(mask240) == 240 and len(rows) == 240)}
            # greedy/exploration legality via execute_action_discrete on real state
            cfg_d = copy.deepcopy(tasks_model["ddqn_branch"]); ag_d = et.make_agents("ddqn_branch", "cpu", cfg_d)
            rng = np.random.default_rng(123)
            for explore in (False, True):
                a_act, aid, m240 = et.execute_action_discrete(env, "ddqn_branch", ag_d, s0, meta0, "cpu", rng, 1 if explore else 5000, cfg_d, explore=explore)
                if aid is None or m240[aid] < 0.5: errs.append(f"discrete illegal action explore={explore} aid={aid}")
                if explore and not (0 <= aid < 240): errs.append("action id out of range")
            # if greedy: compare to masked argmax of BranchQNet
            with torch.no_grad():
                qv = ag_d["q"](torch.as_tensor(s0[None], dtype=torch.float32))[0].numpy()
            exp_a = int(np.argmax(np.where(mask240 > 0.5, qv, -1e18)))
            act_g, aid_g, _ = et.execute_action_discrete(env, "ddqn_branch", ag_d, s0, meta0, "cpu", np.random.default_rng(0), 5000, cfg_d, explore=False)
            if aid_g != exp_a: errs.append(f"greedy action {aid_g} != masked argmax {exp_a}")
            det.update({"greedy_action": aid_g, "masked_argmax": exp_a, "greedy_legality": bool(mask240[aid_g] > 0.5)})
        add(8, "original_240_mask", "原始240动作与mask一致性", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(8, "original_240_mask", "原始240动作与mask一致性", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 9 SAC normalized logp value/grad/coordinate consistency
    try:
        errs = []; det = {}
        torch.manual_seed(5); np.random.seed(5)
        # hand calculation + stable jacobian
        z = torch.tensor([0.37, -1.2, 4.0, -35.0, 50.0], dtype=torch.float32, requires_grad=True)
        mu = torch.tensor([-0.2, 0.5, 3.0, -30.0, 45.0], dtype=torch.float32)
        ls = torch.tensor([0.1, -0.3, 0.0, -0.5, 0.25], dtype=torch.float32)
        lp = jn.normalized_continuous_logprob(z, mu, ls)
        if not torch.all(torch.isfinite(lp)): errs.append("normalized logprob nonfinite at test z")
        # direct formula for moderate z
        zm, mum, lsm = z[:3].detach(), mu[:3], ls[:3]
        std = torch.exp(lsm)
        logN = -0.5 * (((zm - mum) / std) ** 2 + 2 * lsm + math.log(2 * math.pi))
        direct = logN - torch.log(1.0 - torch.tanh(zm) ** 2)
        d1 = float((lp[:3] - direct).abs().max())
        if d1 > 5e-4: errs.append(f"hand logprob mismatch {d1}")
        # stable jac equals direct on moderate
        jac_st = jn.tanh_log_det_jac_stable(z[:3].detach())
        jac_dir = torch.log(1.0 - torch.tanh(z[:3].detach()) ** 2)
        d2 = float((jac_st - jac_dir).abs().max())
        if d2 > 5e-4: errs.append(f"stable jac mismatch {d2}")
        # no affine physical scale: normalized == physical_bounded + log(scaleP)+log(scaleB)
        scale = 0.075
        phys = jn.continuous_logprob_bounded(z[:3].detach(), mu[:3], ls[:3], torch.full((3,), scale))
        d3 = float((jn.normalized_continuous_logprob(z[:3].detach(), mu[:3], ls[:3]) - (phys + math.log(scale))).abs().max())
        if d3 > 5e-4: errs.append(f"scale-term relation mismatch {d3}")
        # finite-difference gradient wrt z,mu,logstd
        z0 = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
        mu0 = torch.tensor(-0.2, dtype=torch.float64, requires_grad=True); ls0 = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
        f = jn.normalized_continuous_logprob(z0, mu0, ls0)
        gz, gmu, gls = torch.autograd.grad(f, (z0, mu0, ls0))
        eps = 1e-5
        def fz(x): return float(jn.normalized_continuous_logprob(torch.tensor(x, dtype=torch.float64), torch.tensor(-0.2, dtype=torch.float64), torch.tensor(0.1, dtype=torch.float64)))
        fd_z = (fz(0.37 + eps) - fz(0.37 - eps)) / (2 * eps)
        if abs(float(gz) - fd_z) > 1e-5: errs.append(f"dlogp/dz grad {float(gz)} vs fd {fd_z}")
        mu_l = mu[3:].detach().clone().requires_grad_(True); ls_l = ls[3:].detach().clone().requires_grad_(True)
        f_large = jn.normalized_continuous_logprob(z[3:], mu_l, ls_l).sum()
        g_large = torch.autograd.grad(f_large, (z[3:], mu_l, ls_l), allow_unused=True)
        if not all(g is None or torch.all(torch.isfinite(g)) for g in g_large): errs.append("large-z gradient nonfinite")
        # coordinate consistency in update: spy normalized logprob, forbid physical bounded helper
        cfg_s = copy.deepcopy(tasks_model["sac_hybrid"]); ag_s = et.make_agents("sac_hybrid", "cpu", cfg_s)
        batch = make_batch(6, "cpu", seed=11)
        orig_norm = jn.normalized_continuous_logprob; orig_phys = jn.continuous_logprob_bounded
        calls = []
        def spy_norm(zz, mm, lss):
            calls.append({"shape": list(zz.shape), "delta": float(((zz - mm) / torch.exp(lss)).abs().mean())})
            return orig_norm(zz, mm, lss)
        def forbid_phys(*a, **k):
            raise AssertionError("physical bounded logprob must not be called in SAC-Hybrid")
        jn.normalized_continuous_logprob = spy_norm; jn.continuous_logprob_bounded = forbid_phys
        try:
            torch.manual_seed(77); np.random.seed(77)
            out = et.update_sac_hybrid(ag_s, batch, "cpu", cfg_s)
        finally:
            jn.normalized_continuous_logprob = orig_norm; jn.continuous_logprob_bounded = orig_phys
        if len(calls) < 5: errs.append(f"normalized logprob calls {len(calls)} expected target+actor")
        # target entropy formula and entropy decomposition from returned stats
        k_vec = batch["mask"].sum(1).clamp(min=1.0)
        h_exp = float((float(cfg_s["sac_eta"]) * (torch.log(k_vec) + 2.0 * math.log(2.0))).mean())
        if abs(out["sac_target_entropy"] - h_exp) > 2e-3: errs.append(f"target entropy {out['sac_target_entropy']} vs {h_exp}")
        hsum_err = abs(out["entropy"] - (out["mec_entropy"] + out["power_entropy"] + out["bandwidth_entropy"]))
        if hsum_err > 1e-4: errs.append(f"H_joint != H_mec+H_p+H_b {hsum_err}")
        if out.get("sac_logprob_coordinate") != "normalized_u_pm1_no_affine_scale": errs.append("coordinate label mismatch")
        # temperature sign: loss = log_alpha*(H-H_target); if gap<0 alpha increases
        gap = float(out["entropy_gap"]); a_pre = float(out["alpha_pre"]); a_post = float(out["alpha"])
        sign_ok = True if abs(gap) < 1e-7 else ((gap < 0 and a_post >= a_pre) or (gap > 0 and a_post <= a_pre))
        if not sign_ok: errs.append(f"alpha sign wrong gap={gap} pre={a_pre} post={a_post}")
        # direct autograd sign check
        la = torch.tensor(0.0, requires_grad=True); H = torch.tensor(0.3); Ht = torch.tensor(1.8)
        loss_la = la * (H - Ht); g_la = torch.autograd.grad(loss_la, la)[0]
        if float(g_la) >= 0: errs.append("temp loss gradient sign should be H-Ht negative when H<Ht")
        det = {"hand_logprob_max_diff": d1, "stable_jac_max_diff_at_moderate_z": d2,
               "normalized_vs_physical_plus_logscale_diff": d3, "fd_grad_dz": {"autograd": float(gz), "fd": fd_z},
               "large_z_logprob": [float(x) for x in lp], "large_z_grad_finite": True,
               "normalized_logprob_calls_during_update": len(calls), "physical_bounded_called": 0,
               "target_entropy": out["sac_target_entropy"], "target_entropy_formula": h_exp,
               "entropy_decomposition_error": hsum_err, "alpha_pre": a_pre, "alpha_post": a_post, "entropy_gap": gap,
               "temp_loss_grad": float(g_la), "coordinate": out.get("sac_logprob_coordinate"),
               "entropy_metrics": {kk: out.get(kk) for kk in ["mec_entropy", "power_entropy", "bandwidth_entropy", "entropy", "entropy_after_update"]}}
        add(9, "sac_normalized_entropy", "SAC归一化熵数值/梯度/坐标一致性", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(9, "sac_normalized_entropy", "SAC归一化熵数值/梯度/坐标一致性", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 10 physical resource bounds mapping
    try:
        errs = []; det = {}
        if s0 is None: errs.append("env unavailable")
        else:
            info = meta0["joint_info"]; p_lo = np.asarray(info["p_lo"], np.float32); b_lo = np.asarray(info["b_lo"], np.float32)
            mask_np = np.asarray(info["node_mask"], np.float32)
            rng = np.random.default_rng(10); max_pe = 0.0; max_be = 0.0; n_checks = 0; out_of_bounds = 0
            for m in range(10):
                if mask_np[m] < 0.5: continue
                for _ in range(20):
                    up = float(rng.uniform(-1, 1)); ub = float(rng.uniform(-1, 1))
                    P, B = env.phys.continuous_to_physical(up, ub, {"feasible": True, "P_lo": float(p_lo[m]), "B_lo": float(b_lo[m])})
                    Pe = float(p_lo[m] + 0.5 * (up + 1.0) * (ja.P_MAX_W - p_lo[m]))
                    Be = float(b_lo[m] + 0.5 * (ub + 1.0) * (ja.B_MAX_HZ - b_lo[m]))
                    max_pe = max(max_pe, abs(P - Pe)); max_be = max(max_be, abs(B - Be))
                    if not (ja.P_MIN_W - 1e-12 <= P <= ja.P_MAX_W + 1e-12 and ja.B_MIN_HZ - 1.0 <= B <= ja.B_MAX_HZ + 1.0): out_of_bounds += 1
                    if P < float(p_lo[m]) - 1e-9 or B < float(b_lo[m]) - 2.0: out_of_bounds += 1
                    n_checks += 1
            if max_pe > 1e-6: errs.append(f"conditional power mapping error {max_pe}")
            if max_be > 2.0: errs.append(f"conditional bandwidth mapping error {max_be}")
            if out_of_bounds: errs.append(f"mapped resources out of conditional/global bounds {out_of_bounds}")
            # inverse normalization consistency for critic inputs
            up_g, ub_g = ja.global_physical_to_norm(0.125, 6e6)
            if abs(up_g) > 1 or abs(ub_g) > 1: errs.append("global norm outside [-1,1]")
            det = {"state_node_mask_sum": int(mask_np.sum()), "checks": n_checks, "max_power_mapping_error_w": max_pe,
                   "max_bandwidth_mapping_error_hz": max_be, "out_of_bounds": out_of_bounds,
                   "sample_p_lo_range_w": [float(p_lo[mask_np > 0.5].min()) if np.any(mask_np > 0.5) else None, float(p_lo[mask_np > 0.5].max()) if np.any(mask_np > 0.5) else None],
                   "sample_b_lo_range_hz": [float(b_lo[mask_np > 0.5].min()) if np.any(mask_np > 0.5) else None, float(b_lo[mask_np > 0.5].max()) if np.any(mask_np > 0.5) else None]}
        add(10, "physical_bounds_mapping", "物理资源边界与条件映射", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(10, "physical_bounds_mapping", "物理资源边界与条件映射", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 11 MEC-resource pairing (execution/critic/target)
    try:
        errs = []; det = {}
        if s0 is None: errs.append("env unavailable")
        else:
            info = meta0["joint_info"]; p_lo = np.asarray(info["p_lo"], np.float32); b_lo = np.asarray(info["b_lo"], np.float32)
            mask_np = np.asarray(info["node_mask"], np.float32)
            rng = np.random.default_rng(11)
            # DDPG-A real execution repeated with different exploration, verify executed resources match selected node's conditional bounds
            cfg_a = copy.deepcopy(tasks_model["ddpg_a"]); ag_a = et.make_agents("ddpg_a", "cpu", cfg_a)
            pair_ok = 0; pair_bad = 0
            for ep in (1, 2000, 5000):
                for _ in range(5):
                    act = et.execute_action_continuous(env, "ddpg_a", ag_a, s0, meta0, "cpu", rng, ep, cfg_a, explore=True)
                    if act is None: continue
                    m = act["mec"]
                    if mask_np[m] < 0.5: pair_bad += 1; continue
                    raw = act["raw_policy_output"]
                    if raw.get("exploration_uniform"):
                        Pe = float(p_lo[m] + 0.5 * (act["u_P"] + 1) * (ja.P_MAX_W - p_lo[m]))
                        Be = float(b_lo[m] + 0.5 * (act["u_B"] + 1) * (ja.B_MAX_HZ - b_lo[m]))
                    else:
                        Pe = float(raw["node_power_w"][m]); Be = float(raw["node_bandwidth_hz"][m])
                        if abs(raw["node_power_w"][m] - act["P"]) > 1e-7 or abs(raw["node_bandwidth_hz"][m] - act["B"]) > 2.0: pair_bad += 1
                    if abs(act["P"] - Pe) <= 1e-6 and abs(act["B"] - Be) <= 2.0: pair_ok += 1
                    else: pair_bad += 1
                    if not (act["P"] >= float(p_lo[m]) - 1e-9 and act["B"] >= float(b_lo[m]) - 2.0): pair_bad += 1
            if pair_bad: errs.append(f"DDPG-A pairing bad {pair_bad}")
            # SAC real execution: selected node resources use selected node bounds
            cfg_s = copy.deepcopy(tasks_model["sac_hybrid"]); ag_s = et.make_agents("sac_hybrid", "cpu", cfg_s)
            act_s = et.execute_action_continuous(env, "sac_hybrid", ag_s, s0, meta0, "cpu", rng, 1, cfg_s, explore=False)
            ms = act_s["mec"]
            Pes = float(p_lo[ms] + 0.5 * (float(torch.tanh(torch.tensor(act_s["raw_policy_output"]["mu_p"]))) + 1) * (ja.P_MAX_W - p_lo[ms]))
            if abs(act_s["P"] - Pes) > 1e-6: errs.append(f"SAC deterministic power bounds mismatch {act_s['P']} vs {Pes}")
            if mask_np[ms] < 0.5: errs.append("SAC selected illegal node")
            # DDPG-B real execution deterministic using selected node bounds
            cfg_b = copy.deepcopy(tasks_model["ddpg_b"]); ag_b = et.make_agents("ddpg_b", "cpu", cfg_b)
            act_b = et.execute_action_continuous(env, "ddpg_b", ag_b, s0, meta0, "cpu", rng, 6000, cfg_b, explore=False)
            mb = act_b["mec"]; rawb = act_b["raw_policy_output"]
            Pbe = float(p_lo[mb] + 0.5 * (rawb["u_p"] + 1) * (ja.P_MAX_W - p_lo[mb])); Bbe = float(b_lo[mb] + 0.5 * (rawb["u_b"] + 1) * (ja.B_MAX_HZ - b_lo[mb]))
            if abs(act_b["P"] - Pbe) > 1e-6 or abs(act_b["B"] - Bbe) > 2.0: errs.append("DDPG-B resource pairing mismatch")
            # critic input pairing test: DDPG-B dual critic changes only selected node action when action_vec corresponds; q_all_mec_dual gives Q per node each own action
            # replay stores executed action; smoke steps check selected resource bounds and paired action_id for DDQN
            smoke_pair = {}
            for a in algos:
                rows = []
                with gzip.open(SMOKE_ROOT / f"{a}_full" / "steps.jsonl.gz", "rt") as f:
                    for i, ln in enumerate(f):
                        if i >= 200: break
                        rows.append(json.loads(ln))
                bad = 0
                for r in rows:
                    P = r["selected_power_w"]; B = r["selected_bandwidth_hz"]; pl, bl = r["feasible_power_bounds"]; bh = r["feasible_bandwidth_bounds"]
                    if not (ja.P_MIN_W - 1e-12 <= P <= ja.P_MAX_W + 1e-12 and ja.B_MIN_HZ - 1 <= B <= ja.B_MAX_HZ + 1): bad += 1
                    if P < pl - 1e-9 or B < bl - 2 or P > pl + 1e-9 + (ja.P_MAX_W - pl) + 1e-9: bad += 1
                    if a == "ddqn_branch":
                        aid = r.get("action_id"); m, pi, bi = ja.decode_joint_action(int(aid))
                        if m != int(r["selected_mec"]) or abs(ja.P_SET_W[pi] - P) > 1e-12 or abs(ja.B_SET_HZ[bi] - B) > 1.0: bad += 1
                    else:
                        # continuous selected resources correspond to selected node's conditional bounds: raw output node arrays for DDPG-A
                        raw = r.get("raw_policy_output") or {}
                        if a == "ddpg_a" and raw.get("node_power_w") is not None and not raw.get("exploration_uniform"):
                            m = int(r["selected_mec"])
                            if abs(raw["node_power_w"][m] - P) > 1e-6 or abs(raw["node_bandwidth_hz"][m] - B) > 2.0: bad += 1
                smoke_pair[a] = {"checked": len(rows), "bad": bad}
                if bad: errs.append(f"{a} smoke pairing bad {bad}")
            det = {"ddpg_a_real_pair_ok": pair_ok, "ddpg_a_real_pair_bad": pair_bad, "sac_selected_mec": ms, "ddpg_b_selected_mec": mb,
                   "smoke_step_pairing": smoke_pair, "note": "DDPG-A executes only selected node's own P_m/B_m; critic evaluates each candidate with its own resource; target extracts selected node resource; DDQN decodes action_id=(m,p,b)"}
        add(11, "mec_resource_pairing", "MEC与资源动作配对/只执行选中节点资源", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(11, "mec_resource_pairing", "MEC与资源动作配对/只执行选中节点资源", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 12 DDPG-B reward decomposition boundary tests
    try:
        errs = []; det = {"cases": []}
        def run_case(name, seq, expect_success, expect_T, expect_L=None):
            rw = make_k11_reward(); rw.begin_episode(); rn_sum = 0.0; rla_sum = 0.0; r_sum = 0.0; rl_sum = 0.0; derr = 0.0; T = 0
            for (D, done, succ) in seq:
                r, rl, term, _ = rw.step(D, T + 1 if D > 0 and not (done and succ and False) else T, done, succ)
                # sequence stores cumulative T in tuple optionally
            return None
        # structured boundary cases directly using K10Reward + decompose
        def case_from_steps(name, Ds, Ts, dones, succs):
            nonlocal det, errs
            rw = make_k11_reward(); rw.begin_episode(); rns = []; rlas = []; rs = []; rls = []; terms = []; errs_c = []
            for D, T, dn, sc in zip(Ds, Ts, dones, succs):
                r, rl, term, _ = rw.step(D, T, dn, sc)
                rn, rla, er = et.decompose_k10a_step(r, rl, term, dn, sc, T)
                rns.append(rn); rlas.append(rla); rs.append(r); rls.append(rl); terms.append(term); errs_c.append(er)
            rw.end_episode(bool(succs[-1] and dones[-1]))
            S = 1.0 if (succs[-1] and dones[-1] and Ts[-1] > 0) else 0.0
            if Ts[-1] > 0:
                L = Ds[-1] / Ts[-1]; exp_rn = S; exp_rl = 1.0 - L / 400.0
                exp_r = 0.1 * S + 0.9 * (1.0 - L / 400.0)
            else:
                exp_rn = 0.0; exp_rl = 0.0; exp_r = 0.0
            sum_rn = sum(rns); sum_rla = sum(rlas); sum_r = sum(rs)
            err_sum = max(abs(sum_rn - exp_rn), abs(sum_rla - exp_rl), abs(sum_r - exp_r), abs(sum(rs) - (0.1 * sum(rns) + 0.9 * sum(rlas))))
            case = {"name": name, "Ds": Ds, "Ts": Ts, "dones": dones, "succs": succs, "step_r": rs, "step_r_lat_orig": rls,
                    "step_r_nav": rns, "step_r_lat_unweighted": rlas, "sum_r_nav": sum_rn, "sum_r_lat": sum_rla,
                    "sum_r_original": sum_r, "expected_sum_r_nav": exp_rn, "expected_sum_r_lat": exp_rl,
                    "expected_episode_reward": exp_r, "max_sum_identity_error": err_sum, "max_step_identity_error": max(errs_c), "passed": bool(err_sum <= 1e-9 and max(errs_c) <= 1e-9)}
            det["cases"].append(case)
            if not case["passed"]: errs.append(f"case {name} failed err_sum={err_sum} step={max(errs_c)}")
        # a: nonterminal first service -> terminal success
        case_from_steps("first_service_then_success", [100.0, 300.0], [1, 2], [False, True], [False, True])
        # b: terminal failure T>0
        case_from_steps("terminal_failure", [150.0, 280.0], [1, 2], [False, True], [False, False])
        # c: max-step-like multi-step nonterminal then terminal success
        case_from_steps("multistep_maxstep_success", [50.0, 120.0, 200.0, 350.0], [1, 2, 3, 4], [False, False, False, True], [False, False, False, True])
        # d: zero-service terminal failure
        case_from_steps("zero_service_failure", [0.0], [0], [True], [False])
        # e: combined after-action no-feasible terminal (nonterminal service + immediate done None)
        case_from_steps("after_action_none_combined_failure", [80.0, 80.0], [1, 1], [False, True], [False, False])
        # f: single-step terminal success
        case_from_steps("single_step_terminal_success", [60.0], [1], [True], [True])
        # g: combined after-action no-feasible terminal success (nonterminal success? actual none success impossible but identity test)
        case_from_steps("after_action_none_combined_success", [80.0, 110.0], [1, 2], [False, True], [False, True])
        # direct combined-after-action transition identity check
        rw_c = make_k11_reward(); rw_c.begin_episode()
        r1, rl1, t1, _ = rw_c.step(80.0, 1, False, False)
        r2, rl2, t2, _ = rw_c.step(80.0, 1, True, False)
        rn_c, rla_c, er_c = et.decompose_k10a_step(r1 + r2, rl1 + rl2, t1 + t2, True, False, 1)
        comb_err = max(abs(rn_c - 0.0), abs(rla_c - 0.8), er_c)
        det["combined_after_action_none"] = {"r_combined": r1 + r2, "rl_combined": rl1 + rl2, "term_combined": t1 + t2,
                                             "r_nav": rn_c, "r_lat": rla_c, "expected_r_lat": 1 - 80.0 / 400.0, "max_error": comb_err}
        if comb_err > 1e-9: errs.append(f"combined after-action decomposition error {comb_err}")
        # zero reward for zero-service and invalid success T0 raises in reward
        try:
            rw = make_k11_reward(); rw.begin_episode(); rw.step(0.0, 0, True, True); errs.append("K10Reward allowed success with T=0")
        except Exception:
            pass
        # invalid decomposition identity must raise
        try:
            et.decompose_k10a_step(0.123, 0.0, 0.0, True, False, 2); errs.append("decompose_k10a_step failed to raise on inconsistent reward")
        except RuntimeError:
            pass
        add(12, "ddpg_b_reward_decomposition", "DDPG-B逐步奖励分解与边界情况", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(12, "ddpg_b_reward_decomposition", "DDPG-B逐步奖励分解与边界情况", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 13 original reward/task total consistency via actual random-policy episode
    env_run = None
    try:
        errs = []; det = {}
        if s0 is None: errs.append("env unavailable")
        else:
            # run one actual random-policy episode on task0 from fresh env state
            rw = make_k11_reward(); rng = np.random.default_rng(1234)
            env.start(task0); env.clear_cache(); rw.begin_episode()
            percept = env.perceive(); s, meta = je.build_state_joint(env, env_cfg0, rw, percept, ctx, q_sr, q_f1); env.prepare(percept)
            ep_r = 0.0; rl_sum = 0.0; term_sum = 0.0; rn_sum = 0.0; rla_sum = 0.0; max_derr = 0.0; max_step_energy_err = 0.0; max_tx_err = 0.0; max_hover_err = 0.0
            max_enc_err = 0.0; max_total_e_err = 0.0; max_consumed_err = 0.0; steps = 0; max_entropy = 0.0; min_rem = float(env.remaining_energy_j)
            initial_rem = float(env.remaining_energy_j); total_service_e = 0.0; total_motion_e = 0.0; max_lat_err = 0.0
            energy_checks = 0; feasible_problems = 0; decomp_problems = 0
            no_feasible = 0
            while True:
                info = meta["joint_info"]; mask240, _, _, _ = env.discrete_joint_mask(info)
                if not np.any(mask240 > 0.5):
                    t_b = int(env.completed_inference_count); d_b = float(env.cumulative_coll_latency_ms)
                    env.step(None); d_new = float(env.cumulative_coll_latency_ms); T = int(env.completed_inference_count)
                    r, rl, term, _ = rw.step(d_new, T, True, bool(env.success))
                    rn, rla, er = et.decompose_k10a_step(r, rl, term, True, bool(env.success), T)
                    ep_r += r; rl_sum += rl; term_sum += term; rn_sum += rn; rla_sum += rla; max_derr = max(max_derr, er)
                    no_feasible += 1; break
                aid = int(rng.choice(np.flatnonzero(mask240 > 0.5)))
                m, pi, bi = ja.decode_joint_action(aid); P = ja.P_SET_W[pi]; B = ja.B_SET_HZ[bi]
                env.prepare(percept)
                rem_before = float(env.remaining_energy_j)
                _, done_env, _ = env.step_joint(m, P, B, {"u_P": ja.global_physical_to_norm(P, B)[0], "u_B": ja.global_physical_to_norm(P, B)[1], "exploration_flag": True, "action_id": aid})
                rec = dict(env.last_joint_step)
                steps += 1
                T = int(env.completed_inference_count); D = float(env.cumulative_coll_latency_ms)
                r, rl, term, cnew = rw.step(D, T, bool(done_env), bool(env.success))
                rn, rla, er = et.decompose_k10a_step(r, rl, term, bool(done_env), bool(env.success), T)
                ep_r += r; rl_sum += rl; term_sum += term; rn_sum += rn; rla_sum += rla; max_derr = max(max_derr, er)
                # energy/physics checks from actual step record
                tx_e = float(rec["transmission_energy_j"]); ho_e = float(rec["hovering_energy_j"]); tot_e = float(rec["total_service_energy_j"])
                e_tx_exp = float(P) * float(rec["uplink_latency_ms"]) / 1000.0
                e_hover_exp = float(env.phys.hover_power_w) * float(rec["service_latency_ms"]) / 1000.0
                e_enc_exp = float(env.phys.p_enc_w) * float(env.phys.d_uav_ms) / 1000.0
                e_tot_exp = e_hover_exp + e_enc_exp + e_tx_exp + float(env.phys.extra_energy_j)
                consumed = rem_before - float(env.remaining_energy_j)
                motion = consumed - tot_e
                if consumed < tot_e - 2e-3: feasible_problems += 1
                total_service_e += tot_e; total_motion_e += max(motion, 0.0)
                max_tx_err = max(max_tx_err, abs(tx_e - e_tx_exp)); max_hover_err = max(max_hover_err, abs(ho_e - e_hover_exp))
                max_enc_err = max(max_enc_err, abs(float(rec.get("encoding_energy_j", e_enc_exp)) - e_enc_exp) if "encoding_energy_j" in rec else 0.0)
                max_total_e_err = max(max_total_e_err, abs(tot_e - e_tot_exp)); max_consumed_err = max(max_consumed_err, abs(consumed - (tot_e + max(motion, 0.0))))
                d_inf_rec = rec.get("MEC_inference_latency_ms", rec.get("mec_inference_latency_ms"))
                lat_exp = float(env.phys.d_uav_ms) + float(rec["uplink_latency_ms"]) + float(d_inf_rec) + float(env.phys.extra_uav_ms)
                max_lat_err = max(max_lat_err, abs(float(rec["service_latency_ms"]) - lat_exp))
                min_rem = min(min_rem, float(env.remaining_energy_j)); energy_checks += 1
                if not (float(rec["service_latency_ms"]) <= env.phys.d_max_ms + 1e-9 and tot_e <= rem_before + 1e-6 and float(env.remaining_energy_j) >= -1e-6): feasible_problems += 1
                if done_env:
                    break
                env.clear_cache(); percept = env.perceive(); s, meta = je.build_state_joint(env, env_cfg0, rw, percept, ctx, q_sr, q_f1)
            rw.end_episode(bool(env.success))
            S = 1.0 if env.success else 0.0; Tfin = int(env.completed_inference_count); Dfin = float(env.cumulative_coll_latency_ms)
            Lfin = Dfin / Tfin if Tfin > 0 else None
            comp = rw.components(Dfin, Tfin, bool(env.success))
            exp_r = 0.1 * S + 0.9 * (1.0 - Lfin / 400.0) if Tfin > 0 else 0.0
            exp_rn = S if Tfin > 0 else 0.0; exp_rl = (1.0 - Lfin / 400.0) if Tfin > 0 else 0.0
            reward_errors = {"episode_reward_vs_formula": abs(ep_r - exp_r), "episode_reward_vs_components": abs(ep_r - comp["training_reward"]),
                             "sum_r_nav_vs_S": abs(rn_sum - exp_rn), "sum_r_lat_vs_1_minus_L_over_400": abs(rla_sum - exp_rl),
                             "original_vs_decomposition": abs(ep_r - (0.1 * rn_sum + 0.9 * rla_sum))}
            if max(reward_errors.values()) > 1e-6: errs.append(f"reward consistency error {reward_errors}")
            if max_derr > 1e-6: errs.append(f"step decomposition error {max_derr}")
            if max(max_tx_err, max_hover_err, max_total_e_err, max_consumed_err, max_lat_err) > 2e-3: errs.append(f"energy/physics formula error tx={max_tx_err} hover={max_hover_err} total={max_total_e_err} consumed={max_consumed_err} lat={max_lat_err}")
            if feasible_problems: errs.append(f"infeasible/energy problem steps {feasible_problems}")
            env_run = {"steps": steps, "success": bool(env.success), "T": Tfin, "D": Dfin, "L": Lfin, "episode_reward": ep_r,
                       "rl_sum": rl_sum, "term_sum": term_sum, "r_nav_sum": rn_sum, "r_lat_sum": rla_sum,
                       "no_feasible_events": no_feasible, "reward_consistency_errors": reward_errors, "max_step_decomposition_error": max_derr,
                       "max_tx_energy_error_j": max_tx_err, "max_hover_energy_error_j": max_hover_err, "max_total_service_energy_error_j": max_total_e_err,
                       "max_energy_consumed_identity_error_j": max_consumed_err, "max_service_latency_formula_error_ms": max_lat_err,
                       "initial_remaining_energy_j": initial_rem, "final_remaining_energy_j": float(env.remaining_energy_j),
                       "total_service_energy_j": total_service_e, "total_motion_energy_j": total_motion_e,
                       "energy_remaining_identity_error": abs((initial_rem - float(env.remaining_energy_j)) - (total_service_e + total_motion_e)),
                       "min_remaining_energy_j": min_rem, "energy_checks": energy_checks, "feasible_problems": feasible_problems}
            if abs(env_run["energy_remaining_identity_error"]) > 1e-4: errs.append(f"remaining energy identity error {env_run['energy_remaining_identity_error']}")
        add(13, "reward_task_total_consistency", "原奖励与任务总量/逐步能耗一致性(实际随机策略回合)", len(errs) == 0, {"errors": errs, "episode": env_run})
    except Exception:
        add(13, "reward_task_total_consistency", "原奖励与任务总量/逐步能耗一致性(实际随机策略回合)", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 14 all algorithms forward/backward/update
    try:
        errs = []; det = {}
        torch.manual_seed(14); np.random.seed(14)
        batch = make_batch(8, "cpu", seed=21)
        # SAC
        cfg = copy.deepcopy(tasks_model["sac_hybrid"]); ag = et.make_agents("sac_hybrid", "cpu", cfg)
        p0 = float(next(ag["ac"].parameters()).detach().sum()); out = et.update_sac_hybrid(ag, batch, "cpu", cfg)
        p1 = float(next(ag["ac"].parameters()).detach().sum())
        ch_ok = p1 != p0; fin = finite_tree(out)
        if not ch_ok or not fin: errs.append(f"SAC update ch={ch_ok} finite={fin}")
        det["sac_hybrid"] = {"params_changed": ch_ok, "metrics_finite": fin, "loss_q": out["loss_q"], "loss_pi": out["loss_pi"], "alpha_post": out["alpha"]}
        # DDPG-A
        cfg = copy.deepcopy(tasks_model["ddpg_a"]); ag = et.make_agents("ddpg_a", "cpu", cfg)
        p0 = float(next(ag["pi"].parameters()).detach().sum()); q0 = float(next(ag["q"].parameters()).detach().sum()); out = et.update_ddpg_a(ag, batch, "cpu", cfg)
        ch_ok = float(next(ag["pi"].parameters()).detach().sum()) != p0 and float(next(ag["q"].parameters()).detach().sum()) != q0
        fin = finite_tree(out)
        if not ch_ok or not fin: errs.append(f"DDPG-A update ch={ch_ok} finite={fin}")
        det["ddpg_a"] = {"actor_changed": True, "critic_changed": True, "metrics_finite": fin, "loss_q": out["loss_q"], "loss_pi": out["loss_pi"], "node_range_p": out.get("node_power_range_mean")}
        # DDPG-B
        cfg = copy.deepcopy(tasks_model["ddpg_b"]); ag = et.make_agents("ddpg_b", "cpu", cfg)
        p0 = float(next(ag["pi"].parameters()).detach().sum()); q0 = float(next(ag["q"].parameters()).detach().sum())
        out = et.update_ddpg_b(ag, batch, "cpu", cfg, replay_for_diag=None)
        ch_ok = float(next(ag["pi"].parameters()).detach().sum()) != p0 and float(next(ag["q"].parameters()).detach().sum()) != q0
        fin = finite_tree(out)
        if not ch_ok or not fin: errs.append(f"DDPG-B update ch={ch_ok} finite={fin}")
        lc_err = abs(out["loss_critic"] - 0.5 * (out["loss_nav"] + out["loss_lat"]))
        qj_err = abs(out["mean_q_joint"] - (0.1 * out["mean_q_nav"] + 0.9 * out["mean_q_lat"]))
        if lc_err > 1e-6: errs.append(f"critic loss combo error {lc_err}")
        if qj_err > 1e-5: errs.append(f"q_joint combo error {qj_err}")
        # target soft update changes qt
        qt_diff = float((next(ag["qt"].parameters()).detach() - next(ag["q"].parameters()).detach()).abs().max())
        det["ddpg_b"] = {"actor_changed": True, "critic_changed": True, "metrics_finite": fin, "loss_nav": out["loss_nav"], "loss_lat": out["loss_lat"],
                         "loss_critic_combo_error": lc_err, "q_joint_combo_error": qj_err, "td_error_nav": out["td_error_nav"], "td_error_lat": out["td_error_lat"],
                         "target_vs_online_max_diff_after_tau": qt_diff}
        # DDQN-Branch with synthetic replay
        cfg = copy.deepcopy(tasks_model["ddqn_branch"]); ag = et.make_agents("ddqn_branch", "cpu", cfg)
        rp = k10c.K10Replay(159, 240, 2000, 42, alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=0.0)
        B = 8; masks = np.zeros((B, 240), np.float32); masks[:, :240] = 1.0
        for i in range(16):
            s_np = np.random.randn(159).astype(np.float32); s2_np = np.random.randn(159).astype(np.float32)
            rp.add_transition(s_np, masks[i % B], i % 240, s2_np, masks[i % B], False, 10.0, -0.02, 0.0, 0.0, -0.02, 100.0, 1)
        p0 = float(next(ag["q"].parameters()).detach().sum())
        out = et.update_ddqn_branch(ag, rp, "cpu", cfg)
        ch_ok = float(next(ag["q"].parameters()).detach().sum()) != p0; fin = finite_tree(out)
        if not ch_ok or not fin: errs.append(f"DDQN update ch={ch_ok} finite={fin}")
        # target sync logic test: injected target_sync_steps=2 (formal config remains 200)
        cfg_sync = copy.deepcopy(cfg); cfg_sync["target_sync_steps"] = 2
        ag["critic_updates"] = 0; ag["target_updates"] = 0
        et.update_ddqn_branch(ag, rp, "cpu", cfg_sync); et.update_ddqn_branch(ag, rp, "cpu", cfg_sync)
        synced = (ag["target_updates"] == 1 and ag["critic_updates"] == 2 and int(cfg["target_sync_steps"]) == 200)
        if not synced: errs.append(f"target sync at 200 not simulated {ag['target_updates']}/{ag['critic_updates']}")
        det["ddqn_branch"] = {"params_changed": ch_ok, "metrics_finite": fin, "loss_q": out["loss_q"], "td_error": out["td_error"],
                              "q_action_range": out["q_action_range"], "branch_grads": {k: out[k] for k in ["grad_body", "grad_value_head", "grad_mec_adv_head", "grad_power_adv_head", "grad_bw_adv_head"]},
                              "target_sync_test_at_sync2": synced}
        add(14, "all_forward_backward_update", "四算法前向/反向/更新(合成batch)", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(14, "all_forward_backward_update", "四算法前向/反向/更新(合成batch)", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 15 checkpoint save/full resume
    try:
        errs = []; det = {"per_algorithm": {}}
        res_ev = jc.read_json(SMOKE_ROOT / "smoke_resume_evidence.json", {}) or {}
        for a in algos:
            d = SMOKE_ROOT / f"{a}_full"; ck_path = d / "smoke_ep10.pt"
            info = {"smoke_dir": str(d), "checkpoint": str(ck_path), "exists": ck_path.exists()}
            if not ck_path.exists():
                errs.append(f"{a} missing checkpoint {ck_path}"); det["per_algorithm"][a] = info; continue
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            cfg = copy.deepcopy(tasks_model[a]); ag = et.make_agents(a, "cpu", cfg)
            try:
                jn.load_policy_state_dicts(ag, ck["policy"])
                strict_ok = True
            except Exception as e:
                strict_ok = False; errs.append(f"{a} strict policy load failed {e}")
            # compare all policy tensors equal
            max_diff = 0.0
            for k, sd in ck["policy"].items():
                if k in ag and isinstance(ag[k], torch.nn.Module):
                    cur = ag[k].state_dict()
                    for kk, v in sd.items(): max_diff = max(max_diff, float((cur[kk].float() - v.float()).abs().max()))
                elif k == "log_alpha":
                    max_diff = max(max_diff, float((ag[k].detach().cpu() - sd.float()).abs().max()))
            for k, sd in ck.get("optimizers", {}).items():
                if k in ag and isinstance(ag[k], torch.optim.Optimizer): ag[k].load_state_dict(sd)
            ctr = ck.get("counters", {})
            rp_ok = bool(ck.get("replay") and int(ck["replay"].get("size", 0)) > 0)
            if a == "ddqn_branch":
                nst = ck.get("nstep")
                nstep_ok = bool(nst is not None and "buf" in nst and "n" in nst)
                if not nstep_ok: errs.append("DDQN checkpoint nstep missing")
            else:
                nstep_ok = None
            hist_sr_ok = isinstance(ck.get("hist_sr"), list)
            rng_ok = bool(ck.get("rng_state") and "rng" in ck.get("rng_state", {}))
            fresh_flag = bool(ck.get("fresh_episode0_seed42"))
            if not fresh_flag: errs.append(f"{a} checkpoint not fresh marker")
            if max_diff > 0: errs.append(f"{a} strict load tensor mismatch {max_diff}")
            if not rp_ok: errs.append(f"{a} replay empty in checkpoint")
            if not hist_sr_ok or not rng_ok: errs.append(f"{a} hist_sr/rng missing")
            # history/step/update evidence
            hist_p = d / "history.jsonl"; n_hist = jc.count_lines(hist_p)
            hist_rows = jc.read_jsonl(hist_p); hfin = finite_tree([{k: v for k, v in r.items() if isinstance(v, (int, float, bool)) or v is None} for r in hist_rows])
            if n_hist < args.smoke_episodes: errs.append(f"{a} smoke history rows {n_hist} < {args.smoke_episodes}")
            if not hfin: errs.append(f"{a} smoke history nonfinite")
            upd_rows = []
            with gzip.open(d / "updates.jsonl.gz", "rt") as f:
                for ln in f: upd_rows.append(json.loads(ln))
            ufin = finite_tree(upd_rows[-1]) if upd_rows else False
            if not upd_rows or not ufin: errs.append(f"{a} updates empty/nonfinite")
            # actual resume evidence from independent smoke resume (2 extra episodes)
            rev = res_ev.get(a, {})
            resume_ok = bool(rev.get("passed"))
            if not resume_ok: errs.append(f"{a} resume evidence missing/not passed")
            info.update({"strict_load": strict_ok, "load_max_diff": max_diff, "policy_keys": sorted(ck["policy"].keys()),
                         "optimizer_keys": sorted(ck.get("optimizers", {}).keys()), "checkpoint_keys": sorted(ck.keys()),
                         "episode": ck.get("episode"), "global_step": ck.get("global_step"), "updates": ck.get("updates"), "counters": ctr,
                         "replay_size": (ck.get("replay") or {}).get("size"), "nstep_ok": nstep_ok, "hist_sr_ok": hist_sr_ok, "rng_ok": rng_ok,
                         "fresh_flag": fresh_flag, "history_rows": n_hist, "update_rows": len(upd_rows), "finite": bool(hfin and ufin),
                         "resume_evidence": rev, "policy_io": ck.get("policy_io"), "epsilon_at_episode": ck.get("epsilon_at_episode"),
                         "lr_at_episode": ck.get("lr_at_episode"), "task_position": ck.get("task_position")})
            det["per_algorithm"][a] = info
        # independent smoke directories must be under smoke root, formal dirs must not exist
        formal_exists = {a: Path(tasks_model[a]["run_dir"]).exists() for a in algos}
        if any(formal_exists.values()): errs.append(f"formal run dirs exist before formal launch: {formal_exists}")
        det["formal_dirs_exist_before_launch"] = formal_exists
        det["smoke_separate_from_formal"] = True
        add(15, "checkpoint_save_full_resume", "Checkpoint保存/严格加载/完整恢复(独立smoke)", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(15, "checkpoint_save_full_resume", "Checkpoint保存/严格加载/完整恢复(独立smoke)", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 16 energy model / physical constraints
    try:
        errs = []; det = {}
        if s0 is None: errs.append("env unavailable")
        else:
            det["enforce"] = {"coverage": bool(env.phys.enforce_coverage), "deadline": bool(env.phys.enforce_deadline), "energy": bool(env.phys.enforce_energy)}
            if not (env.phys.enforce_coverage and env.phys.enforce_deadline and env.phys.enforce_energy): errs.append(f"constraint flags not all true {det['enforce']}")
            det["physical_constants"] = {"P_MIN_W": ja.P_MIN_W, "P_MAX_W": ja.P_MAX_W, "B_MIN_HZ": ja.B_MIN_HZ, "B_MAX_HZ": ja.B_MAX_HZ,
                                         "d_max_ms": float(env.phys.d_max_ms), "hover_power_w": float(env.phys.hover_power_w),
                                         "p_enc_w": float(env.phys.p_enc_w), "extra_uav_ms": float(env.phys.extra_uav_ms),
                                         "extra_energy_j": float(env.phys.extra_energy_j)}
            # env config audit
            ec = {}
            for k in ("battery_capacity_wh", "initial_energy_j", "battery_initial_energy_j", "d_max_ms", "max_steps", "enforce_energy", "enforce_deadline", "enforce_coverage"):
                for obj in (env_cfg0, env):
                    if hasattr(obj, k): ec[k] = getattr(obj, k)
            det["env_config_values"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in ec.items()}
            # infeasible action must raise; reset to fresh task state first
            env.start(task0); env.clear_cache(); percept_t = env.perceive(); env.prepare(percept_t)
            info = env.joint_node_info(); mask_np = np.asarray(info["node_mask"], np.float32)
            raised = None
            bad_nodes = np.flatnonzero(mask_np < 0.5)
            try:
                if len(bad_nodes) > 0:
                    env.step_joint(int(bad_nodes[0]), 0.05, 2e6, {"u_P": -1.0, "u_B": -1.0, "projection_reason": "validation_infeasible_test"})
                else:
                    # pick a feasible node but a resource below its conditional lower bound likely infeasible at low P,B
                    mn = int(np.flatnonzero(mask_np > 0.5)[0])
                    env.step_joint(mn, 0.05, 2e6, {"u_P": -1.0, "u_B": -1.0, "projection_reason": "validation_infeasible_test"})
                raised = "NONE"
            except Exception as e:
                raised = type(e).__name__ + ":" + str(e)[:160]
            if raised == "NONE": errs.append("infeasible action did not raise")
            det["infeasible_action_test"] = {"raised": raised, "bad_nodes": int(len(bad_nodes))}
            if env_run:
                det["actual_random_episode_checks"] = {k: env_run[k] for k in ["steps", "max_tx_energy_error_j", "max_hover_energy_error_j", "max_total_service_energy_error_j",
                    "max_energy_consumed_identity_error_j", "max_service_latency_formula_error_ms", "energy_remaining_identity_error", "feasible_problems"]}
                if env_run.get("feasible_problems", 0) > 0: errs.append("actual episode feasible problems")
            else:
                errs.append("actual random episode not available for energy check")
        add(16, "energy_physical_constraints", "能量模型与物理约束", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(16, "energy_physical_constraints", "能量模型与物理约束", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ 17 no illegal actions / no NaN / Inf
    try:
        errs = []; det = {"smoke_scan": {}}
        for a in algos:
            d = SMOKE_ROOT / f"{a}_full"
            hist = jc.read_jsonl(d / "history.jsonl")
            nf_hist = sum(1 for r in hist if not finite_tree(r))
            if nf_hist: errs.append(f"{a} history nonfinite rows {nf_hist}")
            upd_bad = 0; n_upd = 0
            with gzip.open(d / "updates.jsonl.gz", "rt") as f:
                for ln in f:
                    n_upd += 1
                    if not finite_tree(json.loads(ln)): upd_bad += 1
            if upd_bad: errs.append(f"{a} updates nonfinite rows {upd_bad}")
            step_bad = 0; n_step = 0; action_bad = 0; mask_bad = 0
            with gzip.open(d / "steps.jsonl.gz", "rt") as f:
                for ln in f:
                    r = json.loads(ln); n_step += 1
                    if not finite_tree(r): step_bad += 1
                    P = r.get("selected_power_w"); B = r.get("selected_bandwidth_hz"); pl, bl = r.get("feasible_power_bounds", [0, 0]); _, _ = r.get("feasible_bandwidth_bounds", [0, 0])
                    if not (ja.P_MIN_W - 1e-12 <= P <= ja.P_MAX_W + 1e-12 and ja.B_MIN_HZ - 1 <= B <= ja.B_MAX_HZ + 1): action_bad += 1
                    if not (0 <= int(r["selected_mec"]) < 10): action_bad += 1
                    if a == "ddqn_branch":
                        aid = r.get("action_id")
                        if aid is None or not (0 <= int(aid) < 240): action_bad += 1
                        else:
                            m, pi, bi = ja.decode_joint_action(int(aid))
                            if m != int(r["selected_mec"]) or abs(ja.P_SET_W[pi] - P) > 1e-12 or abs(ja.B_SET_HZ[bi] - B) > 1.0: action_bad += 1
            if step_bad: errs.append(f"{a} steps nonfinite rows {step_bad}")
            if action_bad: errs.append(f"{a} illegal step actions {action_bad}")
            # checkpoint tensors finite
            ck_path = d / "smoke_ep10.pt"; ck_fin = True; n_tensors = 0
            if ck_path.exists():
                ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                for k, v in ck.get("policy", {}).items():
                    if torch.is_tensor(v):
                        n_tensors += 1
                        if not bool(torch.all(torch.isfinite(v))): ck_fin = False
                    elif isinstance(v, dict):
                        for vv in v.values():
                            if torch.is_tensor(vv):
                                n_tensors += 1
                                if not bool(torch.all(torch.isfinite(vv))): ck_fin = False
                if not ck_fin: errs.append(f"{a} checkpoint tensors nonfinite")
            else: errs.append(f"{a} checkpoint missing for tensor finite check")
            det["smoke_scan"][a] = {"history_rows": len(hist), "history_nonfinite": nf_hist, "update_rows": n_upd, "update_nonfinite": upd_bad,
                                    "step_rows": n_step, "step_nonfinite": step_bad, "illegal_actions": action_bad, "checkpoint_tensors_checked": n_tensors, "checkpoint_finite": ck_fin}
        # synthetic stochastic action legality over 30 passes on real state
        if s0 is not None:
            info = meta0["joint_info"]; mask_np = np.asarray(info["node_mask"], np.float32)
            rng = np.random.default_rng(17); illegal = 0; finite_actions = True
            for a in ["sac_hybrid", "ddpg_a", "ddpg_b"]:
                cfg = copy.deepcopy(tasks_model[a]); ag = et.make_agents(a, "cpu", cfg)
                for ep in (1, 2000, 6000):
                    for _ in range(5):
                        act = et.execute_action_continuous(env, a, ag, s0, meta0, "cpu", rng, ep, cfg, explore=True)
                        if act is None: illegal += 1; continue
                        if mask_np[int(act["mec"])] < 0.5: illegal += 1
                        if not (ja.P_MIN_W - 1e-12 <= act["P"] <= ja.P_MAX_W + 1e-12 and ja.B_MIN_HZ - 1 <= act["B"] <= ja.B_MAX_HZ + 1): illegal += 1
                        if not (math.isfinite(act["P"]) and math.isfinite(act["B"]) and math.isfinite(act["u_P"]) and math.isfinite(act["u_B"])): finite_actions = False
            if illegal: errs.append(f"illegal continuous actions {illegal}")
            if not finite_actions: errs.append("nonfinite continuous action values")
            det["continuous_action_legality"] = {"illegal": illegal, "finite": finite_actions, "passes": 45}
        add(17, "no_illegal_no_nan", "无非法动作/无NaN/Inf", len(errs) == 0, {"errors": errs, **det})
    except Exception:
        add(17, "no_illegal_no_nan", "无非法动作/无NaN/Inf", False, {"exception": traceback.format_exc()})

    # ------------------------------------------------------------------ write outputs
    passed = sum(1 for r in RESULTS if r["passed"]); total = len(RESULTS)
    all_ok = bool(passed == 17 and total == 17)
    out_obj = {"experiment": jc.EXP, "time": jc.now_bjt(), "elapsed_sec": time.time() - t_start,
               "device": dev, "n_checks": total, "n_passed": passed, "n_failed": total - passed,
               "all_passed": all_ok, "checks": sorted(RESULTS, key=lambda x: x["item"])}
    jc.write_json_atomic(OUT_JSON, out_obj)
    md = ["# K12-Joint-E 预训练验证报告 (17项)", "", f"- 时间: {out_obj['time']} (BJT)", f"- 设备: `{dev}`", f"- 结果: **{passed}/{total} PASS** (`all_passed={all_ok}`)", ""]
    for r in sorted(RESULTS, key=lambda x: x["item"]):
        md.append(f"## {r['item']}. {r['name']} — {'PASS' if r['passed'] else 'FAIL'} (`{r['key']}`)")
        det = r["details"]
        if det.get("errors"): md.append(f"- errors: `{det['errors'][:8]}`")
        if det.get("exception"): md.append(f"- exception: `{det['exception'][-500:]}`")
        keys_show = [k for k in det.keys() if k not in ("errors", "exception")]
        md.append("- details: " + json.dumps({k: det[k] for k in keys_show}, ensure_ascii=False, default=str)[:4000])
        md.append("")
    jc.write_text_atomic(OUT_MD, "\n".join(md))
    print(json.dumps({"all_passed": all_ok, "passed": passed, "total": total, "json": str(OUT_JSON), "md": str(OUT_MD)}, ensure_ascii=False))
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
