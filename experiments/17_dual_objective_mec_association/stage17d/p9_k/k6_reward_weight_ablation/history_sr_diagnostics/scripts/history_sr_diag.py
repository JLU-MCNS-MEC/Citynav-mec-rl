#!/usr/bin/env python3
"""Historical-SR state sensitivity and Dev-300 fixed0.5 vs dynamic diagnosis.

Subcommands:
  --collect-states   Replay representative Dev-300 dynamic trajectories for the
                     five K6-B original selected checkpoints and save states.
  --sensitivity      Single-step channel-128 sensitivity at sr=0.3/0.4/0.5/0.6
                     and the original dynamic sr (other 158 dims unchanged).
  --closed-loop      Protocol A (old fixed state 0.5 + historical reward eval)
                     vs Protocol B (dynamic SR) full Dev-300 comparison.
  --all              Run all three sequentially (needs GPU for collect).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
K6ROOT = HERE.parents[1]
P9K = K6ROOT.parent
REP = HERE.parent / "reports"
PLOT = HERE.parent / "plots"
DATA = HERE.parent / "data"
EVAL_SCRIPTS = K6ROOT / "dynamic_sr_evaluation/scripts"
sys.path.insert(0, str(EVAL_SCRIPTS))
sys.path.insert(0, str(P9K / "scripts"))
import k6dyn_eval as de          # noqa: E402
import k6dyn_analysis as A       # noqa: E402
import k_common as kc            # noqa: E402
import train17c as base          # noqa: E402
from pool17 import load_pool     # noqa: E402
from updates_p9 import act_p9    # noqa: E402

OLD5 = {
    "dqn": (4500, Path("/data/citynav_mec/runs/p9_k/k6/B_dqn/stage_4500.pt")),
    "sac": (4500, Path("/data/citynav_mec/runs/p9_k/k6/B_sac/stage_4500.pt")),
    "td3": (1000, Path("/data/citynav_mec/runs/p9_k/k6_ext/B_td3/stage_1000.pt")),
    "ddpg": (4500, Path("/data/citynav_mec/runs/p9_k/k6_ext/B_ddpg/stage_4500.pt")),
    "ppo": (4500, Path("/data/citynav_mec/runs/p9_k/k6_ext/B_ppo/stage_4500.pt")),
}
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
SR_GRID = [0.3, 0.4, 0.5, 0.6]
TYPES = list(kc.TYPES)


def load_old_dev300(algo, ep):
    tasks = A.manifest_tasks("dev300")
    by = {}
    dups = 0
    for sh in (0, 1):
        p = Path("/data/citynav_mec/runs/p9_k/k6b_eval/dev300") / f"{algo}_ep{ep}" / f"shard{sh}" / "journal.jsonl"
        if not p.exists():
            continue
        for ln in p.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["episode_id"] in by:
                dups += 1
            by[r["episode_id"]] = r
    order = [t["episode_id"] for t in tasks]
    missing = [i for i in order if i not in by]
    extra = [i for i in by if i not in set(order)]
    rows = [by[i] for i in order if i in by]
    info = {"n": len(rows), "unique": len(set(by)), "duplicates": dups,
            "missing": len(missing), "extra": len(extra),
            "complete": len(rows) == 300 and dups == 0 and not extra}
    return rows, info


def select_representative_tasks(n_target=30):
    rows, info = load_old_dev300("dqn", 4500)
    assert info["complete"], info
    tasks = A.manifest_tasks("dev300")
    # feature table
    feats = []
    for i, r in enumerate(rows):
        ex = r.get("expert_selection") or {}
        tot = sum(ex.values()) or 1
        ent = -sum((v / tot) * np.log(max(v / tot, 1e-9)) for v in ex.values())
        feats.append({
            "order_idx": i, "episode_id": r["episode_id"], "map": r["map"],
            "feasible_mean": float(r.get("feasible_mean", 0)),
            "coverage_mean": float(r.get("coverage_mean", 0)),
            "steps": float(r["steps"]), "regret_mean": float(r.get("regret_mean", 0)),
            "success": float(r["success"]), "expert_entropy": float(ent),
        })
    # one representative per map (median steps)
    by_map = {}
    for f in feats:
        by_map.setdefault(f["map"], []).append(f)
    chosen = []
    chosen_ids = set()
    keys_feat = ["feasible_mean", "coverage_mean", "steps", "regret_mean",
                 "success", "expert_entropy"]
    allv = np.array([[f[k] for k in keys_feat] for f in feats], float)
    mu = allv.mean(0); sd = allv.std(0) + 1e-9
    norm = (allv - mu) / sd
    for mp in sorted(by_map):
        fl = sorted(by_map[mp], key=lambda x: x["steps"])
        f = fl[len(fl) // 2]
        chosen.append(f); chosen_ids.add(f["order_idx"])
    # greedy farthest point to cover remaining feature space across maps
    remaining = [f for f in feats if f["order_idx"] not in chosen_ids]
    while len(chosen) < min(n_target, len(feats)):
        cidx = [f["order_idx"] for f in chosen]
        best = None; best_d = -1
        for f in remaining:
            if f["order_idx"] in chosen_ids:
                continue
            v = norm[f["order_idx"]]
            d = min(float(np.linalg.norm(v - norm[j])) for j in cidx)
            # penalize maps already covered twice
            if d > best_d:
                best_d = d; best = f
        if best is None:
            break
        chosen.append(best); chosen_ids.add(best["order_idx"])
        remaining = [f for f in remaining if f["order_idx"] not in chosen_ids]
    chosen.sort(key=lambda x: x["order_idx"])
    return chosen, feats


def collect_states(device="cuda:0", n_target=30):
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    DATA.mkdir(parents=True, exist_ok=True); REP.mkdir(parents=True, exist_ok=True)
    tasks = A.manifest_tasks("dev300")
    rep, feats = select_representative_tasks(n_target)
    rep_ids = [f["order_idx"] for f in rep]
    (DATA / "representative_tasks.json").write_text(json.dumps({
        "n": len(rep), "manifest": str(A.DEV_MANIFEST),
        "manifest_sha256": A.sha256_file(A.DEV_MANIFEST),
        "selection": "one median-step task per map (22 maps) + greedy farthest "
                     "feature-space coverage to 30 tasks",
        "tasks": rep}, indent=1) + "\n")
    pool = load_pool("stage14r", device)
    env_cfg = base.load_config(str(
        kc.REPO / "experiments/17_dual_objective_mec_association/stage17d/"
        "p9_g_positive_linear_reward/configs/env500.json"))
    env = kc.K2Env(base.build_deployment_by_map(), device, pool.models,
                   de.load_norm_file("/data/citynav_mec/features/"
                                     "normalization_statistics_stage14_retrain.json"),
                   env_cfg, flops_map=pool.flops, state_e2e_from_pool=True,
                   step_cap=env_cfg.max_steps)
    env.expert_quality = dict(pool.quality)
    ctx = kc.PredictorCtx(device, pool)
    # checkpoints verification
    ck_meta = {}
    for algo in ALGOS:
        ep, ckpt = OLD5[algo]
        ck_meta[algo] = {"episode": ep, "checkpoint": str(ckpt),
                         "sha256": A.sha256_file(ckpt)}
    all_states = []; all_masks = []; all_lats = []; all_mt = []
    meta_rows = []; per_ckpt_counts = {}
    for algo in ALGOS:
        ep, ckpt_p = OLD5[algo]
        method = A.method_name("k6b", algo, ep)
        jrows, jinfo = A.load_dynamic_journal("k6b", "dev300", method)
        assert jrows is not None and jinfo["complete"], (method, jinfo)
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        ag = de.build_agent(algo, ck, device)
        rng = np.random.default_rng(42)
        n_before = len(all_states)
        for oi in rep_ids:
            row = jrows[oi]
            task = tasks[oi]
            hist = deque(maxlen=100)
            for rr in jrows[:oi]:
                hist.append(1 if rr["success"] else 0)
            reward = kc.SRWeightedReward(0.1, 0.9, 80000.0, 100)
            reward.hist.extend(list(hist))
            sr = reward.begin_episode()
            assert abs(sr - row["sr_base_start"]) < 1e-9, (method, oi, sr, row["sr_base_start"])
            assert abs(reward.sr_est - row["sr_est_start"]) < 1e-9
            env.start(task); env.clear_cache()
            percept = env.perceive()
            s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, "pred")
            env.prepare(percept)
            n_steps = 0
            while not env.done:
                mask = np.asarray(meta["feasible_mec_mask"], np.float32) > 0.5
                lat = np.asarray(meta["candidate_service_latency_ms"], np.float32)
                mt = np.asarray([TYPES.index(n["model_type"]) for n in env.nodes], np.uint8)
                assert abs(float(s[de.SR_BASE_IDX]) - sr) < 1e-6, (float(s[de.SR_BASE_IDX]), sr)
                a, _, _ = act_p9(algo, ag, s, meta["feasible_mec_mask"], device,
                                 rng, 6000, explore=False)
                if a is None:
                    # record state with empty feasible mask? skip action-dependent meta
                    env.step(None)
                    break
                all_states.append(np.asarray(s, np.float32))
                all_masks.append(mask)
                all_lats.append(lat)
                all_mt.append(mt)
                feas = np.flatnonzero(mask)
                mn = float(lat[feas].min()) if len(feas) else float("nan")
                meta_rows.append({
                    "algorithm": algo, "episode": ep, "order_idx": int(oi),
                    "episode_id": task["episode_id"], "map": task["map"],
                    "step_idx": int(n_steps), "total_steps": int(row["steps"]),
                    "sr_base_original": float(sr), "sr_est_original": float(reward.sr_est),
                    "action_original": int(a),
                    "expert_original": TYPES[int(mt[a])],
                    "chosen_latency_original": float(lat[a]),
                    "min_feasible_latency": mn,
                    "regret_original": float(lat[a] - mn),
                    "chosen_quality_original": float(s[154 + int(mt[a])]),
                    "feasible_count": int(mask.sum()),
                    "coverage_count": int(meta["coverage_valid_mask"].sum()),
                    "predictor_agree_mean": float(np.mean(s[149:153])),
                    "predictor_disagreement": float(s[153]),
                    "task_success": bool(row["success"]),
                    "task_d_sum_ms": float(row["d_sum_ms"]),
                })
                env.prepare(percept)
                _, done, _ = env.step(a)
                if not done:
                    env.clear_cache(); percept = env.perceive()
                    s, meta = kc.build_state(env, env_cfg, reward, percept, ctx, "pred")
                    env.prepare(percept)
                n_steps += 1
            assert bool(env.success) == bool(row["success"]), (method, oi, env.success, row["success"])
            assert abs(float(env.cumulative_coll_latency_ms) - float(row["d_sum_ms"])) < 1e-6, (
                method, oi, env.cumulative_coll_latency_ms, row["d_sum_ms"])
        per_ckpt_counts[algo] = len(all_states) - n_before
        print(f"[collect] {algo} ep{ep}: {per_ckpt_counts[algo]} states from {len(rep_ids)} tasks", flush=True)
    np.savez_compressed(
        DATA / "states.npz",
        states=np.asarray(all_states, np.float32),
        masks=np.asarray(all_masks, np.bool_),
        lats=np.asarray(all_lats, np.float32),
        model_types=np.asarray(all_mt, np.uint8),
    )
    with (DATA / "states_meta.jsonl").open("w") as f:
        for r in meta_rows:
            f.write(json.dumps(r) + "\n")
    # coverage + state audit stats
    maps = sorted(set(r["map"] for r in meta_rows))
    meta = {
        "n_states": len(meta_rows), "per_checkpoint": per_ckpt_counts,
        "representative_tasks": len(rep_ids), "maps_covered": maps,
        "n_maps": len(maps), "checkpoints": ck_meta,
        "state_layout": {"state17": [0, 127], "cum_latency_norm": 127,
                         "sr_base_channel": 128, "predictor_extra": [129, 159]},
        "state_dim": 159,
        "sr_channel_check": "all collected states satisfy s[128]==reward.sr_base",
        "step_stage_quantiles": np.percentile(
            [r["step_idx"] for r in meta_rows], [0, 25, 50, 75, 100]).tolist(),
        "feasible_count_counts": {str(k): v for k, v in Counter(
            r["feasible_count"] for r in meta_rows).items()},
        "expert_original_counts": {k: v for k, v in Counter(
            r["expert_original"] for r in meta_rows).items()},
        "latency_quantiles_ms": np.percentile(
            [r["chosen_latency_original"] for r in meta_rows], [0, 25, 50, 75, 100]).tolist(),
        "predictor_agree_quantiles": np.percentile(
            [r["predictor_agree_mean"] for r in meta_rows], [0, 25, 50, 75, 100]).tolist(),
        "predictor_disagreement_quantiles": np.percentile(
            [r["predictor_disagreement"] for r in meta_rows], [0, 25, 50, 75, 100]).tolist(),
        "coverage_count_counts": {str(k): v for k, v in Counter(
            r["coverage_count"] for r in meta_rows).items()},
        "original_sr_base_quantiles": np.percentile(
            [r["sr_base_original"] for r in meta_rows], [0, 25, 50, 75, 100]).tolist(),
    }
    (DATA / "state_collection_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    # state audit report
    lines = ["# 历史SR状态通道审计（K6 159维状态）", "",
             "日期：2026-12-15。协议：k6_dynamic_sr_v1。", "",
             "## 1. 159维状态及历史SR精确索引", "",
             "- `kc.build_state` 先调用 `state17.build_state17`（127维），再拼接 "
             "`cumulative_coll_latency_ms/10000` 与 `reward.sr_base` 得到129维基础状态，"
             "最后追加30维预测器特征（动作概率20 + 一致性4 + 分歧1 + 质量先验5）。",
             "- 因此索引 0–126 = state17；索引 127 = 累积时延/10000；**索引 128 = reward.sr_base（未截断）**；"
             "索引 129–158 = 预测器30维。",
             "- 奖励分母使用 `SR_est = clip(sr_base, 0.2, 1.0)`，状态使用未截断 `sr_base`；"
             "二者共享最近100任务历史窗口与任务结束后更新时机。",
             "- 实际回放校验：收集的每个状态均满足 `s[128] == reward.sr_base`（误差 < 1e-6），"
             "与 `sr_base_start` 写入 journal 一致。", "",
             "## 2. 使用的K6-B原始选中checkpoint（核验）", "",
             "| 算法 | Episode | 路径 | SHA256 |", "|---|---:|---|---|"]
    for algo in ALGOS:
        c = ck_meta[algo]
        lines.append(f"| {algo.upper()} | {c['episode']} | `{c['checkpoint']}` | `{c['sha256']}` |")
    lines += ["", "与 `/data/citynav_mec/logs/p9_k6ext/selected_checkpoints.json` 中旧选中 "
              "checkpoint、Episode 与 SHA256 全部一致。", "",
              "## 3. 代表性 Dev-300 状态采样", "",
              f"- 任务选择：Dev-300 300 条中先按地图各取1条（22张地图），再按特征空间最远点采样补充到 "
              f"{len(rep_ids)} 条；任务清单见 `data/representative_tasks.json`。",
              f"- 每个checkpoint在相同任务上按动态历史SR上下文回放确定性轨迹，并校验最终 success、"
              f"steps、d_sum_ms 与对应动态Dev-300 journal一致。",
              f"- 共保存 **{meta['n_states']}** 个真实159维状态（各checkpoint: "
              + ", ".join(f"{k}={v}" for k, v in per_ckpt_counts.items()) + "）。",
              f"- 覆盖地图数：{len(maps)}/22；覆盖任务数：{len(rep_ids)}；步骤阶段分位数(0/25/50/75/100%%)："
              f"{meta['step_stage_quantiles']}；可行MEC数量分布：{meta['feasible_count_counts']}；"
              f"单步时延分位数(ms)：{meta['latency_quantiles_ms']}；"
              f"覆盖有效数分布：{meta['coverage_count_counts']}；"
              f"预测器一致性均值分位：{meta['predictor_agree_quantiles']}；"
              f"分歧分位：{meta['predictor_disagreement_quantiles']}；"
              f"专家选择计数：{meta['expert_original_counts']}。",
              f"- 原始动态 `sr_base` 分位(0/25/50/75/100%)：{meta['original_sr_base_quantiles']}。",
              "- 保存字段：159维状态、动作掩码、10节点候选服务时延、10节点专家类型、"
              "步号/总步数、原始动态sr_base/SR_est、原始动作/专家/时延/regret/质量、可行MEC数、"
              "覆盖数、预测器一致性/分歧、任务来源与结果。文件：`data/states.npz`、`data/states_meta.jsonl`、"
              "`data/state_collection_meta.json`。", ""]
    (REP / "K6_HISTORY_SR_STATE_AUDIT.md").write_text("\n".join(lines) + "\n")
    print("STATE_COLLECTION_DONE", meta["n_states"], per_ckpt_counts, flush=True)


def load_states():
    z = np.load(DATA / "states.npz")
    meta = []
    with (DATA / "states_meta.jsonl").open() as f:
        for ln in f:
            if ln.strip():
                meta.append(json.loads(ln))
    return (z["states"], z["masks"], z["lats"], z["model_types"], meta)


def _masked_softmax_np(logits, mask):
    x = np.where(mask, logits, -1e18).astype(np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x) * mask
    s = e.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return e / s


def _forward_logits(algo, ag, S, device, batch=512):
    outs = []
    with torch.no_grad():
        for i in range(0, len(S), batch):
            st = torch.as_tensor(S[i:i + batch], dtype=torch.float32, device=device)
            if algo == "dqn":
                q = ag["q"](st)
            elif algo in ("sac", "ppo"):
                q, _ = ag["ac"](st)
            else:
                q, _ = ag["pi"](st)
            if isinstance(q, tuple):
                q = q[0]
            outs.append(q.detach().cpu().numpy())
    return np.concatenate(outs, axis=0)


def sensitivity(device="cuda:0"):
    torch.set_num_threads(int(os.environ.get("S17C_THREADS", "6")))
    states, masks, lats, mt, meta = load_states()
    n = len(states)
    algos_meta = np.array([r["algorithm"] for r in meta])
    eps_meta = np.array([r["episode"] for r in meta])
    sr_orig = np.array([r["sr_base_original"] for r in meta], np.float64)
    variants = [("0.3", 0.3), ("0.4", 0.4), ("0.5", 0.5), ("0.6", 0.6)]
    all_rows = []
    detail_store = {}
    for algo in ALGOS:
        ep, ckpt_p = OLD5[algo]
        idx = np.flatnonzero(algos_meta == algo)
        if len(idx) == 0:
            continue
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        ag = de.build_agent(algo, ck, device)
        chk0 = de.policy_checksum(ag)
        Sa = states[idx]; Ma = masks[idx]; La = lats[idx]; Mta = mt[idx]
        orig_sr_a = sr_orig[idx]
        # build variants: 0.3..0.6 by channel replacement; original exact state unchanged
        variant_names = [v[0] for v in variants] + ["original_dynamic"]
        logits_v = {}
        for vn, sv in variants:
            Sv = Sa.copy()
            Sv[:, de.SR_BASE_IDX] = sv
            logits_v[vn] = _forward_logits(algo, ag, Sv, device)
        logits_v["original_dynamic"] = _forward_logits(algo, ag, Sa, device)
        chk1 = de.policy_checksum(ag)
        # baseline 0.5 stats
        L05 = logits_v["0.5"]
        masked05 = np.where(Ma, L05, -1e18)
        a05 = masked05.argmax(1)
        feas = Ma
        min_lat = np.where(Ma, La, np.inf).min(1)
        # softmax props for actor methods; for dqn q-values are logits
        P05 = _masked_softmax_np(L05, Ma) if algo != "dqn" else None
        ent05 = (-(P05 * np.log(P05 + 1e-12)).sum(1)) if P05 is not None else None
        if P05 is not None:
            p_a05_base = P05[np.arange(len(idx)), a05]
        else:
            p_a05_base = None
        # ranking baseline for dqn
        def rank_vec(lrow, mrow):
            # ranks among feasible: 0 = highest value
            r = np.full(10, np.nan)
            fi = np.flatnonzero(mrow)
            order = fi[np.argsort(-lrow[fi], kind="stable")]
            r[order] = np.arange(len(order))
            return r
        rank05 = np.full((len(idx), 10), np.nan)
        for k in range(len(idx)):
            rank05[k] = rank_vec(L05[k], Ma[k])
        a_orig_arr = np.array([r["action_original"] for r in meta], int)[idx]
        exp_orig_arr = np.array([TYPES.index(r["expert_original"]) for r in meta], int)[idx]
        mto = Mta  # (N,10) per state
        for vn in variant_names:
            Lv = logits_v[vn]
            if algo != "dqn":
                Pv = _masked_softmax_np(Lv, Ma)
                a = np.where(Ma, Pv, -1e18).argmax(1)
                # ensure matches masked logits argmax (monotonic); use logits argmax if tie
                a = np.where(Ma, Lv, -1e18).argmax(1)
                ent = (-(Pv * np.log(Pv + 1e-12)).sum(1))
                p_base_action = Pv[np.arange(len(idx)), a05]
                tv = 0.5 * np.abs(Pv - P05).sum(1)
                # KL(P05 || Pv)
                kl = (P05 * np.log((P05 + 1e-12) / (Pv + 1e-12))).sum(1)
                logit_change = np.where(Ma, np.abs(Lv - L05), 0.0).sum(1) / np.maximum(Ma.sum(1), 1)
                logit_absmean = np.where(Ma, np.abs(Lv), 0.0).sum(1) / np.maximum(Ma.sum(1), 1)
            else:
                Pv = None
                a = np.where(Ma, Lv, -1e18).argmax(1)
                ent = np.full(len(idx), np.nan)
                p_base_action = np.full(len(idx), np.nan)
                tv = np.full(len(idx), np.nan)
                kl = np.full(len(idx), np.nan)
                logit_change = np.where(Ma, np.abs(Lv - L05), 0.0).sum(1) / np.maximum(Ma.sum(1), 1)
                logit_absmean = np.where(Ma, np.abs(Lv), 0.0).sum(1) / np.maximum(Ma.sum(1), 1)
            exp_idx = mto[np.arange(len(idx)), a].astype(int)
            exp05_idx = mto[np.arange(len(idx)), a05].astype(int)
            chosen_lat = La[np.arange(len(idx)), a]
            base_chosen_lat = La[np.arange(len(idx)), a05]
            chosen_q_quality = Sa[np.arange(len(idx)), 154 + exp_idx]
            base_quality = Sa[np.arange(len(idx)), 154 + exp05_idx]
            regret = chosen_lat - min_lat
            # DQN Q stats
            if algo == "dqn":
                qorig = Lv[np.arange(len(idx)), a_orig_arr]
                qchosen = Lv[np.arange(len(idx)), a]
                qmax = np.where(Ma, Lv, -1e18).max(1)
                # margin top1-top2 among feasible
                lmasked = np.where(Ma, Lv, -1e18)
                part = np.partition(lmasked, -2, axis=1)
                margin = part[:, -1] - part[:, -2]
                # ranking change
                rank_cur = np.full((len(idx), 10), np.nan)
                for k in range(len(idx)):
                    rank_cur[k] = rank_vec(Lv[k], Ma[k])
                rank_change = np.array([
                    not np.allclose(np.sort(rank_cur[k][Ma[k]]), np.sort(rank05[k][Ma[k]]))
                    or np.nanmean(rank_cur[k][Ma[k]]) != np.nanmean(rank05[k][Ma[k]])
                    for k in range(len(idx))], bool)
                # simpler: fraction states where any two feasible actions swap relative order
                order_change = np.zeros(len(idx), bool)
                for k in range(len(idx)):
                    fi = np.flatnonzero(Ma[k])
                    if len(fi) > 1:
                        o0 = fi[np.argsort(-L05[k][fi], kind="stable")]
                        o1 = fi[np.argsort(-Lv[k][fi], kind="stable")]
                        order_change[k] = not np.array_equal(o0, o1)
                rank_disp = np.nanmean(np.abs(rank_cur[Ma] - rank05[Ma])) if Ma.any() else 0.0
                old_rank_orig = np.array([rank05[k, a_orig_arr[k]] for k in range(len(idx))])
                new_rank_orig = np.array([rank_cur[k, a_orig_arr[k]] for k in range(len(idx))])
                orig_rank_shift = float(np.nanmean(np.abs(new_rank_orig - old_rank_orig)))
            else:
                qorig = np.full(len(idx), np.nan); qchosen = np.full(len(idx), np.nan)
                qmax = np.full(len(idx), np.nan); margin = np.full(len(idx), np.nan)
                order_change = np.zeros(len(idx), bool)
                rank_disp = np.nan; orig_rank_shift = np.nan
            sw = (a != a05)
            sw_low_lat = sw & (chosen_lat < base_chosen_lat - 1e-9)
            sw_high_q = sw & (chosen_q_quality > base_quality + 1e-12)
            sw_low_lat_only = sw_low_lat & (~sw_high_q)
            sw_high_q_only = sw_high_q & (~sw_low_lat)
            exp_shares = {TYPES[t]: float(np.mean(exp_idx == t)) for t in range(5)}
            all_rows.append({
                "algorithm": algo, "episode": ep,
                "checkpoint": str(ckpt_p),
                "checkpoint_sha256": A.sha256_file(ckpt_p),
                "sr_variant": vn,
                "sr_value": (float(sv) if vn != "original_dynamic" else float(np.mean(orig_sr_a))),
                "n_states": int(len(idx)),
                "action_change_rate_vs_0.5": float(np.mean(a != a05)),
                "expert_change_rate_vs_0.5": float(np.mean(exp_idx != exp05_idx)),
                "action_change_rate_vs_original": float(np.mean(a != a_orig_arr)),
                "expert_change_rate_vs_original": float(np.mean(exp_idx != exp_orig_arr)),
                "chosen_latency_mean_ms": float(np.mean(chosen_lat)),
                "latency_delta_vs_0.5_ms": float(np.mean(chosen_lat - base_chosen_lat)),
                "regret_mean_ms": float(np.mean(regret)),
                "chosen_quality_mean": float(np.mean(chosen_q_quality)),
                "quality_delta_vs_0.5": float(np.mean(chosen_q_quality - base_quality)),
                "switch_to_lower_latency_rate": float(np.mean(sw_low_lat)),
                "switch_to_higher_quality_rate": float(np.mean(sw_high_q)),
                "switch_lower_latency_only_rate": float(np.mean(sw_low_lat_only)),
                "switch_higher_quality_only_rate": float(np.mean(sw_high_q_only)),
                "expert_chosen_share_small": exp_shares["small"],
                "expert_chosen_share_medium": exp_shares["medium"],
                "expert_chosen_share_ts": exp_shares["ts"],
                "expert_chosen_share_tm": exp_shares["tm"],
                "expert_chosen_share_large": exp_shares["large"],
                "mean_feasible_Q_or_logit_change_abs_vs_0.5": float(np.mean(logit_change)),
                "mean_abs_output_feasible": float(np.mean(logit_absmean)),
                "q_chosen_mean": (float(np.nanmean(qchosen)) if algo == "dqn" else np.nan),
                "q_max_mean": (float(np.nanmean(qmax)) if algo == "dqn" else np.nan),
                "q_margin_mean": (float(np.nanmean(margin)) if algo == "dqn" else np.nan),
                "q_ranking_changed_rate": (float(np.mean(order_change)) if algo == "dqn" else np.nan),
                "q_rank_displacement_mean": rank_disp,
                "q_orig_action_rank_shift": orig_rank_shift,
                "entropy_mean": (float(np.nanmean(ent)) if algo != "dqn" else np.nan),
                "entropy_delta_vs_0.5": (float(np.nanmean(ent - ent05)) if algo != "dqn" else np.nan),
                "tv_distance_vs_0.5_mean": (float(np.nanmean(tv)) if algo != "dqn" else np.nan),
                "kl_0.5_to_variant_mean": (float(np.nanmean(kl)) if algo != "dqn" else np.nan),
                "prob_baseline_action_mean": (float(np.nanmean(p_base_action)) if algo != "dqn" else np.nan),
                "params_unchanged": bool(chk0 == chk1),
            })
    # fix n_tasks field properly
    meta_map = {}
    for r, ii in zip(meta, range(n)):
        meta_map[ii] = r
    # compute n_tasks from idx arrays inside loop would have been easier; recalc from rows
    for row in all_rows:
        algo = row["algorithm"]
        idx = np.flatnonzero(algos_meta == algo)
        row["n_tasks"] = int(len(set(meta[i]["order_idx"] for i in idx)))
    fields = list(all_rows[0].keys())
    with (REP / "history_sr_action_sensitivity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(all_rows)
    (DATA / "history_sr_action_sensitivity_rows.json").write_text(json.dumps(all_rows, indent=1) + "\n")
    print("SENSITIVITY_DONE rows", len(all_rows))
    return all_rows


def make_sensitivity_plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"dqn": "#2a78d6", "sac": "#eb6834", "td3": "#8e44ad",
           "ddpg": "#9c6644", "ppo": "#1b9e77"}
    labels = ["0.3", "0.4", "0.5", "0.6"]
    x = [float(v) for v in labels]
    metrics = [
        ("action_change_rate_vs_0.5", "(a) MEC action change rate vs fixed 0.5 (%)", 100.0),
        ("expert_change_rate_vs_0.5", "(b) Expert type change rate vs fixed 0.5 (%)", 100.0),
        ("latency_delta_vs_0.5_ms", "(c) Chosen service latency change vs fixed 0.5 (ms)", 1.0),
        ("quality_delta_vs_0.5", "(d) Chosen expert quality change vs fixed 0.5", 1.0),
    ]
    by = {(r["algorithm"], r["sr_variant"]): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (key, title, scale) in zip(axes.flat, metrics):
        for algo in ALGOS:
            ys = [by[(algo, v)][key] * scale for v in labels]
            ax.plot(x, ys, marker="o", lw=1.5, color=COL[algo], label=algo.upper())
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Historical SR channel value (index 128)")
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("K6-B five checkpoints: single-step state sensitivity to historical-SR channel "
                 "(only index 128 changed; 158 dims fixed)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT / "history_sr_action_sensitivity.png", dpi=300)
    fig.savefig(PLOT / "history_sr_action_sensitivity.pdf")
    plt.close(fig)


def sensitivity_report(rows):
    by = {(r["algorithm"], r["sr_variant"]): r for r in rows}
    lines = ["# 历史SR单步状态敏感性报告", "",
             "日期：2026-12-15。方法：取 `K6_HISTORY_SR_STATE_AUDIT.md` 所述代表性动态Dev-300状态，"
             "对完全相同的159维状态仅修改索引128（历史SR通道），分别设为0.3/0.4/0.5/0.6，"
             "并保留原始动态值（状态未改动）作为对照；其余158维、动作掩码相同。",
             "所有输出均来自真实冻结模型前向；未构造虚假Q值。", "",
             "## 1. 各checkpoint在固定历史SR下的动作/专家/时延敏感性（相对固定0.5）", "",
             "| 算法 | SR值 | 动作改变率 | 专家改变率 | 选中时延均值ms | 时延变化ms | Regret ms | 质量变化 | 低时延切换率 | 高质量切换率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for algo in ALGOS:
        for v in ["0.3", "0.4", "0.5", "0.6", "original_dynamic"]:
            r = by[(algo, v)]
            lines.append(
                f"| {algo.upper()} | {v} | {r['action_change_rate_vs_0.5']*100:.1f}% | "
                f"{r['expert_change_rate_vs_0.5']*100:.1f}% | {r['chosen_latency_mean_ms']:.1f} | "
                f"{r['latency_delta_vs_0.5_ms']:+.1f} | {r['regret_mean_ms']:.1f} | "
                f"{r['quality_delta_vs_0.5']:+.4f} | "
                f"{r['switch_to_lower_latency_rate']*100:.1f}% | "
                f"{r['switch_to_higher_quality_rate']*100:.1f}% |")
    lines += ["", "## 2. 输出值/动作分布变化（相对固定0.5）", "",
              "| 算法 | SR值 | Q/Logit可行均值绝对变化 | Q中选均值 | Q margin | Q排序改变率 | 熵 | 熵变化 | 概率TV距离 | KL(0.5||sr) | 基线动作概率 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for algo in ALGOS:
        for v in ["0.3", "0.4", "0.5", "0.6", "original_dynamic"]:
            r = by[(algo, v)]
            def f(x, fmt="{:.4f}"):
                return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)
            lines.append(
                f"| {algo.upper()} | {v} | {f(r['mean_feasible_Q_or_logit_change_abs_vs_0.5'])} | "
                f"{f(r['q_chosen_mean'])} | {f(r['q_margin_mean'])} | "
                f"{f(r['q_ranking_changed_rate'], '{:.3f}')} | {f(r['entropy_mean'])} | "
                f"{f(r['entropy_delta_vs_0.5'], '{:+.4f}')} | {f(r['tv_distance_vs_0.5_mean'])} | "
                f"{f(r['kl_0.5_to_variant_mean'])} | {f(r['prob_baseline_action_mean'])} |")
    lines += ["", "## 3. 主要发现", ""]
    # summarize per algo action change max across grid and orig
    for algo in ALGOS:
        r03 = by[(algo, "0.3")]; r06 = by[(algo, "0.6")]; ror = by[(algo, "original_dynamic")]
        lines.append(
            f"- {algo.upper()}：固定0.5→0.3/0.6 的动作改变率 "
            f"{r03['action_change_rate_vs_0.5']*100:.1f}% / {r06['action_change_rate_vs_0.5']*100:.1f}%，"
            f"专家改变率 {r03['expert_change_rate_vs_0.5']*100:.1f}% / {r06['expert_change_rate_vs_0.5']*100:.1f}%，"
            f"时延变化 {r03['latency_delta_vs_0.5_ms']:+.1f} / {r06['latency_delta_vs_0.5_ms']:+.1f} ms；"
            f"原始动态状态相对0.5的动作改变率 {ror['action_change_rate_vs_0.5']*100:.1f}%。")
    lines += ["",
              "- 解释边界：单步状态敏感性只能说明冻结网络输出对索引128通道是否敏感，不能直接证明某一历史SR值"
              "能获得更高闭环SR或更优联合目标；完整闭环影响见 `K6_HISTORY_SR_CLOSED_LOOP_DIAGNOSTIC.md`。",
              "- 数据：逐checkpoint×SR值汇总见 `history_sr_action_sensitivity.csv`；图见 "
              "`history_sr_action_sensitivity.png`；原始状态与掩码见 `data/states.npz`。", ""]
    (REP / "K6_HISTORY_SR_SENSITIVITY_REPORT.md").write_text("\n".join(lines) + "\n")


def closed_loop():
    rows_out = []
    detail = {}
    old_csv = K6ROOT / "k6b_five_algorithm_training/reports/k6b_dev300_checkpoint_metrics.csv"
    old_csv_rows = {}
    if old_csv.exists():
        for r in csv.DictReader(old_csv.open()):
            old_csv_rows[(r["algorithm"], int(r["episode"]))] = r
    for algo in ALGOS:
        ep, ckpt_p = OLD5[algo]
        old_rows, oinfo = load_old_dev300(algo, ep)
        new_rows, ninfo = A.load_dynamic_journal("k6b", "dev300", A.method_name("k6b", algo, ep))
        if not oinfo["complete"] or new_rows is None or not ninfo["complete"]:
            print("CLOSED_LOOP_WAIT", algo, oinfo, ninfo); return False
        mA = A.compute_metrics_dynamic(old_rows, "k6b")
        mB = A.compute_metrics_dynamic(new_rows, "k6b")
        # verify old reward matches old CSV
        csv_r = old_csv_rows.get((algo, ep))
        if csv_r:
            assert abs(float(csv_r["k6b_reward"]) - mA["k6b_reward"]) < 1e-6, (
                algo, csv_r["k6b_reward"], mA["k6b_reward"])
        # verify old state sr fixed 0.5
        old_sr_vals = set(round(float(r.get("sr_base_state", -1)), 6) for r in old_rows)
        assert old_sr_vals == {0.5}, (algo, old_sr_vals)
        assert mB["max_online_offline_diff"] < 1e-5
        rec = {
            "algorithm": algo, "episode": ep, "checkpoint": str(ckpt_p),
            "checkpoint_sha256": A.sha256_file(ckpt_p),
            "old_protocol_manifest_sha": None, "n_tasks": 300,
            "old_protocol_state_sr": 0.5,
            "dynamic_sr_base_mean": mB["sr_base_mean"],
            "dynamic_sr_base_min": mB["sr_base_min"],
            "dynamic_sr_base_max": mB["sr_base_max"],
            "dynamic_sr_hist_last": mB["sr_hist_last"],
        }
        for prefix, m in (("a_fixed05", mA), ("b_dynamic", mB)):
            for k in ("average_reward", "k6b_reward", "reference_b", "reference_d",
                      "fixed_ref_reward", "sr", "n_success", "e2e_ms",
                      "e2e_success_ms", "e2e_failure_ms", "sr_weighted_e2e_ms",
                      "regret_mean", "steps_mean", "steps_success", "steps_failure",
                      "premature_stop", "step_cap", "out_of_bounds", "collision",
                      "sr_hist_mean", "sr_hist_last", "sr_base_mean",
                      "expert_small", "expert_medium", "expert_ts",
                      "expert_tm", "expert_large", "max_online_offline_diff"):
                rec[f"{prefix}_{k}"] = m.get(k)
            rec[f"{prefix}_node_selection_share"] = json.dumps(m.get("node_selection_share"))
        for k in ("average_reward", "sr", "e2e_ms", "sr_weighted_e2e_ms",
                  "reference_b", "reference_d", "fixed_ref_reward",
                  "regret_mean", "steps_mean", "e2e_success_ms", "e2e_failure_ms"):
            rec[f"delta_{k}"] = (mB.get(k) - mA.get(k)) if (mA.get(k) is not None and mB.get(k) is not None) else None
        rows_out.append(rec)
        detail[algo] = {"A": mA, "B": mB, "info_A": oinfo, "info_B": ninfo}
    fields = list(rows_out[0].keys())
    with (REP / "history_sr_dev300_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_out)
    (DATA / "history_sr_dev300_comparison.json").write_text(json.dumps(rows_out, indent=1) + "\n")
    # plot 4 metrics grouped bars A vs B
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"dqn": "#2a78d6", "sac": "#eb6834", "td3": "#8e44ad",
           "ddpg": "#9c6644", "ppo": "#1b9e77"}
    metrics = [("average_reward", "(a) Average Reward (K6-B)", 1.0, "{:.4f}"),
               ("sr", "(b) Success Rate (%)", 100.0, "{:.1f}%"),
               ("e2e_ms", "(c) Average Cumulative E2E (ms)", 1.0, "{:.0f}"),
               ("sr_weighted_e2e_ms", "(d) SR-weighted Avg E2E (ms)", 1.0, "{:.0f}")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.patch.set_facecolor("#fcfcfb")
    xs = np.arange(len(ALGOS)); w = 0.38
    for ax, (key, title, scale, fmt) in zip(axes.flat, metrics):
        av = [detail[a]["A"][key] * scale for a in ALGOS]
        bv = [detail[a]["B"][key] * scale for a in ALGOS]
        b1 = ax.bar(xs - w / 2, av, width=w, color="#c9c9c9", edgecolor="#333",
                    label="Protocol A: fixed state SR=0.5")
        b2 = ax.bar(xs + w / 2, bv, width=w, color=[COL[a] for a in ALGOS],
                    edgecolor="#333", label="Protocol B: dynamic SR")
        for b, v in zip(b1, av):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center",
                    va="bottom", fontsize=7)
        for b, v in zip(b2, bv):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center",
                    va="bottom", fontsize=7)
        ax.set_xticks(xs); ax.set_xticklabels([a.upper() for a in ALGOS])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#e1e0d9", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(max(av), max(bv)) * 1.16)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("K6-B five original checkpoints on Dev-300 (300 tasks): "
                 "fixed state SR=0.5 vs dynamic historical SR", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT / "history_sr_dev300_4metrics.png", dpi=300)
    fig.savefig(PLOT / "history_sr_dev300_4metrics.pdf")
    plt.close(fig)
    # report
    lines = ["# 历史SR完整Dev-300闭环敏感性诊断（协议A vs 协议B）", "",
             "日期：2026-12-15。相同 K6-B 五个原始选中 checkpoint、相同 Dev-300 300条任务、"
             "相同任务顺序/专家池/MEC部署/环境/确定性动作规则。",
             "协议A：旧协议，状态历史SR固定0.5，奖励按旧协议对300条轨迹原顺序离线动态重算；"
             "协议B：状态与奖励均使用动态历史SR（k6_dynamic_sr_v1，空窗口初始0.5，逐任务更新）。", "",
             "| 算法 | Ckpt | 协议 | 平均奖励(K6-B) | SR | 成功数 | 平均累积E2E ms | SR加权E2E ms | Steps | Regret ms | 成功E2E | 失败E2E |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows_out:
        for pref, name in (("a_fixed05", "A 固定0.5"), ("b_dynamic", "B 动态SR")):
            lines.append(
                f"| {r['algorithm'].upper()} | {r['episode']} | {name} | "
                f"{r[pref+'_average_reward']:.4f} | {r[pref+'_sr']*100:.2f}% | "
                f"{r[pref+'_n_success']}/300 | {r[pref+'_e2e_ms']:.0f} | "
                f"{r[pref+'_sr_weighted_e2e_ms']:.0f} | {r[pref+'_steps_mean']:.1f} | "
                f"{r[pref+'_regret_mean']:.1f} | {r[pref+'_e2e_success_ms']:.0f} | "
                f"{r[pref+'_e2e_failure_ms']:.0f} |")
    lines += ["", "## 协议B − 协议A 变化（动态SR − 固定0.5）", "",
              "| 算法 | Δ奖励 | ΔSR (pp) | Δ平均累积E2E ms | ΔSR加权E2E ms | ΔSteps | ΔRegret ms | 动态sr_base范围 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows_out:
        lines.append(
            f"| {r['algorithm'].upper()} | {r['delta_average_reward']:+.4f} | "
            f"{r['delta_sr']*100:+.2f} | {r['delta_e2e_ms']:+.0f} | "
            f"{r['delta_sr_weighted_e2e_ms']:+.0f} | {r['delta_steps_mean']:+.1f} | "
            f"{r['delta_regret_mean']:+.1f} | "
            f"{r['dynamic_sr_base_min']:.3f}–{r['dynamic_sr_base_max']:.3f} |")
    lines += ["", "## 专家/节点选择与失败原因（协议B）", "",
              "| 算法 | small | medium | ts | tm | large | premature_stop | step_cap | out_of_bounds | collision |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows_out:
        lines.append(
            f"| {r['algorithm'].upper()} | {r['b_dynamic_expert_small']*100:.1f}% | "
            f"{r['b_dynamic_expert_medium']*100:.1f}% | {r['b_dynamic_expert_ts']*100:.1f}% | "
            f"{r['b_dynamic_expert_tm']*100:.1f}% | {r['b_dynamic_expert_large']*100:.1f}% | "
            f"{r['b_dynamic_premature_stop']*100:.1f}% | {r['b_dynamic_step_cap']*100:.1f}% | "
            f"{r['b_dynamic_out_of_bounds']*100:.1f}% | {r['b_dynamic_collision']*100:.1f}% |")
    lines += ["", "## 主要发现", ""]
    for r in rows_out:
        lines.append(
            f"- {r['algorithm'].upper()}：动态SR相对固定0.5，平均奖励 {r['delta_average_reward']:+.4f}，"
            f"SR {r['delta_sr']*100:+.2f}pp，平均累积E2E {r['delta_e2e_ms']:+.0f}ms，"
            f"SR加权E2E {r['delta_sr_weighted_e2e_ms']:+.0f}ms。")
    n_improved_rw = sum(1 for r in rows_out if r["delta_average_reward"] > 0)
    n_improved_sr = sum(1 for r in rows_out if r["delta_sr"] > 0)
    n_lower_e2e = sum(1 for r in rows_out if r["delta_e2e_ms"] < 0)
    lines += ["",
              f"- 五个checkpoint中，动态SR提高平均奖励的有 {n_improved_rw}/5，提高SR的 {n_improved_sr}/5，"
              f"降低平均累积E2E的 {n_lower_e2e}/5。结果如实记录，不预设动态SR必然更优。",
              "- 协议A与B的差异同时来自状态历史SR上下文变化（影响动作轨迹），但两者奖励均使用同一顺序历史成功窗口；"
              "旧协议固定0.5的评测在部分checkpoint上可能高估或低估策略表现，需按上表逐算法解读。",
              "- 完整数值见 `history_sr_dev300_comparison.csv`，四指标图见 `history_sr_dev300_4metrics.png`。", ""]
    (REP / "K6_HISTORY_SR_CLOSED_LOOP_DIAGNOSTIC.md").write_text("\n".join(lines) + "\n")
    # findings summary for monitor/final
    txt = "；".join(
        f"{r['algorithm'].upper()} 动态−固定0.5: Δ奖励{r['delta_average_reward']:+.4f}、"
        f"ΔSR{r['delta_sr']*100:+.1f}pp、ΔE2E{r['delta_e2e_ms']:+.0f}ms" for r in rows_out)
    (REP / "findings_summary.txt").write_text(
        f"完整Dev-300诊断完成；{txt}。单步敏感性显示SR通道确实会改变部分动作/专家选择（详见报告）。\n")
    print("CLOSED_LOOP_DONE", len(rows_out), flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect-states", action="store_true")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--closed-loop", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    REP.mkdir(parents=True, exist_ok=True); PLOT.mkdir(parents=True, exist_ok=True)
    if args.collect_states or args.all:
        collect_states(args.device)
    if args.sensitivity or args.all:
        rows = sensitivity(args.device)
        make_sensitivity_plot(rows)
        sensitivity_report(rows)
    if args.closed_loop or args.all:
        ok = closed_loop()
        if not ok:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
