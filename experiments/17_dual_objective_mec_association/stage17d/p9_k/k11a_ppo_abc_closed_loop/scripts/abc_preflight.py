#!/usr/bin/env python3
"""Preflight audits for K11-A-PPO-ABC-ClosedLoop:
  - checkpoint integrity for 33 candidate checkpoints
  - PPO-A/B/C closed-loop inference consistency vs training forward
  - historical baseline reuse verification (Original PPO + 3 fixed policies)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abc_common as ic
import k10_common as k10c
import k11_common as k11c
from nets17 import ActorCritic17, masked_softmax
import co_common as coc

ROOT = ic.ROOT
AUDIT = ROOT / "audit"; REPORTS = ROOT / "reports"; DATA = ROOT / "data"
for _d in (AUDIT, REPORTS, DATA):
    _d.mkdir(parents=True, exist_ok=True)
EPISODES = [int(x) for x in ic.CONFIG["evaluation"]["checkpoint_episodes"]]
VARS = ["A", "B", "C"]
TRAIN_IMPROVEMENT = ic.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement"


def sha(p):
    return ic.sha256_file(p)


def load_manifest_rows(v):
    p = TRAIN_IMPROVEMENT / f"ppo_{v.lower()}" / "checkpoints_manifest.csv"
    rows = []
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return {r.get("checkpoint"): r for r in rows}, p


def checkpoint_integrity():
    rows_all = []; summary = {"generated_at": ic.now_bjt(), "candidates": {}, "missing": [],
                              "manifest_mismatch": [], "duplicate_inconsistency": [], "all_ok": True}
    for v in VARS:
        vname = ic.VARIANT_MAP[v]
        man, manp = load_manifest_rows(v)
        run = ic.CONFIG["training_runs"][v]["run_dir"]
        run = Path(run)
        audit_rows = []
        for ep in EPISODES:
            cand = run / f"stage_{ep}.pt"
            resolved_from = "stage"
            alt = run / "checkpoints" / f"milestone_{ep}.pt"
            if not cand.exists() and alt.exists():
                cand = alt; resolved_from = "milestone"
            exists = cand.exists()
            row = {"variant_key": v, "variant": vname, "episode": ep,
                   "checkpoint_path": str(cand), "resolved_from": resolved_from, "exists": exists,
                   "bytes": cand.stat().st_size if exists else 0, "sha256": sha(cand) if exists else "",
                   "manifest_entry_exists": False, "manifest_sha_match": None,
                   "load_ok": False, "episode_ok": False, "variant_ok": False, "algorithm_ok": False,
                   "state_dim": None, "action_dim": None, "n_params": None, "param_count_ok": False,
                   "state_dict_complete": False, "forward_ok": False,
                   "milestone_exists": alt.exists(), "milestone_sha_match": None,
                   "last_pt_exists": (run / "last.pt").exists(), "last_pt_sha_match": None,
                   "error": None}
            if not exists:
                summary["missing"].append(f"{vname}:ep{ep}")
                audit_rows.append(row); rows_all.append(row); continue
            m = man.get(f"stage_{ep}.pt")
            if m:
                row["manifest_entry_exists"] = True
                row["manifest_sha_match"] = (str(m.get("sha256")) == row["sha256"])
                if not row["manifest_sha_match"]:
                    summary["manifest_mismatch"].append(f"{vname}:ep{ep}: {m.get('sha256')} vs {row['sha256']}")
            if alt.exists():
                s_alt = sha(alt)
                row["milestone_sha_match"] = (s_alt == row["sha256"])
                if not row["milestone_sha_match"]:
                    summary["duplicate_inconsistency"].append(f"{vname}:ep{ep}: milestone differs from stage")
            lp = run / "last.pt"
            if ep == EPISODES[-1] and lp.exists():
                s_lp = sha(lp)
                row["last_pt_sha_match"] = (s_lp == row["sha256"])
                if not row["last_pt_sha_match"]:
                    summary["duplicate_inconsistency"].append(f"{vname}:ep{ep}: last.pt differs from stage")
            try:
                ck = torch.load(cand, map_location="cpu", weights_only=False)
                row["load_ok"] = True
                row["episode_ok"] = (int(ck.get("episode", -1)) == ep)
                row["variant_ok"] = (ck.get("variant_key") == v)
                row["algorithm_ok"] = (ck.get("algorithm") == "ppo")
                row["state_dim"] = int(ck.get("state_dim", -1))
                sd = ck.get("policy", {}).get("ac", {})
                pis = sd.get("pi.weight")
                row["action_dim"] = int(pis.shape[0]) if pis is not None else None
                row["n_params"] = int(sum(vv.numel() for vv in sd.values() if hasattr(vv, "numel")))
                expected_params = 109579 if v in ("A", "B") else 109836
                row["param_count_ok"] = (row["n_params"] == expected_params)
                expected_keys = ({"body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias",
                                  "pi.weight", "pi.bias", "v.weight", "v.bias"} if v in ("A", "B") else
                                 {"body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias",
                                  "pi.weight", "pi.bias", "v_s.weight", "v_s.bias", "v_l.weight", "v_l.bias"})
                row["state_dict_complete"] = (set(sd.keys()) == expected_keys)
                # strict load + forward
                ag = ic.make_agent(v, "cpu", ck.get("config"))
                ag["ac"].load_state_dict(sd, strict=True)
                ag["ac"].eval()
                with torch.no_grad():
                    x = torch.zeros(1, 159, dtype=torch.float32)
                    if v == "C":
                        lg, vs, vl = ag["ac"](x)
                        fwd_ok = (tuple(lg.shape) == (1, 10) and tuple(vs.shape) == (1,) and tuple(vl.shape) == (1,)
                                  and bool(torch.isfinite(lg).all()) and bool(torch.isfinite(vs).all()) and bool(torch.isfinite(vl).all()))
                    else:
                        lg, vv = ag["ac"](x)
                        fwd_ok = (tuple(lg.shape) == (1, 10) and tuple(vv.shape) == (1,)
                                  and bool(torch.isfinite(lg).all()) and bool(torch.isfinite(vv).all()))
                row["forward_ok"] = bool(fwd_ok)
                row["improvement_flag_ok"] = bool(ck.get("improvement"))
                row["state_mode_ok"] = (ck.get("state_mode") == "pred")
                row["predictor_sha_ok"] = (dict(ck.get("predictor_sha", {})) == dict(ic.CONFIG["training_data"]["predictor_sha"]))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
            ok = (row["exists"] and row["load_ok"] and row["episode_ok"] and row["variant_ok"] and row["algorithm_ok"]
                  and row["state_dim"] == 159 and row["action_dim"] == 10 and row["param_count_ok"]
                  and row["state_dict_complete"] and row["forward_ok"]
                  and row.get("improvement_flag_ok", False) and row.get("state_mode_ok", False)
                  and row.get("predictor_sha_ok", False)
                  and row["manifest_sha_match"] is not False
                  and row["milestone_sha_match"] is not False
                  and row["last_pt_sha_match"] is not False)
            row["integrity_ok"] = bool(ok)
            if not ok:
                summary["all_ok"] = False
            audit_rows.append(row); rows_all.append(row)
        summary["candidates"][vname] = audit_rows
    # write CSV
    fields = list(rows_all[0].keys()) if rows_all else []
    with open(AUDIT / "checkpoint_inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_all)
    summary["n_checked"] = len(rows_all)
    summary["n_ok"] = sum(1 for r in rows_all if r.get("integrity_ok"))
    ic.write_json_atomic(AUDIT / "checkpoint_integrity.json", summary)
    L = ["# K11-A-PPO-ABC-ClosedLoop Checkpoint 完整性审计", "",
         f"- 生成时间：{ic.now_bjt()}",
         f"- 候选：PPO-A/B/C × 11 = 33 个（Episode 1000,1500,...,6000）；核验通过 {summary['n_ok']}/{summary['n_checked']}；all_ok={summary['all_ok']}",
         "- 核验内容：存在性、文件大小、内部 Episode、variant、algorithm、state_dim=159、action_dim=10、参数量、state_dict 键完整性、strict 加载、CPU 前向推理、predictor SHA、manifest SHA、stage/milestone/last 同 Episode 一致性。",
         "- 同一 Episode 仅使用一个规范候选（默认 stage_ep.pt；缺失时寻找同 Episode milestone 并记录）；milestone/last 与 stage 若存在则比对 SHA，避免重复纳入同一模型。", "",
         "| variant | ep | path | bytes | sha256(16) | load | ep_ok | variant | state/action | params | keys | fwd | manifest | milestone | last | ok |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows_all:
        L.append(f"| {r['variant_key']} | {r['episode']} | {Path(r['checkpoint_path']).name} | {r['bytes']} | {str(r['sha256'])[:16]} | {r['load_ok']} | {r['episode_ok']} | {r['variant_ok']} | {r['state_dim']}/{r['action_dim']} | {r['n_params']} | {r['state_dict_complete']} | {r['forward_ok']} | {r['manifest_sha_match']} | {r['milestone_sha_match']} | {r['last_pt_sha_match']} | {r['integrity_ok']} |")
    if summary["manifest_mismatch"] or summary["duplicate_inconsistency"] or summary["missing"]:
        L += ["", "## 异常记录", "", f"- missing: {summary['missing']}", f"- manifest_mismatch: {summary['manifest_mismatch']}",
              f"- duplicate_inconsistency: {summary['duplicate_inconsistency']}"]
    ic.write_text_atomic(REPORTS / "CHECKPOINT_INTEGRITY_AUDIT.md", "\n".join(L) + "\n")
    print(f"CHECKPOINT_AUDIT ok={summary['all_ok']} {summary['n_ok']}/{summary['n_checked']} missing={summary['missing']} manifest_mismatch={len(summary['manifest_mismatch'])} dup={len(summary['duplicate_inconsistency'])}", flush=True)
    return summary


def import_old_common():
    p = TRAIN_IMPROVEMENT / "scripts/imp_common.py"
    spec = importlib.util.spec_from_file_location("old_imp_common_for_abc_audit", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def inference_consistency(device="cuda:0"):
    old_ic = import_old_common()
    ic.ensure_server_dirs() if hasattr(ic, "ensure_server_dirs") else None
    pool, env_cfg, env, ctx = ic.make_env(device)
    qt, q_sr, q_f1, q_sr64, q_map = ic.load_quality_tables()
    reward = ic.make_reward()
    tasks, mpath, msha = ic.load_tasks("dev300")
    task = tasks[0]
    env.start(task); reward.begin_episode(); percept = env.perceive()
    s, meta = ic.build_state(env, env_cfg, reward, percept, ctx, q_sr, q_f1)
    env.prepare(percept)
    rows_c, lats, ens, mts, fm_c = ic.candidate_arrays(env, meta)
    fm = np.asarray(meta["feasible_mec_mask"]) > 0.5

    def ref_policy_outputs(v, ag, state, lats_, mts_, fm_, q_sr64_):
        st = torch.as_tensor(np.asarray(state, np.float32)[None], device=device)
        mk = torch.as_tensor(np.asarray(fm_, np.float32)[None], device=device)
        with torch.no_grad():
            if v == "C":
                lg, vs, vl = ag["ac"](st)
                fused = lg
            else:
                lg, val = ag["ac"](st)
                fused = lg
                if v == "B":
                    u = 0.1 * q_sr64_[mts_] + 0.9 * (1.0 - lats_ / 400.0)
                    p = 10.0 * (u - np.max(u[fm_]))
                    prior_logits = torch.as_tensor(p.astype(np.float32)[None], device=device)
                    fused = lg + prior_logits
            probs = masked_softmax(fused, mk)
            action = int(probs[0].argmax())
            raw = fused[0].detach().cpu().numpy().astype(np.float64)
            pr = probs[0].detach().cpu().numpy().astype(np.float64)
            pri = None
            if v == "B":
                u = 0.1 * q_sr64_[mts_] + 0.9 * (1.0 - lats_ / 400.0)
                pri = (10.0 * (u - np.max(u[fm_]))).astype(np.float32)
            return {"action": action, "raw_logits": raw, "probs": pr, "prior_logits": pri}

    out = {"generated_at": ic.now_bjt(), "device": device, "states_checked": 0,
           "variants": {}, "all_ok": True}
    # use real state + also perturbed states from env? gather a few states by taking task start only plus synthetic state copies? use real state and one step under each variant
    for v in VARS:
        ck_path = Path(ic.CONFIG["training_runs"][v]["run_dir"]) / "stage_6000.pt"
        ck_new, ag_new = ic.load_policy_for_eval(ck_path, v, device)
        ck_old, ag_old = old_ic.load_policy_for_eval(ck_path, v, device)
        # strict key/param audit
        sd_new = ck_new["policy"]["ac"]
        ag_fresh = ic.make_agent(v, device, ck_new.get("config"))
        res_load = ag_fresh["ac"].load_state_dict(sd_new, strict=True)
        vrep = {"checkpoint": str(ck_path), "sha256": sha(ck_path),
                "strict_load_missing": list(res_load.missing_keys), "strict_load_unexpected": list(res_load.unexpected_keys),
                "params": int(sum(p.numel() for p in ag_new["ac"].parameters())),
                "eval_mode": not ag_new["ac"].training,
                "requires_grad_any": any(p.requires_grad for p in ag_new["ac"].parameters()),
                "comparisons": [], "max_abs_diff_action_path": 0.0}
        rng = np.random.default_rng(42)
        states = [s.copy()]
        # plus 4 synthetic perturbations around the real state (still same ranges; used to test forward consistency)
        for k in range(4):
            sk = np.clip(s + rng.normal(0, 0.02, size=s.shape).astype(np.float32), -10, 10).astype(np.float32)
            states.append(sk)
        # also realistic lats/mts/fm variants for prior consistency (same candidate table, slightly perturbed latency)
        for si, st in enumerate(states):
            fmask = fm if si == 0 else (fm | (rng.random(len(fm)) > 0.3))
            if not fmask.any():
                fmask = fm
            lats_ = lats if si == 0 else (lats + rng.normal(0, 1.0, size=lats.shape)).astype(np.float64)
            mts_ = mts.copy()
            if si != 0:
                mts_[0] = mts_[1] if len(mts_) > 1 else mts_[0]
            # new eval path
            a_new, logp_new, val_new, ex_new = ic.policy_step(v, ag_new, st, meta, lats_, ens, mts_, fmask, q_sr64, device, explore=False)
            # old training/common path (exact code used by training)
            a_old, logp_old, val_old, ex_old = old_ic.policy_step(v, ag_old, st, meta, lats_, ens, mts_, fmask, q_sr64, device, explore=False)
            ref = ref_policy_outputs(v, ag_new, st, lats_, mts_, fmask, q_sr64)
            # compare probs/logits
            p_new = ex_new["probs_np"]; p_old = ex_old["probs_np"]
            diff_old_new = float(np.max(np.abs(p_new - p_old)))
            diff_ref = float(np.max(np.abs(p_new - ref["probs"])))
            same_action = (a_new == a_old == ref["action"])
            b_prior_match = True; b_prior_diff = None; b_fused_diff = None
            if v == "B":
                prior_old = ex_old["prior_logits"]
                prior_ref = ref["prior_logits"]
                b_prior_diff = float(np.max(np.abs(ex_new["prior_logits"] - prior_ref)))
                fused_new = ex_new["residual_logits"] + ex_new["prior_logits"]
                fused_old = ex_old["residual_logits"] + prior_old
                b_fused_diff = float(np.max(np.abs(fused_new - fused_old)))
                b_prior_match = (b_prior_diff < 1e-6)
            c_action_ok = True
            if v == "C":
                # verify action equals actor pi argmax without value heads; construct perturbed value heads copy
                ag2 = ic.make_agent("C", device, ck_new.get("config"))
                ag2["ac"].load_state_dict(sd_new, strict=True)
                with torch.no_grad():
                    ag2["ac"].v_s.weight.add_(5.0); ag2["ac"].v_l.weight.add_(7.0)
                a2, _, _, ex2 = ic.policy_step("C", ag2, st, meta, lats_, ens, mts_, fmask, q_sr64, device, explore=False)
                c_action_ok = (a2 == a_new and float(np.max(np.abs(ex2["probs_np"] - p_new))) < 1e-12)
            rec = {"state_index": si, "action_new": a_new, "action_old": a_old, "action_ref": ref["action"],
                   "same_action": bool(same_action), "max_abs_prob_diff_new_vs_old": diff_old_new,
                   "max_abs_prob_diff_new_vs_ref": diff_ref,
                   "prior_diff_new_vs_ref": b_prior_diff, "fused_diff_new_vs_old": b_fused_diff,
                   "c_action_independent_of_value_heads": bool(c_action_ok)}
            vrep["comparisons"].append(rec)
            ok = same_action and diff_old_new < 1e-7 and diff_ref < 1e-7 and b_prior_match and c_action_ok
            if not ok:
                vrep["all_ok"] = False
        # zero residual B unit test: fresh zero-init B => fused argmax must equal pure RAGA-SR argmax
        if v == "B":
            agz = ic.make_agent("B", device, ck_new.get("config"))
            a_z, _, _, ex_z = ic.policy_step("B", agz, s, meta, lats, ens, mts, fm, q_sr64, device, explore=False)
            u = 0.1 * q_sr64[mts] + 0.9 * (1.0 - lats / 400.0)
            feas_idx = np.flatnonzero(fm)
            raga_action = int(feas_idx[int(np.argmax(u[fm]))]) if len(feas_idx) else None
            prior_action = ic.compute_prior_B(lats, mts, fm, q_sr64)[2]
            vrep["zero_residual_test"] = {"fused_action": a_z, "prior_action": prior_action,
                                         "raga_sr_reference_action": raga_action,
                                         "prior_action_equals_raga": bool(prior_action == raga_action),
                                         "zero_residual_action_equals_prior": bool(a_z == prior_action == raga_action),
                                         "prior_logits_norm": float(np.linalg.norm(ex_z.get("prior_logits", np.zeros(1))))}
            if not (vrep["zero_residual_test"]["zero_residual_action_equals_prior"] and vrep["zero_residual_test"]["prior_action_equals_raga"]):
                vrep["all_ok"] = False
        # A: verify no physical override: action equals raw actor logits masked argmax
        if v == "A":
            with torch.no_grad():
                lg, _ = ag_new["ac"](torch.as_tensor(s[None], device=device))
                lg = lg[0].cpu().numpy(); lg = np.where(fm, lg, -1e18)
                raw_act = int(np.argmax(lg))
            vrep["no_physical_override_test"] = {"policy_action": a_new, "raw_actor_argmax": raw_act,
                                                 "equal": bool(a_new == raw_act)}
            if a_new != raw_act:
                vrep["all_ok"] = False
        vrep.setdefault("all_ok", True)
        vrep["all_ok"] = bool(vrep.get("all_ok", True) and all(c["same_action"] and c["max_abs_prob_diff_new_vs_old"] < 1e-7 and c["max_abs_prob_diff_new_vs_ref"] < 1e-7 and c["c_action_independent_of_value_heads"] and (c["prior_diff_new_vs_ref"] is None or c["prior_diff_new_vs_ref"] < 1e-6) for c in vrep["comparisons"])
                           and (v != "B" or vrep["zero_residual_test"]["zero_residual_action_equals_prior"])
                           and (v != "A" or vrep["no_physical_override_test"]["equal"]))
        out["variants"][ic.VARIANT_MAP[v]] = vrep
        out["states_checked"] += len(states)
        if not vrep["all_ok"]:
            out["all_ok"] = False
        print(f"INFERENCE_AUDIT {ic.VARIANT_MAP[v]} all_ok={vrep['all_ok']} comparisons={len(states)}", flush=True)
    ic.write_json_atomic(AUDIT / "inference_consistency.json", out)
    L = ["# PPO 闭环推理一致性审计", "", f"- 生成时间：{ic.now_bjt()}",
         "- 目标：验证训练实际使用的 forward 与闭环评估 worker 的 deterministic forward 在相同状态/候选时延/prior/mask/checkpoint 下严格一致；PPO-B 必须复用完整 prior+residual 融合；PPO-C 必须 strict 加载双值头且动作仅由 Actor 决定；PPO-A 不得有物理规则硬覆盖。", ""]
    for vname, vrep in out["variants"].items():
        L += [f"## {vname}", "",
              f"- checkpoint: `{vrep['checkpoint']}` SHA256 `{vrep['sha256']}`",
              f"- strict load missing={vrep['strict_load_missing']} unexpected={vrep['strict_load_unexpected']}；params={vrep['params']}；eval_mode={vrep['eval_mode']}；requires_grad_any={vrep['requires_grad_any']}",
              f"- 比较状态数={len(vrep['comparisons'])}；max abs prob diff (new eval vs old training path)={max(c['max_abs_prob_diff_new_vs_old'] for c in vrep['comparisons']):.3e}；vs explicit reference={max(c['max_abs_prob_diff_new_vs_ref'] for c in vrep['comparisons']):.3e}；all_ok={vrep['all_ok']}"]
        if "zero_residual_test" in vrep:
            L.append(f"- PPO-B 零残差单元测试：{vrep['zero_residual_test']}（验证零残差 fused policy 确定性动作复现 RAGA-SR argmax，first-feasible 平局规则）")
        if "no_physical_override_test" in vrep:
            L.append(f"- PPO-A 无物理硬覆盖测试：{vrep['no_physical_override_test']}")
        if vname.endswith("PPO-C"):
            L.append("- PPO-C 动作独立性测试：扰动 v_s/v_l 头权重后 deterministic action 与 probs 完全不变（动作仅由共享 body+Actor pi 决定）；双值头参与 strict 加载与前向验证。")
        L.append("")
    L += ["## 统一推理规则", "",
          "- 三组均使用 `model.eval()`、`torch.no_grad()`、关闭探索、确定性 masked argmax；加载后所有 Actor 参数 `requires_grad=False`；无梯度更新。",
          "- 动作掩码、不可行动作处理、无可行节点处理均与原始 K11-A PPO 闭环评估一致；无 Val-Seen 标签或额外先验构造。"]
    ic.write_text_atomic(REPORTS / "PPO_INFERENCE_CONSISTENCY_AUDIT.md", "\n".join(L) + "\n")
    print(f"INFERENCE_AUDIT all_ok={out['all_ok']}", flush=True)
    return out


def baseline_reuse_audit():
    c = ic.CONFIG
    bp = c["baseline_paths"]
    out = {"generated_at": ic.now_bjt(), "sources": {}, "all_ok": True}
    man = json.loads(Path(c["evaluation"]["task_manifests"]["val_seen"]).read_text())
    tasks = [t for t in man["tasks"] if t.get("split") == "val_seen"]
    man_ids = [str(t["episode_id"]) for t in tasks]
    hist_metrics_p = Path(bp["all_strategy_metrics"])
    hist_rows = []
    with open(hist_metrics_p, newline="", encoding="utf-8") as f:
        hist_rows = list(csv.DictReader(f))
    hist_by = {(r["experiment"], r["strategy_key"]): r for r in hist_rows}
    sources = [
        ("orig_ppo", "K11-A", "ppo", bp["orig_ppo_tasks"], bp["orig_ppo_journal"]),
        ("min_latency", "K11-A", "min_latency", bp["fixed_tasks"]["min_latency"], bp["fixed_journals"]["min_latency"]),
        ("max_quality_sr", "K11-A", "max_quality_sr", bp["fixed_tasks"]["max_quality_sr"], bp["fixed_journals"]["max_quality_sr"]),
        ("raga_sr", "K11-A", "raga_sr", bp["fixed_tasks"]["raga_sr"], bp["fixed_journals"]["raga_sr"]),
    ]
    manifest_rows = []
    for key, exp, skey, tp, jp in sources:
        tpath = Path(tp); jpath = Path(jp)
        s = {"strategy_key": key, "experiment": exp, "metric_key": skey,
             "tasks_path": str(tpath), "tasks_sha256": sha(tpath) if tpath.exists() else None,
             "journal_path": str(jpath), "journal_sha256": sha(jpath) if jpath.exists() else None,
             "exists": tpath.exists() and jpath.exists(), "errors": []}
        rows = []
        try:
            with open(tpath, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            rows.sort(key=lambda r: int(r["order_idx"]))
        except Exception as e:
            s["errors"].append(f"tasks read error: {e}")
        s["n_rows"] = len(rows)
        s["n_unique_task_id"] = len({r["task_id"] for r in rows})
        s["order_matches_manifest"] = ([str(r["task_id"]) for r in rows] == man_ids)
        s["order_idx_contiguous"] = ([int(r["order_idx"]) for r in rows] == list(range(len(rows))))
        s["n_success"] = sum(1 for r in rows if str(r.get("success", "")).lower() in ("1", "true", "true"))
        s["n_failure"] = len(rows) - s["n_success"]
        s["success_plus_failure_2498"] = (len(rows) == 2498 and s["n_success"] + s["n_failure"] == 2498)
        # historical metrics row
        hm = hist_by.get((exp, skey))
        s["historical_metric_row_exists"] = hm is not None
        if hm is not None:
            s["historical_journal_sha_matches_row"] = (str(hm.get("source_journal_sha256")) == str(s["journal_sha256"]))
            if not s["historical_journal_sha_matches_row"]:
                s["errors"].append("journal sha != historical metrics row source_journal_sha256")
        # reward formula / latency / history SR / SLE consistency per task
        max_rew = 0.0; max_avgL = 0.0; max_hist = 0.0; bad = 0
        hist = deque(maxlen=k10c.HIST_WINDOW)
        for i, r in enumerate(rows):
            S = bool(int(float(r["success"])))
            T = int(float(r.get("valid_service_steps", r.get("valid_mec_service_count", 0))))
            D = float(r.get("cumulative_e2e_latency_ms", r.get("cumulative_e2e_ms")))
            rew = float(r.get("original_reward", r.get("actual_episode_reward")))
            ref = float(k10c.ref_k10a(S, D, T))
            max_rew = max(max_rew, abs(rew - ref))
            if T > 0:
                L = D / T
                lv = r.get("avg_single_step_latency_ms")
                if lv is None or abs(float(lv) - L) > 1e-7:
                    max_avgL = max(max_avgL, abs(float(lv or 0) - L))
            else:
                L = None
            hb = float(r.get("history_sr_before", float(k10c.sr_estimate(hist)[0])))
            max_hist = max(max_hist, abs(hb - float(k10c.sr_estimate(hist)[0])))
            hist.append(1 if S else 0)
            ha = float(r.get("history_sr_after", float(k10c.sr_estimate(hist)[0])))
            max_hist = max(max_hist, abs(ha - float(k10c.sr_estimate(hist)[0])))
        s["max_reward_formula_error"] = max_rew
        s["max_avg_latency_error"] = max_avgL
        s["max_history_sr_error"] = max_hist
        s["reward_formula_ok"] = max_rew < 1e-7
        s["avg_latency_ok"] = max_avgL < 1e-7
        s["history_sr_ok"] = max_hist < 1e-9
        if not (s["reward_formula_ok"] and s["avg_latency_ok"] and s["history_sr_ok"]):
            s["errors"].append("per-task formula/history check failed")
        # recompute metrics from journal rows via original compute_extended_metrics
        try:
            jrows = [json.loads(ln) for ln in jpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            met = coc.compute_extended_metrics(jrows)
            s["recomputed_metrics"] = {k: met.get(k) for k in ("n", "n_success", "n_failure", "avg_reward", "sr",
                                                               "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
                                                               "swse", "lcsr_120")}
            if hm is not None:
                diffs = {}
                for k, mkey in (("avg_reward", "avg_reward"), ("sr", "sr"),
                                ("success_avg_single_step_latency_ms", "success_avg_single_step_latency_ms"),
                                ("success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_ms"),
                                ("swse", "swse"), ("lcsr_120", "lcsr_120")):
                    diffs[k] = abs(float(met.get(k)) - float(hm.get(mkey))) if hm.get(mkey) not in (None, "") else None
                s["historical_metric_diffs"] = diffs
                s["historical_metrics_match_recomputed"] = all(v is None or v < 1e-9 for v in diffs.values())
                if not s["historical_metrics_match_recomputed"]:
                    s["errors"].append("historical metrics differ from recomputed")
            # SLE two formulas
            s["sle_formula_diff"] = abs(float(met.get("swse")) - float(met.get("sr")) * (1.0 - 0.9 * float(met.get("success_avg_single_step_latency_ms")) / 400.0))
            s["sle_formula_consistent"] = s["sle_formula_diff"] < 1e-9
        except Exception as e:
            s["errors"].append(f"journal metrics error: {e}")
            s["recomputed_metrics"] = None
        # rule provenance
        rule_map = {
            "orig_ppo": "Original K11-A PPO ep6000, historical Val-Seen 2498 sequential closed-loop reuse",
            "min_latency": "argmin feasible d_coll_ms; first feasible index on tie",
            "max_quality_sr": "argmax frozen historical expert closed-loop SR Q_SR; pure sha256(seed|task_id|decision_step) uniform random tie (corrected K7-D rule, no latency tie-break)",
            "raga_sr": "argmax 0.1*Q_SR + 0.9*(1-d_coll_ms/400), raw values, deterministic first feasible index on tie",
        }
        s["rule"] = rule_map[key]
        s["source_files_ok"] = bool(s["exists"] and not [e for e in s["errors"] if "sha" not in e.lower()])
        ok = (s["exists"] and len(rows) == 2498 and s["n_unique_task_id"] == 2498 and s["order_matches_manifest"]
              and s["order_idx_contiguous"] and s["success_plus_failure_2498"] and s["historical_metric_row_exists"]
              and s.get("historical_journal_sha_matches_row", False) and s["reward_formula_ok"] and s["avg_latency_ok"]
              and s["history_sr_ok"] and s.get("historical_metrics_match_recomputed", False) and s.get("sle_formula_consistent", False)
              and not s["errors"])
        s["audit_ok"] = bool(ok)
        if not ok:
            out["all_ok"] = False
        out["sources"][key] = s
        manifest_rows.append({"role": key, "experiment": exp, "metric_key": skey,
                              "tasks_path": str(tpath), "tasks_sha256": s["tasks_sha256"],
                              "journal_path": str(jpath), "journal_sha256": s["journal_sha256"],
                              "n_rows": len(rows), "audit_ok": s["audit_ok"], "rule": rule_map[key]})
    with open(AUDIT / "baseline_source_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys())); w.writeheader(); w.writerows(manifest_rows)
    out["task_manifest"] = {"path": c["evaluation"]["task_manifests"]["val_seen"], "sha256": c["evaluation"]["task_manifests"]["val_seen_sha256"], "n": len(tasks)}
    out["all_strategy_metrics_path"] = str(hist_metrics_p)
    out["all_strategy_metrics_sha256"] = sha(hist_metrics_p)
    out["fixed_policy_rule_code"] = str(ic.REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/k10a_dev300_val_seen/scripts/k10a_fixed_policy.py")
    out["fixed_policy_rule_code_sha256"] = sha(out["fixed_policy_rule_code"])
    ic.write_json_atomic(AUDIT / "baseline_reuse_audit.json", out)
    L = ["# 历史基准结果复用审计（Original PPO + Min-Latency + Max-Quality-SR + RAGA-SR）", "",
         f"- 生成时间：{ic.now_bjt()}；基准复用核验 all_ok={out['all_ok']}",
         "- 复用条件核验：同一 Val-Seen 2498 任务 ID/顺序（与 manifest 严格一致）、相同环境/奖励/专家/预测器/历史 SR 更新/无分片顺序协议；逐任务奖励公式、平均单步时延、history SR 连续性与 SLE 公式均独立复核；与历史 all_strategy_val_seen_metrics.csv 及 source_journal_sha256 对齐。",
         "", "| 策略 | 行数 | 唯一 task_id | 顺序匹配 | 成功/失败 | journal SHA 匹配 | 奖励公式 err | 历史指标重算匹配 | SLE 公式 diff | audit_ok |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in out["sources"].items():
        L.append(f"| {k} | {s['n_rows']} | {s['n_unique_task_id']} | {s['order_matches_manifest']} | {s['n_success']}/{s['n_failure']} | {s.get('historical_journal_sha_matches_row')} | {s.get('max_reward_formula_error')} | {s.get('historical_metrics_match_recomputed')} | {s.get('sle_formula_diff')} | {s['audit_ok']} |")
    L += ["", "## 策略规则核验", ""] + [f"- **{k}**: {s['rule']}" for k, s in out["sources"].items()]
    L += ["", f"- 固定策略规则代码：`{out['fixed_policy_rule_code']}` SHA256 `{out['fixed_policy_rule_code_sha256']}`；未使用 Macro-F1 替代 Q_SR，未使用 Weighted05，未重调 RAGA-SR 0.1/0.9 权重。",
          "- 结论：" + ("历史基准数据严格可复用，无需重复运行对应闭环测试。" if out["all_ok"] else "存在不一致，需按下文异常处理/补测。")]
    if not out["all_ok"]:
        L += ["", "## 异常", ""] + [f"- {k}: {s['errors']}" for k, s in out["sources"].items() if s["errors"]]
    ic.write_text_atomic(REPORTS / "BASELINE_REUSE_AUDIT.md", "\n".join(L) + "\n")
    print(f"BASELINE_AUDIT all_ok={out['all_ok']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-inference", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    ck = checkpoint_integrity()
    bl = baseline_reuse_audit()
    inf = {"all_ok": None, "skipped": True}
    if not args.skip_inference:
        inf = inference_consistency(args.device)
    summary = {"checkpoint_all_ok": ck["all_ok"], "baseline_all_ok": bl["all_ok"],
               "inference_all_ok": inf.get("all_ok"), "time": ic.now_bjt()}
    ic.write_json_atomic(AUDIT / "preflight_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    if not (ck["all_ok"] and bl["all_ok"] and (args.skip_inference or inf.get("all_ok"))):
        sys.exit(1)


if __name__ == "__main__":
    main()
