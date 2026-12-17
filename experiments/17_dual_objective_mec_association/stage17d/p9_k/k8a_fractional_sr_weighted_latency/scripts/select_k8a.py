#!/usr/bin/env python3
"""K8-A Dev-300 checkpoint selection.

Selection rule per task directive:
  1) exclude SR=0, anomalous metrics, or incomplete evaluation;
  2) select minimum SR-weighted average cumulative latency = D_avg / SR;
  3) exact tie -> higher SR (then smaller episode);
  4) additionally report best candidate with SR >= 50% if any (NOT used for
     formal selection; no post-hoc SR constraint filtering).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
P9K = HERE.parents[1]
REP = K8A / "reports"; REP.mkdir(parents=True, exist_ok=True)
LOGD = Path("/data/citynav_mec/logs/p9_k8a"); LOGD.mkdir(parents=True, exist_ok=True)
DEV_MANIFEST = P9K / "k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json"
EVALROOT = Path("/data/citynav_mec/runs/p9_k/k8a_eval")
TRAINROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
ALGOS = ["dqn", "sac", "td3"]
CANDIDATES = [1000, 2000, 3000, 4000, 4500, 5000]
FIXED_ETA = 25000.0
D_UPPER = 80000.0


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_rows(jp):
    rows = []
    with open(jp) as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def compute_metrics(rows, ckpt_path, algo, ep):
    n = len(rows)
    succ = [r for r in rows if r.get("success")]
    fail = [r for r in rows if not r.get("success")]
    ns, nf = len(succ), len(fail)
    sr = ns / n if n else 0.0
    D = np.asarray([float(r["d_sum_ms"]) for r in rows], float)
    steps = np.asarray([int(r["steps"]) for r in rows], float)
    sc = np.asarray([int(r["service_count"]) for r in rows], float)
    rw_off = np.asarray([float(r["reward_offline"]) for r in rows], float)
    rw_k7d = np.asarray([float(r["k7d_reference_reward"]) for r in rows], float)
    rw_online = np.asarray([float(r["reward_online"]) for r in rows], float)
    Ds = np.asarray([float(r["d_sum_ms"]) for r in succ], float) if succ else np.asarray([])
    Df = np.asarray([float(r["d_sum_ms"]) for r in fail], float) if fail else np.asarray([])
    scs = np.asarray([int(r["service_count"]) for r in succ], float) if succ else np.asarray([])
    scf = np.asarray([int(r["service_count"]) for r in fail], float) if fail else np.asarray([])
    sts = np.asarray([int(r["steps"]) for r in succ], float) if succ else np.asarray([])
    stf = np.asarray([int(r["steps"]) for r in fail], float) if fail else np.asarray([])
    tsl = D / np.maximum(sc, 1.0)
    ft = Counter(r.get("failure") for r in fail)
    out = {
        "algorithm": algo, "episode": int(ep), "method": f"k8a_{algo}_ep{ep}",
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha(ckpt_path) if Path(ckpt_path).exists() else None,
        "n": n, "n_success": ns, "n_failure": nf, "sr": sr,
        "d_avg_ms": float(D.mean()) if n else None,
        "sr_weighted_e2e_ms": (float(D.mean()) / sr) if sr > 0 else None,
        "d_success_ms": float(Ds.mean()) if ns else None,
        "d_failure_ms": float(Df.mean()) if nf else None,
        "steps_success_mean": float(sts.mean()) if ns else None,
        "steps_failure_mean": float(stf.mean()) if nf else None,
        "service_count_success_mean": float(scs.mean()) if ns else None,
        "service_count_failure_mean": float(scf.mean()) if nf else None,
        "single_step_latency_success_ratio_ms": (float(Ds.sum() / scs.sum()) if ns and scs.sum() > 0 else None),
        "single_step_latency_failure_ratio_ms": (float(Df.sum() / scf.sum()) if nf and scf.sum() > 0 else None),
        "single_step_latency_success_taskmean_ms": (float(np.mean(Ds / np.maximum(scs, 1.0))) if ns else None),
        "single_step_latency_failure_taskmean_ms": (float(np.mean(Df / np.maximum(scf, 1.0))) if nf else None),
        "single_step_latency_all_ratio_ms": (float(D.sum() / sc.sum()) if n and sc.sum() > 0 else None),
        "single_step_latency_all_taskmean_ms": float(np.mean(tsl)) if n else None,
        "k8a_fixed_eta_reward_mean": float(rw_off.mean()) if n else None,
        "k7d_reference_reward_mean": float(rw_k7d.mean()) if n else None,
        "reward_online_mean": float(rw_online.mean()) if n else None,
        "mean_abs_reward_identity_diff": float(np.max(np.abs(rw_online - rw_off))) if n else None,
        "premature_stop": ft.get("premature_stop", 0),
        "out_of_bounds": ft.get("out_of_bounds", 0),
        "step_cap": ft.get("step_cap", 0),
        "collision": ft.get("collision", 0),
        "no_feasible_mec": ft.get("no_feasible_mec", 0),
        "energy_budget_exhausted": ft.get("energy_budget_exhausted", 0),
        "invalid_mec_action": ft.get("invalid_mec_action", 0),
        "premature_stop_rate": ft.get("premature_stop", 0) / n if n else None,
        "out_of_bounds_rate": ft.get("out_of_bounds", 0) / n if n else None,
        "step_cap_rate": ft.get("step_cap", 0) / n if n else None,
        "collision_rate": ft.get("collision", 0) / n if n else None,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=["", "dqn", "sac", "td3"], default="")
    args = ap.parse_args()
    manp = REP / "K8A_SELECTED_CHECKPOINT_MANIFEST.json"
    if manp.exists():
        man = json.loads(manp.read_text())
    else:
        man = {
            "experiment": "K8-A", "protocol_eval": "k8a_dynamic_sr_v1",
            "reward_family": "K8-A", "fixed_eta_ms": FIXED_ETA,
            "dev300_manifest": str(DEV_MANIFEST),
            "dev300_manifest_sha256": sha(DEV_MANIFEST),
            "candidates": CANDIDATES,
            "selection_rule": "exclude SR=0/anomalous/incomplete; minimize SR-weighted average cumulative latency D_avg/SR; exact tie -> higher SR, then smaller episode; report best SR>=50% candidate separately but do NOT use it for formal selection",
            "selected": {}, "best_sr_ge_50": {},
            "all_selected": False,
        }
    dev_tasks = json.loads(DEV_MANIFEST.read_text())["tasks"]
    expected_ids = [t["episode_id"] for t in dev_tasks]
    all_rows = []
    status = {}
    for a in ALGOS:
        cands = []
        missing = []
        for ep in CANDIDATES:
            method = f"k8a_{a}_ep{ep}"
            d = EVALROOT / "dev300" / method
            jp = d / "journal.jsonl"
            cp = d / "complete.json"
            ckpt = TRAINROOT / f"D_{a}" / f"stage_{ep}.pt"
            if not jp.exists() or not cp.exists():
                missing.append(f"{method}:incomplete")
                continue
            try:
                rows = load_rows(jp)
                comp = json.loads(cp.read_text())
            except Exception as e:
                missing.append(f"{method}:parse_error"); continue
            order_ok = (len(rows) == len(dev_tasks)
                        and [r.get("episode_id") for r in rows] == expected_ids
                        and [r.get("order_idx") for r in rows] == list(range(len(rows))))
            if not order_ok:
                missing.append(f"{method}:order_or_count"); continue
            ck_ok = ckpt.exists() and comp.get("checkpoint_sha256") == sha(ckpt)
            comp_ok = bool(comp.get("complete")) and bool(comp.get("params_unchanged", False))
            m = compute_metrics(rows, ckpt, a, ep)
            m["evaluation_complete"] = bool(comp_ok and order_ok and ck_ok)
            m["params_unchanged"] = bool(comp.get("params_unchanged", False))
            m["order_ok"] = order_ok
            m["checkpoint_match"] = bool(ck_ok)
            exclusion = []
            if not m["evaluation_complete"]:
                exclusion.append("evaluation_incomplete_or_checkpoint_mismatch")
            if not (m["sr"] > 0):
                exclusion.append("SR=0")
            if m["mean_abs_reward_identity_diff"] is None or not math.isfinite(m["mean_abs_reward_identity_diff"]) \
                    or m["mean_abs_reward_identity_diff"] > 1e-5:
                exclusion.append("reward_identity_anomaly")
            if m["sr_weighted_e2e_ms"] is None or not math.isfinite(m["sr_weighted_e2e_ms"]):
                exclusion.append("metric_nonfinite")
            # extra NaN checks
            for k in ("d_avg_ms", "sr", "k8a_fixed_eta_reward_mean", "k7d_reference_reward_mean"):
                v = m.get(k)
                if v is None or not math.isfinite(float(v)):
                    if "metric_nonfinite" not in exclusion:
                        exclusion.append("metric_nonfinite")
            m["valid_for_selection"] = (len(exclusion) == 0)
            m["exclusion_reason"] = ";".join(exclusion)
            cands.append(m)
        status[a] = {"n_candidates_evaluated": len(cands), "missing": missing}
        if args.algorithm and a != args.algorithm:
            # keep existing rows for other algorithms only if already fully evaluated
            pass
        if len(cands) == len(CANDIDATES):
            valid = [c for c in cands if c["valid_for_selection"]]
            if valid:
                pick = min(valid, key=lambda c: (c["sr_weighted_e2e_ms"], -c["sr"], c["episode"]))
                s50 = [c for c in valid if c["sr"] >= 0.5]
                pick50 = min(s50, key=lambda c: (c["sr_weighted_e2e_ms"], -c["sr"], c["episode"])) if s50 else None
                man["selected"][a] = {
                    "episode": pick["episode"], "method": pick["method"],
                    "checkpoint": pick["checkpoint"],
                    "checkpoint_sha256": pick["checkpoint_sha256"],
                    "selection_reason": "minimum Dev-300 SR-weighted average cumulative latency D_avg/SR among valid candidates (SR>0, complete, identity-consistent); no SR>=50% post-filter applied",
                    "metrics": {k: pick[k] for k in (
                        "n", "n_success", "sr", "d_avg_ms", "sr_weighted_e2e_ms",
                        "d_success_ms", "d_failure_ms", "steps_success_mean",
                        "steps_failure_mean", "single_step_latency_success_ratio_ms",
                        "single_step_latency_failure_ratio_ms",
                        "k8a_fixed_eta_reward_mean", "k7d_reference_reward_mean",
                        "mean_abs_reward_identity_diff")},
                    "selected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                man["best_sr_ge_50"][a] = (
                    {"episode": pick50["episode"], "method": pick50["method"],
                     "sr": pick50["sr"], "sr_weighted_e2e_ms": pick50["sr_weighted_e2e_ms"],
                     "checkpoint": pick50["checkpoint"]} if pick50 else None)
                man.setdefault("selection_notes", {})[a] = (
                    "No candidate reached SR>=50%." if pick50 is None else
                    f"Best SR>=50% candidate: ep{pick50['episode']} (SR={pick50['sr']*100:.2f}%, SRwE2E={pick50['sr_weighted_e2e_ms']:.1f} ms); not used for formal selection.")
            else:
                status[a]["selection_error"] = "no valid candidate"
        all_rows.extend(cands)
    # Determine all_selected only when all 3 algos have selection
    man["all_selected"] = all(a in man.get("selected", {}) for a in ALGOS)
    man["selection_status"] = {a: ("selected" if a in man.get("selected", {}) else status[a]) for a in ALGOS}
    manp.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    (LOGD / "selected_k8a.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    # CSV all candidate metrics
    fields = ["algorithm", "episode", "method", "checkpoint", "checkpoint_sha256",
              "n", "n_success", "n_failure", "sr", "d_avg_ms", "sr_weighted_e2e_ms",
              "d_success_ms", "d_failure_ms", "steps_success_mean", "steps_failure_mean",
              "service_count_success_mean", "service_count_failure_mean",
              "single_step_latency_success_ratio_ms", "single_step_latency_failure_ratio_ms",
              "single_step_latency_success_taskmean_ms", "single_step_latency_failure_taskmean_ms",
              "single_step_latency_all_ratio_ms", "single_step_latency_all_taskmean_ms",
              "k8a_fixed_eta_reward_mean", "k7d_reference_reward_mean", "reward_online_mean",
              "mean_abs_reward_identity_diff",
              "premature_stop", "out_of_bounds", "step_cap", "collision",
              "premature_stop_rate", "out_of_bounds_rate", "step_cap_rate", "collision_rate",
              "evaluation_complete", "params_unchanged", "order_ok", "checkpoint_match",
              "valid_for_selection", "exclusion_reason", "selected", "selected_sr_ge_50"]
    sel_eps = {a: man["selected"][a]["episode"] for a in man.get("selected", {}) if a}
    s50_eps = {a: (man["best_sr_ge_50"].get(a) or {}).get("episode") for a in ALGOS}
    with (REP / "K8A_DEV300_CHECKPOINT_METRICS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            r2 = {k: r.get(k) for k in fields}
            r2["selected"] = bool(r["algorithm"] in sel_eps and sel_eps[r["algorithm"]] == r["episode"])
            r2["selected_sr_ge_50"] = bool(s50_eps.get(r["algorithm"]) == r["episode"])
            w.writerow(r2)
    # Markdown report
    dev_sha = sha(DEV_MANIFEST)
    L = ["# K8-A Dev-300 Checkpoint 选择", "",
         f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（北京时间 UTC+8）。协议：`k8a_dynamic_sr_v1`；Dev-300 300 条（manifest SHA `{dev_sha}`）；空历史 SR 状态窗口初始 0.5、逐任务更新（仅状态通道，不进入 K8-A 奖励）；固定 η=25000ms 分式参考奖励与真实 SR 加权累积时延。",
         "选择规则：排除 SR=0、指标异常、评测不完整或 checkpoint 不匹配的候选；在有效候选中最小化 SR 加权平均累积时延 `D_avg/SR`；指标相同时取 SR 更高者、再取更小 Episode；另报告 SR≥50% 的最佳候选，但**不作为正式选择依据**。", "",
         "| 算法 | 选中 ckpt | SR | D_avg ms | SR加权E2E ms | 成功时延 ms | 失败时延 ms | 成功单步 ms | 失败单步 ms | SR≥50%最佳候选 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for a in ALGOS:
        if a in man.get("selected", {}):
            s = man["selected"][a]; m = s["metrics"]
            b50 = man["best_sr_ge_50"].get(a)
            b50s = (f"ep{b50['episode']} (SR={b50['sr']*100:.2f}%, SRwE2E={b50['sr_weighted_e2e_ms']:.0f}ms)"
                    if b50 else "不存在（无候选 SR≥50%）")
            L.append(f"| {a.upper()} | ep{s['episode']} | {m['sr']*100:.2f}% | {m['d_avg_ms']:.0f} | "
                     f"{m['sr_weighted_e2e_ms']:.0f} | {m['d_success_ms']:.0f} | {m['d_failure_ms']:.0f} | "
                     f"{m['single_step_latency_success_ratio_ms']:.1f} | {m['single_step_latency_failure_ratio_ms']:.1f} | {b50s} |")
        else:
            L.append(f"| {a.upper()} | 评测中/待完成 | – | – | – | – | – | – | – | – |")
    L += ["", "- 全部候选指标见 `K8A_DEV300_CHECKPOINT_METRICS.csv`；选点结果见 `K8A_SELECTED_CHECKPOINT_MANIFEST.json`；每候选均验证奖励恒等式、任务顺序、冻结网络参数不变与 checkpoint SHA256。",
          "- 正式选择不施加 SR≥50% 过滤（按任务书保持无约束分式目标研究目的）；50% 满足情况另行报告。", ""]
    (REP / "K8A_DEV300_CHECKPOINT_SELECTION.md").write_text("\n".join(L) + "\n")
    print("SELECT", {a: (man["selected"].get(a, {}) or {}).get("episode") for a in ALGOS})
    if args.algorithm:
        if args.algorithm in man.get("selected", {}):
            return 0
        print("WAIT", args.algorithm, status[args.algorithm])
        return 1
    return 0 if man["all_selected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
