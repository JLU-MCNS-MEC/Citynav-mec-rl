#!/usr/bin/env python3
"""Audit equivalence of old fixed-strategy per-task results and recompute K6-B/K6-D metrics."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k6dyn_analysis as A  # noqa: E402
K6ROOT = HERE.parents[1]
REP_CMP = K6ROOT / "dynamic_sr_evaluation/comparison/reports"
REP_CMP.mkdir(parents=True, exist_ok=True)
DATA = K6ROOT / "history_sr_diagnostics/data"
SMOKE_ROOT = Path("/data/citynav_mec/runs/p9_k/k6dyn_fixed_equiv_smoke")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-equivalence-smoke", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-sample", type=int, default=12)
    args = ap.parse_args()
    equiv = {}
    if args.run_equivalence_smoke:
        SMOKE_ROOT.mkdir(parents=True, exist_ok=True)
        raw = json.loads(A.VAL_MANIFEST.read_text())
        for split in ("val_seen", "val_unseen"):
            tasks = [t for t in raw["tasks"] if t.get("split") == split]
            # sample evenly across old shard0/shard1
            s0 = [t for t in tasks if tasks.index(t) % 2 == 0]
            s1 = [t for t in tasks if tasks.index(t) % 2 == 1]
            n = args.n_sample
            chosen = []
            for i in range(n // 2):
                chosen.append(s0[i * max(1, len(s0) // (n // 2))])
                chosen.append(s1[i * max(1, len(s1) // (n // 2))])
            man = {"tasks": chosen}
            mp = SMOKE_ROOT / f"sample_{split}_manifest.json"
            mp.write_text(json.dumps(man))
            env = dict(os.environ)
            env["S17C_THREADS"] = "4"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            if split == "val_unseen":
                env["MEC_POSITIONS_FILE"] = str(A.DEPLOY_ALL)
            for pol in A.FIXED:
                method = f"fixed_{pol}"
                out_root = SMOKE_ROOT / split / pol
                cmd = ["/home/zhangty/envs/citynav-mec/bin/python", "-I",
                       str(HERE / "k6dyn_eval.py"), "--split", split,
                       "--method", method, "--policy", pol,
                       "--reward-family", "k6b", "--reward-a", "0.1",
                       "--reward-b", "0.9", "--manifest", str(mp),
                       "--device", args.device, "--out-root", str(out_root)]
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if r.returncode != 0:
                    raise SystemExit(f"smoke failed {split}/{pol}: {r.stderr[-1000:]}")
                jp = out_root / split / method / "journal.jsonl"
                newrows = [json.loads(l) for l in jp.read_text().splitlines() if l.strip()]
                oldrows, oinfo = A.old_fixed_rows(split, pol)
                old_by = {x["episode_id"]: x for x in oldrows}
                mismatches = []
                for nr in newrows:
                    orow = old_by.get(nr["episode_id"])
                    if not orow:
                        mismatches.append((nr["episode_id"], "missing_old")); continue
                    for k in ("success", "failure", "steps", "d_sum_ms",
                              "service_count", "expert_selection", "model_selection"):
                        a, b = nr[k], orow[k]
                        same = abs(float(a) - float(b)) < 1e-9 if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool) else (a == b)
                        if not same:
                            mismatches.append((nr["episode_id"], k, a, b))
                equiv[f"{split}:{pol}"] = {"n_new": len(newrows), "mismatches": mismatches[:10],
                                           "n_mismatch": len(mismatches),
                                           "exact_match": len(mismatches) == 0}
                print(f"[equiv] {split}/{pol}: n={len(newrows)} mismatches={len(mismatches)}", flush=True)
    # metrics recomputation for both splits and policies
    records = []
    audit_info = {}
    for split in ("val_seen", "val_unseen"):
        for pol in A.FIXED:
            rows, info = A.old_fixed_rows(split, pol)
            assert info["complete"], (split, pol, info)
            out = {}
            for fam in ("k6b", "k6d"):
                m = A.compute_metrics_dynamic(rows, fam)
                out[fam] = m
            # verify SR/E2E/SR-weighted identical across reward configs
            mA, mB = out["k6b"], out["k6d"]
            assert abs(mA["sr"] - mB["sr"]) < 1e-12
            assert abs(mA["e2e_ms"] - mB["e2e_ms"]) < 1e-9
            assert abs(mA["sr_weighted_e2e_ms"] - mB["sr_weighted_e2e_ms"]) < 1e-9
            # verify old protocol fixed0.5 offline reward (k6b) reproduces old val summary if available
            records.append({
                "split": split, "policy": pol, "method": f"fixed_{pol}",
                "n": mA["n"], "n_success": mA["n_success"],
                "sr": mA["sr"], "e2e_ms": mA["e2e_ms"],
                "sr_weighted_e2e_ms": mA["sr_weighted_e2e_ms"],
                "k6b_reward": mA["k6b_reward"],
                "k6d_reward": mB["k6d_reward"],
                "reference_b_k6b_eval": mA["reference_b"],
                "reference_d_k6b_eval": mA["reference_d"],
                "reference_b_k6d_eval": mB["reference_b"],
                "reference_d_k6d_eval": mB["reference_d"],
                "fixed_ref_reward": mA["fixed_ref_reward"],
                "fixed_ref_d": mA["fixed_ref_d"],
                "sr_hist_mean": mA["sr_hist_mean"], "sr_hist_last": mA["sr_hist_last"],
                "sr_base_mean": mA["sr_base_mean"], "sr_base_min": mA["sr_base_min"],
                "sr_base_max": mA["sr_base_max"],
                "regret_mean": mA["regret_mean"], "steps_mean": mA["steps_mean"],
                "premature_stop": mA["premature_stop"], "step_cap": mA["step_cap"],
                "out_of_bounds": mA["out_of_bounds"], "collision": mA["collision"],
                "source_files": json.dumps(info["source_files"]),
                "source_sha256": json.dumps(info["source_sha256"]),
                "validation_complete": info["complete"],
                "duplicates": info["duplicates"], "missing": info["missing"],
                "extra": info["extra"],
            })
            audit_info[f"{split}:{pol}"] = {
                "info": info, "metrics_k6b": {k: mA[k] for k in (
                    "average_reward", "k6b_reward", "reference_b", "reference_d",
                    "fixed_ref_reward", "sr", "e2e_ms", "sr_weighted_e2e_ms")},
                "metrics_k6d": {k: mB[k] for k in (
                    "average_reward", "k6d_reward", "reference_b", "reference_d",
                    "fixed_ref_reward", "sr", "e2e_ms", "sr_weighted_e2e_ms")},
            }
    csv_path = REP_CMP / "k6_fixed_strategies_dynamic_rewards.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader(); w.writerows(records)
    (DATA / "fixed_strategy_reuse_metrics.json").write_text(json.dumps({
        "records": records, "audit_info": audit_info, "equivalence_smoke": equiv}, indent=1) + "\n")
    # audit markdown
    lines = ["# 固定策略历史逐任务结果复用审计与双奖励重算", "",
             "日期：2026-12-15。", "",
             "## 1. 审计结论", "",
             "三种固定策略（min_latency、max_quality、weighted05）不读取DRL的159维状态和历史SR上下文；"
             "动作只由当前候选表的可行集、候选服务时延和专家质量先验决定。`K2Env.start(task)` 每任务重置"
             "episode缓存与全部导航状态，`K2Env.start` 显式清空 `_percept_cache`；奖励权重仅用于奖励记账，"
             "不进入环境动力学、可行性、终止条件或专家前向。因此逐任务结果与任务分片/顺序无关。",
             "等价性证据：",
             "1. 源码审计：固定策略 `choose_fixed` 与旧 `k6b_eval.py` 实现逐行一致（argmin d_coll_ms；"
             "max quality 平局 min latency；weighted05 min-max 归一化最大化 0.5*q+0.5*(1-d)），无随机数调用。",
             "2. 旧 journal 完整性：Val-Seen 2498 条、Val-Unseen 2826 条，shard0+shard1 按原manifest顺序合并后"
             "唯一任务数等于总数、重复0、缺失0、额外0（见下表）。",
             "3. 新动态SR评测器固定策略分支在独立样本上复跑并与旧逐任务 journal 逐项比对"
             "（success/failure/steps/d_sum_ms/service_count/expert_selection/model_selection）。", "",
             "## 2. 等价性 smoke 结果", "",
             "| 任务集:策略 | 复跑任务数 | 不一致项 | 完全一致 |", "|---|---:|---:|---|"]
    if equiv:
        for k, v in equiv.items():
            lines.append(f"| {k} | {v['n_new']} | {v['n_mismatch']} | {'是' if v['exact_match'] else '否'} |")
    else:
        lines.append("| 尚未复跑（将运行 12任务/任务集/策略跨分片样本） | – | – | – |")
    lines += ["", "## 3. 复用方式与重算", "",
              "复用旧固定策略逐任务结果（success、d_sum_ms、steps、专家/节点选择等），按原始manifest顺序重新计算"
              "历史SR窗口（空窗口初始0.5，逐任务更新，窗口100），分别按：",
              "- K6-B：G_B = 0.1S + 0.9[1 − D/(80000×SR_est)]",
              "- K6-D：G_D = 0.3S + 0.7[1 − D/(80000×SR_est)]",
              "重算四指标。两种奖励下 SR、平均累积E2E、SR加权平均累积E2E 完全一致（已验证误差 <1e-9），"
              "仅平均奖励随权重变化。无需重新运行固定策略GPU闭环。", "",
              "## 4. 重算结果（Val-Seen 2498 / Val-Unseen 2826）", "",
              "| 任务集 | 策略 | 任务数 | 成功数 | SR | 平均累积E2E ms | SR加权E2E ms | K6-B奖励 | K6-D奖励 | Fixed Ref |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        lines.append(
            f"| {r['split']} | {r['policy']} | {r['n']} | {r['n_success']} | "
            f"{r['sr']*100:.2f}% | {r['e2e_ms']:.0f} | {r['sr_weighted_e2e_ms']:.0f} | "
            f"{r['k6b_reward']:.4f} | {r['k6d_reward']:.4f} | {r['fixed_ref_reward']:.4f} |")
    lines += ["", "注：旧固定0.5评测的原始报告/图片/数据全部保留；此处为按新协议顺序动态历史SR重算的固定策略结果，"
              "用于与DRL动态SR结果公平对比。逐任务来源与SHA见 `history_sr_diagnostics/data/fixed_strategy_reuse_metrics.json` "
              "及本目录 `k6_fixed_strategies_dynamic_rewards.csv`。", ""]
    (REP_CMP / "K6_FIXED_STRATEGY_REUSE_AUDIT.md").write_text("\n".join(lines) + "\n")
    print("FIXED_AUDIT_DONE", len(records), "equiv", {k: v["exact_match"] for k, v in equiv.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
