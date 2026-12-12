#!/usr/bin/env python3
"""P9-J0 dataset report: composition, label distribution and opportunity."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j0_common as jc                                # noqa: E402

KEYS = ["small", "medium", "ts", "tm", "large"]
POLICIES = ["max_quality", "weighted05", "min_latency"]
SPLITS = json.loads((jc.P9J / "configs/splits.json").read_text())


def main():
    files = sorted(jc.DATASET.glob("shard*/*/*.npz"))
    split_of = {int(k): v for k, v in SPLITS.items()}
    stats = defaultdict(lambda: {"episodes": 0, "states": 0, "success": 0,
                                 "disagree": 0, "agree": np.zeros(4),
                                 "actions": np.zeros(5, dtype=np.int64),
                                 "saving": [], "n_action_comb": Counter()})
    by_split = Counter()
    by_policy = defaultdict(Counter)
    by_map = defaultdict(lambda: Counter())
    total = 0
    for p in files:
        try:
            with np.load(p) as d:
                meta = json.loads(str(d["meta_json"]))
                pol = meta["policy"]
                n = len(d["disagree"])
                S = stats[pol]
                S["episodes"] += 1
                S["states"] += n
                S["success"] += int(meta["success"])
                S["disagree"] += int(np.sum(d["disagree"]))
                S["agree"] += np.sum(d["agree"], axis=0)
                acts = d["actions"]
                for row in acts:
                    for a in row:
                        S["actions"][int(a)] += 1
                    S["n_action_comb"][len(set(int(x) for x in row))] += 1
                by_split[(pol, split_of.get(int(meta["task_index"]), "?"))] += n
                by_policy[pol][meta["map"]] += 1
                by_map[meta["map"]][pol] += 1
                total += n
                # oracle saving opportunity when the reference expert is TS
                if pol == "max_quality":
                    dcol = d["d_coll"]
                    feas = d["feasible"].astype(bool)
                    ref = d["ref_node"]
                    ref_type_idx = np.asarray([int(i) % 5 for i in ref])
                    for k in range(n):
                        if not feas[k].any():
                            continue
                        ts_action = int(acts[k, 2])
                        types = np.arange(10) % 5
                        cand = feas[k] & (types == 2)
                        # nodes whose expert action equals TS: build from acts
                        same = np.zeros(10, bool)
                        for j in range(10):
                            t = j % 5
                            same[j] = (int(acts[k, t]) == ts_action)
                        c = np.where(feas[k] & same)[0]
                        if len(c) == 0:
                            continue
                        ref_d = float(dcol[k, int(ref[k])])
                        best = float(dcol[k, c].min())
                        S["saving"].append(ref_d - best)
        except Exception:
            continue
    out = {"n_states": total, "n_episodes": len(files),
           "policies": {}, "by_split": {f"{a}|{b}": v for (a, b), v in by_split.items()},
           "split_tasks": dict(Counter(split_of.values()))}
    for pol in POLICIES:
        S = stats[pol]
        if not S["states"]:
            continue
        comb = S["n_action_comb"]
        out["policies"][pol] = {
            "episodes": S["episodes"], "states": S["states"],
            "success_rate": S["success"] / max(S["episodes"], 1),
            "disagree_rate": S["disagree"] / max(S["states"], 1),
            "n_action_dist": {str(k): v for k, v in sorted(comb.items())},
            "agreement_with_ts": (S["agree"] / max(S["states"], 1)).tolist(),
            "action_distribution": (S["actions"][:4] /
                                    max(S["actions"][:4].sum(), 1)).tolist(),
            "n_saving_samples": len(S["saving"]),
            "oracle_saving_mean_ms": float(np.mean(S["saving"])) if S["saving"] else None,
            "oracle_saving_p90_ms": float(np.percentile(S["saving"], 90)) if S["saving"] else None,
        }
    out["maps"] = len(by_map)
    total_dis = sum(stats[p]["disagree"] for p in POLICIES)
    out["overall_disagree_rate"] = total_dis / max(total, 1)
    (jc.P9J / "j0_dataset/dataset_report.json").write_text(
        json.dumps(out, indent=1) + "\n")

    # ---- markdown ----
    L = ["# P9-J0 数据集报告（Dataset-R）", "",
         f"来源：{len(files)} 个 Episode 文件、{total} 个状态、{out['maps']} 张地图；"
         f"训练任务固定策略闭环（Max-Quality / Weighted05 / Min-Latency）。", "",
         "## 1. 数据来源与规模", "",
         "| 策略 | Episode | 状态数 | 成功率 | 五专家分歧率 | 与 TS 一致率 (small/medium/tm/large) |",
         "|---|---:|---:|---:|---:|---|"]
    for pol in POLICIES:
        x = out["policies"].get(pol)
        if not x:
            continue
        ag = "/".join(f"{100*v:.1f}%" for v in x["agreement_with_ts"])
        L.append(f"| {pol} | {x['episodes']} | {x['states']} | "
                 f"{100*x['success_rate']:.1f}% | {100*x['disagree_rate']:.2f}% | {ag} |")
    L += ["", f"总体五专家分歧率：**{100*out['overall_disagree_rate']:.2f}%**。", "",
          "## 2. 任务级划分", "",
          f"- 训练 / 验证 / 测试任务：{out['split_tasks']}",
          "- 同一任务的全部策略轨迹归入同一划分。", ""]
    for pol in POLICIES:
        x = out["policies"].get(pol)
        if x:
            L += [f"### {pol}", "",
                  f"- 动作分布（Stop/Forward/TurnLeft/TurnRight）："
                  f"{[round(v,3) for v in x['action_distribution']]}",
                  f"- 五专家不同动作数分布：{x['n_action_dist']}",
                  ]
            if x.get("oracle_saving_mean_ms") is not None:
                L.append(f"- Oracle 等价替换节约（参考 TS 节点 vs 同动作最低时延）："
                         f"均值 {x['oracle_saving_mean_ms']:.1f} ms，p90 "
                         f"{x['oracle_saving_p90_ms']:.1f} ms"
                         f"（n={x['n_saving_samples']}）")
            L.append("")
    tmeta_p = jc.RUNS / "dataset_t/meta.json"
    if tmeta_p.exists():
        tm = json.loads(tmeta_p.read_text())
        L += ["## 3. Dataset-T（教师轨迹抽样）", "",
              f"- 状态数：{tm.get('n_states')}；五专家分歧率："
              f"{100*tm.get('disagree_rate', 0):.2f}%；"
              f"动作分布：{[round(v,3) for v in tm.get('action_distribution', [])]}；"
              f"与 TS 一致率（small/medium/tm/large）："
              f"{[round(100*v,1) for v in tm.get('agreement_with_ts', [])]}%。",
              "- Dataset-T 无 129 维 P9 状态（教师 memmap 不含关联前节点/能量量），"
              "只用于 Feature-M 的跨分布评估，不参与 Feature-S 训练。", ""]
    (jc.P9J / "reports/P9_J0_DATASET_REPORT.md").write_text("\n".join(L) + "\n")

    # ---- plots ----
    pl = jc.P9J / "plots"
    pl.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    vals = [100 * out["policies"][p]["disagree_rate"] for p in POLICIES
            if p in out["policies"]]
    ax.bar([p for p in POLICIES if p in out["policies"]], vals,
           color=["#C44E52", "#4C72B0", "#8c8c8c"])
    ax.set_ylabel("Expert disagreement rate (%)"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(pl / "j0_disagreement_by_policy.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    width = 0.25
    for i, p in enumerate(POLICIES):
        if p not in out["policies"]:
            continue
        ax.bar(np.arange(4) + (i - 1) * width,
               out["policies"][p]["action_distribution"], width, label=p)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Stop", "Forward", "TurnLeft", "TurnRight"])
    ax.set_ylabel("Fraction"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(pl / "j0_action_distribution.png")
    plt.close(fig)

    print(json.dumps({"states": total, "episodes": len(files),
                      "disagree_rate": out["overall_disagree_rate"]}, indent=1))


if __name__ == "__main__":
    main()
