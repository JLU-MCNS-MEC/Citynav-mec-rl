#!/usr/bin/env python3
"""Build frozen K7-D-SR expert closed-loop SR prior, comparison CSV, report and plot."""
from __future__ import annotations
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
SR = HERE.parent
K7ROOT = SR.parent
DATE_DIR = Path("/data/citynav_mec/runs/p9_k/k7d_sr/expert_eval/dev300")
REP = SR / "reports"; PLOT = SR / "plots"
REP.mkdir(parents=True, exist_ok=True); PLOT.mkdir(parents=True, exist_ok=True)
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
DEV300 = K7ROOT.parent / "k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json"
POOL_CFG = REPO / "experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json"
EXPERTS = ["small", "medium", "ts", "tm", "large"]
NAMES = {"small": "Small", "medium": "Medium", "ts": "Transformer-S", "tm": "Transformer-M", "large": "Large"}


def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rank_desc(vals):
    # min-rank for ties (higher value = better rank 1)
    out = []
    for v in vals:
        out.append(1 + sum(1 for x in vals if x > v))
    return out


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    rx = rank_desc(list(x)); ry = rank_desc(list(y))
    rx = np.asarray(rx, float); ry = np.asarray(ry, float)
    rx -= rx.mean(); ry -= ry.mean()
    den = math_sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / den) if den > 0 else None


def math_sqrt(x):
    return float(np.sqrt(max(float(x), 0.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-complete", action="store_true")
    args = ap.parse_args()
    manifest = json.loads(DEV300.read_text())
    manifest_sha = sha_file(DEV300)
    task_ids = [t["episode_id"] for t in manifest["tasks"]]
    pool = json.loads(POOL_CFG.read_text())
    pool_sha = sha_file(POOL_CFG)
    expert_prior = {}
    metrics_rows = []
    journals = {}
    for key in EXPERTS:
        od = DATE_DIR / key
        jp = od / "journal.jsonl"
        sp = od / "summary.json"
        if not jp.exists() or not sp.exists():
            print("WAIT incomplete", key, jp.exists(), sp.exists())
            if args.require_complete: return 2
            continue
        rows = [json.loads(x) for x in jp.read_text().splitlines() if x.strip()]
        s = json.loads(sp.read_text())
        cp = od / "complete.json"
        complete = cp.exists() and s.get("complete") and len(rows) == 300
        if args.require_complete and not complete:
            print("WAIT not complete", key, len(rows)); return 2
        # validate task order/ids/uniqueness and required fields
        ids = [r["episode_id"] for r in rows]
        ok_order = ids == task_ids and [r["order_idx"] for r in rows] == list(range(300))
        ok_unique = len(set(ids)) == 300
        ck_cfg = pool["experts"][key]
        ok_ck = all(r["expert_checkpoint_sha256"] == ck_cfg["sha256"] for r in rows)
        ok_man = all(r["manifest_sha256"] == manifest_sha for r in rows)
        sr = float(s["SR"]) if s.get("SR") is not None else (sum(1 for r in rows if r["success"]) / len(rows) if rows else None)
        n_succ = int(sum(1 for r in rows if r["success"]))
        expert_prior[key] = {
            "expert_type": key, "expert_name": NAMES[key],
            "checkpoint": ck_cfg["checkpoint"], "checkpoint_sha256": ck_cfg["sha256"],
            "checkpoint_bytes": Path(ck_cfg["checkpoint"]).stat().st_size,
            "dev_macro_f1": float(ck_cfg["dev_macro_f1"]),
            "closed_loop_success_count": n_succ, "closed_loop_n_tasks": len(rows),
            "closed_loop_sr": sr, "Q_SR": sr,
            "calibration_task_set": "fixed Dev-300 (training-side calibration; overlaps expert Stage14 training 294/300 and internal dev 6/300; NOT fully independent generalization)",
            "calibration_task_manifest": str(DEV300),
            "calibration_task_manifest_sha256": manifest_sha,
            "prior_generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "frozen": True,
            "eval_protocol": "k7d_sr_expert_only_v1",
            "journal_path": str(jp), "journal_sha256": sha_file(jp),
            "complete": bool(complete), "order_unique_ok": bool(ok_order and ok_unique and ok_ck and ok_man),
            "stats": {k: s.get(k) for k in ("mean_steps", "success_mean_steps", "failure_mean_steps",
                                             "premature_stop_rate", "out_of_bounds_rate",
                                             "collision_rate", "step_cap_rate", "final_ne_mean_m",
                                             "final_ne_success_mean_m", "final_ne_failure_mean_m",
                                             "osr", "spl_mean")},
        }
        metrics_rows.append({"expert": key, "expert_name": NAMES[key],
                             "checkpoint": ck_cfg["checkpoint"], "checkpoint_sha256": ck_cfg["sha256"],
                             "dev_macro_f1": float(ck_cfg["dev_macro_f1"]),
                             "closed_loop_success_count": n_succ, "closed_loop_n_tasks": len(rows),
                             "closed_loop_sr": sr,
                             **{k: s.get(k) for k in ("mean_steps", "success_mean_steps", "failure_mean_steps",
                                                       "premature_stop_rate", "out_of_bounds_rate",
                                                       "collision_rate", "step_cap_rate", "final_ne_mean_m",
                                                       "osr", "spl_mean")},
                             "complete": bool(complete)})
        journals[key] = {"journal_path": str(jp), "journal_sha256": sha_file(jp), "complete": bool(complete), "n": len(rows)}
        if args.require_complete and not (ok_order and ok_unique and ok_ck and ok_man):
            print("VALIDATION_FAIL", key, ok_order, ok_unique, ok_ck, ok_man); return 1
    if len(expert_prior) != 5:
        print("WAIT only", len(expert_prior), "experts complete"); return 2
    f1s = [expert_prior[k]["dev_macro_f1"] for k in EXPERTS]
    srs = [expert_prior[k]["closed_loop_sr"] for k in EXPERTS]
    f1_ranks = rank_desc(f1s); sr_ranks = rank_desc(srs)
    rho = spearman(f1s, srs)
    for i, k in enumerate(EXPERTS):
        expert_prior[k]["macro_f1_rank"] = int(f1_ranks[i])
        expert_prior[k]["closed_loop_sr_rank"] = int(sr_ranks[i])
        expert_prior[k]["rank_change_f1_to_sr"] = int(f1_ranks[i] - sr_ranks[i])
        metrics_rows[i]["f1_rank"] = int(f1_ranks[i])
        metrics_rows[i]["sr_rank"] = int(sr_ranks[i])
        metrics_rows[i]["rank_change"] = int(f1_ranks[i] - sr_ranks[i])
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    prior = {
        "experiment": "K7-D-SR", "prior_type": "expert_closed_loop_navigation_SR",
        "formula": "Q_SR(m) = sum_i S_{i,m} / N, N=300 fixed Dev-300 calibration tasks",
        "frozen": True, "generated_at": now,
        "calibration_task_set": "fixed Dev-300 (300 tasks; training-side calibration, overlap with expert Stage14 training 294/300 + internal dev 6/300; not independent generalization)",
        "calibration_task_manifest": str(DEV300), "calibration_task_manifest_sha256": manifest_sha,
        "calibration_task_count": 300, "calibration_task_ids_sha256": hashlib.sha256("\n".join(task_ids).encode()).hexdigest(),
        "no_val_seen_or_val_unseen_used": True,
        "quality_use": "frozen expert quality prior for Max-Quality-SR and Weighted05-SR only; not dynamic/current-task SR",
        "expert_pool_config": str(POOL_CFG), "expert_pool_config_sha256": pool_sha,
        "experts": expert_prior,
    }
    prior_path = REP / "K7D_EXPERT_SR_PRIOR.json"
    prior_path.write_text(json.dumps(prior, indent=1, ensure_ascii=False) + "\n")
    # manifest
    manifest_out = {
        "experiment": "K7-D-SR", "generated_at": now, "frozen_prior": True,
        "prior_path": str(prior_path), "prior_sha256": sha_file(prior_path),
        "calibration_manifest": str(DEV300), "calibration_manifest_sha256": manifest_sha,
        "calibration_task_count": 300, "protocol": "k7d_sr_expert_only_v1",
        "eval_output_root": str(DATE_DIR), "expert_journals": journals,
        "experts": {k: {kk: expert_prior[k][kk] for kk in
                        ("checkpoint", "checkpoint_sha256", "dev_macro_f1", "closed_loop_success_count",
                         "closed_loop_n_tasks", "closed_loop_sr", "Q_SR", "macro_f1_rank", "closed_loop_sr_rank",
                         "complete")} for k in EXPERTS},
        "spearman_rank_correlation_f1_vs_sr_descriptive_only": rho,
        "overlap_disclosure": {"dev300_in_expert_memmap": 300, "dev300_in_expert_train_18151": 294,
                               "dev300_in_expert_internal_dev_370": 6, "dev300_in_drl_train1000": 0,
                               "dev300_in_val_seen": 0, "dev300_in_val_unseen": 0},
    }
    (REP / "K7D_EXPERT_SR_MANIFEST.json").write_text(json.dumps(manifest_out, indent=1, ensure_ascii=False) + "\n")
    # CSV
    fields = ["expert", "expert_name", "checkpoint", "checkpoint_sha256", "dev_macro_f1",
              "closed_loop_success_count", "closed_loop_n_tasks", "closed_loop_sr", "f1_rank", "sr_rank", "rank_change",
              "mean_steps", "success_mean_steps", "failure_mean_steps", "premature_stop_rate",
              "out_of_bounds_rate", "collision_rate", "step_cap_rate", "final_ne_mean_m", "osr", "spl_mean", "complete"]
    with (REP / "K7D_EXPERT_QUALITY_PRIOR_COMPARISON.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in metrics_rows: w.writerow(r)
    # Plot grouped bars
    COL_F1 = "#2a78d6"; COL_SR = "#eb6834"
    x = np.arange(5); w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.4)); fig.patch.set_facecolor("#fcfcfb")
    b1 = ax.bar(x - w/2, f1s, width=w, color=COL_F1, edgecolor="#333", linewidth=0.7, label="Dev Macro-F1")
    b2 = ax.bar(x + w/2, srs, width=w, color=COL_SR, edgecolor="#333", linewidth=0.7, label="Dev Closed-Loop SR")
    for i in range(5):
        ax.text(b1[i].get_x()+b1[i].get_width()/2, f1s[i]+0.012, f"{f1s[i]:.4f}\n(F1 #{f1_ranks[i]})",
                ha="center", va="bottom", fontsize=7.5)
        ax.text(b2[i].get_x()+b2[i].get_width()/2, srs[i]+0.012, f"{srs[i]:.4f}\n(SR #{sr_ranks[i]})",
                ha="center", va="bottom", fontsize=7.5)
        if f1_ranks[i] != sr_ranks[i]:
            arrow = "↑" if sr_ranks[i] < f1_ranks[i] else "↓"
            ax.text(x[i], max(f1s[i], srs[i]) + 0.095, f"rank {arrow}", ha="center", va="bottom",
                    fontsize=8, color="#444")
    ax.set_xticks(x); ax.set_xticklabels([NAMES[k] for k in EXPERTS], fontsize=10)
    ax.set_ylabel("Score", fontsize=10); ax.set_ylim(0, 1.0)
    ax.set_title("Five MEC experts: Dev Macro-F1 vs Dev closed-loop navigation SR (Dev-300, N=300)", fontsize=11)
    ax.grid(axis="y", color="#e1e0d9", lw=0.7); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(PLOT / "K7D_EXPERT_SR_VS_MACRO_F1.png", dpi=300)
    fig.savefig(PLOT / "K7D_EXPERT_SR_VS_MACRO_F1.pdf"); plt.close(fig)

    # Reports
    best_sr_key = max(EXPERTS, key=lambda k: expert_prior[k]["closed_loop_sr"])
    best_f1_key = max(EXPERTS, key=lambda k: expert_prior[k]["dev_macro_f1"])
    rank_same = bool(f1_ranks == sr_ranks)
    L = ["# K7-D 五专家独立闭环导航能力评测（Phase 1）", "",
         f"日期：{now}。校准任务集：固定Dev-300 300条（manifest SHA256 `{manifest_sha}`）。"
         "评测协议：`k7d_sr_expert_only_v1`；每条任务全程固定使用同一冻结专家；移除MEC关联/通信/部署可行性影响，"
         "但保持正式实验的感知、视觉/历史/目标/专家输入（含ts/tm/large训练同源归一化）、动作执行、运动、碰撞/越界/STOP成功判定（20 m）与200步上限一致。",
         "", "## 1. 任务集独立性与重叠披露", "",
         "- Dev-300 300/300位于Stage14专家memmap监督池(18,521)；其中294/300属于专家梯度训练子集(18,151)，6/300属于专家内部2% Dev holdout(370)。"
         "因此本次得到的是**训练侧质量校准**结果，不是完全独立的专家泛化能力测试；所有五种专家使用同一300条任务；"
         "Dev-300与DRL train1000、部署预测器训练任务、K4-A/K4-B、Val-Seen、Val-Unseen均0重叠。",
         "- 未发现既有合适的独立固定300条专家验证任务集（K4-A 293/300、K4-B 491/500与专家训练重叠；Stage14内部Dev370用于checkpoint选择且与DRL训练/预测器任务有重叠）。"
         "按任务书允许的回退方案采用固定Dev-300作为质量校准集，并明确标注该局限。",
         "- 未使用Val-Seen或Val-Unseen真实SR作为先验；历史Stage14 Val-Seen闭环结果仅存档不用于先验。", "",
         "## 2. 五专家结果（N=300）", "",
         "| 专家 | 成功数/300 | 闭环SR | 平均步数 | 成功平均步数 | 失败平均步数 | Premature STOP | OOB | Collision | Step-Cap | 最终导航误差均值 m | OSR | SPL |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in EXPERTS:
        d = expert_prior[k]; st = d["stats"]
        def pct(v): return f"{float(v)*100:.2f}%" if v is not None else "N/A"
        def num(v, fmt="{:.1f}"): return fmt.format(v) if v is not None else "N/A"
        L.append(f"| {NAMES[k]} ({k}) | {d['closed_loop_success_count']}/300 | {d['closed_loop_sr']*100:.2f}% | "
                 f"{num(st['mean_steps'])} | {num(st['success_mean_steps'])} | {num(st['failure_mean_steps'])} | "
                 f"{pct(st['premature_stop_rate'])} | {pct(st['out_of_bounds_rate'])} | {pct(st['collision_rate'])} | "
                 f"{pct(st['step_cap_rate'])} | {num(st['final_ne_mean_m'])} | {pct(st['osr'])} | {num(st['spl_mean'], '{:.4f}')} |")
    L += ["", "## 3. Macro-F1 与闭环SR对比及排名分析", "",
          "| 专家 | Checkpoint SHA256(前16位) | Dev Macro-F1 | F1排名 | 闭环SR | SR排名 | 排名变化(F1→SR) |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for k in EXPERTS:
        d = expert_prior[k]
        ch = int(d["macro_f1_rank"]) - int(d["closed_loop_sr_rank"])
        chs = f"+{ch}" if ch > 0 else str(ch)
        L.append(f"| {NAMES[k]} | `{d['checkpoint_sha256'][:16]}` | {d['dev_macro_f1']:.4f} | #{d['macro_f1_rank']} | "
                 f"{d['closed_loop_sr']:.4f} | #{d['closed_loop_sr_rank']} | {chs} |")
    L += ["", f"- 排名是否完全一致：**{'是' if rank_same else '否'}**；五种专家Spearman秩相关（描述性，不夸大显著性）：**{rho:.4f}**。",
          f"- Macro-F1最高专家：**{NAMES[best_f1_key]}**（{expert_prior[best_f1_key]['dev_macro_f1']:.4f}）；闭环SR最高专家：**{NAMES[best_sr_key]}**（{expert_prior[best_sr_key]['closed_loop_sr']*100:.2f}%）。"]
    small_v = expert_prior["small"]["closed_loop_sr"]; big = [expert_prior[k]["closed_loop_sr"] for k in ("ts", "tm", "large")]
    L += [f"- Small闭环SR {small_v*100:.2f}% 对比 TS/TM/Large 的 {big[0]*100:.2f}%/{big[1]*100:.2f}%/{big[2]*100:.2f}%；"
          f"TS/TM/Large之间SR范围 {min(big)*100:.2f}%–{max(big)*100:.2f}%（最大差 {(max(big)-min(big))*100:.2f} pp）。",
          "- 单步Macro-F1与闭环SR排名差异及“F1较高但闭环SR较低”的具体专家见上表排名变化（如存在负排名变化即该现象）。"
          "相关性仅基于5个点，仅作描述性分析。", "",
          "## 4. 冻结质量先验", "",
          f"- `{REP/'K7D_EXPERT_SR_PRIOR.json'}`（SHA256 `{sha_file(prior_path)}`）已生成并冻结，包含每专家checkpoint/SHA256、原Macro-F1、新闭环SR/Q_SR、"
          "校准任务集、任务数、任务清单SHA256与生成时间。后续Max-Quality-SR与Weighted05-SR只读该冻结文件，不得动态修改。",
          "- 本结果衡量的是专家自身导航能力先验，不是MEC通信/资源约束下的端边协同系统性能。", ""]
    (REP / "K7D_EXPERT_CLOSED_LOOP_EVALUATION.md").write_text("\n".join(L) + "\n")
    # Final required reports that cover this phase
    (REP / "K7D_EXPERT_SR_BASELINE_REPORT.md").write_text(
        "# K7-D-SR 专家闭环导航SR基线报告\n\n"
        + "\n".join(L[3:]) + "\n\n"
        "## 文件\n- 逐任务journal：`/data/citynav_mec/runs/p9_k/k7d_sr/expert_eval/dev300/{expert}/journal.jsonl`（repo含精简CSV见K7D_SR_VAL基础输出）。\n"
        "- 先验JSON：`K7D_EXPERT_SR_PRIOR.json`；清单：`K7D_EXPERT_SR_MANIFEST.json`；CSV：`K7D_EXPERT_QUALITY_PRIOR_COMPARISON.csv`。\n"
        "- 图：`../plots/K7D_EXPERT_SR_VS_MACRO_F1.png/.pdf`。\n")
    (REP / "K7D_EXPERT_QUALITY_PRIOR_REPORT.md").write_text(
        "# K7-D-SR 专家质量先验报告\n\n"
        f"生成时间：{now}。本报告汇总五种MEC专家在固定Dev-300（N=300）上的独立闭环导航质量先验及其与Macro-F1的对比。\n\n"
        + "\n".join(L[1:]) + "\n")
    print("EXPERT_PRIOR_DONE", {k: round(expert_prior[k]["closed_loop_sr"], 4) for k in EXPERTS},
          "rho", round(rho, 4), "rank_same", rank_same)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
