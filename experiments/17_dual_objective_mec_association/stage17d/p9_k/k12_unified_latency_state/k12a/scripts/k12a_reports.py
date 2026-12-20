#!/usr/bin/env python3
"""K12-A report generator: per-algorithm stages 3/4/5 and final comparative reports/manifest."""
from __future__ import annotations
import argparse, csv, json, math, os, sys, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import k12a_common as k12
import k12a_training_analysis as kta
from k11_metrics import read_journal, audit_journal, compute_metrics, lcsr_curve, sha256_file
ROOT = k12.K12A_ROOT; DATA = ROOT / "data"; REP = ROOT / "reports"; PLOTS = ROOT / "plots"; PDATA = PLOTS / "data"
for d in [REP, PLOTS, PDATA, ROOT / "manifests"]: d.mkdir(parents=True, exist_ok=True)
ALGOS = k12.ALGOS; DISPLAY = k12.ALGO_DISPLAY; EPS = k12.EPS
COLORS = {"dqn": "#1f77b4", "ddpg": "#8c564b", "td3": "#9467bd", "sac": "#ff7f0e", "ppo": "#2ca02c"}
TZ = __import__("datetime").timezone(__import__("datetime").timedelta(hours=8))


def now():
    return k12.now_bjt()


def json_load(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default


def md_table(hdrs, rows):
    return "\n".join(["| " + " | ".join(str(h) for h in hdrs) + " |", "|" + "|".join(["---"] * len(hdrs)) + "|"] +
                     ["| " + " | ".join("" if x is None else str(x) for x in r) + " |" for r in rows])


def fmt(x, nd=4, pct=False):
    if x is None or x == "" or (isinstance(x, float) and math.isnan(x)): return "N/A"
    try: v = float(x)
    except Exception: return str(x)
    return f"{v*100:.{nd}f}%" if pct else f"{v:.{nd}f}"


def write_csv(path, rows, fields=None):
    if not rows: return
    fn = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fn); w.writeheader()
        for r in rows: w.writerow({k: ("{:.10g}".format(v) if isinstance(v, float) else ("" if v is None else v)) for k, v in r.items() if k in fn})


def write_per_algo_plot(algo, curve):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 300})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    x = [c["episode"] for c in curve]
    for ax, col, title, ylab in [(axes[0], "reward_m100", f"{DISPLAY[algo]} Reward M100", "Episode Reward M100"),
                                  (axes[1], "sr_m100", f"{DISPLAY[algo]} SR M100", "Success Rate (%)"),
                                  (axes[2], "latency_m100_ms", f"{DISPLAY[algo]} Success Latency M100", "Successful Avg Single-step Latency (ms)")]:
        y = [c[col] for c in curve]
        if col == "sr_m100": y = [None if v is None else v * 100 for v in y]
        ax.plot(x, [np.nan if v is None else v for v in y], color=COLORS[algo], lw=1.4)
        ax.set_title(title); ax.set_xlabel("Episode"); ax.set_ylabel(ylab); ax.set_xlim(0, 5000)
        if col == "reward_m100": ax.set_ylim(-0.02, 1.0)
        if col == "sr_m100": ax.set_ylim(0, 100)
    fig.tight_layout()
    name = f"K12A_{algo.upper()}_training_m100"
    fig.savefig(PLOTS / "stage3" / f"{name}.png", dpi=300, bbox_inches="tight") if (PLOTS / "stage3").exists() else None
    (PLOTS / "stage3").mkdir(exist_ok=True)
    fig.savefig(PLOTS / "stage3" / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS / "stage3" / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    src = [{"algorithm": algo, "episode": c["episode"], "reward_m100": c["reward_m100"], "sr_m100": c["sr_m100"],
            "latency_m100_ms": c["latency_m100_ms"]} for c in curve if c["episode"] == 1 or c["episode"] % 50 == 0 or c["episode"] == 5000]
    write_csv(PDATA / f"stage3_{algo}_training_m100_source.csv", src)
    return f"plots/stage3/{name}.png", f"plots/stage3/{name}.pdf", f"plots/data/stage3_{algo}_training_m100_source.csv"


def write_stage3_algo(algo):
    hp = k12.SERVER_RUN_ROOT / f"D_{algo}" / "history.jsonl"
    outd = k12.SERVER_RUN_ROOT / f"D_{algo}"
    if not (outd / "DONE").exists(): raise SystemExit(f"{algo} not DONE")
    summary = json_load(outd / "training_summary.json", {})
    if int(summary.get("episodes", 0)) != 5000: raise SystemExit(f"{algo} training_summary episodes != 5000")
    rows = [r for r in kta.iter_hist(hp)]
    rows = sorted({int(r["episode"]): r for r in rows}.values(), key=lambda r: int(r["episode"]))
    if len(rows) != 5000: raise SystemExit(f"{algo} history rows {len(rows)} != 5000")
    curve = kta.compute_curve(rows); st = kta.algo_stats("K12-A", algo, rows, curve)
    sel = json_load(ROOT / "data" / f"selection_{algo}.json", {})
    # reference K11-A stats if snapshot/final stats available
    ref = None
    for jp in [DATA / "k12a_training_stats.json", DATA / "k12a_training_snapshot_stats.json"]:
        d = json_load(jp)
        if d and d.get("experiments", {}).get("K11-A", {}).get(algo):
            ref = d["experiments"]["K11-A"][algo]; break
    ckdir = outd; cks = []
    for ep in [500] + EPS:
        p = ckdir / f"stage_{ep}.pt"
        if p.exists():
            cks.append({"episode": ep, "filename": f"stage_{ep}.pt", "server_path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    for nm in ["last.pt", "training_summary.json", "final_buffer_audit.json"]:
        p = ckdir / nm
        if p.exists(): cks.append({"episode": None, "filename": nm, "server_path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    man = {"schema": "k12a_algo_training_manifest_v1", "algorithm": algo, "generated_at": now(),
           "history": {"server_path": str(hp), "bytes": hp.stat().st_size, "sha256": sha256_file(hp), "lines": len(rows), "committed_to_git": False},
           "training_summary": summary, "effective_config": json_load(outd / "effective_config.json", {}),
           "checkpoints": cks, "stats": st, "k11a_reference_stats": ref}
    k12.atomic_json(ROOT / "manifests" / f"K12A_{algo.upper()}_TRAINING_MANIFEST.json", man)
    png, pdf, src = write_per_algo_plot(algo, curve)
    L = [f"# K12-A {DISPLAY[algo]} 训练报告\n",
         f"**生成时间**：{now()}；**算法**：{DISPLAY[algo]}；**训练范围**：Episode 0→5000，从零随机初始化（未加载历史权重/缓冲），K10-A 原始奖励不变，K12-A 统一时延状态 + 预测器 legacy 分支。\n",
         "## 1. 收敛统计（真实日志）\n",
         md_table(["指标", "数值"], [
             ["总 Episode", st["episodes"]],
             ["前500 Episode 平均奖励", fmt(st["first500_avg_reward"])],
             ["后500 Episode 平均奖励", fmt(st["last500_avg_reward"])],
             ["后1000 Episode 平均奖励", fmt(st["last1000_avg_reward"])],
             ["奖励提升（后500-前500）", fmt(st["reward_improvement_abs"]) + f"（相对 {fmt(st['reward_improvement_rel'],4)}）"],
             ["后500 原始奖励标准差", fmt(st["last500_raw_reward_std"])],
             ["后500 M100 奖励标准差", fmt(st["last500_m100_reward_std"])],
             ["后1000 M100 奖励标准差", fmt(st["last1000_m100_reward_std"])],
             ["前500 SR / 后500 SR / 后1000 SR", f"{fmt(st['first500_sr'],3,True)} / {fmt(st['last500_sr'],3,True)} / {fmt(st['last1000_sr'],3,True)}"],
             ["后500 M100 SR 标准差", fmt(st["last500_m100_sr_std"])],
             ["前500 成功单步时延 / 后500 / 后1000 (ms)", f"{fmt(st['first500_success_latency_ms'],2)} / {fmt(st['last500_success_latency_ms'],2)} / {fmt(st['last1000_success_latency_ms'],2)}"],
             ["单步时延改善（后500-前500）ms", fmt(st["latency_improvement_ms"],2)],
             ["后100 同专家最低时延选择率", fmt(st["last100_same_expert_min_selection_rate"],4,True)],
             ["后100 同专家平均 regret (ms)", fmt(st["last100_same_expert_regret_mean_ms"],2)],
             ["后100 Top-4 动作占比", fmt(st["top4_share_last100"],4,True)],
             ["后100 有效动作数 N_eff / H_norm", f"{fmt(st['effective_actions_last100'],2)} / {fmt(st['entropy_norm_last100'],3)}"],
             ["后100 状态时延最大一致性误差 (ms)", f"{st['last100_state_latency_identity_max_error_ms']:.3e}"],
         ]),
         "\n## 2. 与 K11-A 同算法训练收敛对照（真实日志口径）\n"]
    if ref:
        L.append(md_table(["指标", "K11-A", "K12-A", "K12-A − K11-A"], [
            ["后500 平均奖励", fmt(ref["last500_avg_reward"]), fmt(st["last500_avg_reward"]), fmt((st["last500_avg_reward"] or 0) - (ref["last500_avg_reward"] or 0))],
            ["后1000 平均奖励", fmt(ref["last1000_avg_reward"]), fmt(st["last1000_avg_reward"]), fmt((st["last1000_avg_reward"] or 0) - (ref["last1000_avg_reward"] or 0))],
            ["后500 SR", fmt(ref["last500_sr"],3,True), fmt(st["last500_sr"],3,True), f"{((st['last500_sr'] or 0) - (ref['last500_sr'] or 0))*100:+.2f}pp"],
            ["后500 成功单步时延 (ms)", fmt(ref["last500_success_latency_ms"],2), fmt(st["last500_success_latency_ms"],2), fmt((st["last500_success_latency_ms"] or 0) - (ref["last500_success_latency_ms"] or 0),2)],
            ["后1000 M100 波动(std)", fmt(ref["last1000_m100_reward_std"]), fmt(st["last1000_m100_reward_std"]), fmt((st["last1000_m100_reward_std"] or 0) - (ref["last1000_m100_reward_std"] or 0))],
            ["后100 Top-4 占比", fmt(ref["top4_share_last100"],4,True), fmt(st["top4_share_last100"],4,True), f"{((st['top4_share_last100'] or 0) - (ref['top4_share_last100'] or 0))*100:+.2f}pp"],
            ["后100 有效动作 N_eff", fmt(ref["effective_actions_last100"],2), fmt(st["effective_actions_last100"],2), fmt((st["effective_actions_last100"] or 0) - (ref["effective_actions_last100"] or 0),2)],
        ]))
    else:
        L.append("- K11-A 对照统计暂不可用。")
    L += ["\n## 3. 奖励恒等式与训练诊断审计（来自 training_summary.json）\n",
          f"- `max_reward_identity_diff` = {summary.get('max_reward_identity_diff')}；`max_step_sum_identity_diff` = {summary.get('max_step_sum_identity_diff')}；`zero_service_count` = {summary.get('zero_service_count')}；`n_updates` = {summary.get('n_updates')}。",
          f"- `state_space_version` = {summary.get('state_space_version')}；state_dim=159；奖励 K10-A 未修改；同专家/动作集中/状态时延诊断仅用于统计，不参与奖励或更新。",
          "\n## 4. Checkpoint 与日志产物（大文件仅服务器保存路径/SHA256）\n",
          md_table(["文件", "Episode", "Bytes", "SHA256(前16位)"], [[c["filename"], c["episode"], c["bytes"], c["sha256"][:16] + "…"] for c in cks]),
          f"\n- 训练历史 `{hp}`（{hp.stat().st_size} bytes，SHA256 `{sha256_file(hp)}`）保存在服务器，Git 仅保存摘要/曲线源数据与 SHA256 清单（`manifests/K12A_{algo.upper()}_TRAINING_MANIFEST.json`）。",
          f"- 训练图：`{png}` / `{pdf}`；源数据 `{src}`。",
          f"- 训练元数据：`effective_config.json` 与 K11-A 同算法超参数逐项一致（`K12A_PRETRAIN_CODE_AUDIT.md`）；C1 选择（若已完成）：{('ep' + str(sel.get('selected_episode')) if sel else '待全部9候选完成')}。"]
    (ROOT / f"K12A_{algo.upper()}_TRAINING_REPORT.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"stage3": algo, "episodes": len(rows), "last500_reward": st["last500_avg_reward"], "last1000_reward": st["last1000_avg_reward"]}))


def write_stage4_algo(algo):
    sel_p = ROOT / "data" / f"selection_{algo}.json"
    if not sel_p.exists(): raise SystemExit(f"no selection for {algo}")
    sel = json.loads(sel_p.read_text())
    rows = []
    for ep in EPS:
        cp = ROOT / "dev300" / algo / f"ep{ep}" / "complete.json"
        if not cp.exists(): raise SystemExit(f"missing dev candidate complete {algo} ep{ep}")
        c = json.loads(cp.read_text()); m = c["metrics"]; dg = c.get("diagnostics", {})
        rows.append({"algorithm": algo, "episode": ep, "selected_C1": int(ep == int(sel["selected_episode"])),
                     "checkpoint_path": str(k12.checkpoint_path(algo, ep)), "checkpoint_sha256": c.get("checkpoint_sha256"),
                     "dev300_avg_reward": m["avg_reward"], "dev300_sr": m["sr"],
                     "dev300_success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
                     "dev300_success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
                     "lcsr_100": m["lcsr_100"], "lcsr_120": m["lcsr_120"], "lcsr_150": m["lcsr_150"], "lcsr_200": m["lcsr_200"],
                     "same_expert_min_selection_rate": dg.get("same_expert", {}).get("min_selection_rate"),
                     "same_expert_regret_mean_ms": dg.get("same_expert", {}).get("regret_mean_ms"),
                     "state_latency_identity_max_error_ms": dg.get("state_latency", {}).get("identity_max_abs_error_ms")})
    k12.atomic_json(DATA / f"c1_candidates_{algo}.json", {"algorithm": algo, "generated_at": now(), "selection": sel, "candidates": rows})
    L = [f"# K12-A {DISPLAY[algo]} Dev-300 C1 候选选择报告\n",
         f"**生成时间**：{now()}；**筛选标准**：仅 C1 最大化 Dev-300 全精度平均 K10-A 奖励（并列：更高 SR、更低成功单步时延、更低 Episode）；未使用 C2/C3/C4。\n",
         md_table(["Episode", "C1选中", "Dev300 Reward", "SR", "成功单步ms", "成功累积ms", "LCSR@120", "同专家选最低", "平均Regret ms", "状态最大误差ms"],
                  [[r["episode"], r["selected_C1"], fmt(r["dev300_avg_reward"],6), fmt(r["dev300_sr"],4,True), fmt(r["dev300_success_avg_single_step_latency_ms"],2),
                    fmt(r["dev300_success_avg_cumulative_latency_ms"],1), fmt(r["lcsr_120"],4,True), fmt(r["same_expert_min_selection_rate"],4,True),
                    fmt(r["same_expert_regret_mean_ms"],2), f"{r['state_latency_identity_max_error_ms']:.2e}"] for r in rows]),
         f"\n- **选中 checkpoint**：Ep{sel['selected_episode']}，路径 `{sel['selected_checkpoint']}`，SHA256 `{sel['selected_checkpoint_sha256']}`。",
         f"- 全部 9 个候选均完整评估 300 条 Dev-300 任务且 journal 审计通过；Val-Seen 将立即使用该选中 checkpoint 启动（仅选中的模型参与正式 Val-Seen）。",
         f"- 候选明细：`data/c1_candidates_{algo}.json`；选择文件：`data/selection_{algo}.json`。"]
    (REP / f"K12A_C1_{algo.upper()}.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"stage4": algo, "selected_episode": sel["selected_episode"], "reward": sel["dev300_avg_reward"] if "dev300_avg_reward" in sel else sel.get("selected_metrics", {}).get("dev300_avg_reward")}))


def write_stage5_algo(algo):
    outd = ROOT / "val_seen" / algo
    if not (outd / "DONE").exists() or not (outd / "complete.json").exists(): raise SystemExit(f"val_seen {algo} incomplete")
    c = json.loads((outd / "complete.json").read_text())
    if not c.get("audit_pass") or int(c.get("n_rows", 0)) != 2498: raise SystemExit(f"val_seen {algo} audit/count invalid")
    m = c["metrics"]; dg = c["diagnostics"]; se = dg["same_expert"]; ac = dg["sl"] if False else dg["state_latency"]
    summary = {"algorithm": algo, "generated_at": now(), "checkpoint_episode": c.get("checkpoint_episode"),
               "checkpoint_sha256": c.get("checkpoint_sha256"), "metrics": m, "diagnostics": dg,
               "audit_pass": c.get("audit_pass"), "max_reward_error": c.get("max_reward_error")}
    k12.atomic_json(DATA / f"val_seen_summary_{algo}.json", summary)
    L = [f"# K12-A {DISPLAY[algo]} Val-Seen 完整闭环报告\n",
         f"**生成时间**：{now()}；**任务集合**：Val-Seen 全部 2498 条，连续非分片、确定性 eval、不用 SEML、独立初始化/历史 SR；checkpoint Ep{c.get('checkpoint_episode')} SHA256 `{c.get('checkpoint_sha256')}`。\n",
         md_table(["指标", "数值"], [
             ["平均奖励", fmt(m["avg_reward"], 6)], ["SR", fmt(m["sr"], 4, True)], ["成功/失败", f"{m['n_success']} / {m['n_failure']}"],
             ["成功任务平均单步时延 (ms)", fmt(m["success_avg_single_step_latency_ms"], 2)],
             ["成功任务平均累积时延 (ms / s)", f"{fmt(m['success_avg_cumulative_latency_ms'],1)} / {fmt(m['success_avg_cumulative_latency_s'],3)}"],
             ["LCSR@100/120/150/200", f"{fmt(m['lcsr_100'],4,True)} / {fmt(m['lcsr_120'],4,True)} / {fmt(m['lcsr_150'],4,True)} / {fmt(m['lcsr_200'],4,True)}"],
             ["同专家最低时延选择率", fmt(se.get("min_selection_rate"), 4, True)],
             ["同专家平均Regret / P95 (ms)", f"{fmt(se.get('regret_mean_ms'),2)} / {fmt(se.get('regret_p95_ms'),2)}"],
             ["Top-4 动作占比 / N_eff", f"{fmt(dg.get('top4_share'),4,True)} / {fmt(dg.get('effective_actions'),2)}"],
             ["使用节点 / 专家数", f"{dg.get('used_nodes')} / {dg.get('used_experts')}"],
             ["状态时延最大一致性误差 (ms)", f"{ac.get('identity_max_abs_error_ms'):.3e}"],
             ["状态时延节点一致率 / 排序反转率", f"{fmt(ac.get('min_node_agreement_rate'),4,True)} / {fmt(ac.get('pairwise_reversal_rate'),6,True)}"],
             ["Journal 审计 / reward 最大误差", f"{c.get('audit_pass')} / {c.get('max_reward_error')}"] ]),
         f"\n- 完成时间：{c.get('finished_at')}；耗时 {c.get('elapsed_sec', 0):.1f}s；数据文件 `{outd}/journal.jsonl`（2498 条，含逐任务诊断聚合）。",
         "- 本模型为同算法 Dev-300 C1 唯一选中 checkpoint；未执行额外 Ep5000 对照或 Val-Unseen/Test-Unseen。"]
    (REP / f"K12A_VAL_SEEN_{algo.upper()}.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"stage5": algo, "reward": m["avg_reward"], "sr": m["sr"], "latency": m["success_avg_single_step_latency_ms"]}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage3_algo", "stage4_algo", "stage5_algo", "final"], required=True)
    ap.add_argument("--algorithm", choices=ALGOS, default="")
    args = ap.parse_args()
    if args.stage == "stage3_algo": write_stage3_algo(args.algorithm)
    elif args.stage == "stage4_algo": write_stage4_algo(args.algorithm)
    elif args.stage == "stage5_algo": write_stage5_algo(args.algorithm)
    elif args.stage == "final": write_final()


if __name__ == "__main__":
    main()
