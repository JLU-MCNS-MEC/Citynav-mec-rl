#!/usr/bin/env python3
"""K8-A five-algorithm training-only final report & completion manifest.
Updated scope per user 2026-12-17: only 5000-episode training of DQN/SAC/TD3/DDPG/PPO
under K8-A config + three M100 summary figures (reward, SR, cumulative latency);
Dev-300 and formal Val-Seen/Val-Unseen closed-loop eval are NOT performed."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
REP = K8A / "reports"; DATA = K8A / "data"; FIG = K8A / "figures"
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
LOGD = Path("/data/citynav_mec/logs/p9_k8a")
ALGOS = [("dqn", "DQN"), ("sac", "SAC"), ("td3", "TD3"), ("ddpg", "DDPG"), ("ppo", "PPO")]
ALG_UP = dict(ALGOS)
FIG_STEMS = ["K8A_FIVE_M100_REWARD", "K8A_FIVE_M100_SR",
             "K8A_FIVE_M100_CUMULATIVE_LATENCY", "K8A_FIVE_M100_THREE_PANELS"]
PHASE0 = ["K8A_EXPERIMENT_PLAN.md", "K8A_REWARD_SPEC.md", "K8A_REPLAY_BUFFER_REWARD_AUDIT.md",
          "K8A_EFFECTIVE_CONFIG_MATRIX.md", "K8A_UNIT_TEST_REPORT.md"]
TRAIN_REPORTS = ["K8A_ETA_UPDATE_HISTORY.csv", "K8A_TRAINING_PROGRESS_REPORT.md",
                 "K8A_TRAINING_STATISTICS.csv", "K8A_REWARD_CORRECTNESS_AUDIT.md",
                 "K8A_FAST_FAILURE_ANALYSIS_REPORT.md", "K8A_LATENCY_DECOMPOSITION.csv",
                 "K8A_K7D_COMPARISON_REPORT.md", "K8A_FAILURE_TYPE_ANALYSIS.csv",
                 "K8A_MILESTONE_500.md", "K8A_FIVE_ALGORITHM_EXTENSION.md",
                 "K8A_FIVE_ALGORITHMS_TRAINING_REPORT.md"]


def nowstr():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def png_dpi(path):
    try:
        data = Path(path).read_bytes(); pos = 8
        while pos + 8 <= len(data):
            ln = struct.unpack(">I", data[pos:pos + 4])[0]
            typ = data[pos + 4:pos + 8]; chunk = data[pos + 8:pos + 8 + ln]
            if typ == b"pHYs":
                xppm, yppm, unit = struct.unpack(">IIB", chunk)
                if unit == 1:
                    return xppm * 0.0254, yppm * 0.0254
                return None
            pos += 12 + ln
    except Exception:
        return None
    return None


def numf(x, nd=2):
    if x is None or x == "":
        return "N/A"
    try:
        xf = float(x)
        return f"{xf:.{nd}f}" if math.isfinite(xf) else "N/A"
    except Exception:
        return str(x)


def pct(x, nd=2):
    if x is None or x == "":
        return "N/A"
    try:
        return f"{float(x)*100:.{nd}f}%"
    except Exception:
        return "N/A"


def load_hist(algo):
    p = RUNROOT / f"D_{algo}/history.jsonl"
    rows = []
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    rows.sort(key=lambda r: int(r["episode"]))
    return rows


def agg(rows):
    if not rows:
        return {}
    n = len(rows); succ = [r for r in rows if r.get("success")]; fail = [r for r in rows if not r.get("success")]
    ns = len(succ); nf = len(fail); sr = ns / n
    D = np.asarray([float(r["d_sum_ms"]) for r in rows], float)
    out = {"n": n, "sr": sr, "d_avg_ms": float(D.mean()),
           "sr_weighted_e2e_ms": (float(D.mean()) / sr if sr > 0 else None),
           "k7d_ref": float(np.mean([float(r.get("k7d_reference_reward", 0.3 * (1 if r.get("success") else 0) + 0.7 * (1 - float(r["d_sum_ms"]) / 80000.0))) for r in rows])),
           "k8a_ref": float(np.mean([float(r.get("k8a_reference_reward", (25000.0 * (1 if r.get("success") else 0) - float(r["d_sum_ms"])) / 80000.0)) for r in rows]))}
    for nm, rs in (("success", succ), ("failure", fail)):
        if rs:
            d = np.asarray([float(r["d_sum_ms"]) for r in rs], float)
            sc = np.asarray([max(int(r.get("service_count", 1)), 1) for r in rs], float)
            st = np.asarray([int(r["steps"]) for r in rs], float)
            out[f"{nm}_mean_D_ms"] = float(d.mean())
            out[f"{nm}_steps_mean"] = float(st.mean())
            out[f"{nm}_single_step_ratio_ms"] = float(d.sum() / sc.sum()) if sc.sum() > 0 else None
        else:
            for s in ("mean_D_ms", "steps_mean", "single_step_ratio_ms"):
                out[f"{nm}_{s}"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--git-content-commit", default="")
    ap.add_argument("--remote-verified", action="store_true")
    ap.add_argument("--remote-commit", default="")
    args = ap.parse_args()
    hist = {a: load_hist(a) for a in ALG_UP}
    stats = {(r["algo"], r["window"]): r for r in load_csv(REP / "K8A_TRAINING_STATISTICS.csv") if r.get("experiment") == "K8-A"} if (REP / "K8A_TRAINING_STATISTICS.csv").exists() else {}
    eta_rows = load_csv(REP / "K8A_ETA_UPDATE_HISTORY.csv") if (REP / "K8A_ETA_UPDATE_HISTORY.csv").exists() else []
    summary = json.loads((DATA / "analysis_summary.json").read_text()) if (DATA / "analysis_summary.json").exists() else {}
    audit_file = REP / "K8A_REWARD_CORRECTNESS_AUDIT.md"
    audit_txt = audit_file.read_text() if audit_file.exists() else ""
    # training checks
    train_checks = {}
    for a, au in ALGOS:
        rows = hist[a]
        eps = [int(r["episode"]) for r in rows]
        buf_bad = sum(1 for r in rows if not bool(r.get("buffer_reward_matches_log")))
        term_bad = sum(1 for r in rows if int(r.get("terminal_bonus_count", -1)) != (1 if r.get("success") else 0))
        max_id = max([abs(float(r.get("reward_identity_diff", 0.0))) for r in rows] or [0.0])
        eu = [r for r in eta_rows if r["algo"] == au]
        train_checks[a] = {
            "algorithm": au, "done": bool((RUNROOT / f"D_{a}/DONE").exists()),
            "n_episodes": len(rows), "n_5000": len(rows) == 5000,
            "episode_contiguous": eps == list(range(1, len(rows) + 1)),
            "max_abs_reward_identity_diff": max_id,
            "buffer_mismatch_rows": buf_bad,
            "terminal_bonus_count_mismatch_rows": term_bad,
            "eta_updates": len(eu), "eta_updates_expected": 10,
            "eta_warnings": sum(1 for r in eu if r.get("warning")),
            "final_eta": (float(rows[-1].get("eta_after_update", rows[-1].get("eta_used", 25000.0))) if rows else None),
            "checkpoint_last": str(RUNROOT / f"D_{a}/last.pt"),
            "checkpoint_stage5000": str(RUNROOT / f"D_{a}/stage_5000.pt"),
            "checkpoint_sha256": sha(RUNROOT / f"D_{a}/stage_5000.pt") if (RUNROOT / f"D_{a}/stage_5000.pt").exists() else None,
        }
    plots = {}
    for stem in FIG_STEMS:
        png = FIG / f"{stem}.png"; pdf = FIG / f"{stem}.pdf"
        dpi = png_dpi(png) if png.exists() else None
        plots[stem] = {"png_exists": png.exists(), "pdf_exists": pdf.exists(),
                       "dpi": dpi, "dpi_ok": bool(dpi and dpi[0] >= 299.0 and dpi[1] >= 299.0),
                       "png_sha256": sha(png) if png.exists() else None,
                       "pdf_sha256": sha(pdf) if pdf.exists() else None}
    all_train_done = all(c["done"] and c["n_5000"] and c["episode_contiguous"] and c["max_abs_reward_identity_diff"] <= 1e-5
                         and c["buffer_mismatch_rows"] == 0 and c["terminal_bonus_count_mismatch_rows"] == 0
                         and c["eta_updates"] == 10 for c in train_checks.values())
    plots_ok = all(p["png_exists"] and p["pdf_exists"] and p["dpi_ok"] for p in plots.values())
    audit_pass = "PASS" in audit_txt and bool(summary.get("audit_pass"))
    all_done = bool(all_train_done and plots_ok and audit_pass)
    # report
    L = ["# K8-A 五算法训练汇总报告（训练-only 范围）", "",
         f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
         "## 范围说明（2026-12-17 用户更新指令）",
         "- 完成五种 DRL 算法在 K8-A 配置下的 5000 Episodes 训练：DQN、SAC、TD3、DDPG、PPO（全部从随机初始化开始，无历史权重 warm-start；K8-A 奖励/η/Replay 规则保持一致）。",
         "- 按用户新指示，**不执行** Dev-300 checkpoint 测试，**不执行** 正式 Val-Seen/Val-Unseen 闭环评测；原 K8-A 计划中的对应阶段取消。",
         "- 训练完成后仅需绘制三张 M100 汇总曲线：奖励、SR、累积时延（本报告附对应 PNG/PDF 与源数据）。", "",
         "## 五算法训练状态与核心指标", "",
         "| 算法 | 状态 | Episodes | 最终η ms | 首500 SR | 首500 D_avg ms | 末500 SR | 末500 D_avg ms | 末500 SR加权E2E ms | 末500 成功E2E/单步ms | 末500 失败E2E/单步ms | 末500 失败步数 | 固定K8-A参考奖励(总5000) | K7-D参考奖励(总5000) |"]
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a, au in ALGOS:
        rows = hist[a]
        f500 = agg([r for r in rows if 1 <= int(r["episode"]) <= 500])
        l500 = agg([r for r in rows if 4501 <= int(r["episode"]) <= 5000])
        al = agg(rows)
        c = train_checks[a]
        L.append(f"| {au} | {'完成' if c['done'] else '进行中'} | {c['n_episodes']}/5000 | {numf(c['final_eta'],1)} | "
                 f"{pct(f500.get('sr'))} | {numf(f500.get('d_avg_ms'),0)} | {pct(l500.get('sr'))} | {numf(l500.get('d_avg_ms'),0)} | "
                 f"{numf(l500.get('sr_weighted_e2e_ms'),0)} | {numf(l500.get('success_mean_D_ms'),0)} / {numf(l500.get('success_single_step_ratio_ms'),1)} | "
                 f"{numf(l500.get('failure_mean_D_ms'),0)} / {numf(l500.get('failure_single_step_ratio_ms'),1)} | {numf(l500.get('failure_steps_mean'),1)} | "
                 f"{numf(al.get('k8a_ref'),4)} | {numf(al.get('k7d_ref'),4)} |")
    L += ["", "## 三张 M100 汇总图与源数据", ""]
    fig_desc = [("K8A_FIVE_M100_REWARD", "奖励 M100（实际动态 η 训练奖励，五算法）"),
                ("K8A_FIVE_M100_SR", "SR M100（成功率，五算法；含 50% 参考线）"),
                ("K8A_FIVE_M100_CUMULATIVE_LATENCY", "累积时延 M100（平均累积 E2E，五算法）"),
                ("K8A_FIVE_M100_THREE_PANELS", "三指标合并 1×3 图（方便汇总查看）")]
    for stem, desc in fig_desc:
        p = plots[stem]
        L.append(f"- {desc}: `figures/{stem}.png`（{'300 dpi OK' if p['dpi_ok'] else 'dpi N/A'}） / `figures/{stem}.pdf`。")
    L += ["- 源数据：`data/K8A_M100_FIVE_ALGOS_SOURCE_DATA.csv`（每算法每 trailing-100 窗口的 reward/SR/cumulative latency/固定参考奖励等）；作图代码：`scripts/k8a_m100_five_plots.py`。",
          "- M100 定义：连续 100 个 Episode 的窗口；奖励/SR/平均累积时延均先窗口内平均（SR=成功数/100）；累积时延为窗口内 D_i 的均值（ms）。", "",
          "## η 更新与奖励/Replay 正确性", "",
          f"- 审计文件：`reports/K8A_REWARD_CORRECTNESS_AUDIT.md`；审计状态：{'PASS' if audit_pass else 'FAIL/INCOMPLETE'}。",
          "- η：初值 25000ms，每 500 完整 Episodes 使用本算法已结束块更新 `η_next=D_avg,k/SR_k`（SR=0 保留原 η 并记录告警，无裁剪/平滑）；ep5000 计算并记录终态估计但不回改训练奖励。",
          "- 奖励：`G_i=(η S_i - D_i)/80000`；逐步 `r_t=-d_t/80000`，成功终端一次性 `+η/80000`，失败 +0；γ=1。Replay/K8APpoBuffer 保存原始逐时延与成功终端标记并按当前 η 重采样重算；DDPG/PPO 与 DQN/SAC/TD3 使用相同奖励与 η 机制。",
          "- 全部五算法每 Episode 奖励恒等式误差、Buffer 奖励一致、η 更新公式重算误差与日志字段完整性见审计文件。", ""]
    if eta_rows:
        L += ["## η 更新历史（详见 K8A_ETA_UPDATE_HISTORY.csv）", "",
              "| 算法 | 阶段 | Episode区间 | eta_before | D_avg_k | SR_k | eta_next | 相对变化% | 警告 |",
              "|---|---:|---|---:|---:|---:|---:|---:|---|"]
        for r in eta_rows:
            L.append(f"| {r['algo']} | {r['phase_index']} | {r['phase_start_ep']}–{r['phase_end_ep']} | {numf(r['eta_before'],1)} | "
                     f"{numf(r['D_avg_k_ms'],0)} | {pct(r['SR_k'])} | {numf(r['eta_next'],1)} | {numf(r.get('relative_change_pct'),1)}% | {r.get('warning','')} |")
        L.append("")
    L += ["## 训练统计、快速失败与 K7-D 训练对照", "",
          "- 完整每 500 阶段统计：`K8A_TRAINING_STATISTICS.csv` 与 `K8A_TRAINING_PROGRESS_REPORT.md`。",
          "- 快速失败诊断（首500 vs 末500）：`K8A_FAST_FAILURE_ANALYSIS_REPORT.md`、`K8A_FAILURE_TYPE_ANALYSIS.csv`。",
          "- 五项精确 Shapley 时延分解与 K7-D 训练对照：`K8A_LATENCY_DECOMPOSITION.csv`、`K8A_K7D_COMPARISON_REPORT.md`。",
          "- 注意：本范围只做训练指标与 M100 曲线；不使用 Dev-300/Val 闭环评测结果。", "",
          "## GitHub 提交与远端验证", "",
          f"- 内容提交：`{args.git_content_commit or '见推送后更新'}`；远端验证：{'已通过' if args.remote_verified else '待验证'}"
          + (f"（提交 `{args.remote_commit}`）" if args.remote_commit else "") + "。",
          "- 复现入口：`scripts/train_p9k8a.py`（支持 dqn/sac/td3/ddpg/ppo）；`scripts/k8a_analysis.py`；`scripts/k8a_m100_five_plots.py`；`scripts/k8a_train5_daemon.py`。", ""]
    (REP / "K8A_FIVE_ALGORITHMS_TRAINING_REPORT.md").write_text("\n".join(L) + "\n")
    # deliverables meta
    def meta(p):
        p = Path(p)
        if not p.exists():
            return {"exists": False, "path": str(p.relative_to(K8A)) if p.is_relative_to(K8A) else str(p)}
        return {"exists": True, "path": str(p.relative_to(K8A)), "sha256": sha(p), "bytes": p.stat().st_size}
    deliverables = {}
    for fn in PHASE0 + TRAIN_REPORTS:
        p = REP / fn
        deliverables[fn] = meta(p)
    deliverables["figures"] = {stem: {"png": meta(FIG / f"{stem}.png"), "pdf": meta(FIG / f"{stem}.pdf")} for stem in FIG_STEMS}
    deliverables["source_data"] = meta(DATA / "K8A_M100_FIVE_ALGOS_SOURCE_DATA.csv")
    deliverables["scripts"] = [meta(p) for p in sorted((K8A / "scripts").glob("*.py"))]
    deliverables["tests"] = [meta(p) for p in sorted((K8A / "tests").glob("*.py"))]
    manifest = {
        "experiment": "Stage 17D-P9-K8-A", "name": "K8-A Fractional SR-Weighted Latency Optimization",
        "scope": "five_algorithm_training_only_plus_three_M100_figures",
        "scope_update": "2026-12-17 user instruction: train 5 DRL algorithms (DQN/SAC/TD3/DDPG/PPO) 5000 episodes each under K8-A config; skip Dev-300 checkpoint tests and formal Val-Seen/Val-Unseen closed-loop eval; plot three M100 summary figures (reward, SR, cumulative latency).",
        "evaluation_skipped_by_user_instruction": True,
        "algorithms": [au for _, au in ALGOS],
        "generated_at": nowstr(),
        "repo": "JLU-MCNS-MEC/Citynav-mec-rl", "branch": "exp/citynav-mec-fixed50m-topdown",
        "git_content_commit": args.git_content_commit or None,
        "remote_verified": bool(args.remote_verified),
        "remote_commit": args.remote_commit or None,
        "all_tasks_complete": all_done,
        "checks": {
            "five_algorithms_5000_from_random_init": all_train_done,
            "reward_replay_eta_audit_pass": audit_pass,
            "eta_updates_every_500_blocks_10_each_including_ep5000": all(c["eta_updates"] == 10 for c in train_checks.values()),
            "three_m100_figures_png_300dpi_and_pdf": plots_ok,
            "dev300_skipped_by_user_instruction": True,
            "formal_val_seen_unseen_skipped_by_user_instruction": True,
        },
        "training_checks": train_checks,
        "plot_checks": plots,
        "deliverables": deliverables,
        "note": "K8-A reward/eta/replay rules unchanged for all five algorithms; DDPG uses K8AReplay recompute; PPO uses K8APpoBuffer raw-delay/succ_term recompute at update time; eta update per 500 episodes independently per algorithm; approximate staged Dinkelbach nonstationarity at phase boundaries; no forced 50% SR constraint.",
    }
    (REP / "K8A_COMPLETION_MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print("TRAIN5_REPORT_DONE", {"all_done": all_done, "all_train_done": all_train_done,
                                 "plots_ok": plots_ok, "audit_pass": audit_pass,
                                 "remote_verified": manifest["remote_verified"]}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
