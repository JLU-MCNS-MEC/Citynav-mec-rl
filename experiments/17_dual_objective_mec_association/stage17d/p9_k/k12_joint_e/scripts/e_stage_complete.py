#!/usr/bin/env python3
"""Per-algorithm completion package for K12-Joint-E Stage3 (SAC-Hybrid/DDQN-Branch Ep4000 DONE)
and Stage4 (DDPG-A/DDPG-B Ep6000 DONE): export compressed training artifacts, verify checkpoints,
generate summary JSON, quick group figure PNG300+PDF+sourceCSV+script, Chinese stage report.
Only reads server run history/updates/checkpoints; no training changes.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); import j_common as jc
import e_analysis as ea

LABEL = {"sac_hybrid": "SAC-Hybrid", "ddqn_branch": "DDQN-Branch", "ddpg_a": "DDPG-A", "ddpg_b": "DDPG-B"}
BASE_KEY = {"sac_hybrid": "SAC-Original", "ddqn_branch": "DDQN-Original", "ddpg_a": "DDPG-2x256", "ddpg_b": "DDPG-2x256"}
BASE_NAME = {"SAC-Original": "SAC-Original", "DDQN-Original": "DDQN-Original", "DDPG-2x256": "DDPG-2x256"}
COLORS = {"cand": "#0072B2", "base": "#D55E00", "d3": "#009E73", "d4": "#CC79A7"}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def load_hist(path, limit=None):
    rows = []
    if Path(path).exists():
        with open(path, encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                try: rows.append(json.loads(ln))
                except Exception: continue
                if limit and len(rows) >= limit: break
    return rows


def rolling(rows, window, metric):
    out = []; buf = []
    for r in rows:
        if metric == "reward": v = ea.reward_of(r)
        elif metric == "sr": v = 1.0 if r.get("success") else 0.0
        elif metric == "latency":
            v = ea.lat_of(r) if hasattr(ea, "lat_of") else (r.get("avg_single_step_latency_ms") if r.get("success") else None)
        else: v = r.get(metric)
        buf.append(v)
        if len(buf) > window: buf.pop(0)
        if len(buf) < window: out.append(None); continue
        if metric == "latency":
            vv = [float(x) for x in buf if x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))]
            out.append(float(np.mean(vv)) if vv else None)
        else:
            vv = [float(x) for x in buf if x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))]
            out.append(float(np.mean(vv)) if vv else None)
    return out


def checkpoint_manifest(algo, cfg):
    rd = Path(cfg["run_dir"]); rows = []
    eps = list(cfg.get("checkpoints", []))
    entries = [(f"stage_{int(ep)}.pt", int(ep), "stage_checkpoint") for ep in eps] + [("last.pt", None, "latest_recovery")]
    for fn, ep, kind in entries:
        p = rd / fn; rec = {"algorithm": LABEL[algo], "algo_id": algo, "episode": ep, "kind": kind, "filename": fn, "path": str(p), "exists": p.exists()}
        if p.exists():
            rec["size_bytes"] = p.stat().st_size; rec["sha256"] = sha_file(p)
            if ep is None:
                try:
                    ck = __import__("torch").load(str(p), map_location="cpu", weights_only=False)
                    rec["checkpoint_episode"] = int(ck.get("episode", 0)); rec["global_step"] = ck.get("global_step"); rec["updates"] = ck.get("updates")
                    rec["schema"] = ck.get("schema"); rec["policy_keys"] = sorted((ck.get("policy") or {}).keys())
                except Exception as e:
                    rec["load_error"] = str(e)
        rows.append(rec)
    outd = ROOT / "training"; outd.mkdir(parents=True, exist_ok=True)
    jc.write_csv(outd / f"checkpoint_manifest_{algo}.csv", rows, fieldnames=list(rows[0].keys()))
    jc.write_json_atomic(outd / f"checkpoint_manifest_{algo}.json", {"time": jc.now_bjt(), "algorithm": algo, "n_entries": len(rows), "entries": rows,
                                                                    "all_exist": all(r["exists"] for r in rows), "missing": [r["filename"] for r in rows if not r["exists"]]})
    return rows


def update_diagnostics(algo, rd, target):
    up = rd / "updates.jsonl.gz"; out = {"source": str(up), "exists": up.exists(), "n_updates": 0, "alpha_clamp_high_rate": None, "diag_rows": 0}
    keys = ["loss_q", "loss_pi", "td_error", "td_error_nav", "td_error_lat", "mean_q", "mean_q_nav", "mean_q_lat", "alpha", "entropy", "entropy_gap",
            "grad_power_head", "grad_bw_head", "grad_mec_head", "diag_nav_grad_norm", "diag_lat_grad_norm", "diag_nav_lat_grad_cosine", "diag_nav_lat_grad_conflict_element_fraction"]
    sums = {k: [] for k in keys}; nclamp = 0; hi = 0; lo = 0; diag_n = 0
    if up.exists():
        with gzip.open(up, "rt", encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                try: r = json.loads(ln)
                except Exception: continue
                out["n_updates"] += 1
                for k in keys:
                    v = r.get(k)
                    if isinstance(v, (int, float)) and math.isfinite(float(v)): sums[k].append(float(v))
                if r.get("alpha_clamp_high") is not None:
                    nclamp += 1; hi += 1 if r["alpha_clamp_high"] else 0; lo += 1 if r.get("alpha_clamp_low") else 0
                if r.get("diag_nav_grad_norm") is not None: diag_n += 1
    out["diag_rows"] = diag_n
    out["alpha_clamp_high_rate"] = (hi / nclamp) if nclamp else None
    out["alpha_clamp_low_rate"] = (lo / nclamp) if nclamp else None
    out["summary"] = {k: ({"n": len(v), "mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} if v else None) for k, v in sums.items()}
    return out


def plot_stage(algo, stage_tag, rows, base_rows, summary, base_summary):
    FIGS = ROOT / "plots" / "figures"; SRC = ROOT / "plots" / "source"; FIGS.mkdir(parents=True, exist_ok=True); SRC.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8))
    src = []
    panels = [("reward", "M200 Reward", "Reward"), ("sr", "M200 Success Rate (%)", "SR (%)"), ("latency", "M200 Success Single-Step Latency (ms)", "Latency (ms)")]
    for ax, (met, title, ylab) in zip(axes.flatten()[:3], panels):
        for key, lab, col, rs in [("cand", LABEL[algo], COLORS["cand"], rows), ("base", BASE_KEY[algo], COLORS["base"], base_rows)]:
            vals = rolling(rs, 200, met)
            y = [(v * 100 if met == "sr" and v is not None else v) for v in vals]
            eps = [int(r.get("episode", i + 1)) for i, r in enumerate(rs)]
            ax.plot(eps, y, lw=1.7, color=col, label=lab)
            for e, v in zip(eps, y): src.append({"panel": met, "algorithm": lab, "episode": e, "metric": met, "window": 200, "value": v})
        ax.set_title(title); ax.set_xlabel("Episode"); ax.set_ylabel(ylab); ax.grid(True, alpha=0.25)
        if met == "reward": ax.set_ylim(0.4, 0.85)
        if met == "sr": ax.set_ylim(0, 100)
        if met == "latency": ax.legend(fontsize=8, frameon=False)
    # 4th panel: key diagnostic metric from history M200 or last500
    ax = axes.flatten()[3]
    diag_key = {"sac_hybrid": "sac_alpha", "ddqn_branch": "td_error", "ddpg_a": "node_power_range_mean", "ddpg_b": "td_error_nav"}[algo]
    if algo == "sac_hybrid": diag_title = "Alpha (M200 mean)"; diag_metric = "sac_alpha"
    elif algo == "ddqn_branch": diag_title = "TD error (M200 mean)"; diag_metric = "td_error"
    elif algo == "ddpg_a": diag_title = "Node resource output difference P (W, M200)"; diag_metric = "node_power_range_mean"
    else: diag_title = "TD error nav (M200 mean)"; diag_metric = "td_error_nav"
    eps = [int(r.get("episode", i + 1)) for i, r in enumerate(rows)]
    vals = rolling(rows, 200, diag_metric)
    # drop leading None for plot
    ax.plot(eps, vals, lw=1.7, color=COLORS["cand"], label=LABEL[algo])
    for e, v in zip(eps, vals): src.append({"panel": diag_metric, "algorithm": LABEL[algo], "episode": e, "metric": diag_metric, "window": 200, "value": v})
    ax.set_title(diag_title); ax.set_xlabel("Episode"); ax.set_ylabel(diag_metric); ax.grid(True, alpha=0.25); ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{stage_tag} — {LABEL[algo]} vs {BASE_KEY[algo]} (raw training records, M200 windows, no extra smoothing)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    png = FIGS / f"{stage_tag}_metrics.png"; pdf = FIGS / f"{stage_tag}_metrics.pdf"; csvp = SRC / f"{stage_tag}_metrics_source.csv"
    fig.savefig(png, dpi=320, bbox_inches="tight"); fig.savefig(pdf, bbox_inches="tight"); plt.close(fig)
    jc.write_csv(csvp, [{k: (round(v, 8) if isinstance(v, float) and math.isfinite(v) else v) for k, v in row.items()} for row in src], fieldnames=list(src[0].keys()))
    script = SRC / f"plot_{stage_tag}.py"
    script.write_text(f'''#!/usr/bin/env python3
"""Stage plotting script snapshot for {stage_tag} ({LABEL[algo]}). Source CSV: {csvp}"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path({str(HERE)!r})))
import e_stage_complete as esc
# Re-run via: python -I scripts/e_stage_complete.py --algorithm {algo} --stage {stage_tag}
if __name__ == "__main__":
    raise SystemExit("Invoke main e_stage_complete.py with matching --algorithm/--stage to regenerate this figure deterministically.")
''', encoding="utf-8")
    return {"png": str(png), "pdf": str(pdf), "source_csv": str(csvp), "script": str(script), "rows": len(src)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--algorithm", choices=list(LABEL.keys()), required=True); ap.add_argument("--stage", required=True)
    args = ap.parse_args(); a = args.algorithm; stage = args.stage
    cfg = jc.CONFIG["algorithms"][a]; rd = Path(cfg["run_dir"]); target = int(cfg["episodes"])
    done_p = rd / "DONE"
    if not done_p.exists(): raise SystemExit(f"DONE missing for {a}: {done_p}")
    done = jc.read_json(done_p, {}) or {}
    rows = load_hist(rd / "history.jsonl")
    mapping = jc.load_mapping()
    seq_ok = bool(len(rows) == target and [int(r.get("episode", 0)) for r in rows] == list(range(1, target + 1)) and all(str(r.get("task_id")) == str(mapping[int(r["episode"]) - 1]["task_id"]) for r in rows))
    if not seq_ok: raise SystemExit(f"history sequence mismatch for {a}: rows={len(rows)} target={target}")
    # export compressed data
    r_sub = subprocess.run([jc.PY, "-I", str(HERE / "e_export.py"), "--algorithm", a, "--tag", stage], cwd=str(ROOT), capture_output=True, text=True)
    if r_sub.returncode != 0:
        print(r_sub.stdout[-1000:], r_sub.stderr[-1000:]); raise SystemExit("e_export failed")
    ck = checkpoint_manifest(a, cfg)
    if not all(x["exists"] for x in ck): raise SystemExit(f"missing checkpoints for {a}")
    summary = ea.run_summary(rows, a)
    bkey = {"sac_hybrid": "sac_original", "ddqn_branch": "ddqn_original", "ddpg_a": "ddpg_2x256", "ddpg_b": "ddpg_2x256"}[a]
    baserows = load_hist(jc.CONFIG["baselines"][BASE_KEY[a]]["path"], limit=target)
    bs = ea.run_summary(baserows, bkey)
    l5 = summary.get("last500", {}); b5 = bs.get("last500", {}); l10 = summary.get("last1000", {}); q = summary.get("quality", {})
    diag = update_diagnostics(a, rd, target)
    fig = plot_stage(a, stage, rows, baserows, summary, bs)
    outd = ROOT / "data"; outd.mkdir(parents=True, exist_ok=True)
    obj = {"time": jc.now_bjt(), "stage": stage, "algorithm": a, "label": LABEL[a], "target_episodes": target,
           "done": done, "history_rows": len(rows), "sequence_matches_mapping": seq_ok,
           "fresh_origin": jc.read_json(rd / "fresh_origin.json", {}), "effective_config": jc.read_json(rd / "effective_config.json", {}),
           "summary": {k: v for k, v in summary.items() if k != "rolling_m200"}, "baseline": {"key": bkey, "label": BASE_KEY[a], "summary": {k: v for k, v in bs.items() if k != "rolling_m200"}},
           "delta_last500": {"reward": (l5.get("reward_mean") - b5.get("reward_mean")) if l5.get("reward_mean") is not None and b5.get("reward_mean") is not None else None,
                             "sr": (l5.get("sr") - b5.get("sr")) if l5.get("sr") is not None and b5.get("sr") is not None else None,
                             "latency_ms": (l5.get("success_single_step_latency_ms") - b5.get("success_single_step_latency_ms")) if l5.get("success_single_step_latency_ms") is not None and b5.get("success_single_step_latency_ms") is not None else None,
                             "sle_train": (l5.get("sle_train") - b5.get("sle_train")) if l5.get("sle_train") is not None and b5.get("sle_train") is not None else None},
           "update_diagnostics": diag, "checkpoint_manifest": {"csv": str(ROOT / "training" / f"checkpoint_manifest_{a}.csv"), "json": str(ROOT / "training" / f"checkpoint_manifest_{a}.json"),
                                                                 "n_entries": len(ck), "stage_shas": {str(x["episode"]): x.get("sha256") for x in ck if x.get("kind") == "stage_checkpoint"}},
           "figure": fig, "note": "training-only single-seed records; SLE_train is training-only, not closed-loop; no new Dev-300/C1/Val-Seen"}
    jc.write_json_atomic(outd / f"{stage}_summary.json", obj)
    def f4(v): return "—" if v is None else f"{float(v):.4f}"
    def f2(v): return "—" if v is None else f"{float(v):.2f}"
    md = [f"# {stage} 完成报告 — {LABEL[a]}", "", f"- 生成时间 (BJT): {jc.now_bjt()}",
          f"- 运行状态: 完成（DONE: episode={done.get('episode')}, hist_rows={done.get('hist_rows')}, updates={done.get('updates')}, global_step={done.get('global_step')}）",
          f"- 范围: 仅训练记录（fresh Ep0 seed42, 任务序列/映射与历史一致: {seq_ok}）；未进行新增 Dev-300/C1/Val-Seen 闭环测试。", "",
          "## 最终训练统计", "",
          "| 指标 | last500 | last1000 | 基线 last500 | Δ last500 |", "|---|---:|---:|---:|---:|",
          f"| Reward mean | {f4(l5.get('reward_mean'))} | {f4(l10.get('reward_mean'))} | {f4(b5.get('reward_mean'))} | {f4(obj['delta_last500']['reward'])} |",
          f"| SR | {f2((l5.get('sr') or 0)*100 if l5.get('sr') is not None else None)}% | {f2((l10.get('sr') or 0)*100 if l10.get('sr') is not None else None)}% | {f2((b5.get('sr') or 0)*100 if b5.get('sr') is not None else None)}% | {f2(obj['delta_last500']['sr']*100 if obj['delta_last500']['sr'] is not None else None)}pp |",
          f"| Success single-step latency (ms) | {f2(l5.get('success_single_step_latency_ms'))} | {f2(l10.get('success_single_step_latency_ms'))} | {f2(b5.get('success_single_step_latency_ms'))} | {f2(obj['delta_last500']['latency_ms'])} |",
          f"| SLE_train | {f4(l5.get('sle_train'))} | {f4(l10.get('sle_train'))} | {f4(b5.get('sle_train'))} | {f4(obj['delta_last500']['sle_train'])} |",
          f"| Mean power (W) | {f4(l5.get('mean_power_w'))} | {f4(l10.get('mean_power_w'))} | {f4(b5.get('mean_power_w'))} | — |",
          f"| Mean bandwidth (MHz) | {f2(l5.get('mean_bandwidth_mhz'))} | {f2(l10.get('mean_bandwidth_mhz'))} | {f2(b5.get('mean_bandwidth_mhz'))} | — |",
          f"| Joint sat95 | {f4(l5.get('mean_joint_sat95'))} | {f4(l10.get('mean_joint_sat95'))} | {f4(b5.get('mean_joint_sat95'))} | — |",
          f"| MEC concentration | {f4(l5.get('mean_mec_concentration_max_node_share'))} | {f4(l10.get('mean_mec_concentration_max_node_share'))} | {f4(b5.get('mean_mec_concentration_max_node_share'))} | — |",
          f"| TD error | {f4(l5.get('mean_td_error'))} | {f4(l10.get('mean_td_error'))} | {f4(b5.get('mean_td_error'))} | — |", "",
          "## 退化与诊断指标", "",
          f"- best500={f4(q.get('optimal500_avg'))}, best500-last500={f4(q.get('best500_minus_last500'))}, last500-prev500={f4(q.get('last500_minus_prev500'))}",
          f"- last1000 M200 slope/ep={q.get('last1000_m200_slope_per_ep')}, M200 std={q.get('last1000_m200_std')}, max drawdown={q.get('peak_to_trough_max_drawdown_m200')}, persistent_degradation_flag={q.get('persistent_degradation_flag')}",
          f"- numerical_divergence_flag={q.get('numerical_divergence_flag')}, all_finite_history={q.get('all_finite_history')}, last1000 corr(SR,reward)={q.get('last1000_corr_sr_reward')}",
          f"- updates 总数={diag.get('n_updates')}, alpha_clamp_high_rate={diag.get('alpha_clamp_high_rate')}, diag_rows={diag.get('diag_rows')}",
          f"- update 汇总: `{json.dumps(diag.get('summary'), ensure_ascii=False)[:1800]}`", "",
          "## 产物与检查点", "",
          f"- 压缩逐episode: `training/per_episode_{a}.csv.gz`；滚动窗口: `training/rolling_m100/150/200_{a}.csv.gz`",
          f"- update统计: `training/update_stats_{a}.json`, `training/update_sample_{a}.csv.gz`；资源/能量: `training/resource_energy_stats_{a}.csv`",
          f"- checkpoint manifest: `training/checkpoint_manifest_{a}.csv/json`（{len(ck)} 条，全部存在: {all(x['exists'] for x in ck)}）",
          f"- 图: `{Path(fig['png']).relative_to(ROOT)}`, `{Path(fig['pdf']).relative_to(ROOT)}`, `{Path(fig['source_csv']).relative_to(ROOT)}`, `{Path(fig['script']).relative_to(ROOT)}`",
          f"- 汇总JSON: `data/{stage}_summary.json`；原始server数据保留于 `{rd}`", ""]
    rep = ROOT / "reports" / f"{stage}_REPORT.md"; rep.parent.mkdir(parents=True, exist_ok=True)
    jc.write_text_atomic(rep, "\n".join(md))
    print(json.dumps({"ok": True, "stage": stage, "algorithm": a, "report": str(rep), "summary": str(outd / f"{stage}_summary.json"),
                      "figure": fig, "last500_reward": l5.get("reward_mean"), "last500_sr": l5.get("sr"), "baseline_last500_reward": b5.get("reward_mean")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
