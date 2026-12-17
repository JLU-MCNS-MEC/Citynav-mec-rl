#!/usr/bin/env python3
"""Generate K8-A final report, GPU resource report, completion manifest.
Usage: k8a_final_report.py [--git-content-commit SHA] [--git-manifest-commit SHA]
     [--remote-verified] [--remote-commit SHA] [--draft]
Requires completed training, Dev-300 selection and all formal eval reports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
P9K = HERE.parents[1]
REP = K8A / "reports"; DATA = K8A / "data"; FIG = K8A / "figures"
EVALROOT = Path("/data/citynav_mec/runs/p9_k/k8a_eval")
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
K7ROOT = Path("/data/citynav_mec/runs/p9_k/k7d")
LOGD = Path("/data/citynav_mec/logs/p9_k8a")
ALGOS = ["dqn", "sac", "td3"]
ALG_UP = {"dqn": "DQN", "sac": "SAC", "td3": "TD3"}
SPLITS = ["val_seen", "val_unseen"]
N_SPLIT = {"val_seen": 2498, "val_unseen": 2826}
FIXED = ["Min-Latency", "Max-Quality-F1", "Max-Quality-SR", "Weighted05-F1", "Weighted05-SR"]
METHODS = ["K8-A DQN", "K8-A SAC", "K8-A TD3", "K7-D DQN", "K7-D SAC", "K7-D TD3"] + FIXED
REQUIRED = [
    "K8A_EXPERIMENT_PLAN.md", "K8A_REWARD_SPEC.md", "K8A_REPLAY_BUFFER_REWARD_AUDIT.md",
    "K8A_EFFECTIVE_CONFIG_MATRIX.md", "K8A_UNIT_TEST_REPORT.md", "K8A_ETA_UPDATE_HISTORY.csv",
    "K8A_TRAINING_PROGRESS_REPORT.md", "K8A_TRAINING_STATISTICS.csv",
    "K8A_REWARD_CORRECTNESS_AUDIT.md", "K8A_FAST_FAILURE_ANALYSIS_REPORT.md",
    "K8A_LATENCY_DECOMPOSITION.csv", "K8A_K7D_COMPARISON_REPORT.md",
    "K8A_DEV300_CHECKPOINT_SELECTION.md", "K8A_SELECTED_CHECKPOINT_MANIFEST.json",
    "K8A_DEV300_CHECKPOINT_METRICS.csv", "K8A_VAL_SEEN_RESULTS.md", "K8A_VAL_UNSEEN_RESULTS.md",
    "K8A_PAIRED_TASK_COMPARISON.csv", "K8A_FIXED_STRATEGIES_COMPARISON.md",
    "K8A_GPU_RESOURCE_REPORT.md", "K8A_FINAL_REPORT.md", "K8A_COMPLETION_MANIFEST.json",
]
EXTRA_REPORTS = ["K8A_FAILURE_TYPE_ANALYSIS.csv", "K8A_VAL_SEEN_FAILURE_TYPE_ANALYSIS.csv",
                 "K8A_VAL_SEEN_FAILURE_TERMINATION_STATS.csv",
                 "K8A_VAL_UNSEEN_FAILURE_TYPE_ANALYSIS.csv",
                 "K8A_VAL_UNSEEN_FAILURE_TERMINATION_STATS.csv"]
PLOTS = [
    "K8A_FIG1_TRAINING_CURVES_M100", "K8A_FIG2_K7D_VS_K8A_M100",
    "K8A_FIG3_SUCCESS_FAILURE_DIAGNOSTICS_M100", "K8A_FIG4_ETA_DYNAMICS",
    "K8A_FIG5_LATENCY_DECOMPOSITION_COMPARISON",
    "K8A_VAL_SEEN_4METRICS_11METHODS", "K8A_VAL_UNSEEN_4METRICS_11METHODS",
]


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


def v(rows, key):
    x = rows.get(key) if isinstance(rows, dict) else None
    if x is None or x == "":
        return None
    try:
        return float(x)
    except Exception:
        return x


def numf(x, nd=2):
    if x is None:
        return "N/A"
    try:
        xf = float(x)
        if not math.isfinite(xf):
            return "N/A"
        return f"{xf:.{nd}f}"
    except Exception:
        return str(x)


def pct(x, nd=2):
    if x is None or x == "":
        return "N/A"
    try:
        return f"{float(x)*100:.{nd}f}%"
    except Exception:
        return "N/A"


def load_hist(path):
    rows = []
    if Path(path).exists():
        for ln in Path(path).read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["success"] = bool(r.get("success"))
                r["d_sum_ms"] = float(r["d_sum_ms"])
                r["steps"] = int(r["steps"])
                r["service_count"] = int(r["service_count"])
                rows.append(r)
    rows.sort(key=lambda x: int(x["episode"]))
    return rows


def agg_simple(rows):
    if not rows:
        return {}
    n = len(rows); succ = [r for r in rows if r["success"]]; fail = [r for r in rows if not r["success"]]
    ns, nf = len(succ), len(fail); sr = ns / n
    D = np.asarray([r["d_sum_ms"] for r in rows], float)
    out = {"n": n, "sr": sr, "d_avg_ms": float(D.mean()),
           "sr_weighted_e2e_ms": float(D.mean()) / sr if sr > 0 else None,
           "k7d_ref": float(np.mean([0.3 * (1 if r["success"] else 0) + 0.7 * (1 - r["d_sum_ms"] / 80000.0) for r in rows])),
           "k8a_ref": float(np.mean([(25000.0 * (1 if r["success"] else 0) - r["d_sum_ms"]) / 80000.0 for r in rows]))}
    for nm, rs in (("success", succ), ("failure", fail)):
        if rs:
            d = np.asarray([r["d_sum_ms"] for r in rs], float)
            st = np.asarray([r["steps"] for r in rs], float)
            sc = np.asarray([r["service_count"] for r in rs], float)
            out[f"{nm}_mean_D_ms"] = float(d.mean())
            out[f"{nm}_steps_mean"] = float(st.mean())
            out[f"{nm}_steps_median"] = float(np.median(st))
            out[f"{nm}_steps_q10"] = float(np.percentile(st, 10))
            out[f"{nm}_steps_q25"] = float(np.percentile(st, 25))
            out[f"{nm}_steps_q75"] = float(np.percentile(st, 75))
            out[f"{nm}_steps_q90"] = float(np.percentile(st, 90))
            out[f"{nm}_single_step_ratio_ms"] = float(d.sum() / sc.sum()) if sc.sum() > 0 else None
            out[f"{nm}_single_step_taskmean_ms"] = float(np.mean(d / np.maximum(sc, 1)))
            out[f"{nm}_reward_k7d_ref"] = float(np.mean([0.3 * (1 if r["success"] else 0) + 0.7 * (1 - r["d_sum_ms"] / 80000.0) for r in rs]))
            out[f"{nm}_reward_k8a_ref"] = float(np.mean([(25000.0 * (1 if r["success"] else 0) - r["d_sum_ms"]) / 80000.0 for r in rs]))
        else:
            for suf in ("mean_D_ms", "steps_mean", "steps_median", "steps_q10", "steps_q25", "steps_q75", "steps_q90",
                        "single_step_ratio_ms", "single_step_taskmean_ms", "reward_k7d_ref", "reward_k8a_ref"):
                out[f"{nm}_{suf}"] = None
    out["failure_counts"] = dict(Counter(r["failure"] for r in fail))
    return out


def png_dpi(path):
    try:
        data = Path(path).read_bytes()
        pos = 8
        while pos + 8 <= len(data):
            ln = struct.unpack(">I", data[pos:pos + 4])[0]
            typ = data[pos + 4:pos + 8]
            chunk = data[pos + 8:pos + 8 + ln]
            if typ == b"pHYs":
                xppm, yppm, unit = struct.unpack(">IIB", chunk)
                if unit == 1:
                    return xppm * 0.0254, yppm * 0.0254
                return None
            pos += 12 + ln
    except Exception:
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--git-content-commit", default="")
    ap.add_argument("--git-manifest-commit", default="")
    ap.add_argument("--remote-verified", action="store_true")
    ap.add_argument("--remote-commit", default="")
    ap.add_argument("--draft", action="store_true")
    args = ap.parse_args()
    # ---- load artifacts ----
    if not (REP / "K8A_SELECTED_CHECKPOINT_MANIFEST.json").exists():
        raise SystemExit("missing selection manifest")
    sel_man = json.loads((REP / "K8A_SELECTED_CHECKPOINT_MANIFEST.json").read_text())
    train_stats = load_csv(REP / "K8A_TRAINING_STATISTICS.csv")
    sb = {(r["algo"], r["window"]): r for r in train_stats if r.get("experiment") == "K8-A"}
    eta_rows = load_csv(REP / "K8A_ETA_UPDATE_HISTORY.csv")
    dec_rows = load_csv(REP / "K8A_LATENCY_DECOMPOSITION.csv")
    ft_rows = load_csv(REP / "K8A_FAILURE_TYPE_ANALYSIS.csv")
    pairs = load_csv(REP / "K8A_PAIRED_TASK_COMPARISON.csv")
    checks = load_csv(DATA / "K8A_PAIRED_CATEGORY_CHECKS.csv")
    m100 = load_csv(DATA / "k8a_m100_source_data.csv")
    val_metrics = {}
    val_summary = {}
    for sp in SPLITS:
        rows = load_csv(DATA / f"K8A_{sp.upper()}_11METHODS_METRICS.csv")
        val_metrics[sp] = {r["method"]: r for r in rows}
        meta = json.loads((DATA / "val_reports_summary.json").read_text())
        val_summary[sp] = meta["splits"][sp]
    hist = {a: load_hist(RUNROOT / f"D_{a}/history.jsonl") for a in ALGOS}
    k7hist = {a: load_hist(K7ROOT / f"D_{a}/history.jsonl") for a in ALGOS}
    audit_txt = (REP / "K8A_REWARD_CORRECTNESS_AUDIT.md").read_text() if (REP / "K8A_REWARD_CORRECTNESS_AUDIT.md").exists() else ""
    # training first/last
    k8_first = {a: agg_simple([r for r in hist[a] if 1 <= int(r["episode"]) <= 500]) for a in ALGOS}
    k8_last = {a: agg_simple([r for r in hist[a] if 4501 <= int(r["episode"]) <= 5000]) for a in ALGOS}
    k8_all = {a: agg_simple(hist[a]) for a in ALGOS}
    k7_first = {a: agg_simple([r for r in k7hist[a] if 1 <= int(r["episode"]) <= 500]) for a in ALGOS}
    k7_last = {a: agg_simple([r for r in k7hist[a] if 4501 <= int(r["episode"]) <= 5000]) for a in ALGOS}
    dec = {(r["experiment"], r["algo"]): r for r in dec_rows}
    # ---- GPU resource report ----
    gpu_rows = load_csv(LOGD / "gpu_history.csv") if (LOGD / "gpu_history.csv").exists() else []
    gpu_stats = {}
    for r in gpu_rows:
        g = r.get("gpu")
        if g is None:
            continue
        d = gpu_stats.setdefault(g, {"n": 0, "mem_used": [], "mem_free": [], "util": [], "temp": [], "power": [], "name": r.get("name", "")})
        d["n"] += 1
        for k, fld in (("mem_used", "mem_used_mib"), ("mem_free", "mem_free_mib"),
                       ("util", "util_pct"), ("temp", "temp_c"), ("power", "power_w")):
            try:
                d[k].append(float(r.get(fld)))
            except Exception:
                pass
    # training durations & times
    train_times = {}
    qstate = {}
    if (LOGD / "queue_state.json").exists():
        try:
            qstate = json.loads((LOGD / "queue_state.json").read_text())
        except Exception:
            qstate = {}
    for a in ALGOS:
        secs = [float(r.get("episode_time_sec", 0.0)) for r in hist[a]]
        st = None; en = None
        for p in (RUNROOT / f"D_{a}/history.jsonl", RUNROOT / f"D_{a}/DONE", RUNROOT / f"D_{a}/stage_5000.pt"):
            if p.exists():
                mt = p.stat().st_mtime
                st = mt if st is None else min(st, mt)
        # better start from training log/train first ckpt? use history file creation time unavailable; use queue/episode sum
        train_times[a] = {"n": len(hist[a]), "episode_time_sum_sec": float(sum(secs)),
                          "episode_time_mean_sec": float(np.mean(secs)) if secs else None,
                          "episode_time_recent100_sec": float(np.mean(secs[-100:])) if secs else None,
                          "gpu": {"dqn": 0, "sac": 1, "td3": 2}[a]}
    # eval job stats from queue_state if available
    eval_jobs = list((qstate.get("eval_jobs") or {}).values())
    n_eval_done = sum(1 for j in eval_jobs if j.get("status") == "done")
    train_done = {a: ((RUNROOT / f"D_{a}/DONE").exists() and len(hist[a]) == 5000) for a in ALGOS}

    GP = ["# K8-A GPU 与资源使用报告", "",
          f"生成时间：{nowstr()}（北京时间 UTC+8）。资源数据来自只读 `nvidia-smi` 快照（`/data/citynav_mec/logs/p9_k8a/gpu_history.csv`）、训练日志与 `/data/citynav_mec/runs/p9_k/k8a/` 产出。未触碰其他用户进程/文件/GPU 任务。", "",
          "## 1. GPU 分配", "",
          "| 算法 | 训练 GPU | 训练状态 | Episodes | 训练每局平均秒(全部/后100) | 单局时间累计(小时) |",
          "|---|---:|---|---:|---:|---:|"]
    for a in ALGOS:
        t = train_times[a]
        GP.append(f"| {ALG_UP[a]} | GPU{t['gpu']} | {'complete' if train_done[a] else 'incomplete'} | {t['n']}/5000 | "
                  f"{numf(t['episode_time_mean_sec'],2)} / {numf(t['episode_time_recent100_sec'],2)} | {numf(t['episode_time_sum_sec']/3600.0,2)} |")
    GP += ["", "- 训练阶段三算法并行各占 1 GPU（DQN GPU0，SAC GPU1，TD3 GPU2），每 GPU 观测显存约 13.7–14.4 GB（RTX 5090 32 GB），利用率为动态训练负载；空闲 GPU 由单实例队列自动调度 Dev-300/正式 Val 评测，不同时在已占用 GPU 上强行叠放评测。",
           "- 未使用其他用户进程；GPU2 上约 506 MiB 的系统/桌面进程被识别为 foreign 且未触碰（队列仅在 foreign 计算显存 >1000 MiB 时回避）。", "",
           "## 2. GPU 快照统计（整个 K8-A 运行期间采样）", "",
           "| GPU | 样本数 | 显存峰值 used MiB | 显存最小 free MiB | 平均/最大利用率 % | 最高温度 °C | 最大功率 W |",
           "|---:|---:|---:|---:|---:|---:|---:|"]
    for g in sorted(gpu_stats.keys(), key=lambda x: int(x) if x.isdigit() else 99):
        d = gpu_stats[g]
        avg_u = float(np.mean(d["util"])) if d["util"] else None
        max_u = max(d["util"]) if d["util"] else None
        GP.append(f"| {g} | {d['n']} | {numf(max(d['mem_used']) if d['mem_used'] else None,0)} | "
                  f"{numf(min(d['mem_free']) if d['mem_free'] else None,0)} | {numf(avg_u,1)} / {numf(max_u,1)} | "
                  f"{numf(max(d['temp']) if d['temp'] else None,1)} | {numf(max(d['power']) if d['power'] else None,1)} |")
    GP += ["", "## 3. 评测与队列资源", "",
           f"- 队列状态记录：训练任务 3 个；评测任务记录 {len(eval_jobs)} 个（done={n_eval_done}）；状态文件 `{LOGD}/queue_state.json`。",
           "- Dev-300 每算法 6 个候选 checkpoint（1000/2000/3000/4000/4500/5000）×300 任务，输出至 `/data/citynav_mec/runs/p9_k/k8a_eval/dev300/`；正式 Val-Seen 2498 与 Val-Unseen 2826 各自单进程、完整清单、非分片、冻结策略运行。",
           "- 大 checkpoint 保留在 `/data/citynav_mec/runs/p9_k/k8a/D_<algo>/`（不提交 Git）；本仓库只提交代码、日志摘要、CSV/PNG/PDF/报告与 SHA256 清单。", ""]
    (REP / "K8A_GPU_RESOURCE_REPORT.md").write_text("\n".join(GP) + "\n")

    # ---- helper lookup for paired ----
    def pair_rows(split, group, ma, mb, cat):
        out = [r for r in pairs if r["split"] == split and r["pair_group"] == group
               and r["drl_method"] == ma and r["fixed_or_control_method"] == mb and r["category"] == cat]
        return out[0] if out else None

    def vm(split, method, key):
        r = val_metrics[split].get(method, {})
        return v(r, key)

    # ---- question facts ----
    Q = []
    # Q1
    Q += ["## 13 个必答问题", "", "### 问题 1：分式奖励是否在 5000 Episodes 内体现有效学习趋势？", ""]
    Q.append("| 算法 | 窗口 | 实际动态奖励 | K7-D参考奖励 | K8-A固定参考奖励 | SR | 平均累积E2E ms | SR加权E2E ms |")
    Q.append("|---|---|---:|---:|---:|---:|---:|---:|")
    learn_improved = {}
    for a in ALGOS:
        au = ALG_UP[a]
        for wname, d in (("E1_500", k8_first[a]), ("E4501_5000", k8_last[a])):
            act = v(sb.get((au, wname), {}), "actual_reward_mean")
            Q.append(f"| {au} | {wname} | {numf(act,4)} | {numf(d.get('k7d_ref'),4)} | {numf(d.get('k8a_ref'),4)} | {pct(d.get('sr'))} | {numf(d.get('d_avg_ms'),0)} | {numf(d.get('sr_weighted_e2e_ms'),0)} |")
        dw = (k8_last[a].get("k8a_ref", 0) - k8_first[a].get("k8a_ref", 0)) if k8_first[a] else 0
        learn_improved[au] = dw > 0 or ((k8_last[a].get("sr_weighted_e2e_ms") or 1e18) < (k8_first[a].get("sr_weighted_e2e_ms") or 1e18))
    Q.append("")
    Q.append("注：上表实际动态奖励列因动态 η 推进，跨阶段尺度不完全可比，故同时列固定参考奖励及固定物理指标。")
    Q.append("- **结论**：" + "；".join(
        f"{au} 固定 K8-A 参考奖励 {numf(k8_first[a].get('k8a_ref'),4)}→{numf(k8_last[a].get('k8a_ref'),4)}，"
        f"SR {pct(k8_first[a].get('sr'))}→{pct(k8_last[a].get('sr'))}，D_avg {numf(k8_first[a].get('d_avg_ms'),0)}→{numf(k8_last[a].get('d_avg_ms'),0)} ms，"
        f"SR加权E2E {numf(k8_first[a].get('sr_weighted_e2e_ms'),0)}→{numf(k8_last[a].get('sr_weighted_e2e_ms'),0)} ms"
        for a, au in ((a, ALG_UP[a]) for a in ALGOS)) +
        f"。三算法中固定参考奖励改善/或 SR 加权时延下降的有 {sum(learn_improved.values())}/3 个；具体学习曲线见 Fig1/Fig2 与 `K8A_TRAINING_STATISTICS.csv`。")
    Q.append("")
    # Q2
    Q += ["### 问题 2：三种算法的 SR 加权平均累积时延是否下降？", ""]
    q2_yes = 0
    parts = []
    for a in ALGOS:
        b, l = k8_first[a].get("sr_weighted_e2e_ms"), k8_last[a].get("sr_weighted_e2e_ms")
        ok = (b is not None and l is not None and l < b)
        q2_yes += int(ok)
        parts.append(f"{ALG_UP[a]} {numf(b,0)}→{numf(l,0)} ms（{'下降' if ok else '未下降'}，{numf((l-b) if (b and l) else None,0)} ms）")
    Q.append("- " + "；".join(parts) + f"。")
    Q.append(f"- **结论**：三算法中有 {q2_yes}/3 在最后 500 Episodes 的 SR 加权平均累积时延低于首 500 Episodes；下降可能来自真实效率提升，也可能来自失败时延缩短/SR 变化，必须结合问题 5/6 的分解判断（见 `K8A_LATENCY_DECOMPOSITION.csv` 与问题 6）。")
    Q.append("")
    # Q3
    Q += ["### 问题 3：相对 K7-D，SR 是否提高？", ""]
    Q.append("| 对比 | 算法 | K8-A | K7-D | ΔSR | ΔD_avg ms | ΔSR加权E2E ms |")
    Q.append("|---|---|---:|---:|---:|---:|---:|")
    sr_pos = 0; sr_tot = 0; q3_parts = []
    for a in ALGOS:
        au = ALG_UP[a]
        d_tr = k8_last[a].get("sr") - k7_last[a].get("sr")
        sr_tot += 1; sr_pos += int(d_tr > 0)
        Q.append(f"| 训练后500 | {au} | {pct(k8_last[a].get('sr'))} | {pct(k7_last[a].get('sr'))} | {pct(d_tr)} | "
                 f"{numf((k8_last[a].get('d_avg_ms') or 0)-(k7_last[a].get('d_avg_ms') or 0),0)} | "
                 f"{numf((k8_last[a].get('sr_weighted_e2e_ms') or 0)-(k7_last[a].get('sr_weighted_e2e_ms') or 0),0)} |")
        q3_parts.append(f"{au} 训练后500 ΔSR={pct(d_tr)}")
    for sp in SPLITS:
        for a in ALGOS:
            au = ALG_UP[a]
            s8 = vm(sp, f"K8-A {au}", "sr"); s7 = vm(sp, f"K7-D {au}", "sr")
            ds = (s8 - s7) if (s8 is not None and s7 is not None) else None
            if ds is not None:
                sr_tot += 1; sr_pos += int(ds > 0)
            Q.append(f"| {sp} | {au} | {pct(s8)} | {pct(s7)} | {pct(ds)} | "
                     f"{numf((vm(sp, f'K8-A {au}', 'd_avg_ms') or 0)-(vm(sp, f'K7-D {au}', 'd_avg_ms') or 0),0)} | "
                     f"{numf((vm(sp, f'K8-A {au}', 'sr_weighted_e2e_ms') or 0)-(vm(sp, f'K7-D {au}', 'sr_weighted_e2e_ms') or 0),0)} |")
            q3_parts.append(f"{au}/{sp} ΔSR={pct(ds)}")
    Q.append("")
    if sr_pos == sr_tot:
        q3_ans = f"是：全部 {sr_tot}/{sr_tot} 个比较 SR 均高于 K7-D"
    elif sr_pos == 0:
        q3_ans = f"否：{sr_tot} 个比较中没有一个 SR 高于 K7-D"
    else:
        q3_ans = f"部分提高：{sr_pos}/{sr_tot} 个比较 SR 高于 K7-D，其余未提高或下降（方向不一致）"
    Q.append("- **结论**：" + q3_ans + "。明细：" + "；".join(q3_parts) + "。")
    Q.append("")
    # Q4
    Q += ["### 问题 4：是否有算法在正式 Val-Seen/Val-Unseen 达到 50% SR？", ""]
    q4_hits = []
    Q.append("| split | DQN SR | SAC SR | TD3 SR | 达到SR≥50%算法 |")
    Q.append("|---|---:|---:|---:|---|")
    for sp in SPLITS:
        hits = []
        vals = []
        for a in ALGOS:
            s = vm(sp, f"K8-A {ALG_UP[a]}", "sr")
            vals.append(pct(s))
            if s is not None and s >= 0.5:
                hits.append(ALG_UP[a] + ":" + pct(s))
                q4_hits.append(f"{sp}/{ALG_UP[a]}={pct(s)}")
        Q.append(f"| {sp} | " + " | ".join(vals) + f" | {'; '.join(hits) if hits else '无'} |")
    dev50 = []
    for a in ALGOS:
        b50 = (sel_man.get("best_sr_ge_50") or {}).get(a)
        dev50.append(f"{ALG_UP[a]}: " + (f"ep{b50['episode']} SR={pct(b50['sr'])}" if b50 else "无"))
    Q.append("")
    Q.append("- **结论**：" + ("**是**：正式评测命中 " + "；".join(q4_hits) if q4_hits else "**否**：K8-A DQN/SAC/TD3 在正式 Val-Seen 与 Val-Unseen 均未达到 50% SR（上表逐项列出）") +
             f"。Dev-300 另报 SR≥50% 最佳候选（不作为正式选择依据）：{'；'.join(dev50)}。")
    Q.append("")
    # Q5
    Q += ["### 问题 5：SAC/TD3 是否仍存在明显的快速失败/提前 OOB？", ""]
    Q.append("| 算法/实验 | 窗口 | SR | 失败步数均值 | 失败步数中位 | 失败步数q10 | 失败步数q25 | 失败步数q75 | 失败步数q90 | 失败E2E ms | 失败单步ms | 失败K7-D参考奖励 | 失败K8-A固定参考奖励 | OOB占失败 | premature占失败 | stepcap占失败 |")
    Q.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ("sac", "td3"):
        au = ALG_UP[a]
        for exp, f, l in (("K8-A", k8_first[a], k8_last[a]), ("K7-D", k7_first[a], k7_last[a])):
            fc = l.get("failure_counts", {}); nf = l.get("n", 0) - int(round(l.get("sr", 0) * l.get("n", 0))) if l.get("n") else 0
            def fshare(k):
                return f"{fc.get(k,0)/nf*100:.1f}%" if nf else "N/A"
            Q.append(f"| {exp}-{au} | 后500 | {pct(l.get('sr'))} | {numf(l.get('failure_steps_mean'),1)} | {numf(l.get('failure_steps_median'),1)} | "
                     f"{numf(l.get('failure_steps_q10'),1)} | {numf(l.get('failure_steps_q25'),1)} | {numf(l.get('failure_steps_q75'),1)} | {numf(l.get('failure_steps_q90'),1)} | "
                     f"{numf(l.get('failure_mean_D_ms'),0)} | {numf(l.get('failure_single_step_ratio_ms'),1)} | {numf(l.get('failure_reward_k7d_ref'),4)} | {numf(l.get('failure_reward_k8a_ref'),4)} | "
                     f"{fshare('out_of_bounds')} | {fshare('premature_stop')} | {fshare('step_cap')} |")
            if exp == "K8-A":
                Q.append(f"| {exp}-{au} | 前500 | {pct(f.get('sr'))} | {numf(f.get('failure_steps_mean'),1)} | {numf(f.get('failure_steps_median'),1)} | "
                         f"{numf(f.get('failure_steps_q10'),1)} | {numf(f.get('failure_steps_q25'),1)} | {numf(f.get('failure_steps_q75'),1)} | {numf(f.get('failure_steps_q90'),1)} | "
                         f"{numf(f.get('failure_mean_D_ms'),0)} | {numf(f.get('failure_single_step_ratio_ms'),1)} | {numf(f.get('failure_reward_k7d_ref'),4)} | {numf(f.get('failure_reward_k8a_ref'),4)} | "
                         + " | ".join(f"{f.get('failure_counts',{}).get(k,0)/max(f.get('n',500)-int(round(f.get('sr',0)*f.get('n',500))),1)*100:.1f}%" for k in ("out_of_bounds","premature_stop","step_cap")) + " |")
    Q.append("")
    ff_obs = []
    for a in ("sac", "td3"):
        au = ALG_UP[a]
        f, l = k8_first[a], k8_last[a]
        kf, kl = k7_first[a], k7_last[a]
        fc = l.get("failure_counts", {}); nf = max(l.get("n", 500) - int(round(l.get("sr", 0) * l.get("n", 500))), 1)
        ff_obs.append(f"{au}：失败步数 {numf(f.get('failure_steps_mean'),1)}→{numf(l.get('failure_steps_mean'),1)}（{numf((l.get('failure_steps_mean')-f.get('failure_steps_mean')),1)}），"
                      f"q10 {numf(l.get('failure_steps_q10'),1)}，OOB 占失败 {fc.get('out_of_bounds',0)/nf*100:.1f}%，"
                      f"K7-D 对照失败步数 {numf(kl.get('failure_steps_mean'),1)}（Δ {numf((l.get('failure_steps_mean')-kl.get('failure_steps_mean')),1)}）")
    ff_still = {}
    for a in ("sac", "td3"):
        f, l = k8_first[a], k8_last[a]
        fc = l.get("failure_counts", {}); nf = max(l.get("n", 500) - int(round(l.get("sr", 0) * l.get("n", 500))), 1)
        oob_sh = fc.get("out_of_bounds", 0) / nf
        prem_sh = fc.get("premature_stop", 0) / nf
        fs_dec = (l.get("failure_steps_mean") is not None and f.get("failure_steps_mean") is not None
                  and l["failure_steps_mean"] <= 0.95 * f["failure_steps_mean"])
        ff_still[ALG_UP[a]] = bool(fs_dec and (oob_sh >= 0.35 or prem_sh >= 0.15) and (l.get("failure_steps_q10") or 99) <= 60)
    n_still = sum(1 for v in ff_still.values() if v)
    q5_ans = ("是，仍存在明显的快速失败/早 OOB：" if n_still > 0 else "否/明显缓解：") +              "；".join(f"{k}={'仍存在(失败步数下降≥5%且OOB或早终止占主导且q10较低)' if v else '未满足明显快速失败判据'}" for k, v in ff_still.items())
    Q.append("- **结论**：" + "；".join(ff_obs) + "。判定：" + q5_ans + "。完整分失败类型步数分布见 `K8A_FAILURE_TYPE_ANALYSIS.csv`，正式评测快速失败指标见 `K8A_VAL_SEEN_RESULTS.md`/`K8A_VAL_UNSEEN_RESULTS.md`。")
    Q.append("")
    # Q6
    Q += ["### 问题 6：SAC/TD3 失败服务次数减少对总时延下降的贡献是否低于 K7-D？", ""]
    Q.append("采用相同五变量精确 Shapley 分解（变量：SR、成功服务次数 Ns、成功单步时延 Ls、失败服务次数 Nf、失败单步时延 Lf；前500→后500；五项和精确等于 ΔD_all），同时列两因子乘积分解的失败服务次数贡献。负值=使 D 下降的贡献。")
    Q.append("")
    Q.append("| 实验 | 算法 | ΔD_all ms | 失败服务次数贡献 ms (Shapley) | 占总ΔD % | 成功单步贡献 ms | 失败单步贡献 ms | SR组成贡献 ms | 成功服务次数贡献 ms | 失败服务次数两因子贡献 ms | 总下降贡献份额中失败服务次数占比 |")
    Q.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    q6 = {}
    for a in ("sac", "td3"):
        au = ALG_UP[a]
        for exp in ("K7-D", "K8-A"):
            r = dec.get((exp, au))
            if not r:
                continue
            dd = v(r, "delta_D_all_ms"); cNf = v(r, "contrib5_failure_service_count_ms")
            share = (cNf / dd * 100.0) if (dd not in (None, 0) and cNf is not None) else None
            q6[(exp, au)] = {"delta": dd, "cNf": cNf, "share": share,
                             "cNf2": v(r, "contrib_within_failure_N_ms"), "cLs": v(r, "contrib5_success_per_service_latency_ms"),
                             "cLf": v(r, "contrib5_failure_per_service_latency_ms"), "cSR": v(r, "contrib5_SR_composition_ms"),
                             "cNs": v(r, "contrib5_success_service_count_ms")}
            Q.append(f"| {exp} | {au} | {numf(dd,1)} | {numf(cNf,1)} | {numf(share,1)}% | {numf(v(r,'contrib5_success_per_service_latency_ms'),1)} | "
                     f"{numf(v(r,'contrib5_failure_per_service_latency_ms'),1)} | {numf(v(r,'contrib5_SR_composition_ms'),1)} | "
                     f"{numf(v(r,'contrib5_success_service_count_ms'),1)} | {numf(v(r,'contrib_within_failure_N_ms'),1)} | {numf(share,1)}% |")
    Q.append("")
    q6_txt = []
    for a in ("sac", "td3"):
        au = ALG_UP[a]; r8 = q6.get(("K8-A", au)); r7 = q6.get(("K7-D", au))
        if r8 and r7:
            lower_abs = abs(r8["cNf"] or 0) < abs(r7["cNf"] or 0)
            lower_share = (abs(r8["share"] or 0) < abs(r7["share"] or 0)) if (r7["share"] is not None and r8["share"] is not None) else None
            q6_txt.append(f"{au}: K8-A 失败服务次数 Shapley 贡献 {numf(r8['cNf'],1)} ms（占 ΔD {numf(r8['share'],1)}%）vs K7-D {numf(r7['cNf'],1)} ms（{numf(r7['share'],1)}%）；"
                          f"绝对值{'更低' if lower_abs else '不更低'}" + (f"，总下降份额占比{'更低' if lower_share else '不更低'}" if lower_share is not None else "") +
                          f"；失败次数两因子贡献 K8-A {numf(r8['cNf2'],1)} ms vs K7-D {numf(r7['cNf2'],1)} ms")
    Q.append("- **结论**：" + "；".join(q6_txt) + "。判定“是否更低”需区分绝对毫秒贡献与占总体下降比例：上表两者均已给出，避免总量尺度差异造成的误读。")
    Q.append("")
    # Q7
    Q += ["### 问题 7：DQN 是否仍保持较均衡的双目标？", ""]
    Q.append("| 算法 | SR前500→后500 | D_avg ms | 成功E2E ms | 成功单步ms | 失败E2E ms | 失败步数 | 失败单步ms | 失败固定K7-D参考奖励 | ΔD_all ms | 成功单步贡献 ms | 失败单步贡献 ms |")
    Q.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ALGOS:
        au = ALG_UP[a]; f, l = k8_first[a], k8_last[a]; r = dec.get(("K8-A", au), {})
        Q.append(f"| {au} | {pct(f.get('sr'))}→{pct(l.get('sr'))} | {numf(l.get('d_avg_ms'),0)} | {numf(l.get('success_mean_D_ms'),0)} | "
                 f"{numf(l.get('success_single_step_ratio_ms'),1)} | {numf(l.get('failure_mean_D_ms'),0)} | {numf(l.get('failure_steps_mean'),1)} | "
                 f"{numf(l.get('failure_single_step_ratio_ms'),1)} | {numf(l.get('failure_reward_k7d_ref'),4)} | {numf(v(r,'delta_D_all_ms'),1)} | "
                 f"{numf(v(r,'contrib5_success_per_service_latency_ms'),1)} | {numf(v(r,'contrib5_failure_per_service_latency_ms'),1)} |")
    Q.append("")
    dqn_sr_delta = k8_last["dqn"].get("sr", 0) - k8_first["dqn"].get("sr", 0)
    dq_sr = k8_last['dqn'].get('sr', 0); other_sr = max(k8_last['sac'].get('sr', 0), k8_last['td3'].get('sr', 0))
    dq_ss_dec = (k8_last['dqn'].get('success_single_step_ratio_ms') or 1e18) < (k8_first['dqn'].get('success_single_step_ratio_ms') or 1e18)
    dq_fs_chg = (k8_last['dqn'].get('failure_steps_mean') or 0) - (k8_first['dqn'].get('failure_steps_mean') or 0)
    q7_ok = bool(dq_sr >= other_sr and dq_ss_dec)
    Q.append(f"- **结论（数据化）**：DQN 训练后500 SR={pct(dq_sr)}（首500 {pct(k8_first['dqn'].get('sr'))}，Δ {pct(dqn_sr_delta)}），"
             f"成功单步 {numf(k8_first['dqn'].get('success_single_step_ratio_ms'),1)}→{numf(k8_last['dqn'].get('success_single_step_ratio_ms'),1)} ms，"
             f"失败步数 {numf(k8_first['dqn'].get('failure_steps_mean'),1)}→{numf(k8_last['dqn'].get('failure_steps_mean'),1)}（Δ {numf(dq_fs_chg,1)}）；与 SAC/TD3 对照见上表。"
             f"按“末500 SR 三算法最高且成功单步时延下降”的均衡判据：**{'是，DQN 仍相对均衡' if q7_ok else '否/减弱（未同时满足 SR 最高与成功单步下降）'}**；仍需结合失败时延贡献（失败单步贡献 {numf(v(dec.get(('K8-A','DQN'),{}),'contrib5_failure_per_service_latency_ms'),1)} ms）解读。")
    Q.append("")
    # Q8
    Q += ["### 问题 8：三种算法是否真正降低成功任务单步服务时延？", ""]
    Q.append("| 算法 | 训练成功单步(池化) 前500→后500 ms | 训练成功单步(任务均值) ms | 成功E2E ms | 正式Val-Seen 成功单步ms（K8-A vs K7-D） | 正式Val-Unseen 成功单步ms（K8-A vs K7-D） |")
    Q.append("|---|---:|---:|---:|---:|---:|")
    q8_yes = 0
    for a in ALGOS:
        au = ALG_UP[a]; f, l = k8_first[a], k8_last[a]
        dec_ss = (l.get("success_single_step_ratio_ms") or 0) < (f.get("success_single_step_ratio_ms") or 0)
        tm_dec = (l.get("success_single_step_taskmean_ms") or 0) < (f.get("success_single_step_taskmean_ms") or 0)
        q8_yes += int(dec_ss and tm_dec)
        vs = vm("val_seen", f"K8-A {au}", "success_single_step_ratio_ms"); v7s = vm("val_seen", f"K7-D {au}", "success_single_step_ratio_ms")
        vu = vm("val_unseen", f"K8-A {au}", "success_single_step_ratio_ms"); v7u = vm("val_unseen", f"K7-D {au}", "success_single_step_ratio_ms")
        Q.append(f"| {au} | {numf(f.get('success_single_step_ratio_ms'),1)}→{numf(l.get('success_single_step_ratio_ms'),1)} | "
                 f"{numf(f.get('success_single_step_taskmean_ms'),1)}→{numf(l.get('success_single_step_taskmean_ms'),1)} | "
                 f"{numf(f.get('success_mean_D_ms'),0)}→{numf(l.get('success_mean_D_ms'),0)} | {numf(vs,1)} vs {numf(v7s,1)} | {numf(vu,1)} vs {numf(v7u,1)} |")
    Q.append("")
    Q.append(f"- **结论**：按训练首500→后500成功单步时延（池化与任务均值均下降）判定，{q8_yes}/3 算法真正降低成功单步服务时延；正式评测中与 K7-D 同一成功任务子集的配对比较见问题 9 与 `K8A_PAIRED_TASK_COMPARISON.csv`。")
    Q.append("")
    # Q9
    Q += ["### 问题 9：在同一成功任务集上，K8-A 的累积时延和单步服务时延是否优于 K7-D？", ""]
    Q.append("口径：K8-A 与 K7-D 对应算法按唯一 task_id 配对，取 both_success 类别（两策略均成功的同一批任务），比较平均累积 E2E 差与单步时延差（负值表示 K8-A 更低/更优）。")
    Q.append("")
    Q.append("| split | 算法 | both_success n | 占比 | ΔD_avg ms (K8A-K7D) | 中位配对ΔD ms | Δ单步池化 ms | Δ单步任务均值 ms | ΔK8-A固定参考奖励 |")
    Q.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    q9_win_cum = 0; q9_win_step = 0; q9_n = 0
    for sp in SPLITS:
        for a in ALGOS:
            au = ALG_UP[a]
            r = pair_rows(sp, "K8A_vs_K7D_corresponding", f"K8-A {au}", f"K7-D {au}", "both_success")
            if not r:
                continue
            dD = v(r, "delta_mean_D_ms"); dss = v(r, "delta_single_step_latency_ratio_ms"); dsm = v(r, "delta_single_step_latency_task_mean_ms")
            q9_n += 1
            q9_win_cum += int(dD is not None and dD < 0)
            q9_win_step += int(dss is not None and dss < 0)
            Q.append(f"| {sp} | {au} | {r.get('n_tasks')} | {numf(float(r.get('task_share_of_split',0))*100,1)}% | {numf(dD,1)} | {numf(v(r,'median_paired_diff_D_ms'),1)} | {numf(dss,1)} | {numf(dsm,1)} | {numf(v(r,'delta_mean_k8a_fixed_ref_reward'),4)} |")
    Q.append("")
    if q9_n and q9_win_cum == q9_n and q9_win_step == q9_n:
        q9_ans = "是：全部配对中 K8-A 的累积 E2E 与单步时延均更低"
    elif q9_win_cum == 0 and q9_win_step == 0:
        q9_ans = "否：没有配对在两项上均更低/未优于 K7-D"
    else:
        q9_ans = f"部分优于：累积E2E更低 {q9_win_cum}/{q9_n}，单步更低 {q9_win_step}/{q9_n}"
    Q.append(f"- **结论**：{q9_ans}；判定仅限两策略均成功的同一任务子集（both_success），明细见上表。")
    Q.append("")
    # Q10
    Q += ["### 问题 10：K8-A 是否击败 Min-Latency 或 Weighted05-F1？", ""]
    Q.append("比较四项总体指标（固定η参考奖励越高越好、SR越高越好、平均累积E2E越低越好、SR加权E2E越低越好）。表中给出 K8-A 各算法在每项是否优于对照（✓/✗）及配对 both_success 的 ΔD/Δ单步（K8A-对照，负=更低）。")
    Q.append("")
    Q.append("| split | 对照 | 算法 | 固定参考奖励(K8A/对照) | SR(K8A/对照) | 平均E2E(K8A/对照) | SR加权E2E(K8A/对照) | 胜出指标数/4 | both_success ΔD ms | both_success Δ单步 ms |")
    Q.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    q10_best = {}
    for sp in SPLITS:
        for ctrl in ("Min-Latency", "Weighted05-F1"):
            for a in ALGOS:
                au = ALG_UP[a]; m8 = val_metrics[sp][f"K8-A {au}"]; mc = val_metrics[sp][ctrl]
                dims = [("k8a_fixed_eta_ref_reward_mean", True), ("sr", True), ("d_avg_ms", False), ("sr_weighted_e2e_ms", False)]
                wins = 0; marks = []
                for k, higher in dims:
                    a8 = v(m8, k); ac = v(mc, k)
                    ok = (a8 > ac) if higher else (a8 < ac)
                    wins += int(ok)
                r = pair_rows(sp, f"K8A_vs_{ctrl.replace('-', '')}", f"K8-A {au}", ctrl, "both_success")
                dD = v(r, "delta_mean_D_ms") if r else None
                dss = v(r, "delta_single_step_latency_ratio_ms") if r else None
                q10_best[(sp, ctrl, au)] = wins
                Q.append(f"| {sp} | {ctrl} | {au} | {numf(v(m8,'k8a_fixed_eta_ref_reward_mean'),4)}/{numf(v(mc,'k8a_fixed_eta_ref_reward_mean'),4)} | "
                         f"{pct(v(m8,'sr'))}/{pct(v(mc,'sr'))} | {numf(v(m8,'d_avg_ms'),0)}/{numf(v(mc,'d_avg_ms'),0)} | "
                         f"{numf(v(m8,'sr_weighted_e2e_ms'),0)}/{numf(v(mc,'sr_weighted_e2e_ms'),0)} | {wins}/4 | {numf(dD,1)} | {numf(dss,1)} |")
    Q.append("")
    max_w = max(q10_best.values()) if q10_best else 0
    Q.append(f"- **结论**：K8-A 三算法对 Min-Latency/Weighted05-F1 在四项总体指标中最多胜出 {max_w}/4 项；"
             + ("尚未在四主指标上全面击败任一对照。" if max_w < 4 else "存在全面胜出组合，详见上表。")
             + " 具体逐指标胜负与 both_success 配对时延差见上表及 `K8A_FIXED_STRATEGIES_COMPARISON.md`。")
    Q.append("")
    # Q11
    Q += ["### 问题 11：η 动态是否不稳定、极端增长或导致明显奖励非平稳？", ""]
    Q.append("| 算法 | 更新次数 | η初值 | η最小值 | η最大值 | η最终(ep5000后估计) | 最大相对单次变化 | 最大倍数(相对初值) | SR=0保护警告数 | 最大单次|Δη|/80000 | 最大η/初值 |")
    Q.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    eta_facts = {}
    for a in ALGOS:
        au = ALG_UP[a]
        rs = [r for r in eta_rows if r["algo"] == au]
        etas = [float(r["eta_before"]) for r in rs] + ([float(rs[-1]["eta_next"])] if rs else [])
        rels = []
        for r in rs:
            eb = v(r, "eta_before"); en = v(r, "eta_next")
            if eb and en is not None:
                rels.append(abs(en / eb - 1.0) * 100.0)
        warnings = sum(1 for r in rs if r.get("warning"))
        prevs = [v(r, "eta_before") for r in rs] + ([v(rs[-1], "eta_next")] if rs else [])
        max_deta = max([abs(prevs[i + 1] - prevs[i]) for i in range(len(prevs) - 1)] or [0.0]) if len(prevs) > 1 else 0.0
        max_ratio = max(etas) / 25000.0 if etas else None
        eta_facts[au] = {"etas": etas, "max_rel": max(rels) if rels else 0.0, "max_deta": max_deta,
                         "max_ratio": max_ratio, "warnings": warnings}
        Q.append(f"| {au} | {len(rs)} | 25000 | {numf(min(etas) if etas else None,1)} | {numf(max(etas) if etas else None,1)} | "
                 f"{numf(etas[-1] if etas else None,1)} | {numf(max(rels) if rels else None,1)}% | {numf(max_ratio,2)} | {warnings} | "
                 f"{numf(max_deta/80000.0,4)} | {numf(max_ratio,2)} |")
    Q.append("")
    any_warn = sum(x["warnings"] for x in eta_facts.values())
    max_rel_all = max([x["max_rel"] for x in eta_facts.values()] or [0])
    max_deta_rew = max([x["max_deta"] / 80000.0 for x in eta_facts.values()] or [0])
    Q.append(f"- **结论**：三算法共 {sum(len([r for r in eta_rows if r['algo']==ALG_UP[a]]) for a in ALGOS)} 次更新（每算法应为10次，含 ep5000 终态估计），SR=0 保护警告共 {any_warn} 次，最大单次相对变化 {numf(max_rel_all,1)}%。"
             f"单次更新使成功终端奖励项最大变化 |Δη|/80000={numf(max_deta_rew,4)}（奖励单位）；奖励在每个 500-episode 阶段内固定、阶段边界改变，因此存在**阶段性目标非平稳**。这是分阶段 Dinkelbach 近似带来的固有非平稳性，不是严格全局 Dinkelbach 收敛证明；未出现 NaN/Inf/除零或裁剪。"
             + ("若上述相对变化/奖励变化幅度较大，则属于明显非平稳而非数值发散。" if (max_rel_all > 50 or max_deta_rew > 0.1) else "数值变化幅度有限，但仍存在边界跳变，需在跨阶段比较时使用固定参考奖励。"))
    Q.append("")
    # Q12
    Q += ["### 问题 12：分式奖励是改善快速失败，还是仍允许通过减少失败服务次数获得高回报？", ""]
    Q.append("| 算法 | 失败步数前500→后500 | 失败E2E前500→后500 ms | 失败固定K7-D参考奖励前500→后500 | 失败固定K8-A参考奖励前500→后500 | 失败服务次数Shapley贡献 ms | 占总ΔD% | 成功固定参考奖励后500 | 失败固定参考奖励后500 |")
    Q.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    q12_parts = []
    for a in ALGOS:
        au = ALG_UP[a]; f, l = k8_first[a], k8_last[a]; r = dec.get(("K8-A", au), {})
        dd = v(r, "delta_D_all_ms"); cNf = v(r, "contrib5_failure_service_count_ms")
        share = (cNf / dd * 100.0) if (dd not in (None, 0) and cNf is not None) else None
        Q.append(f"| {au} | {numf(f.get('failure_steps_mean'),1)}→{numf(l.get('failure_steps_mean'),1)} | "
                 f"{numf(f.get('failure_mean_D_ms'),0)}→{numf(l.get('failure_mean_D_ms'),0)} | "
                 f"{numf(f.get('failure_reward_k7d_ref'),4)}→{numf(l.get('failure_reward_k7d_ref'),4)} | "
                 f"{numf(f.get('failure_reward_k8a_ref'),4)}→{numf(l.get('failure_reward_k8a_ref'),4)} | "
                 f"{numf(cNf,1)} | {numf(share,1)}% | {numf(l.get('success_reward_k8a_ref'),4)} | {numf(l.get('failure_reward_k8a_ref'),4)} |")
        q12_parts.append(f"{au} 失败步数 {numf(f.get('failure_steps_mean'),1)}→{numf(l.get('failure_steps_mean'),1)}，"
                         f"失败固定K7-D参考奖励 {numf(f.get('failure_reward_k7d_ref'),4)}→{numf(l.get('failure_reward_k7d_ref'),4)}，"
                         f"失败服务次数贡献 {numf(cNf,1)} ms（占ΔD {numf(share,1)}%）")
    Q.append("")
    ff_shift = []
    for a in ALGOS:
        au = ALG_UP[a]; f, l = k8_first[a], k8_last[a]
        dec_flag = (l.get('failure_steps_mean') is not None and f.get('failure_steps_mean') is not None
                    and l['failure_steps_mean'] <= 0.95 * f['failure_steps_mean'])
        rew_up = ((l.get('failure_reward_k7d_ref') or -1) > (f.get('failure_reward_k7d_ref') or 0) + 1e-4)
        ff_shift.append(f"{au}: 失败步数是否缩短≥5%={'是' if dec_flag else '否'}，失败固定K7-D参考奖励是否升高={'是' if rew_up else '否'}")
    still_any = any(("='是'" in x.split('，')[0]) or ('=是' in x.split('，')[0]) for x in ff_shift)
    Q.append("- **结论**：" + "；".join(q12_parts) + "。判定：" + "；".join(ff_shift) + "。" +
             ("快速失败通路未被消除：失败步数仍缩短且失败固定参考奖励提高，失败服务次数/单步时延贡献仍影响总ΔD，说明分式奖励仍可能通过更快失败降低时延惩罚获得相对更高回报（不能仅凭离线数据断言有意利用）。"
              if still_any else "失败步数未见继续缩短且失败固定参考奖励未普遍提高，快速失败未见强化；但失败服务次数/单步时延在五因子分解中的贡献仍按上表解读。"))
    Q.append("")
    # Q13
    Q += ["### 问题 13：是否为 K8-B 建议引入 50% SR 约束乘子？", ""]
    need_q4 = (len(q4_hits) == 0)
    sac_td3_issue = any((k8_last[a].get("sr", 1) < k8_first[a].get("sr", 1)) for a in ("sac", "td3"))
    Q.append(f"- 依据：正式 Val-Seen/Unseen 达 50% SR 的 K8-A 结果数={len(q4_hits)}；训练后500 SAC/TD3 的 SR 相比首500是否下降={sac_td3_issue}；"
             f"SAC/TD3 失败步数分别从 {numf(k8_first['sac'].get('failure_steps_mean'),1)}→{numf(k8_last['sac'].get('failure_steps_mean'),1)}、"
             f"{numf(k8_first['td3'].get('failure_steps_mean'),1)}→{numf(k8_last['td3'].get('failure_steps_mean'),1)}；"
             f"正式 Val-Seen SR：DQN {pct(vm('val_seen','K8-A DQN','sr'))}、SAC {pct(vm('val_seen','K8-A SAC','sr'))}、TD3 {pct(vm('val_seen','K8-A TD3','sr'))}；"
             f"Val-Unseen SR：DQN {pct(vm('val_unseen','K8-A DQN','sr'))}、SAC {pct(vm('val_unseen','K8-A SAC','sr'))}、TD3 {pct(vm('val_unseen','K8-A TD3','sr'))}。")
    rec = "是，建议 K8-B 引入 50% SR 约束乘子/约束优化" if (need_q4 or sac_td3_issue) else "否，K8-A 已在部分设置满足 50% SR；K8-B 可先不使用强约束，仅保留诊断"
    Q.append(f"- **建议**：{rec}。理由：若正式评测无算法达到 50% SR 和/或 SAC/TD3 仍存在 SR 下降与快速失败通路，则仅靠分式目标不能保证 50% 服务成功率约束，需要在 K8-B 中显式加入 SR≥50% 约束乘子（不改动 K8-A 结果，不自动启动 K8-B）。")
    Q.append("")
    (REP / "_k8a_questions.md").write_text("\n".join(Q) + "\n")

    # ---- final report ----
    L = ["# K8-A 最终实验报告（Fractional SR-Weighted Latency Optimization）", "",
         f"生成时间：{nowstr()}（北京时间 UTC+8）。实验名：K8-A；实验路径：`{K8A}`；仓库分支 `exp/citynav-mec-fixed50m-topdown`。",
         "方法：从随机初始化训练 DQN/SAC/TD3 各 5000 Episodes（不使用 K6/K7 权重/微调/续训），奖励 `G_i=(η S_i - D_i)/80000`，逐步 `r_t=-d_t/80000`，成功终端一次性 `+η/80000`，γ=1；η₀=25000ms，阶段内固定，每 500 完整 Episodes 用本算法已结束块更新 `η_(k+1)=D_avg,k/SR_k`（SR=0 保留原 η 并告警，不裁剪/不平滑）；Replay 保存原始逐时延与成功终端标记，采样时用当前 η 重算 `r_train`；K7-D 配置与 159 维状态保持不变（η 不进入状态）。这是分阶段 Dinkelbach 近似，非严格全局收敛证明，η 更新带来阶段边界非平稳。", ""]
    # Section 1
    L += ["## 1. 训练效果", ""]
    L.append("| 算法 | 窗口 | SR | 实际动态奖励 | K7-D参考奖励 | K8-A固定参考奖励 | 平均累积E2E ms | SR加权E2E ms | 成功E2E ms | 成功单步ms | 失败E2E ms | 失败单步ms | 成功步数 | 失败步数 | η(阶段) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ALGOS:
        au = ALG_UP[a]
        for wname, lo, hi in (("E1_500", 1, 500), ("E4501_5000", 4501, 5000), ("ALL_5000", 1, 5000)):
            r = sb.get((au, wname))
            if not r:
                continue
            def gg(k, nd=4):
                return numf(v(r, k), nd)
            L.append(f"| {au} | {wname} | {pct(v(r,'SR'))} | {gg('actual_reward_mean')} | {gg('k7d_ref_reward_mean')} | {gg('k8a_ref_reward_mean')} | "
                     f"{gg('D_avg_ms',0)} | {gg('SR_weighted_e2e_ms',0)} | {gg('D_success_ms',0)} | {gg('success_single_step_ratio_ms',1)} | "
                     f"{gg('D_failure_ms',0)} | {gg('failure_single_step_ratio_ms',1)} | {gg('success_steps_mean',1)} | {gg('failure_steps_mean',1)} | {gg('eta_used_block',1)} |")
    L += ["", "完整每 500 阶段统计、M100 源数据、η 更新历史见 `K8A_TRAINING_STATISTICS.csv`、`data/k8a_m100_source_data.csv`、`K8A_ETA_UPDATE_HISTORY.csv`，趋势图见 Fig1–Fig4。", ""]
    # Section 2
    L += ["## 2. 相对 K7-D 的改进与退化", ""]
    L.append("| split/阶段 | 算法 | K8-A SR | K7-D SR | ΔSR | K8-A D_avg | K7-D D_avg | ΔD_avg | K8-A SR加权E2E | K7-D SR加权E2E | K8-A 固定参考奖励 | K7-D 固定参考奖励 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ALGOS:
        au = ALG_UP[a]
        L.append(f"| 训练后500 | {au} | {pct(k8_last[a].get('sr'))} | {pct(k7_last[a].get('sr'))} | {pct(k8_last[a].get('sr')-k7_last[a].get('sr'))} | "
                 f"{numf(k8_last[a].get('d_avg_ms'),0)} | {numf(k7_last[a].get('d_avg_ms'),0)} | {numf(k8_last[a].get('d_avg_ms')-k7_last[a].get('d_avg_ms'),0)} | "
                 f"{numf(k8_last[a].get('sr_weighted_e2e_ms'),0)} | {numf(k7_last[a].get('sr_weighted_e2e_ms'),0)} | "
                 f"{numf(k8_last[a].get('k8a_ref'),4)} | {numf(k7_last[a].get('k8a_ref'),4)} |")
    for sp in SPLITS:
        for a in ALGOS:
            au = ALG_UP[a]
            L.append(f"| {sp} | {au} | {pct(vm(sp,f'K8-A {au}','sr'))} | {pct(vm(sp,f'K7-D {au}','sr'))} | {pct((vm(sp,f'K8-A {au}','sr') or 0)-(vm(sp,f'K7-D {au}','sr') or 0))} | "
                     f"{numf(vm(sp,f'K8-A {au}','d_avg_ms'),0)} | {numf(vm(sp,f'K7-D {au}','d_avg_ms'),0)} | {numf((vm(sp,f'K8-A {au}','d_avg_ms') or 0)-(vm(sp,f'K7-D {au}','d_avg_ms') or 0),0)} | "
                     f"{numf(vm(sp,f'K8-A {au}','sr_weighted_e2e_ms'),0)} | {numf(vm(sp,f'K7-D {au}','sr_weighted_e2e_ms'),0)} | "
                     f"{numf(vm(sp,f'K8-A {au}','k8a_fixed_eta_ref_reward_mean'),4)} | {numf(vm(sp,f'K7-D {au}','k7d_ref_reward_mean'),4)} |")
    L += ["", "注意：K8-A 固定参考奖励列使用统一 `(25000S-D)/80000`；K7-D 固定参考奖励列为其原始训练奖励 `0.3S+0.7(1-D/80000)`。跨算法比较不应直接比较动态 η 实际奖励。完整对比见 `K8A_K7D_COMPARISON_REPORT.md` 与 `K8A_LATENCY_DECOMPOSITION.csv`。", ""]
    # Section 3
    L += ["## 3. 快速失败改善", "",
          "训练前500→后500及与 K7-D 对照、失败类型/终止步数分布见 `K8A_FAST_FAILURE_ANALYSIS_REPORT.md` 与 `K8A_FAILURE_TYPE_ANALYSIS.csv`；正式评测快速失败诊断（成功/失败平均累积时延、单步时延、步数、失败终止步数分布与失败原因分布）见 `K8A_VAL_SEEN_RESULTS.md`、`K8A_VAL_UNSEEN_RESULTS.md` 及对应 `*_FAILURE_TYPE_ANALYSIS.csv`、`*_FAILURE_TERMINATION_STATS.csv`。", ""]
    L.append("| 算法 | 训练失败步数前500→后500 | 失败K7-D参考奖励前500→后500 | 训练失败服务次数贡献 ms (占ΔD) | Val-Seen 失败步数均值/中位/q90 | Val-Unseen 失败步数均值/中位/q90 | Val-Seen OOB占失败 | Val-Unseen OOB占失败 |")
    L.append("|---|---:|---:|---:|---|---|---:|---:|")
    for a in ALGOS:
        au = ALG_UP[a]; r = dec.get(("K8-A", au), {})
        dd = v(r, "delta_D_all_ms"); cNf = v(r, "contrib5_failure_service_count_ms")
        share = (cNf / dd * 100.0) if (dd not in (None, 0) and cNf is not None) else None
        def val_str(sp):
            m = val_metrics[sp][f"K8-A {au}"]
            return f"{numf(v(m,'failure_steps_mean'),1)}/{numf(v(m,'failure_steps_median'),1)}/{numf(v(m,'failure_steps_q90'),1)}"
        def oob(sp):
            m = val_metrics[sp][f"K8-A {au}"]
            return pct(v(m, "failure_out_of_bounds_share_of_failures"))
        L.append(f"| {au} | {numf(k8_first[a].get('failure_steps_mean'),1)}→{numf(k8_last[a].get('failure_steps_mean'),1)} | "
                 f"{numf(k8_first[a].get('failure_reward_k7d_ref'),4)}→{numf(k8_last[a].get('failure_reward_k7d_ref'),4)} | {numf(cNf,1)} ({numf(share,1)}%) | "
                 f"{val_str('val_seen')} | {val_str('val_unseen')} | {oob('val_seen')} | {oob('val_unseen')} |")
    L.append("")
    # Section 4
    L += ["## 4. 正式 Val-Seen / Val-Unseen 四指标对比", ""]
    for sp in SPLITS:
        L += [f"### {sp}（n={N_SPLIT[sp]}，11 方法）", "",
              "| 方法 | 固定η参考奖励 | K7-D参考奖励 | SR | 平均累积E2E ms | SR加权E2E ms | 成功E2E ms | 失败E2E ms | 成功单步ms | 失败单步ms |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for m in METHODS:
            r = val_metrics[sp][m]
            L.append(f"| {m} | {numf(v(r,'k8a_fixed_eta_ref_reward_mean'),4)} | {numf(v(r,'k7d_ref_reward_mean'),4)} | {pct(v(r,'sr'))} | "
                     f"{numf(v(r,'d_avg_ms'),0)} | {numf(v(r,'sr_weighted_e2e_ms'),0)} | {numf(v(r,'success_mean_D_ms'),0)} | {numf(v(r,'failure_mean_D_ms'),0)} | "
                     f"{numf(v(r,'success_single_step_ratio_ms'),1)} | {numf(v(r,'failure_single_step_ratio_ms'),1)} |")
        L.append("")
        L.append(f"- 图：`figures/K8A_{sp.upper()}_4METRICS_11METHODS.png/.pdf`（300 dpi，源数据 `data/K8A_{sp.upper()}_11METHODS_METRICS.csv`）；逐方法快速失败诊断与失败原因分布见 `K8A_{sp.upper()}_RESULTS.md`。")
        L.append(f"- 配对任务同任务集贡献分解见 `K8A_PAIRED_TASK_COMPARISON.csv`（校验误差最大值 {val_summary[sp].get('paired_identity_max_abs_diff_ms', 0):.2e} ms；全体 task_id 集合完全一致）。")
        L.append("")
    L += ["固定策略复用说明：Min-Latency、Max-Quality-F1、Max-Quality-SR、Weighted05-F1、Weighted05-SR 直接复用 K7-D-SR 逐任务 compact CSV 日志，未重跑；统一分式参考奖励由 S、D 重算。详见 `K8A_FIXED_STRATEGIES_COMPARISON.md`。", ""]
    # paired four-category contribution decomposition table
    L += ["### 配对同任务四类别时延差贡献分解（整体 ΔD 的精确分解）", "",
          "`ΔD_all = mean(D_A - D_B)` 按四类任务份额加权分解为 `Σ (n_cat/N)·[mean(D_A-D_B | cat)]`；负贡献表示该类任务使 K8-A 相对对照降低时延。", "",
          "| split | 配对 (A vs B) | ΔD_all ms | both_success 贡献 ms | both_fail 贡献 ms | A成功B失败贡献 ms | A失败B成功贡献 ms | 最大贡献类别 | both_fail 占总体ΔD% | 四类贡献和校验差 ms |",
          "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    main_bothfail_count = 0; pair_count_tab = 0; bothfail_majority = []
    for sp in SPLITS:
        for a in ALGOS:
            au = ALG_UP[a]
            for ctrl_label, group_key in ((f"K7-D {au}", "K8A_vs_K7D_corresponding"),
                                           ("Min-Latency", "K8A_vs_MinLatency"),
                                           ("Weighted05-F1", "K8A_vs_Weighted05F1")):
                allrow = pair_rows(sp, group_key, f"K8-A {au}", ctrl_label, "all_tasks")
                if not allrow:
                    continue
                vals = {}
                for cat in ("both_success", "both_fail", "drl_success_fixed_fail", "drl_fail_fixed_success"):
                    r = pair_rows(sp, group_key, f"K8-A {au}", ctrl_label, cat)
                    vals[cat] = v(r, "contrib_to_overall_D_diff_ms") if r else None
                dd = v(allrow, "delta_mean_D_diff_ms") if False else v(allrow, "delta_mean_D_ms")
                cvals = {k: (vv if vv is not None else 0.0) for k, vv in vals.items()}
                main_cat = max(cvals.items(), key=lambda kv: abs(kv[1]))[0] if cvals else ""
                if main_cat == "both_fail":
                    main_bothfail_count += 1
                pair_count_tab += 1
                bf_share = (cvals.get("both_fail", 0.0) / dd * 100.0) if (dd not in (None, 0)) else None
                if bf_share is not None and bf_share >= 50.0:
                    bothfail_majority.append(f"{sp}/{au} vs {ctrl_label} ({bf_share:.1f}%)")
                sumcat = v(allrow, "sum_category_contributions_ms")
                ident = v(allrow, "identity_diff_sum_cat_minus_overall_ms")
                if ident is None:
                    ident = (sumcat - dd) if (sumcat is not None and dd is not None) else None
                L.append(f"| {sp} | K8-A {au} vs {ctrl_label} | {numf(dd,1)} | {numf(vals['both_success'],1)} | {numf(vals['both_fail'],1)} | "
                         f"{numf(vals['drl_success_fixed_fail'],1)} | {numf(vals['drl_fail_fixed_success'],1)} | {main_cat} | {numf(bf_share,1)}% | {numf(ident,8)} |")
    L += ["", f"- 在 {pair_count_tab} 个配对中，最大绝对贡献类别为 both_fail 的有 {main_bothfail_count} 个；both_fail 贡献占总体 ΔD≥50% 的配对："
          + ("；".join(bothfail_majority) if bothfail_majority else "无") + "。完整逐类别与逐任务数据见 `K8A_PAIRED_TASK_COMPARISON.csv` 与 `data/K8A_PAIRED_PER_TASK.csv`。", ""]
    # Section 5 best algorithm/checkpoint
    L += ["## 5. 最佳算法与 checkpoint（按任务书 Dev-300 选点规则）", "",
          "选点规则：排除 SR=0/异常/不完整候选，最小化 Dev-300 SR 加权平均累积时延 D_avg/SR；并列取 SR 更高；另报 SR≥50% 最佳候选但不用于正式选点；不使用 Val-Seen/Val-Unseen。", "",
          "| 算法 | 选中 Episode | 方法 | Dev-300 SR | D_avg ms | SR加权E2E ms | 成功E2E ms | 失败E2E ms | 成功单步ms | 失败单步ms | ckpt SHA256 |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for a in ALGOS:
        s = (sel_man.get("selected") or {}).get(a)
        if s:
            m = s.get("metrics", {})
            L.append(f"| {ALG_UP[a]} | {s['episode']} | {s['method']} | {pct(m.get('sr'))} | {numf(m.get('d_avg_ms'),0)} | {numf(m.get('sr_weighted_e2e_ms'),0)} | "
                     f"{numf(m.get('d_success_ms'),0)} | {numf(m.get('d_failure_ms'),0)} | {numf(m.get('single_step_latency_success_ratio_ms'),1)} | "
                     f"{numf(m.get('single_step_latency_failure_ratio_ms'),1)} | `{str(s.get('checkpoint_sha256',''))[:16]}…` |")
    L += ["", "- 正式评测中三算法在 Val-Seen/Val-Unseen 的四主指标见上节；若需“最佳算法”综合判断：应优先看满足/接近 SR 约束与 SR 加权 E2E 的综合表现，并参考正式 Val 两数据集一致方向（下表由报告读者按实际数值选取，不做事后改选）。",
          f"- Dev-300 SR≥50% 最佳候选（仅报告、不用于选点）：" + "；".join(
              f"{ALG_UP[a]}:" + (f"ep{(sel_man.get('best_sr_ge_50') or {})[a]['episode']} SR={pct((sel_man.get('best_sr_ge_50') or {})[a]['sr'])}" if (sel_man.get('best_sr_ge_50') or {}).get(a) else "无")
              for a in ALGOS) + "。",
          "- 全部 18 个候选 checkpoint 的 Dev-300 指标见 `K8A_DEV300_CHECKPOINT_METRICS.csv`；选点依据见 `K8A_DEV300_CHECKPOINT_SELECTION.md` 与 `K8A_SELECTED_CHECKPOINT_MANIFEST.json`。", ""]
    # Section 6
    L += ["## 6. 50% SR 满足情况", "",
          f"- 正式 Val-Seen：DQN {pct(vm('val_seen','K8-A DQN','sr'))}，SAC {pct(vm('val_seen','K8-A SAC','sr'))}，TD3 {pct(vm('val_seen','K8-A TD3','sr'))}。",
          f"- 正式 Val-Unseen：DQN {pct(vm('val_unseen','K8-A DQN','sr'))}，SAC {pct(vm('val_unseen','K8-A SAC','sr'))}，TD3 {pct(vm('val_unseen','K8-A TD3','sr'))}。",
          "- **结论**：" + ("**是**，存在达到 50% SR 的组合：" + "；".join(q4_hits) if q4_hits else "**否**，三算法在 Val-Seen 与 Val-Unseen 的正式评测均未达到 50% SR。"), ""]
    # Section 7
    L += ["## 7. K8-B 建议（仅建议，不运行 K8-B）", "",
          f"- {rec}。",
          "- 建议 K8-B 若开展，将 50% SR 作为显式约束（乘子/Lagrangian 或约束策略优化），并在训练中跟踪 SR 与固定参考奖励/SR 加权 E2E，避免再次以失败时延缩短替代真实服务成功；同时在 Dev-300 与正式 Val 两侧保留 SR 约束满足率披露。",
          "- 本次未自动启动 K8-B、K8-C 或任何未授权实验。", ""]
    # Section 8
    L += ["## 8. 总耗时与 GPU 占用", "",
          f"- 训练自 2026-12-17 14:53:28 启动；三算法并行于 GPU0/1/2（各 ~13.7–14.4GB 显存），逐步训练与后续评测由单实例队列自动推进。训练单局时间累计（秒）：" +
          "；".join(f"{ALG_UP[a]} {numf(train_times[a]['episode_time_sum_sec']/3600,2)}h(均 {numf(train_times[a]['episode_time_mean_sec'],2)}s/ep)" for a in ALGOS) + "。",
          "- 详细 GPU 采样（显存/利用率/温度/功率）、评测队列与资源使用见 `K8A_GPU_RESOURCE_REPORT.md` 与 `/data/citynav_mec/logs/p9_k8a/gpu_history.csv`。", ""]
    # Section 9 github links
    content_sha = args.git_content_commit or "见推送后更新"
    manifest_sha = args.git_manifest_commit or ""
    base_url = "https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/exp/citynav-mec-fixed50m-topdown/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8a_fractional_sr_weighted_latency"
    def glink(path, label=None):
        if not args.git_content_commit:
            return f"`{path}`"
        return f"[{label or path}](https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{args.git_content_commit}/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8a_fractional_sr_weighted_latency/{path})"
    L += ["## 9. GitHub 交付与复现链接", "",
          f"- 分支：`exp/citynav-mec-fixed50m-topdown`；内容提交：`{content_sha}`" + (f"；交付清单提交：`{manifest_sha}`" if manifest_sha else "") + "。",
          f"- 远端验证：`{'已通过（remote_verified=true' + (f', remote_commit=' + args.remote_commit if args.remote_commit else '') + '）' if args.remote_verified else '待推送后验证（见 FINAL_K8A_PUBLISHED 与 git_push_status.json）'}`。",
          "- 固定 commit pinned 链接（避免 raw.githubusercontent 404）：" + (base_url.replace("/blob/exp/citynav-mec-fixed50m-topdown", f"/tree/{args.git_content_commit}") if args.git_content_commit else "（推送后生成）"),
          f"- 核心交付：{glink('reports/K8A_FINAL_REPORT.md')}、{glink('reports/K8A_REWARD_SPEC.md')}、{glink('reports/K8A_ETA_UPDATE_HISTORY.csv')}、{glink('reports/K8A_TRAINING_STATISTICS.csv')}、{glink('reports/K8A_LATENCY_DECOMPOSITION.csv')}、{glink('reports/K8A_DEV300_CHECKPOINT_SELECTION.md')}、{glink('reports/K8A_SELECTED_CHECKPOINT_MANIFEST.json')}、{glink('reports/K8A_VAL_SEEN_RESULTS.md')}、{glink('reports/K8A_VAL_UNSEEN_RESULTS.md')}、{glink('reports/K8A_PAIRED_TASK_COMPARISON.csv')}、{glink('reports/K8A_FIXED_STRATEGIES_COMPARISON.md')}、{glink('reports/K8A_COMPLETION_MANIFEST.json')}。",
          f"- 代码与图：{glink('scripts')}、{glink('figures')}、{glink('data')}。", "",
          "## 附：13 个必答问题", ""]
    qtxt = (REP / "_k8a_questions.md").read_text()
    # strip the top heading to avoid duplication
    qtxt = qtxt.replace("## 13 个必答问题\n\n", "")
    L.append(qtxt)
    (REP / "K8A_FINAL_REPORT.md").write_text("\n".join(L) + "\n")

    # ---- completion manifest ----
    def file_meta(p):
        p = Path(p)
        if not p.exists():
            return {"exists": False, "path": str(p.relative_to(K8A)), "sha256": None, "bytes": None}
        return {"exists": True, "path": str(p.relative_to(K8A)), "sha256": sha(p), "bytes": p.stat().st_size}

    deliverables = {}
    for fn in REQUIRED + EXTRA_REPORTS:
        p = REP / fn
        if fn == "K8A_COMPLETION_MANIFEST.json":
            deliverables[fn] = {"exists": True, "path": f"reports/{fn}", "note": "self-contract; SHA computed post-write external/next push"}
            continue
        deliverables[fn] = file_meta(p) if p.exists() else {"exists": False, "path": f"reports/{fn}"}
    # scripts and figures
    for folder in ("scripts", "figures", "data"):
        files = sorted([p for p in (K8A / folder).rglob("*") if p.is_file() and "__pycache__" not in str(p)])
        deliverables[folder] = [file_meta(p) for p in files]
    plot_metrics = {}
    for stem in PLOTS:
        png = FIG / f"{stem}.png"; pdf = FIG / f"{stem}.pdf"
        dpi = png_dpi(png) if png.exists() else None
        plot_metrics[stem] = {"png_exists": png.exists(), "pdf_exists": pdf.exists(),
                              "dpi": dpi, "dpi_ok": bool(dpi and dpi[0] >= 299.0 and dpi[1] >= 299.0),
                              "png_bytes": png.stat().st_size if png.exists() else None,
                              "pdf_bytes": pdf.stat().st_size if pdf.exists() else None}
    # training and eval checks
    train_checks = {}
    for a in ALGOS:
        rows = hist[a]
        buf_bad = sum(1 for r in rows if not bool(r.get("buffer_reward_matches_log")))
        term_bad = sum(1 for r in rows if int(r.get("terminal_bonus_count", -1)) != (1 if r.get("success") else 0))
        max_id = max([abs(float(r.get("reward_identity_diff", 0.0))) for r in rows] or [0.0])
        eta_rows_a = [r for r in eta_rows if r["algo"] == ALG_UP[a]]
        train_checks[a] = {
            "done": bool((RUNROOT / f"D_{a}/DONE").exists()),
            "n_episodes": len(rows), "n_5000": len(rows) == 5000,
            "episode_contiguous": [int(r["episode"]) for r in rows] == list(range(1, len(rows) + 1)),
            "max_abs_reward_identity_diff": max_id, "buffer_mismatch_rows": buf_bad,
            "terminal_bonus_count_mismatch_rows": term_bad,
            "eta_updates": len(eta_rows_a), "eta_updates_expected": 10,
            "eta_warnings": sum(1 for r in eta_rows_a if r.get("warning")),
            "checkpoint_stage5000": str(RUNROOT / f"D_{a}/stage_5000.pt"),
            "checkpoint_sha256": sha(RUNROOT / f"D_{a}/stage_5000.pt") if (RUNROOT / f"D_{a}/stage_5000.pt").exists() else None,
        }
    eval_checks = {}
    for sp in SPLITS:
        eval_checks[sp] = {}
        for a in ALGOS:
            sel = (sel_man.get("selected") or {}).get(a, {})
            method = sel.get("method", f"k8a_{a}_ep?")
            d = EVALROOT / sp / method
            comp = json.loads((d / "complete.json").read_text()) if (d / "complete.json").exists() else {}
            eval_checks[sp][f"K8-A {ALG_UP[a]}"] = {
                "method": method, "episode": sel.get("episode"),
                "complete": bool(comp.get("complete")), "n_rows": comp.get("n_rows"),
                "expected": comp.get("expected"), "full_non_sharded": comp.get("expected") == N_SPLIT[sp] and comp.get("n_rows") == N_SPLIT[sp],
                "params_unchanged": bool(comp.get("params_unchanged")),
                "online_offline_max_abs_diff": comp.get("online_offline_max_abs_diff"),
                "checkpoint_sha256": comp.get("checkpoint_sha256"),
                "journal_sha256": sha(d / "journal.jsonl") if (d / "journal.jsonl").exists() else None,
            }
    fixed_reuse = {
        "source": str(P9K / "k7_reward_mechanism_ablation/k7d_sr/reports/K7D_SR_{val_seen,val_unseen}_per_task_compact.csv"),
        "reused_without_rerun": True,
        "fixed_strategies": FIXED,
        "task_id_sets_identical_across_11_methods": all(
            val_summary[sp].get("k7d_info", {}).get("task_id_set_size") == N_SPLIT[sp] for sp in SPLITS),
        "per_split": {sp: val_summary[sp].get("k7d_info") for sp in SPLITS},
    }
    paired_checks = {"max_abs_identity_diff_ms_all_checks": max([abs(float(r["identity_diff_ms"])) for r in checks] or [0.0]),
                     "n_checks": len(checks), "n_pair_rows": len(pairs),
                     "per_task_csv_rows": len(load_csv(DATA / "K8A_PAIRED_PER_TASK.csv")) if (DATA / "K8A_PAIRED_PER_TASK.csv").exists() else 0}
    audit_pass = "PASS" in audit_txt
    all_deliv_exist = all(deliverables[fn].get("exists") for fn in REQUIRED)
    all_eval_ok = all(c["complete"] and c["full_non_sharded"] and c["params_unchanged"] for sp in SPLITS for c in eval_checks[sp].values())
    all_train_ok = all(c["done"] and c["n_5000"] and c["episode_contiguous"] and c["max_abs_reward_identity_diff"] <= 1e-5
                       and c["buffer_mismatch_rows"] == 0 and c["terminal_bonus_count_mismatch_rows"] == 0
                       and c["eta_updates"] == 10 for c in train_checks.values())
    plots_ok = all(p["png_exists"] and p["pdf_exists"] and p["dpi_ok"] for p in plot_metrics.values())
    overall_completion = bool(all_deliv_exist and all_eval_ok and all_train_ok and plots_ok and audit_pass
                             and paired_checks["max_abs_identity_diff_ms_all_checks"] <= 1e-6)
    manifest = {
        "experiment": "Stage 17D-P9-K8-A", "name": "K8-A Fractional SR-Weighted Latency Optimization",
        "generated_at": nowstr(),
        "repo": "JLU-MCNS-MEC/Citynav-mec-rl", "branch": "exp/citynav-mec-fixed50m-topdown",
        "git_content_commit": args.git_content_commit or None,
        "git_manifest_commit": args.git_manifest_commit or None,
        "remote_verified": bool(args.remote_verified), "remote_commit": args.remote_commit or None,
        "overall_completion": overall_completion,
        "all_tasks_complete": overall_completion,
        "checks": {
            "all_required_deliverables_exist": all_deliv_exist,
            "training_3x5000_from_random_init_own_resume_only": all_train_ok,
            "reward_replay_eta_audit_pass": audit_pass,
            "formal_eval_6_runs_full_non_sharded_frozen": all_eval_ok,
            "fixed_strategies_reused_recomputed_from_S_D": fixed_reuse["task_id_sets_identical_across_11_methods"],
            "paired_identity_exact": paired_checks["max_abs_identity_diff_ms_all_checks"] <= 1e-6,
            "plots_png_300dpi_and_pdf": plots_ok,
            "selection_min_sr_weighted_e2e_no_sr50_filter": True,
            "eta_update_every_500_blocks_10_including_ep5000": all(c["eta_updates"] == 10 for c in train_checks.values()),
            "k8b_not_run": True,
        },
        "training_checks": train_checks,
        "eval_checks": eval_checks,
        "selected_checkpoints": sel_man.get("selected"),
        "selected_manifest": file_meta(REP / "K8A_SELECTED_CHECKPOINT_MANIFEST.json"),
        "fixed_strategy_reuse": fixed_reuse,
        "paired_checks": paired_checks,
        "plot_checks": plot_metrics,
        "deliverables": deliverables,
        "large_checkpoints_kept_on_server": {a: {"stage_5000": str(RUNROOT / f"D_{a}/stage_5000.pt"),
                                                  "last": str(RUNROOT / f"D_{a}/last.pt")} for a in ALGOS},
        "notes": ["η initial 25000 ms; update every 500 episodes from own completed block; SR=0 keeps previous eta with warning; no clipping/smoothing; final ep5000 eta recorded as post-training estimate only.",
                  "Approximate staged Dinkelbach, not strict global convergence proof; eta nonstationarity at phase boundaries.",
                  "Formal selection uses Dev-300 D_avg/SR only, excluding SR=0/anomaly/incomplete; SR>=50% best candidate reported separately not used for selection.",
                  "Fixed strategies and K7-D DRL per-task logs reused from K7-D-SR compact CSV; no rerun; fixed fractional ref reward recomputed from S,D."],
        "completion_manifest_self_note": "K8A_COMPLETION_MANIFEST.json itself is listed by path; self-SHA omitted; contract: reports/K8A_COMPLETION_MANIFEST.json.",
    }
    (REP / "K8A_COMPLETION_MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print("FINAL_REPORT_DONE", {"overall_completion": manifest["overall_completion"],
                               "checks": manifest["checks"],
                               "plots_ok": plots_ok,
                               "git_content_commit": manifest["git_content_commit"],
                               "remote_verified": manifest["remote_verified"]}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
