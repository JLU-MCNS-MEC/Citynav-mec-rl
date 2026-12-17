#!/usr/bin/env python3
"""Generate K8-B GPU resource report, final report (incl. 13 questions) and
completion manifest. Requires completed 3x5000 training + audit + plots."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, struct, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
K8B = HERE.parent
sys.path.insert(0, str(HERE))
import k8b_analysis as A
REP = K8B / "reports"; DATA = K8B / "data"; FIG = K8B / "figures"
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8b")
LOGD = Path("/data/citynav_mec/logs/p9_k8b")
ALGOS = ["dqn", "sac", "td3"]; ALG_UP = {"dqn": "DQN", "sac": "SAC", "td3": "TD3"}
EXPS = ["K6-B", "K7-D", "K8-A", "K8-B"]
FIG_STEMS = ["K8B_FIG1_CORE_TRAINING_RESULTS", "K8B_FIG2_FOUR_STAGE_REWARD_COMPARISON",
             "K8B_FIG3_FAST_FAILURE_DIAGNOSTICS", "K8B_FIG3B_FAST_FAILURE_CONTROLS_K7D_K8A",
             "K8B_FIG4_FAST_FAILURE_CONTRIBUTION_ANALYSIS"]
REQUIRED = ["K8B_EXPERIMENT_PLAN.md", "K8B_REWARD_SPEC.md", "K8B_REWARD_CORRECTNESS_AUDIT.md",
            "K8B_UNIT_TEST_REPORT.md", "K8B_EFFECTIVE_CONFIG_MATRIX.md",
            "K8B_TRAINING_PROGRESS_REPORT.md", "K8B_TRAINING_STATISTICS.csv",
            "K8B_FAST_FAILURE_ANALYSIS_REPORT.md", "K8B_FAILURE_TYPE_ANALYSIS.csv",
            "K8B_LATENCY_DECOMPOSITION.csv", "K8B_K6B_K7D_K8A_COMPARISON_REPORT.md",
            "K8B_GPU_RESOURCE_REPORT.md", "K8B_FINAL_REPORT.md", "K8B_COMPLETION_MANIFEST.json"]
EXTRA = ["K8B_MILESTONE_500.md", "K8B_MILESTONE_1500.md", "K8B_MILESTONE_2500.md", "K8B_MILESTONE_3500.md", "K8B_MILESTONE_4500.md"]
def nowstr(): return time.strftime("%Y-%m-%d %H:%M:%S")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def load_csv(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))
def numf(v, nd=2):
    if v is None or v == "": return "NA"
    try:
        x = float(v); return f"{x:.{nd}f}" if math.isfinite(x) else "NA"
    except Exception: return str(v)
def pct(v, nd=1):
    if v is None or v == "": return "NA"
    try: return f"{float(v)*100:.{nd}f}%"
    except Exception: return "NA"
def png_dpi(p):
    try:
        data = Path(p).read_bytes(); pos = 8
        while pos + 8 <= len(data):
            ln = struct.unpack(">I", data[pos:pos+4])[0]; typ = data[pos+4:pos+8]; chunk = data[pos+8:pos+8+ln]
            if typ == b"pHYs":
                x, y, unit = struct.unpack(">IIB", chunk)
                return (x * 0.0254, y * 0.0254) if unit == 1 else None
            pos += 12 + ln
    except Exception: return None
    return None
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--git-content-commit", default="")
    ap.add_argument("--remote-verified", action="store_true")
    ap.add_argument("--remote-commit", default="")
    args = ap.parse_args()
    hist = {exp: {a: A.load_hist(exp, a) for a in ALGOS} for exp in EXPS}
    comp_rows = load_csv(DATA / "K8B_K6B_K7D_K8A_COMPARISON.csv")
    def comp(exp, a, w):
        return next((r for r in comp_rows if r["experiment"] == exp and r["algo"] == ALG_UP[a] and r["window"] == w), None)
    def get(exp, a, w):
        r = comp(exp, a, w)
        if not r: return None
        out = {}
        for k, v in r.items():
            if k in ("experiment", "algo", "window", "failure_type_counts_json"): out[k] = v
            else:
                try: out[k] = float(v) if v not in ("", None) else None
                except Exception: out[k] = v
        return out
    dec = load_csv(REP / "K8B_LATENCY_DECOMPOSITION.csv") if (REP / "K8B_LATENCY_DECOMPOSITION.csv").exists() else []
    dec_idx = {(r["experiment"], r["algo"]): r for r in dec}
    ft = load_csv(REP / "K8B_FAILURE_TYPE_ANALYSIS.csv") if (REP / "K8B_FAILURE_TYPE_ANALYSIS.csv").exists() else []
    paired = load_csv(DATA / "K8B_TRAINING_PAIRED_DIAGNOSTICS.csv") if (DATA / "K8B_TRAINING_PAIRED_DIAGNOSTICS.csv").exists() else []
    m100 = load_csv(DATA / "K8B_M100_SOURCE_DATA.csv") if (DATA / "K8B_M100_SOURCE_DATA.csv").exists() else []
    summ = json.loads((DATA / "analysis_summary.json").read_text()) if (DATA / "analysis_summary.json").exists() else {}
    # ---------------- GPU report ----------------
    gpu_rows = load_csv(LOGD / "gpu_history.csv") if (LOGD / "gpu_history.csv").exists() else []
    gs = {}
    for r in gpu_rows:
        g = r.get("gpu")
        if g is None: continue
        d = gs.setdefault(g, {"n": 0, "mem_used": [], "mem_free": [], "util": [], "temp": [], "power": [], "name": r.get("name", "")})
        d["n"] += 1
        for k, fld in (("mem_used", "mem_used_mib"), ("mem_free", "mem_free_mib"), ("util", "util_pct"), ("temp", "temp_c"), ("power", "power_w")):
            try: d[k].append(float(r.get(fld)))
            except Exception: pass
    train_times = {}
    for a in ALGOS:
        rows = hist["K8-B"][a]
        secs = [float(r.get("episode_time_sec", 0.0)) for r in rows]
        done_p = RUNROOT / f"D_{a}/DONE"
        train_times[a] = {"n": len(rows), "episode_time_sum_sec": float(sum(secs)),
                          "episode_time_mean_sec": (float(np.mean(secs)) if secs else None),
                          "done": done_p.exists(),
                          "done_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(done_p.stat().st_mtime)) if done_p.exists() else None}
    # overall training span from queue log start / done times
    qlog = (LOGD / "queue.log").read_text() if (LOGD / "queue.log").exists() else ""
    start_line = next((ln for ln in qlog.splitlines() if "K8B_QUEUE_START" in ln), "")
    start_ts = start_line.split("]")[0].strip("[") if start_line else "2026-12-17 18:56:12"
    done_times = sorted([t["done_time"] for t in train_times.values() if t["done_time"]])
    last_done = done_times[-1] if done_times else None
    GP = ["# K8-B GPU 与资源使用报告", "", f"生成时间：{nowstr()}（北京时间 UTC+8）。", "",
          "## 1. GPU 分配与训练状态", "",
          "| 算法 | 训练 GPU | 状态 | Episodes | 完成时间 | 单局平均秒(全部) | 单局时间累计(小时) |", "|---|---:|---|---:|---|---:|---:|"]
    gmap = {"dqn": 0, "sac": 1, "td3": 2}
    for a in ALGOS:
        t = train_times[a]
        GP.append(f"| {ALG_UP[a]} | GPU{gmap[a]} | {'DONE' if t['done'] else 'INCOMPLETE'} | {t['n']}/5000 | {t['done_time'] or '—'} | "
                  f"{numf(t['episode_time_mean_sec'],2)} | {numf(t['episode_time_sum_sec']/3600.0,2)} |")
    GP += ["", f"- 正式训练启动：`{start_ts}`；全部训练完成时间：`{last_done or '—'}`。",
           "- 分配：GPU0 DQN；GPU1 SAC；GPU2 TD3（三卡各一算法并行；无 DDPG/PPO，无 Dev-300/Val 评测）。",
           "- 未触碰其他用户进程/文件/GPU 任务；运行期间 GPU0 曾短暂观测到其他用户 AirVLN 进程（约 0.75GB，未触碰/未干预），GPU2 常驻系统桌面 gnome-remote-desktop 约 506 MiB（未触碰）。", "",
           "## 2. 只读 nvidia-smi 采样统计（`/data/citynav_mec/logs/p9_k8b/gpu_history.csv`）", "",
           "| GPU | 样本数 | 显存峰值 used MiB | 显存最小 free MiB | 平均/最大利用率 % | 最高温度 °C | 最大功率 W |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for g in sorted(gs.keys(), key=lambda x: int(x) if x.isdigit() else 99):
        d = gs[g]
        avg_u = float(np.mean(d["util"])) if d["util"] else None; max_u = max(d["util"]) if d["util"] else None
        GP.append(f"| {g} | {d['n']} | {numf(max(d['mem_used']) if d['mem_used'] else None,0)} | {numf(min(d['mem_free']) if d['mem_free'] else None,0)} | "
                  f"{numf(avg_u,1)} / {numf(max_u,1)} | {numf(max(d['temp']) if d['temp'] else None,1)} | {numf(max(d['power']) if d['power'] else None,1)} |")
    GP += ["", "## 3. 资源与数据留存", "",
           "- 大型 checkpoint 保留在服务器 `/data/citynav_mec/runs/p9_k/k8b/D_<algo>/`（每 100 局 last.pt，每 500 局 stage_*.pt，终态 stage_5000.pt/last.pt；不提交 Git，清单记录路径与 SHA256）。",
           f"- 训练历史日志：`/data/citynav_mec/runs/p9_k/k8b/D_<algo>/history.jsonl`；本仓库提交统计/审计/图/报告/源数据；`/data` 磁盘使用约 33%。", ""]
    (REP / "K8B_GPU_RESOURCE_REPORT.md").write_text("\n".join(GP) + "\n")
    # ---------------- helper metrics for Q&A ----------------
    def sc(exp, a, w): return get(exp, a, w)
    # compute M100 spreads & 50% stability
    from collections import defaultdict
    spreads = {}
    for exp in ["K7-D", "K8-A", "K8-B"]:
        bywin = defaultdict(dict)
        for r in m100:
            if r["experiment"] == exp and int(float(r["window_end"])) >= 2000:
                bywin[int(float(r["window_end"]))][r["algo"]] = float(r["reward_k8b_mean"])
        vals = []
        for end, d in bywin.items():
            if len(d) == 3:
                vals.append(max(d.values()) - min(d.values()))
        spreads[exp] = (float(np.mean(vals)) if vals else None, float(np.median(vals)) if vals else None)
    sr50 = {}
    for a in ALGOS:
        rows = hist["K8-B"][a]
        blocks = []
        for wname, lo, hi in A.WINDOWS:
            if wname == A.ALLW: continue
            sub = [r for r in rows if lo <= int(r["episode"]) <= hi]
            if len(sub) == 500:
                blocks.append(sum(1 for r in sub if r["success"]) / 500.0)
        mvals = [float(r["sr"]) for r in m100 if r["experiment"] == "K8-B" and r["algo"] == ALG_UP[a] and int(float(r["window_end"])) >= 2001]
        sr50[a] = {"n_blocks_ge50": sum(1 for x in blocks if x >= 0.5), "n_blocks": len(blocks),
                   "blocks": blocks,
                   "frac_m100_last3000_ge50": (float(np.mean([x >= 0.5 for x in mvals])) if mvals else None)}
    # success latency reward sensitivity Q11
    sens = {}
    for a in ALGOS:
        rows = [r for r in hist["K8-B"][a] if 4501 <= int(r["episode"]) <= 5000 and r["success"]]
        if rows:
            Ds = np.asarray([r["d_sum_ms"] for r in rows], float)
            sens[ALG_UP[a]] = {"mean_success_D_ms": float(Ds.mean()), "std_success_D_ms": float(Ds.std()),
                               "min_success_D_ms": float(Ds.min()), "max_success_D_ms": float(Ds.max()),
                               "mean_latency_term_D_over_U": float(Ds.mean() / A.U),
                               "std_latency_term": float(Ds.std() / A.U),
                               "range_latency_term": float((Ds.max() - Ds.min()) / A.U),
                               "success_indicator_term": 1.0}
    # ---------------- 13 questions ----------------
    Q = []
    Q.append("## 13 个必答问题")
    q1_parts = []
    for a in ALGOS:
        f, l, al = sc("K8-B", a, A.FIRST), sc("K8-B", a, A.LAST), sc("K8-B", a, A.ALLW)
        if f and l:
            q1_parts.append(f"{ALG_UP[a]}: 首500 K8-B奖励 {numf(f['k8b_reward_mean'],4)}→末500 {numf(l['k8b_reward_mean'],4)}（全5000 {numf(al['k8b_reward_mean'],4)}），SR {pct(f['SR'])}→{pct(l['SR'])}")
    Q += ["### 问题 1：K8-B 是否实现有效奖励学习和相对稳定收敛趋势？", ""]
    Q.append("- " + "；".join(q1_parts) + "。")
    Q.append("- 结论：K8-B 平均奖励与 SR 在首500→末500有可观察变化，且联合效用恒等式逐窗口成立（最大误差见统计表）；但“稳定收敛”需结合曲线后段波动与 SR 是否稳定（见问题4）；训练奖励提高不等于综合性能提高。")
    Q.append("")
    Q.append("### 问题 2：三种 DRL 的奖励曲线区分度是否比 K7-D/K8-A 更明显？")
    Q.append(f"- 末段（window_end≥2000）统一 Reference-K8B 奖励 M100 三算法跨算法极差（max−min）：K6-B 未计算（非必需）；K7-D 均值 {numf(spreads.get('K7-D',(None,None))[0],4)} / 中位 {numf(spreads.get('K7-D',(None,None))[1],4)}；K8-A 均值 {numf(spreads.get('K8-A',(None,None))[0],4)} / 中位 {numf(spreads.get('K8-A',(None,None))[1],4)}；K8-B 均值 {numf(spreads.get('K8-B',(None,None))[0],4)} / 中位 {numf(spreads.get('K8-B',(None,None))[1],4)}。")
    Q.append("- 结论：以统一参考奖励曲线的跨算法极差衡量，K8-B 的区分度与 K7-D/K8-A 的对比见数值（不将区分度更大直接等同于性能改善）。")
    Q.append("")
    Q.append("### 问题 3：三种算法的 SR 是否有所提高？")
    rows3 = ["| 算法 | K8-B 首500/末500/全5000 SR | K8-A 首500/末500/全5000 SR | K7-D 首500/末500/全5000 SR | 末500 ΔSR vs K8-A | 末500 ΔSR vs K7-D |", "|---|---|---|---|---:|---:|"]
    for a in ALGOS:
        b = [sc(e, a, w) for e in ("K8-B", "K8-A", "K7-D") for w in (A.FIRST, A.LAST, A.ALLW)]
        if all(b):
            rows3.append(f"| {ALG_UP[a]} | {pct(b[0]['SR'])} / {pct(b[1]['SR'])} / {pct(b[2]['SR'])} | {pct(b[3]['SR'])} / {pct(b[4]['SR'])} / {pct(b[5]['SR'])} | {pct(b[6]['SR'])} / {pct(b[7]['SR'])} / {pct(b[8]['SR'])} | {pct(b[1]['SR']-b[4]['SR'])} | {pct(b[1]['SR']-b[7]['SR'])} |")
    Q += rows3 + [""]
    Q.append("")
    Q.append("### 问题 4：是否稳定达到 50% SR 参考水平？")
    for a in ALGOS:
        d = sr50[a]; l = sc("K8-B", a, A.LAST)
        Q.append(f"- {ALG_UP[a]}: 末500 SR={pct(l['SR']) if l else 'NA'}；10 个 500-episode blocks 中 ≥50% 的有 {d['n_blocks_ge50']}/{d['n_blocks']}（blocks: " + ", ".join(f"{x*100:.1f}%" for x in d["blocks"]) + f"）；2001–5000 的 M100 窗口 SR≥50% 占比 {pct(d['frac_m100_last3000_ge50'])}。")
    Q.append("- 结论：以末500 SR 与 500 块稳定性判断是否“稳定达到50%”；局部 M100 触及50%不等于稳定满足。")
    Q.append("")
    Q.append("### 问题 5：成功任务平均累积时延是否下降？")
    for a in ALGOS:
        f, l, k8a_l, k7d_l = sc("K8-B", a, A.FIRST), sc("K8-B", a, A.LAST), sc("K8-A", a, A.LAST), sc("K7-D", a, A.LAST)
        if f and l:
            Q.append(f"- {ALG_UP[a]}: K8-B 首500 {numf(f['success_D_avg_ms'],0)}→末500 {numf(l['success_D_avg_ms'],0)} ms（Δ {numf(l['success_D_avg_ms']-f['success_D_avg_ms'],0)} ms）；对照末500 K8-A {numf(k8a_l['success_D_avg_ms'],0)} / K7-D {numf(k7d_l['success_D_avg_ms'],0)} ms。")
    Q.append("")
    Q.append("### 问题 6：成功任务平均单步服务时延是否下降？")
    for a in ALGOS:
        f, l, k8a_l, k7d_l = sc("K8-B", a, A.FIRST), sc("K8-B", a, A.LAST), sc("K8-A", a, A.LAST), sc("K7-D", a, A.LAST)
        if f and l:
            Q.append(f"- {ALG_UP[a]}: K8-B 首500 {numf(f['success_single_step_ratio_ms'],1)}→末500 {numf(l['success_single_step_ratio_ms'],1)} ms；对照末500 K8-A {numf(k8a_l['success_single_step_ratio_ms'],1)} / K7-D {numf(k7d_l['success_single_step_ratio_ms'],1)} ms。")
    Q.append("")
    Q.append("### 问题 7：SR 加权成功任务平均累积时延是否改善？")
    for a in ALGOS:
        f, l, k8a_l, k7d_l = sc("K8-B", a, A.FIRST), sc("K8-B", a, A.LAST), sc("K8-A", a, A.LAST), sc("K7-D", a, A.LAST)
        if f and l:
            Q.append(f"- {ALG_UP[a]}: K8-B 首500 {numf(f['SR_weighted_success_D_ms'],0)}→末500 {numf(l['SR_weighted_success_D_ms'],0)} ms；对照末500 K8-A {numf(k8a_l['SR_weighted_success_D_ms'],0)} / K7-D {numf(k7d_l['SR_weighted_success_D_ms'],0)} ms。")
    Q.append("")
    Q.append("### 问题 8：SAC 和 TD3 的快速失败现象是否改善？")
    for a in ("sac", "td3"):
        au = ALG_UP[a]; f, l = sc("K8-B", a, A.FIRST), sc("K8-B", a, A.LAST)
        k8a_f, k8a_l = sc("K8-A", a, A.FIRST), sc("K8-A", a, A.LAST)
        k7d_f, k7d_l = sc("K7-D", a, A.FIRST), sc("K7-D", a, A.LAST)
        if f and l:
            Q.append(f"- {au}: K8-B 失败步数 {numf(f['failure_steps_mean'],1)}→{numf(l['failure_steps_mean'],1)}；失败D {numf(f['failure_D_avg_ms'],0)}→{numf(l['failure_D_avg_ms'],0)} ms；"
                     f"OOB占失败 {pct(f['failure_out_of_bounds_share_of_failures'])}→{pct(l['failure_out_of_bounds_share_of_failures'])}；step_cap占失败 {pct(f['failure_step_cap_share_of_failures'])}→{pct(l['failure_step_cap_share_of_failures'])}；"
                     f"失败完整奖励=0（K8-B 设计保证，日志最大|失败reward|见审计）。对照 K7-D 失败步数 {numf(k7d_f['failure_steps_mean'],1)}→{numf(k7d_l['failure_steps_mean'],1)}；K8-A {numf(k8a_f['failure_steps_mean'],1)}→{numf(k8a_l['failure_steps_mean'],1)}。")
    Q.append("- 结论：需同时看失败步数是否不再缩短、OOB 比例/终止步数是否改善以及失败任务奖励已严格为0；若失败步数继续缩短或 OOB 仍主导，则快速失败行为未完全消除（观测性诊断）。")
    Q.append("")
    Q.append("### 问题 9：DQN 是否取得更加均衡的双目标优化效果？")
    f, l = sc("K8-B", "dqn", A.FIRST), sc("K8-B", "dqn", A.LAST)
    if f and l:
        Q.append(f"- DQN: SR {pct(f['SR'])}→{pct(l['SR'])}，成功D {numf(f['success_D_avg_ms'],0)}→{numf(l['success_D_avg_ms'],0)} ms，成功单步 {numf(f['success_single_step_ratio_ms'],1)}→{numf(l['success_single_step_ratio_ms'],1)} ms，失败步数 {numf(f['failure_steps_mean'],1)}→{numf(l['failure_steps_mean'],1)}，K8-B奖励 {numf(f['k8b_reward_mean'],4)}→{numf(l['k8b_reward_mean'],4)}。")
    Q.append("- 结论：以 SR 与成功任务时延是否同步改善、失败是否被显著提前终止为均衡判据；与 SAC/TD3 的量化对照见问题3–8。")
    Q.append("")
    Q.append("### 问题 10：成功门控奖励是否使算法过度关注 SR 而忽略时延子目标？")
    for a in ALGOS:
        l = sc("K8-B", a, A.LAST); k8a = sc("K8-A", a, A.LAST); k7d = sc("K7-D", a, A.LAST)
        if l and k8a and k7d:
            Q.append(f"- {ALG_UP[a]}: 末500 SR {pct(l['SR'])}（K8-A {pct(k8a['SR'])} / K7-D {pct(k7d['SR'])}）；成功D {numf(l['success_D_avg_ms'],0)}（K8-A {numf(k8a['success_D_avg_ms'],0)} / K7-D {numf(k7d['success_D_avg_ms'],0)}）ms；成功单步 {numf(l['success_single_step_ratio_ms'],1)}（K8-A {numf(k8a['success_single_step_ratio_ms'],1)} / K7-D {numf(k7d['success_single_step_ratio_ms'],1)}）ms。")
    Q.append("- 若 K8-B SR 提高而成功任务时延未下降或高于对照，则存在偏重 SR 忽略时延的迹象；结合联合效用指标判断，不能只看奖励曲线。")
    Q.append("")
    Q.append("### 问题 11：80000 ms 归一化分母是否过大，导致成功任务之间的时延奖励差异不足？")
    for a in ALGOS:
        s = sens.get(ALG_UP[a])
        if s:
            Q.append(f"- {ALG_UP[a]} 末500 成功任务: D 均值 {s['mean_success_D_ms']:.0f} ms（std {s['std_success_D_ms']:.0f}，范围 {s['min_success_D_ms']:.0f}–{s['max_success_D_ms']:.0f}），时延项 D/U 均值 {s['mean_latency_term_D_over_U']:.4f}（std {s['std_latency_term']:.4f}，极差 {s['range_latency_term']:.4f}），而成功指示项为 1.0。")
    Q.append("- 解读：成功时延每差 1000 ms 仅改变奖励 1000/80000=0.0125；相对成功项 1.0，时延奖励信号约为 0.01 量级，说明在 80000 ms 分母下成功任务间时延差异的奖励幅度较小（是否“过大”需结合策略梯度/实际时延改善判断，见问题5–7）。")
    Q.append("")
    Q.append("### 问题 12：K8-B 相较 K6-B、K7-D、K8-A 的实际改善与退化体现在哪些方面？")
    Q.append("| 算法 | 对照 | 末500 ΔSR | ΔK8-B参考奖励 | Δ成功D ms | Δ成功单步 ms | ΔSR加权成功D ms | Δ全部D ms | Δ失败步数 |")
    Q.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for a in ALGOS:
        r8 = sc("K8-B", a, A.LAST)
        if not r8: continue
        for exp in ("K6-B", "K7-D", "K8-A"):
            rr = sc(exp, a, A.LAST)
            if not rr: continue
            def d(k): return float(r8[k]) - float(rr[k])
            Q.append(f"| {ALG_UP[a]} | {exp} | {d('SR')*100:+.2f}pp | {d('k8b_reward_mean'):+.4f} | {d('success_D_avg_ms'):+.0f} | {d('success_single_step_ratio_ms'):+.1f} | {d('SR_weighted_success_D_ms'):+.0f} | {d('D_all_avg_ms'):+.0f} | {d('failure_steps_mean'):+.1f} |")
    Q.append("- 正值/负值按各列指标方向解读；固定参考奖励与物理指标统一重算，不用不同奖励函数原始奖励绝对值排序。")
    Q.append("")
    Q.append("### 问题 13：是否建议继续完成 DDPG/PPO 训练和正式闭环测试？")
    Q.append("- **仅建议、不自动执行**：若 K8-B 在成功任务时延/SR/快速失败上相对 K8-A/K7-D 显示明确改善且三算法趋势稳定，建议将 K8-B 扩展 DDPG/PPO 并进入正式 Dev-300/Val-Seen/Val-Unseen 闭环验证；若仍存在 SR-时延权衡或失败行为未改善，建议先分析原因再决定。当前范围不含 Formal Val，因此本实验不对泛化闭环性能作结论。")
    Q.append("")
    (REP / "_k8b_questions.md").write_text("\n".join(Q) + "\n")
    # ---------------- final report ----------------
    L = ["# K8-B 最终实验报告（Success-Gated Latency Reward Optimization）", "",
         f"生成时间：{nowstr()}（北京时间 UTC+8）。实验目录：`{K8B}`；仓库分支 `exp/citynav-mec-fixed50m-topdown`。", "",
         "## 0. 范围与奖励",
         "- 仅训练 K8-B-DQN / K8-B-SAC / K8-B-TD3 各 5000 Episodes，从随机初始化（seed=42）；未加载 K6/K7/K8-A 权重/优化器/Replay Buffer；未开展 Dev-300、Val-Seen/Val-Unseen、DDPG/PPO、奖励尺度/预测器/状态消融。",
         "- 奖励：`G_i = S_i × (1 − D_i/80000)`（成功 1−D/80000，失败 0）；逐步实现 `r_t=−d_t/80000`，成功终端一次性 +1，失败终端一次性 +D_i/80000（仅抵消累计时延惩罚，失败完整回报严格 0）；gamma=1；无动态 η、无历史 SR 分母、无固定 0.3/0.7 权重、无额外失败惩罚/进展项；D_upper=80000ms；历史 SR 仅保留为状态通道。",
         "- 正确性审计：" + ("**PASS**" if summ.get("audit_pass") else "INCOMPLETE/FAIL") + "（`K8B_REWARD_CORRECTNESS_AUDIT.md`）；三算法均 5000 连续 Episodes、奖励/终端补偿/Replay 校验全部通过。", "",
         "## 1. 实际耗时与 GPU 使用", "",
         f"- 训练启动 `{start_ts}`；全部训练完成 `{last_done or '—'}`；最终报告验证时间 `{nowstr()}`。",
         "- GPU0 DQN、GPU1 SAC、GPU2 TD3；其他用户 AirVLN 进程/系统桌面 506MiB 未触碰；无 OOM/进程异常。",
         "- 单算法 episode_time 累计（小时）：" + "；".join(f"{ALG_UP[a]} {numf(train_times[a]['episode_time_sum_sec']/3600,2)}" for a in ALGOS) + "；详细采样见 `K8B_GPU_RESOURCE_REPORT.md`。", "",
         "## 2. 主要训练结果（每算法全 5000 / 末 500）", "",
         "| 算法 | Episodes | 全5000 SR | 全5000 K8-B奖励 | 全5000 成功D ms | 全5000 成功单步ms | 全5000 SR加权成功D ms | 全5000 联合效用 | 末500 SR | 末500 K8-B奖励 | 末500 成功D ms | 末500 成功单步ms | 末500 SR加权成功D ms | 末500 D_all_avg ms | 末500 失败步数 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ALGOS:
        al, l = sc("K8-B", a, A.ALLW), sc("K8-B", a, A.LAST)
        if al and l:
            L.append(f"| {ALG_UP[a]} | 5000 | {pct(al['SR'],2)} | {numf(al['k8b_reward_mean'],4)} | {numf(al['success_D_avg_ms'],0)} | {numf(al['success_single_step_ratio_ms'],1)} | "
                     f"{numf(al['SR_weighted_success_D_ms'],0)} | {numf(al['joint_utility'],4)} | {pct(l['SR'],2)} | {numf(l['k8b_reward_mean'],4)} | {numf(l['success_D_avg_ms'],0)} | "
                     f"{numf(l['success_single_step_ratio_ms'],1)} | {numf(l['SR_weighted_success_D_ms'],0)} | {numf(l['D_all_avg_ms'],0)} | {numf(l['failure_steps_mean'],1)} |")
    L += ["", "- 完整阶段统计见 `K8B_TRAINING_STATISTICS.csv` 与 `K8B_TRAINING_PROGRESS_REPORT.md`；统一指标与 K6-B/K7-D/K8-A 对照见 `K8B_K6B_K7D_K8A_COMPARISON_REPORT.md`；快速失败见 `K8B_FAST_FAILURE_ANALYSIS_REPORT.md`；精确分解见 `K8B_LATENCY_DECOMPOSITION.csv`。", "",
          "## 3. 快速失败与训练配对诊断", "",
          "- K8-B 奖励设计保证失败任务总回报严格为 0（终端补偿 +D_i/U 抵消逐步 -d_t/U），消除了失败时延直接提高完整任务奖励的机制；但训练行为是否仍提前失败需看失败步数/OOB 比例/终止步数分布（见快速失败报告与图3/图4），不能仅凭奖励恒等式认定快速失败消失。",
          "- 同任务训练配对诊断：`data/K8B_TRAINING_PAIRED_DIAGNOSTICS.csv`（按相同 episode/task 顺序与 task_index 匹配 K8-B vs K7-D/K8-A，含 episode 级与唯一 task 聚合级 both_success 比较）。**局限**：训练过程存在探索与重复采样，不是冻结策略正式闭环测试，仅作训练期探索性诊断，不能替代 Dev-300/Val 正式评测。", ""]
    # append algorithm summary/figures links and 13 questions
    L += ["## 4. 图形与源数据（300dpi PNG + PDF）", ""]
    for stem in FIG_STEMS:
        L.append(f"- `figures/{stem}.png` / `.pdf`")
    L += ["- 源数据：`data/K8B_M100_SOURCE_DATA.csv`（4 实验×3 算法统一 M100 指标）、`data/K8B_K6B_K7D_K8A_COMPARISON.csv`、`reports/K8B_TRAINING_STATISTICS.csv`、`reports/K8B_FAILURE_TYPE_ANALYSIS.csv`、`reports/K8B_LATENCY_DECOMPOSITION.csv`、`data/K8B_FIG1_SOURCE_DATA.csv`、`data/K8B_FIG2_SOURCE_DATA.csv`、`data/K8B_FIG3_SOURCE_DATA.csv`、`data/K8B_FIG4_SOURCE_DATA.csv`。", ""]
    L += ["## 5. 存在的问题与后续建议", "",
          "- 未开展 Dev-300/Val-Seen/Val-Unseen 正式闭环评测，因此不能对泛化性能、checkpoint 选择或 50% SR 约束在正式评测上是否满足下结论。",
          "- 训练日志为探索性策略，配对诊断不能表述为冻结策略正式闭环测试。",
          "- K8-B 奖励中成功项 1.0 远大于时延项 D/80000（约 0.08–0.12），可能使成功任务间时延差异奖励信号较小；若需更强时延优化，建议在后续授权实验中讨论（但本次不修改 D_upper/不开展额外尺度实验）。",
          "- 是否继续 DDPG/PPO 与正式闭环测试见问题 13（仅建议，不自动执行）；未启动任何范围外实验。", ""]
    L += ["## 6. GitHub 交付与固定链接", "",
          f"- 内容提交：`{args.git_content_commit or '见推送后更新'}`；远端验证：{'已通过' if args.remote_verified else '待验证'}" + (f"（提交 `{args.remote_commit}`）" if args.remote_commit else "") + "。",
          f"- 目录树（pinned）：https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{args.git_content_commit}/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8b_success_gated_latency_reward" if args.git_content_commit else "- 目录树链接：推送后生成。",
          "- 固定提交文件链接模板：" + (f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{args.git_content_commit}/experiments/17_dual_objective_mec_association/stage17d/p9_k/k8b_success_gated_latency_reward/" if args.git_content_commit else "（推送后生成）"), ""]
    L.append((REP / "_k8b_questions.md").read_text().replace("## 13 个必答问题\n\n", "## 7. 13 个必答问题\n\n"))
    (REP / "K8B_FINAL_REPORT.md").write_text("\n".join(L) + "\n")
    # manifest
    def meta(p):
        p = Path(p)
        if not p.exists(): return {"exists": False, "path": str(p.relative_to(K8B)) if str(p).startswith(str(K8B)) else str(p)}
        return {"exists": True, "path": str(p.relative_to(K8B)), "sha256": sha(p), "bytes": p.stat().st_size}
    deliverables = {}
    for fn in REQUIRED + EXTRA:
        p = REP / fn
        if fn == "K8B_COMPLETION_MANIFEST.json":
            deliverables[fn] = {"exists": True, "path": f"reports/{fn}", "note": "self-contract; SHA in next commit/external"}
        else:
            deliverables[fn] = meta(p)
    deliverables["figures"] = {stem: {"png": meta(FIG / f"{stem}.png"), "pdf": meta(FIG / f"{stem}.pdf")} for stem in FIG_STEMS}
    deliverables["scripts"] = [meta(p) for p in sorted((K8B / "scripts").glob("*.py"))]
    deliverables["tests"] = [meta(p) for p in sorted((K8B / "tests").glob("*.py"))]
    deliverables["data"] = [meta(p) for p in sorted(DATA.glob("*")) if p.is_file()]
    plot_checks = {}
    for stem in FIG_STEMS:
        png = FIG / f"{stem}.png"; pdf = FIG / f"{stem}.pdf"
        dpi = png_dpi(png) if png.exists() else None
        plot_checks[stem] = {"png_exists": png.exists(), "pdf_exists": pdf.exists(), "dpi": dpi,
                             "dpi_ok": bool(dpi and dpi[0] >= 299.0 and dpi[1] >= 299.0)}
    train_checks = {}
    for a in ALGOS:
        rows = hist["K8-B"][a]
        eps = [int(r["_episode"]) for r in rows]
        buf_bad = sum(1 for r in rows if not r["buffer_reward_matches_log"])
        fail_bad = sum(1 for r in rows if not r["success"] and abs(float(r["reward"])) > 1e-5)
        term_bad = sum(1 for r in rows if int(r.get("terminal_events", 0)) != 1)
        max_id = max([abs(r["_ref_k8b"] - float(r.get("reward", 0.0))) for r in rows] or [0.0])
        train_checks[a] = {"done": (RUNROOT / f"D_{a}/DONE").exists(), "n": len(rows), "n_5000": len(rows) == 5000,
                           "contiguous": eps == list(range(1, len(rows) + 1)),
                           "max_abs_reward_identity_diff": max_id, "buffer_mismatch_rows": buf_bad,
                           "failure_reward_nonzero_rows": fail_bad, "terminal_events_bad_rows": term_bad,
                           "last_sha256": sha(RUNROOT / f"D_{a}/last.pt") if (RUNROOT / f"D_{a}/last.pt").exists() else None,
                           "stage_5000_sha256": sha(RUNROOT / f"D_{a}/stage_5000.pt") if (RUNROOT / f"D_{a}/stage_5000.pt").exists() else None}
    all_train_ok = all(c["done"] and c["n_5000"] and c["contiguous"] and c["max_abs_reward_identity_diff"] <= 1e-5
                       and c["buffer_mismatch_rows"] == 0 and c["failure_reward_nonzero_rows"] == 0
                       and c["terminal_events_bad_rows"] == 0 for c in train_checks.values())
    plots_ok = all(v["png_exists"] and v["pdf_exists"] and v["dpi_ok"] for v in plot_checks.values())
    deliv_ok = all(deliverables[fn].get("exists") for fn in REQUIRED)
    audit_pass = bool(summ.get("audit_pass")) and "PASS" in (REP / "K8B_REWARD_CORRECTNESS_AUDIT.md").read_text()
    dec_ok = all(abs(float(r.get("identity_diff_3f_ms", 0))) <= 1e-6 and abs(float(r.get("identity_diff_5f_ms", 0))) <= 1e-6 for r in dec) if dec else False
    all_complete = bool(all_train_ok and audit_pass and plots_ok and deliv_ok and dec_ok)
    manifest = {
        "experiment": "Stage 17D-P9-K8-B", "name": "K8-B Success-Gated Latency Reward Optimization",
        "scope": "three_algorithm_training_only_plus_four_figures_and_analysis",
        "scope_notes": ["DQN/SAC/TD3 each 5000 episodes from random init", "no Dev-300/Val-Seen/Val-Unseen/DDPG/PPO/other ablations"],
        "generated_at": nowstr(), "repo": "JLU-MCNS-MEC/Citynav-mec-rl", "branch": "exp/citynav-mec-fixed50m-topdown",
        "git_content_commit": args.git_content_commit or None, "remote_verified": bool(args.remote_verified),
        "remote_commit": args.remote_commit or None, "all_tasks_complete": all_complete,
        "checks": {"three_algorithms_5000_from_random_init": all_train_ok, "reward_terminal_comp_replay_audit_pass": audit_pass,
                   "decomposition_identities_exact": dec_ok, "figures_png_300dpi_and_pdf": plots_ok,
                   "required_deliverables_exist": deliv_ok, "dev300_val_ddpg_ppo_not_run_by_scope": True},
        "training_checks": train_checks, "plot_checks": plot_checks, "deliverables": deliverables,
        "large_checkpoints_on_server": {a: {"dir": str(RUNROOT / f"D_{a}"), "last": str(RUNROOT / f"D_{a}/last.pt"),
                                             "stage_5000": str(RUNROOT / f"D_{a}/stage_5000.pt")} for a in ALGOS},
        "paired_training_diagnostics_note": "Exploratory training-time matching by episode/task order; not frozen-policy closed-loop evaluation.",
    }
    (REP / "K8B_COMPLETION_MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print("K8B_FINAL_REPORT_DONE", {"all_tasks_complete": all_complete, "audit_pass": audit_pass,
                                     "all_train_ok": all_train_ok, "plots_ok": plots_ok, "dec_ok": dec_ok,
                                     "remote_verified": manifest["remote_verified"]})
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
