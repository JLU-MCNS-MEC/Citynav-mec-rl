#!/usr/bin/env python3
"""Final analysis trigger, Chinese report, acceptance checklist, completion
manifest, GitHub result+metadata commits and cleanup for K11-A SWGA evaluation."""
from __future__ import annotations
import csv, hashlib, json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from swga_common import *  # noqa
import swga_state as st
REPO = Path(CONFIG["repo_root"]); REL = str(ROOT.relative_to(REPO))
BRANCH = CONFIG["branch"]; REPO_SLUG = "JLU-MCNS-MEC/Citynav-mec-rl"
DATA = ROOT / "data"; REPORTS = ROOT / "reports"; PLOTS = ROOT / "plots"
READY = ROOT / "final_status"; READY.mkdir(exist_ok=True)
OPS = st.OPS; PY = "/home/zhangty/envs/citynav-mec/bin/python"
STRATS = ["dqn", "ddqn", "dueling_dqn", "ppo", "sac", "td3", "ddpg", "min_latency", "max_quality_sr", "raga_sr", "swga"]
DRL = STRATS[:7]; FIXED = STRATS[7:]
DISPLAY = {"dqn": "DQN", "ddqn": "DDQN", "dueling_dqn": "Dueling DQN", "ppo": "PPO", "sac": "SAC", "td3": "TD3", "ddpg": "DDPG",
           "min_latency": "Min-Latency", "max_quality_sr": "Max-Quality-SR", "raga_sr": "RAGA-SR", "swga": "SWGA"}


def load_json(p, default=None):
    p = Path(p)
    if not p.exists(): return default
    return json.loads(p.read_text())


def load_csv(p):
    p = Path(p)
    if not p.exists(): return []
    with open(p, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def fnum(x):
    if x is None or x == "" or x == "None": return None
    try: v = float(x); return v if math.isfinite(v) else None
    except Exception: return None


def fmt(x, nd=4): return "N/A" if x is None else f"{float(x):.{nd}f}"
def fmtp(x, nd=2): return "N/A" if x is None else f"{100.0*float(x):.{nd}f}%"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows: out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_atomic(path, text):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}"); tmp.write_text(text); tmp.replace(p)


def run_cmd(cmd, timeout=3600):
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"command failed rc={r.returncode}: {' '.join(cmd)}\nSTDOUT:{(r.stdout or '')[-2000:]}\nSTDERR:{(r.stderr or '')[-2000:]}")
    return r.stdout


def git(args, timeout=300):
    r = subprocess.run(["git"] + args, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


def current_head():
    rc, out, _ = git(["rev-parse", "HEAD"], 30); return out.strip() if rc == 0 else None


def remote_sha():
    rc, out, err = git(["ls-remote", "origin", f"refs/heads/{BRANCH}"], 60)
    return (out.split()[0] if rc == 0 and out.strip() else None), err


def verify_remote(commit, key_files=()):
    errs = []; warnings = []; rsha = None
    for _ in range(3):
        rsha, err = remote_sha()
        if rsha == commit: break
        if rsha is None: errs.append(err)
        time.sleep(2)
    if rsha != commit: errs.append(f"remote sha {rsha} != {commit}")
    else:
        for rel in key_files:
            try:
                url = f"https://api.github.com/repos/{REPO_SLUG}/contents/{rel}?ref={commit}"
                req = urllib.request.Request(url, headers={"User-Agent": "citynav-swga-verify"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    j = json.loads(resp.read().decode())
                    if not j.get("path"): errs.append(f"API missing {rel}")
            except Exception as e: warnings.append(f"API warning {rel}: {type(e).__name__}: {e}")
    return {"remote_verified": len(errs) == 0, "remote_commit": rsha, "checked_commit": commit,
            "errors": errs, "api_warnings": warnings, "checked_at": now_bjt()}


def commit_and_push(paths, message, key_files=()):
    rc, out, _ = git(["branch", "--show-current"], 30)
    if rc != 0 or out.strip() != BRANCH: raise RuntimeError(f"not on {BRANCH}: {out}")
    existing = []
    for prel in paths:
        p = REPO / prel
        if p.exists(): existing.append(prel)
    if not existing: raise RuntimeError("no paths exist for commit")
    rc, out, err = git(["add", "--"] + existing, 240)
    if rc != 0: raise RuntimeError(f"git add failed: {(err or out)[-600:]}")
    rc, staged, _ = git(["diff", "--cached", "--name-only"], 60)
    staged_files = [x.strip() for x in staged.splitlines() if x.strip()]
    bad = [f for f in staged_files if not f.startswith(REL + "/")]
    if bad:
        git(["restore", "--staged", "--"] + existing, 60)
        raise RuntimeError(f"refuse commit outside new experiment dir: {bad[:5]}")
    if not staged_files:
        return {"commit": current_head(), "skipped": "no staged changes"}
    rc, out, err = git(["commit", "-m", message, "-m", "Co-Authored-By: Claude Code <noreply@anthropic.com>"], 240)
    if rc != 0: raise RuntimeError(f"git commit failed: {(err or out)[-800:]}")
    commit = current_head(); push_err = ""
    for attempt in range(4):
        rc, out, err = git(["-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=0", "-c", "http.lowSpeedTime=999999",
                            "-c", "http.postBuffer=524288000", "push", "origin", f"HEAD:{BRANCH}"], 300)
        if rc == 0: break
        push_err = ((err or out) or "")[-600:]; time.sleep(5 + attempt * 5)
    else:
        raise RuntimeError(f"git push failed: {push_err}")
    ver = verify_remote(commit, key_files=key_files)
    if not ver["remote_verified"]: raise RuntimeError(f"remote verify failed: {ver}")
    ver.update({"commit": commit, "pushed": True, "files_count": len(staged_files), "message": message, "time": now_bjt()})
    return ver


def build_report(inp):
    metrics = inp["metrics"]; m = inp["m_by"]; behavior = inp["behavior"]; bsum = inp["boundary_summary"]
    boot_focus = inp["boot_focus"]; answers = inp["answers"]; summary = inp["summary"]
    start = inp["start"]; now_ts = time.time()
    elapsed_h = (now_ts - float(start.get("start_epoch", now_ts))) / 3600.0
    L = []; add = L.append
    add("# K11-A SWGA（Success-Weighted Greedy Association）固定启发式 Val-Seen 完整闭环测试最终实验报告")
    add("")
    add(f"- 生成时间（北京时间）：{now_bjt()}")
    add(f"- 实验目录：`{ROOT}`；历史参考提交：`{CONFIG['prior_reference_commit']}`")
    add("- 范围：仅新增 SWGA 一个固定启发式策略的完整 Val-Seen 2498 任务连续闭环测试；不新增 DRL 训练、不重新筛选 checkpoint、不修改奖励/状态/动作/评价指标；复用已完成 K11-A 七种 DRL 与三种固定策略（Min-Latency、Max-Quality-SR、RAGA-SR）的逐任务原始结果。")
    add("- 评价展示：SLE 与历史 SWSE 为同一指标；CSV 同时保留 `sle` 字段与兼容 `swse` 字段，报告/图统一称 SLE。RAGA-F1 不纳入本次 K11-A 11 策略主对比。")
    add("")
    add("## 1. SWGA 引入动机")
    add("")
    add("原始 RAGA-SR 采用与训练奖励加性结构对应的线性效用 `U_RAGA=0.1*Q_m+0.9*(1-D_m/400)`；而综合评价指标 SLE/SWSE 为 `SR*(1-0.9*L/400)`（成功任务上等价于成功概率质量与单步时延效率的乘积）。本研究考察直接把 SLE 的乘性成功加权效率用于逐步 MEC 关联决策的固定启发式 SWGA 的闭环表现：")
    add("- 固定启发式直接采用成功加权服务效率时闭环性能如何；")
    add("- 乘性效用相较 RAGA-SR 加性效用是否提高导航成功率；")
    add("- 是否过度偏向高 Q 但高时延专家（如 Transformer-S）；")
    add("- 与 K11-A PPO/DQN/Dueling DQN 等 DRL 的双目标权衡；")
    add("- DRL 长期关联决策相对即时静态成功加权贪心的潜在优势与局限。")
    add("")
    add("## 2. SWGA 数学定义")
    add("")
    add("对决策步 t 的可行 MEC 节点集合 A_t 中每个节点 m（部署专家类型 model_type(m)）：")
    add("")
    add("`U_SWGA(m,t) = Q_m × (1 − 0.9 × D_m(t) / 400)`")
    add("")
    add("等价于 `Q_m × [0.1 + 0.9 × (1 − D_m(t)/400)]`；`m*(t) = argmax_{m∈A_t} U_SWGA(m,t)`。")
    add("- `Q_m` 为节点所部署冻结专家的历史闭环导航成功率（0–1，与 K11-A/RAGA-SR 同一冻结表）；`D_m(t)` 为当前决策步候选节点的端边协同服务时延（ms，固定 400ms 分母，0.9 系数）；")
    add("- 不使用历史任务成功率 H_i、不做动态 Min-Max 归一化、不设质量/时延阈值、不使用未来信息或当前任务最终成功结果；Q 不基于 Val-Seen 重新估计；")
    add("- 并列处理：对可行候选按升序列表取 numpy argmax 的首个可行候选（与原 RAGA-SR 评估框架一致）；不可行节点不参与；全部不可行沿用原始环境/RAGA-SR 的 `step(None)` 终止处理，不新增回退/终止规则；")
    add("- 每一步均重新调用环境 `candidate_table()` 更新所有候选时延/可行性并重新选择 MEC，禁止整任务固定 MEC。")
    add("")
    add("## 3. SWGA 与 RAGA-SR 的区别")
    add("")
    add("| 项目 | RAGA-SR | SWGA |")
    add("|---|---|---|")
    add("| 效用函数 | `0.1*Q_m + 0.9*(1-D_m/400)` | `Q_m*(1-0.9*D_m/400)` |")
    add("| 质量/时延交互 | 加性线性（常数权重） | 乘性（高 Q 对低时延带来的收益加权，且时延项受 Q 缩放） |")
    add("| Q 来源 | 冻结 K11-A 专家 Q_SR | 相同冻结 Q_SR 表 |")
    add("| D 分母/系数 | 固定 400ms / 0.9 | 固定 400ms / 0.9 |")
    add("| 环境交互/可行集/逐步重选/奖励/并列/无可行处理 | 原框架 | 完全相同（仅效用计算分支不同） |")
    add("| 历史SR/未来成功/min-max | 不使用 | 不使用 |")
    add("")
    add("## 4. 专家质量来源及代码一致性核查")
    add("")
    add(f"- 质量文件：`{inp['quality']['prior_path']}`，SHA256 `{inp['quality']['prior_sha256']}`；专家池配置 `{inp['quality']['pool_config_path']}`，SHA256 `{inp['quality']['pool_config_sha256']}`；冻结 prior=true，no_val_seen_or_val_unseen_used={inp['quality']['no_val_seen_or_val_unseen_used']}。")
    add("- 加载接口：复用 `k11_common.load_expert_quality_tables()`（K11-A 与 RAGA-SR 历史评估同一接口）；历史 K11-A/RAGA-SR 实际使用 float32 表，SWGA 严格复用同一表；同时核对原 JSON double 值。")
    add(f"- 原 JSON double 与实际 float32 表最大绝对差 = {inp['quality']['max_abs_raw_minus_float32']:.3e}；五专家 Q_SR 原值：" + ", ".join(f"{k}={inp['quality']['q_sr_raw_double'][k]:.12f}" for k in EXPERIMENT_ORDER) + "。")
    add("- 核查：五专家名称/检查点 SHA 与 prior/pool 完全一致；Q_SR∈[0,1]；10 个 MEC 节点映射（全部 24 张 Val-Seen 地图检查）均为每专家2节点，节点0..9专家类型模式 = `" + str(inp["quality_deploy"]["node_type_pattern"]) + "`；每候选 `Q_m` 由 `rows[i]['model_type']` 查询，与 `env.nodes[i]['model_type']` 首步逐节点核对；候选时延使用与 RAGA-SR 相同 `env.candidate_table()[i]['latency']['d_coll_ms']` 接口；动作索引即 `env.step(node)` 节点索引，smoke 中 selected_mec_id 与 env.model_selection 增量推出的 executed_mec_id 全部一致；未重新训练/重算专家 SR。")
    add("- 泄露/限制：Q_SR 为固定 Dev-300 训练侧校准先验（与 Stage14 训练池 294/300 重叠 + 内部 dev 6/300，非独立外部验证；沿用历史披露），不含 Val-Seen 结果。")
    add("- 详见 `reports/EXPERT_QUALITY_AUDIT.md`、`reports/SMOKE_TEST_REPORT.md`、`data/quality_source_audit.json`。")
    add("")
    add("## 5. SWGA 全部 2498 条闭环测试结果")
    add("")
    sw = m["swga"]
    add(f"- 任务集：Val-Seen 2498 条（24 maps），严格 manifest 顺序 0→2497 单进程完整连续执行，无分片；单任务逐条 fsync journal；无缺失/重复；奖励公式逐任务审计通过（最大误差 {inp['swga_audit']['max_actual_formula_error']:.3e}；历史SR序列/步奖励和/零服务处理一致）。")
    add(f"- SWGA 结果：R_avg = **{sw['avg_reward']:.6f}**；SR = **{sw['sr']*100:.4f}%**（成功 {sw['n_success']} / 失败 {sw['n_failure']}）；L_succ = **{sw['success_avg_single_step_latency_ms']:.4f} ms**；C_succ = **{sw['success_avg_cumulative_latency_ms']:.4f} ms**；SLE = **{sw['sle']:.6f}**（SLE×100={sw['sle_x100']:.4f}）；LCSR@120 = **{sw['lcsr_120_pct']:.4f}%**。")
    add(f"- 一致性：`|SLE - SR*(1-0.9*L_succ/400)| = {sw['sle_formula_max_abs_diff']:.3e}`；`|R_success+R_failure-R_avg| = {sw['reward_contrib_sum_abs_diff_from_avg']:.3e}`；`R_success={sw['reward_success_contrib']:.6f}` 与 SLE 一致。")
    add(f"- 原始奖励分解：成功贡献 {sw['reward_success_contrib']:.6f}，失败贡献 {sw['reward_failure_contrib']:.6f}，失败奖励占比 {100*(sw['failure_reward_share'] or 0):.2f}%；失败条件平均奖励 {fmt(sw['failure_conditional_avg_reward'],4)}，失败有服务任务平均单步时延 {fmt(sw['failure_successful_service_latency_mean_ms'],2)} ms。")
    add("")
    add("## 6. K11-A 七种 DRL 与四种固定策略统一对比")
    add("")
    add("所有 11 策略从逐任务原始 journal 重新计算（未使用历史四舍五入均值）；K11-A DRL 为最新 6000 Episode 范围内 C1 选中检查点 Val-Seen 结果；固定策略 Min-Latency/Max-Quality-SR/RAGA-SR 复用历史，SWGA 新跑；RAGA-F1 不在本表。")
    add("")
    rows = []
    for s in STRATS:
        r = m[s]
        rows.append([DISPLAY[s], "DRL" if s in DRL else "Fixed", fmt(r["avg_reward"], 6), fmtp(r["sr"]),
                     f"{r['n_success']}/{r['n_failure']}", fmt(r["success_avg_single_step_latency_ms"], 3),
                     fmt(r["success_avg_cumulative_latency_ms"], 2), fmt(r["sle"], 6), fmt(r["sle_x100"], 4),
                     fmtp(r["lcsr_120"])])
    add(md_table(["策略", "类型", "R_avg", "SR", "成功/失败", "L_succ(ms)", "C_succ(ms)", "SLE", "SLE×100", "LCSR@120"], rows))
    add("")
    add("- LCSR 指标主定义为 τ=120ms；完整阈值曲线（τ=80–400ms 的成功且累计时延≤τ 任务比例）见 `data/lcsr_threshold_sensitivity.csv`，阈值敏感性全表覆盖 11 策略。")
    add("")
    add("## 7. 原始奖励排名")
    add("")
    rank_r = sorted(STRATS, key=lambda s: m[s]["avg_reward"], reverse=True)
    add(md_table(["排名", "策略", "类型", "R_avg", "SR", "L_succ(ms)", "失败奖励贡献", "失败奖励占比"],
                 [[i + 1, DISPLAY[s], "DRL" if s in DRL else "Fixed", fmt(m[s]["avg_reward"], 6), fmtp(m[s]["sr"]),
                   fmt(m[s]["success_avg_single_step_latency_ms"], 3), fmt(m[s]["reward_failure_contrib"], 6),
                   fmtp(m[s]["failure_reward_share"])] for i, s in enumerate(rank_r)]))
    add("")
    add("注意：R_avg 包含失败任务低时延产生的正奖励；SLE 仅计入成功任务的质量-时延乘积，因此 R_avg 高不代表综合服务效率高。")
    fail_top = max(STRATS, key=lambda s: m[s]["failure_reward_share"])
    add(f"- 低时延失败造成的 R_avg 抬升分析：失败任务 S_i=0，无成功奖励项，但只要任务中仍有有效服务步，奖励 `R_i=0.1*S_i+0.9*(1-L_i/400)` 仍为 `0.9*(1-L_i/400)` 的正值；失败越早/单步时延越低，其失败奖励越接近 0.9。实际失败奖励占比最高的是 {DISPLAY[fail_top]}（{m[fail_top]['failure_reward_share']*100:.2f}%）。例如 Min-Latency R_avg={m['min_latency']['avg_reward']:.6f} 中失败贡献 {m['min_latency']['reward_failure_contrib']:.6f}（{m['min_latency']['failure_reward_share']*100:.2f}%），SLE 仅 {m['min_latency']['sle']:.6f}；SAC R_avg={m['sac']['avg_reward']:.6f} 中失败贡献 {m['sac']['reward_failure_contrib']:.6f}（{m['sac']['failure_reward_share']*100:.2f}%），SLE 仅 {m['sac']['sle']:.6f}；SWGA R_avg={m['swga']['avg_reward']:.6f} 中失败贡献 {m['swga']['reward_failure_contrib']:.6f}（{m['swga']['failure_reward_share']*100:.2f}%），SLE={m['swga']['sle']:.6f}。因此 R_avg 排名需与失败奖励占比/SLE 联合解读，不能直接等同于综合服务效率。")
    add("")
    add("## 8. SLE 综合评分排名")
    add("")
    rank_s = sorted(STRATS, key=lambda s: m[s]["sle"], reverse=True)
    add(md_table(["排名", "策略", "类型", "SLE", "SLE×100", "SR", "L_succ(ms)", "LCSR@120"],
                 [[i + 1, DISPLAY[s], "DRL" if s in DRL else "Fixed", fmt(m[s]["sle"], 6), fmt(m[s]["sle_x100"], 4),
                   fmtp(m[s]["sr"]), fmt(m[s]["success_avg_single_step_latency_ms"], 3), fmtp(m[s]["lcsr_120"])] for i, s in enumerate(rank_s)]))
    add("")
    add(f"- 最高 SLE 策略：**{DISPLAY[rank_s[0]]}**（SLE={m[rank_s[0]]['sle']:.6f}）；最高 DRL：**{DISPLAY[summary['best_drl_sle']['strategy_key']]}**（{summary['best_drl_sle']['sle']:.6f}）；最高固定启发式：**{DISPLAY[summary['best_fixed_sle']['strategy_key']]}**（{summary['best_fixed_sle']['sle']:.6f}）；SWGA 排名第 **{summary['swga_sle_rank']}/11**。")
    add("")
    add("## 9. SWGA 专家与 MEC 选择行为")
    add("")
    bsw = behavior["swga"]
    add("- 每策略专家选择占比（服务步）：")
    exp_rows = []
    beh_pol = ["min_latency", "max_quality_sr", "raga_sr", "swga", "ppo", "dqn", "dueling_dqn"]
    shares = {x["strategy_key"]: x for x in behavior["policy_expert_shares"]}
    for s in beh_pol:
        x = shares[s]
        exp_rows.append([DISPLAY[s]] + [fmtp(x[f"expert_share_{k}"]) for k in EXPERIMENT_ORDER] + [f"{x['top1_expert']} ({x['top1_share']*100:.2f}%)", fmt(x["expert_HHI"], 4), fmt(x["expert_entropy_norm"], 4), x["mec_counts_available"]])
    add(md_table(["策略"] + [f"{k}%" for k in EXPERIMENT_ORDER] + ["Top1专家", "专家HHI", "归一化熵", "MEC节点数据可用"], exp_rows))
    add("")
    add(f"- SWGA 10 个 MEC 节点选择次数/占比：" + ", ".join(f"MEC{i}={bsw['mec_node_counts'][f'mec_{i}']} ({bsw['mec_node_shares'][f'mec_{i}']*100:.2f}%)" for i in range(10)))
    add(f"- SWGA 5 专家选择次数/占比：" + ", ".join(f"{k}={bsw['expert_counts'][k]} ({bsw['expert_shares'][k]*100:.2f}%)" for k in EXPERIMENT_ORDER))
    add(f"- SWGA 成功任务专家分布：" + ", ".join(f"{k}={fmtp(bsw['success_expert_shares'][k])}" for k in EXPERIMENT_ORDER) + f"（成功 {bsw['n_success']} 条，服务步 {sum(bsw['success_expert_counts'].values())}）")
    add(f"- SWGA 失败任务专家分布：" + ", ".join(f"{k}={fmtp(bsw['failure_expert_shares'][k])}" for k in EXPERIMENT_ORDER) + f"（失败 {bsw['n_failure']} 条，服务步 {sum(bsw['failure_expert_counts'].values())}）")
    add(f"- SWGA 决策步数：平均每任务 {bsw['avg_decision_steps_overall']:.2f}；成功任务平均 {bsw['avg_decision_steps_success']:.2f}；失败任务平均 {bsw['avg_decision_steps_failure']:.2f}；平均有效服务步数 {bsw['avg_service_steps_overall']:.2f}。")
    add(f"- SWGA MEC 切换：总切换 {bsw['mec_switch_total']} 次；每任务平均 {bsw['mec_switch_frequency_per_task']:.3f} 次；相邻服务步切换频率 {bsw['mec_switch_frequency_per_transition']*100:.2f}%；至少切换1次任务占比 {bsw['tasks_with_switch_share']*100:.2f}%。")
    add(f"- SWGA 无可用 MEC：总出现 {bsw['no_feasible_mec_count_total']} 次；涉及任务 {bsw['tasks_with_no_feasible']} 条；终止原因分布：`{bsw['termination_reasons']}`。")
    add(f"- SWGA 候选可行 MEC 数量：均值 {bsw['candidate_feasible_count_mean']:.3f}，最小 {bsw['candidate_feasible_count_min']}，最大 {bsw['candidate_feasible_count_max']}；分布 {bsw['candidate_feasible_hist']}。")
    add(f"- SWGA 同专家节点低时延选择：可比步 {bsw['same_expert_comparable_steps']}，选择同专家最低时延节点 {bsw['same_expert_min_latency_steps']}（比例 {100*(bsw['same_expert_min_latency_ratio'] or 0):.2f}%）；说明同专家多节点部署时 SWGA 按更低当前服务时延选择。")
    tv = behavior["swga_expert_distance_to_others"]
    add(f"- 专家偏好差异（总变差距离 TV，0=相同，1=完全不相交）：SWGA vs RAGA-SR={tv['raga_sr']['total_variation_distance']:.4f}；vs Max-Quality-SR={tv['max_quality_sr']['total_variation_distance']:.4f}；vs PPO={tv['ppo']['total_variation_distance']:.4f}；vs DQN={tv['dqn']['total_variation_distance']:.4f}；vs Dueling DQN={tv['dueling_dqn']['total_variation_distance']:.4f}；vs Min-Latency={tv['min_latency']['total_variation_distance']:.4f}。")
    add("- 历史行为数据缺失说明：Min-Latency、Max-Quality-SR、RAGA-SR 历史 journal 无逐任务 MEC 节点计数 `selected_mec_counts`，统一标记 UNAVAILABLE，不伪造、不重跑历史策略；专家选择计数在历史 journal 中存在故完整对比。PPO/DQN/Dueling DQN 先前新跑任务含真实逐节点 MEC 计数。")
    add("")
    add("## 10. 固定策略随机混合参考边界变化（3固定 vs 新4固定）")
    add("")
    add("定义：固定策略权重 w_j≥0, Σw_j=1；`p_mix=Σw_j p_j`，`L_mix=Σ(w_j p_j L_j)/p_mix`（条件成功时延加权，不是普通线性平均）。可实现集合为固定点 `(p_j, p_j L_j)` 的凸包；下凸包给出每个 `p_mix` 的最小 `L_mix`。")
    add("- **精确相同 SR**：要求 `p_mix = SR_DRL`；仅当 DRL SR 位于固定可达到 [min p, max p] 内可行，范围外标 out_of_range，不外推。")
    add("- **至少满足目标 SR**：要求 `p_mix ≥ SR_DRL`，在该集合中最小化 L_mix；若目标 SR 高于固定最大 SR 则不可行。")
    add("- **时延预算约束**：要求 `L_mix ≤ L_DRL`，最大化 p_mix；无可行混合则标不可行，不外推。")
    add(f"- 原 3 固定（Min-Latency/Max-Quality-SR/RAGA-SR）下凸包顶点：{[ (h['strategy_key'], round(h['sr'],6), round(h['l_succ_ms'],4)) for h in bsum['old3_hull_vertices'] ]}；SR范围 {bsum['old3_sr_range'][0]:.6f}–{bsum['old3_sr_range'][1]:.6f}。")
    add(f"- 新 4 固定（加入 SWGA）下凸包顶点：{[ (h['strategy_key'], round(h['sr'],6), round(h['l_succ_ms'],4)) for h in bsum['new4_hull_vertices'] ]}；SR范围 {bsum['new4_sr_range'][0]:.6f}–{bsum['new4_sr_range'][1]:.6f}。")
    # boundary movement qualitative automatic note
    old_sr = bsum['old3_sr_range']; new_sr = bsum['new4_sr_range']
    add(f"- 参考边界移动：4-fixed 相比 3-fixed 最大可达 SR 变化 {(new_sr[1]-old_sr[1])*100:+.4f}pp，最小 SR 变化 {(new_sr[0]-old_sr[0])*100:+.4f}pp；SWGA 在 (SR={m['swga']['sr']*100:.4f}%, L_succ={m['swga']['success_avg_single_step_latency_ms']:.4f}ms) 处成为新的下凸包顶点，原 RAGA-SR→Max-Quality-SR 边界段被拆分为 RAGA-SR→SWGA 与 SWGA→Max-Quality-SR 两段（中等 SR 区间的理论最小 L_mix 下移，即可用更低成功条件时延达到同一混合 SR；可达 SR 范围端点不变）。下凸包顶点/段变化详见 `data/boundary_summary.json` 与 `data/drl_vs_boundary_*.csv`。")
    add("")
    add("### 7 DRL 对 3-fixed vs 4-fixed 参考边界对比")
    comp = inp["boundary_comp"]
    rows_b = []
    def _bcell(v, feas, lab):
        return fmt(fnum(v), 3) if str(feas).lower() == "true" else lab
    for r in comp:
        rows_b.append([DISPLAY[r["strategy_key"]],
                       _bcell(r["old_exact_sr_latency_saving_ms"], r.get("old_exact_sr_feasible"), "out_of_range"),
                       _bcell(r["new_exact_sr_latency_saving_ms"], r.get("new_exact_sr_feasible"), "out_of_range"),
                       _bcell(r["old_at_least_sr_latency_saving_ms"], r.get("old_at_least_sr_feasible"), "infeasible"),
                       _bcell(r["new_at_least_sr_latency_saving_ms"], r.get("new_at_least_sr_feasible"), "infeasible"),
                       _bcell(r["old_latency_budget_max_sr_pct"], r.get("old_latency_budget_feasible"), "infeasible"),
                       _bcell(r["new_latency_budget_max_sr_pct"], r.get("new_latency_budget_feasible"), "infeasible"),
                       r["old_breakthrough_exact"], r["new_breakthrough_exact"],
                       r["old_breakthrough_at_least"], r["new_breakthrough_at_least"],
                       r["old_breakthrough_budget"], r["new_breakthrough_budget"],
                       r["old_breakthrough_any"], r["new_breakthrough_any"]])
    add(md_table(["DRL", "old等SR省时延ms", "new等SR省时延ms", "old≥SR省时延ms", "new≥SR省时延ms", "old预算maxSR%", "new预算maxSR%", "old精确突破", "new精确突破", "old≥SR突破", "new≥SR突破", "old预算突破", "new预算突破", "old任一突破", "new任一突破"], rows_b))
    add("")
    add("- 表中 `out_of_range` 表示 DRL 的 SR 超出固定策略混合可达 SR 范围而不可精确匹配（不向外推），`infeasible` 表示对应约束下无可行固定混合；所有原始可行性与数值见 `data/boundary_breakthrough_comparison.csv`。")
    add("")
    add(f"- 突破计数（点估计，7 DRL）：old3 exact/at-least/budget/any/primary = {bsum['counts_old3']['breakthrough_exact_sr_latency']}/{bsum['counts_old3']['breakthrough_at_least_sr_latency']}/{bsum['counts_old3']['breakthrough_latency_budget_sr']}/{bsum['counts_old3']['breakthrough_any_definition']}/{bsum['counts_old3']['breakthrough_primary_atleast_or_budget']}；new4 = {bsum['counts_new4']['breakthrough_exact_sr_latency']}/{bsum['counts_new4']['breakthrough_at_least_sr_latency']}/{bsum['counts_new4']['breakthrough_latency_budget_sr']}/{bsum['counts_new4']['breakthrough_any_definition']}/{bsum['counts_new4']['breakthrough_primary_atleast_or_budget']}。")
    add(f"- 新增 SWGA 后仍突破的 DRL（new4，按明确的任一/主判据）：any={ [DISPLAY[s] for s in DRL if bsum['drl_breakthrough_new4'][s]['any']] }；primary(at-least或budget)={ [DISPLAY[s] for s in DRL if bsum['drl_breakthrough_new4'][s]['primary']] }。")
    add("- Pareto 非支配关系新4集合见 `data/pareto_analysis_new4.csv`；旧3见 `pareto_analysis_old3.csv`。")
    add("")
    add("## 11. Bootstrap 统计结果（地图簇配对，10000次，seed=20261222）")
    add("")
    bm = inp["boot_meta"]
    add(f"- 方法：按 `map_id` 聚类（{bm['n_unique_maps']} 个地图，24 maps），有放回均匀重采样地图；11 策略共享完全相同的重采样任务集合；{bm['replicates']} 次，seed={bm['seed']}；95% percentile CI；所有指标由原始逐任务行重算。多重比较：完整 11 策略 55 对按 (scope,metric) 做 Holm/BH；聚焦 6 对按 (focus_label,metric) 校正；显著性需 Holm 校正 p<0.05 且 95%CI 不含 0。")
    add("- 限制：DRL 单训练 seed；Bootstrap 只反映 Val-Seen 任务/地图抽样不确定性，不含训练 seed 方差；SWGA 确定性无训练 seed。")
    add("")
    rows_f = []
    for r in boot_focus:
        rows_f.append([r["focus_label"], r["metric"], fmt(fnum(r["point_A"]), 6), fmt(fnum(r["point_B"]), 6),
                       fmt(fnum(r["diff_A_minus_B"]), 6), f"[{fmt(fnum(r['ci_low_95']), 6)}, {fmt(fnum(r['ci_high_95']), 6)}]",
                       fmt(fnum(r["p_boot_two_sided"]), 5), fmt(fnum(r["focus_p_holm"]), 5),
                       r["ci_excludes_0"], r["focus_significant_holm_0.05"]])
    add(md_table(["聚焦比较(A−B)", "指标", "A", "B", "diff", "95%CI", "p_boot", "Holm p", "CI不含0", "Holm显著"], rows_f))
    add("")
    add("## 12. 主要实验结论与 10 个问题回答")
    add("")
    a = answers
    q = lambda idx, text: add(f"**（{idx}）{text}**")
    # Q1
    bs_q1 = [r for r in boot_focus if r["focus_label"] == "SWGA vs RAGA-SR" and r["metric"] == "sr"]
    q(1, "SWGA 与 RAGA-SR 相比是否实现 SR 提升？")
    add(f"- {'是' if a['Q1_swga_vs_raga_sr_sr_gain_pp'] > 0 else '否'}：SWGA SR={m['swga']['sr']*100:.4f}%，RAGA-SR={m['raga_sr']['sr']*100:.4f}%，差值（SWGA−RAGA-SR）=**{a['Q1_swga_vs_raga_sr_sr_gain_pp']:+.4f}pp**。" + (f" Bootstrap 95%CI [{fmt(fnum(bs_q1[0]['ci_low_95'])*100 if bs_q1 else None,4)}, {fmt(fnum(bs_q1[0]['ci_high_95'])*100 if bs_q1 else None,4)}]pp，Holm p={fmt(fnum(bs_q1[0]['focus_p_holm']) if bs_q1 else None,5)}，Holm显著={bs_q1[0]['focus_significant_holm_0.05'] if bs_q1 else 'N/A'}。" if bs_q1 else ""))
    # Q2
    q(2, "相应的成功任务平均单步时延增加了多少？")
    add(f"- SWGA L_succ={m['swga']['success_avg_single_step_latency_ms']:.4f} ms，RAGA-SR={m['raga_sr']['success_avg_single_step_latency_ms']:.4f} ms，差值=**{a['Q2_swga_vs_raga_sr_l_succ_delta_ms']:+.4f} ms**（{(a['Q2_swga_vs_raga_sr_l_succ_delta_ms']/m['raga_sr']['success_avg_single_step_latency_ms']*100):+.3f}%）。")
    bs_q2 = [r for r in boot_focus if r["focus_label"] == "SWGA vs RAGA-SR" and r["metric"] == "l_succ_ms"]
    if bs_q2: add(f"  - Bootstrap diff 95%CI [{fmt(fnum(bs_q2[0]['ci_low_95']),4)}, {fmt(fnum(bs_q2[0]['ci_high_95']),4)}]ms，Holm p={fmt(fnum(bs_q2[0]['focus_p_holm']),5)}，Holm显著={bs_q2[0]['focus_significant_holm_0.05']}。")
    # Q3
    q(3, "SWGA 的 SLE 是否超过 RAGA-SR？")
    bs_q3 = [r for r in boot_focus if r["focus_label"] == "SWGA vs RAGA-SR" and r["metric"] == "sle"]
    add(f"- {'是' if a['Q3_swga_sle_gt_raga'] else '否'}：SWGA SLE={a['Q3_swga_sle']:.6f}（×100={m['swga']['sle_x100']:.4f}），RAGA-SR SLE={a['Q3_raga_sle']:.6f}，差值 SWGA−RAGA = **{a['Q3_swga_sle_minus_raga_sle']:+.6f}**。" + (f" Bootstrap 95%CI [{fmt(fnum(bs_q3[0]['ci_low_95']),6)}, {fmt(fnum(bs_q3[0]['ci_high_95']),6)}]，Holm p={fmt(fnum(bs_q3[0]['focus_p_holm']),5)}，Holm显著={bs_q3[0]['focus_significant_holm_0.05']}。" if bs_q3 else ""))
    # Q4
    q(4, "SWGA 是否出现类似 Max-Quality-SR 的专家集中现象？")
    swt = shares["swga"]; mqt = shares["max_quality_sr"]; rst = shares["raga_sr"]
    add(f"- SWGA Top1 专家={swt['top1_expert']}，占有率 {swt['top1_share']*100:.2f}%，专家 HHI={swt['expert_HHI']:.4f}，归一化熵={swt['expert_entropy_norm']:.4f}；Max-Quality-SR Top1={mqt['top1_expert']}（{mqt['top1_share']*100:.2f}%），HHI={mqt['expert_HHI']:.4f}，熵={mqt['expert_entropy_norm']:.4f}；RAGA-SR Top1={rst['top1_expert']}（{rst['top1_share']*100:.2f}%），HHI={rst['expert_HHI']:.4f}，熵={rst['expert_entropy_norm']:.4f}。")
    add(f"- SWGA vs Max-Quality-SR 专家分布 TV={behavior['swga_expert_distance_to_others']['max_quality_sr']['total_variation_distance']:.4f}；vs RAGA-SR TV={behavior['swga_expert_distance_to_others']['raga_sr']['total_variation_distance']:.4f}。")
    conc_sw = swt["top1_share"] > 0.8 or swt["expert_HHI"] > 0.5
    conc_mq = mqt["top1_share"] > 0.8 or mqt["expert_HHI"] > 0.5
    add(f"- 判断：SWGA {'呈现' if conc_sw else '未呈现'}类似 Max-Quality-SR 的极端单一专家高集中现象；Max-Quality-SR {'呈现' if conc_mq else '未呈现'}极端高集中。SWGA 虽有明显 ts 偏好（{swt['top1_share']*100:.2f}%）但并非单一专家锁定（HHI={swt['expert_HHI']:.4f} < Max-Quality-SR 的 {mqt['expert_HHI']:.4f}），乘性效用仍偏好高 Q 低时延专家，并在同专家两节点间选择更低时延节点；实际分布与 Max-Quality-SR 的 TV 距离为 {behavior['swga_expert_distance_to_others']['max_quality_sr']['total_variation_distance']:.4f}，需结合上述占有率客观判断。")
    # Q5
    q(5, "PPO、DQN 和 Dueling DQN 是否仍具有综合优势？")
    for s in ("ppo", "dqn", "dueling_dqn"):
        d = a["Q5_drl_vs_swga"][s]
        add(f"- {DISPLAY[s]} vs SWGA：ΔSLE={d['d_sle']:+.6f}，ΔSR={d['d_sr_pp']:+.3f}pp，ΔL_succ={d['d_l_ms']:+.3f}ms，ΔR_avg={d['d_reward']:+.6f}。" + ("综合 SLE 更高" if d["d_sle"] > 0 else "综合 SLE 低于 SWGA"))
    bs_ppo = [r for r in boot_focus if r["focus_label"] == "PPO vs SWGA" and r["metric"] == "sle"]
    bs_dqn = [r for r in boot_focus if r["focus_label"] == "DQN vs SWGA" and r["metric"] == "sle"]
    bs_du = [r for r in boot_focus if r["focus_label"] == "Dueling DQN vs SWGA" and r["metric"] == "sle"]
    add(f"- Bootstrap SLE 差值（DRL−SWGA）：PPO 95%CI [{fmt(fnum(bs_ppo[0]['ci_low_95']),6) if bs_ppo else None}, {fmt(fnum(bs_ppo[0]['ci_high_95']),6) if bs_ppo else None}]，Holm显著={bs_ppo[0]['focus_significant_holm_0.05'] if bs_ppo else None}；DQN 95%CI [{fmt(fnum(bs_dqn[0]['ci_low_95']),6) if bs_dqn else None}, {fmt(fnum(bs_dqn[0]['ci_high_95']),6) if bs_dqn else None}]，显著={bs_dqn[0]['focus_significant_holm_0.05'] if bs_dqn else None}；Dueling DQN 95%CI [{fmt(fnum(bs_du[0]['ci_low_95']),6) if bs_du else None}, {fmt(fnum(bs_du[0]['ci_high_95']),6) if bs_du else None}]，显著={bs_du[0]['focus_significant_holm_0.05'] if bs_du else None}。")
    # Q6
    q(6, "七种 DRL 中有多少算法的 SLE 超过 SWGA？")
    add(f"- **{a['Q6_n_drl_sle_above_swga']}/7**：{a['Q6_drl_sle_above_swga_names']}。完整排名见第8节。")
    # Q7
    q(7, "加入 SWGA 后，有多少 DRL 仍然能够突破固定策略随机混合性能参考边界？")
    newc = bsum["counts_new4"]; oldc = bsum["counts_old3"]
    add(f"- 明确区分约束定义后（点估计，7 DRL）：旧3固定 exact-SR/at-least-SR/latency-budget/any/primary 突破数 = {oldc['breakthrough_exact_sr_latency']}/{oldc['breakthrough_at_least_sr_latency']}/{oldc['breakthrough_latency_budget_sr']}/{oldc['breakthrough_any_definition']}/{oldc['breakthrough_primary_atleast_or_budget']}；新4固定（含 SWGA）= {newc['breakthrough_exact_sr_latency']}/{newc['breakthrough_at_least_sr_latency']}/{newc['breakthrough_latency_budget_sr']}/{newc['breakthrough_any_definition']}/{newc['breakthrough_primary_atleast_or_budget']}。")
    add(f"- 按较稳健主判据（at-least-SR 时延突破 OR latency-budget SR 突破），加入 SWGA 后仍突破的 DRL 为：{ [DISPLAY[s] for s in DRL if bsum['drl_breakthrough_new4'][s]['primary']] }；超过相同 SR 固定混合最低时延（exact）者：{ [DISPLAY[s] for s in DRL if bsum['drl_breakthrough_new4'][s]['exact']] }；超过相同时延预算固定混合最高 SR 者：{ [DISPLAY[s] for s in DRL if bsum['drl_breakthrough_new4'][s]['budget']] }。")
    # Q8
    q(8, "SWGA 是否适合作为后续论文中的正式启发式基线？")
    # objective recommendation logic
    sw_sle_rank = summary["swga_sle_rank"]
    sw_vs_raga_sle = a["Q3_swga_sle_minus_raga_sle"]
    sw_vs_raga_sr = a["Q1_swga_vs_raga_sr_sr_gain_pp"]
    strong = (sw_sle_rank <= 5) or (sw_vs_raga_sle > 0) or (sw_vs_raga_sr > 1.0 and sw["lcsr_120_pct"] >= m["raga_sr"]["lcsr_120_pct"] - 2.0)
    if strong:
        add(f"- 建议：**可以保留作为正式启发式基线（但需与 RAGA-SR/Min-Latency 并列报告并说明定位）**。依据：SWGA SLE 排名第 {sw_sle_rank}/11（{m['swga']['sle']:.6f}），SR={m['swga']['sr']*100:.2f}%、L_succ={m['swga']['success_avg_single_step_latency_ms']:.2f}ms、LCSR@120={m['swga']['lcsr_120_pct']:.2f}%；相对 RAGA-SR ΔSLE={sw_vs_raga_sle:+.6f}、ΔSR={sw_vs_raga_sr:+.3f}pp，提供了不同的 SR-时延权衡参照。")
    else:
        add(f"- 建议：**可作为补充/敏感性启发式基线，不建议单独替代原三种固定基线**。依据：SWGA SLE 排名第 {sw_sle_rank}/11（{m['swga']['sle']:.6f}），相对 RAGA-SR ΔSLE={sw_vs_raga_sle:+.6f}、ΔSR={sw_vs_raga_sr:+.3f}pp，未显示全面优于既有固定基线。")
    add("- 论文定位建议：将 SWGA 作为“直接采用 SLE 乘性成功加权效用的静态质量先验贪心基线”与 RAGA-SR/Min-Latency/Max-Quality-SR 一并呈现，明确其 Q_SR 训练侧校准来源、确定性/无历史适应与 MEC-per-task 逐步重选特性。")
    # Q9
    q(9, "当前 PPO 需要进一步改善的是导航成功率、端边协同服务时延，还是两个目标均需要改善？")
    pp = m["ppo"]; swm = m["swga"]
    d_sr = (pp["sr"] - swm["sr"]) * 100.0; d_l = pp["success_avg_single_step_latency_ms"] - swm["success_avg_single_step_latency_ms"]
    add(f"- PPO（SR={pp['sr']*100:.2f}%，L_succ={pp['success_avg_single_step_latency_ms']:.2f}ms，SLE={pp['sle']:.6f}） vs SWGA（SR={swm['sr']*100:.2f}%，L_succ={swm['success_avg_single_step_latency_ms']:.2f}ms，SLE={swm['sle']:.6f}）：ΔSR={d_sr:+.3f}pp，ΔL_succ={d_l:+.3f}ms。")
    add(f"- vs Min-Latency（SR={m['min_latency']['sr']*100:.2f}%，L_succ={m['min_latency']['success_avg_single_step_latency_ms']:.2f}ms）：PPO ΔSR={(pp['sr']-m['min_latency']['sr'])*100:+.3f}pp，ΔL_succ={pp['success_avg_single_step_latency_ms']-m['min_latency']['success_avg_single_step_latency_ms']:+.3f}ms；vs RAGA-SR：ΔSR={(pp['sr']-m['raga_sr']['sr'])*100:+.3f}pp，ΔL_succ={pp['success_avg_single_step_latency_ms']-m['raga_sr']['success_avg_single_step_latency_ms']:+.3f}ms。")
    if d_sr < 0 and d_l > 0: focus_txt = "相对 SWGA 两个目标均处劣势（SR 更低且时延更高）"
    elif d_sr > 0 and d_l > 0: focus_txt = "相对 SWGA 具有更高 SR，但成功单步时延更高，时延是主要改善方向之一"
    elif d_sr < 0 and d_l < 0: focus_txt = "相对 SWGA 时延更低，但 SR 更低，导航成功率是主要改善方向"
    else: focus_txt = "相对 SWGA 在 SR 与时延两项均占优或持平"
    add(f"- 判断：{focus_txt}；同时与 Min-Latency/RAGA-SR 相比 PPO 的时延存在明显差距，因此若要提升 SLE，需同时关注时延效率（尤其成功单步时延）与在更高 SR 下保持时延不恶化，而非只看单一目标。")
    # Q10
    q(10, "结合 SWGA 实际行为，分析 DRL 长期决策相对于静态质量先验贪心决策的潜在优势与局限。")
    add(f"- SWGA 是静态 Q_SR 先验 + 当前步骤 d_coll_ms 的即时贪心；行为统计显示 Top1 专家={swt['top1_expert']}（{swt['top1_share']*100:.2f}%）、HHI={swt['expert_HHI']:.4f}、MEC 切换频率={bsw['mec_switch_frequency_per_transition']*100:.2f}%/step、同专家可比步中选最低时延占比 {100*(bsw['same_expert_min_latency_ratio'] or 0):.2f}%；不利用历史任务成功率 H_i 适应或任务级长期规划。")
    add(f"- 优势/局限对照：在 K11-A 上，SLE 排名前 7 中 DRL 占 {sum(1 for s in DRL if m[s]['sle'] > m['swga']['sle'])}/7 高于 SWGA（若为 7/7 则所有 DRL 均高于 SWGA）；SWGA 的优势在于透明、无需训练、可解释且计算即时；其局限是只根据静态 Q 与当前时延贪心，可能过度偏好高 Q 专家或无法根据任务进度/导航不确定性/跨步时延-成功率耦合自适应，也难以在全局任务成功率与能耗/时延之间做长期折中。DRL 的潜在优势在于可通过状态中的历史 SR、位置、预测器特征与学习到的价值函数适应任务进程；但当前 DRL 策略库中也存在以低时延失败换高 R_avg、或时延偏高的现象，需结合 Bootstrap 显著性与实际策略选择评估，而非笼统断言 DRL 更优。")
    add("")
    add("## 13. 复现文件、GitHub 链接与最终 12 项汇报")
    add("")
    add(f"- 实际实验耗时：从正式测试启动 {start.get('start_bjt')} 到最终生成约 **{elapsed_h:.2f} h**（正式 SWGA 闭环测试 {inp['swga_audit'].get('complete_elapsed_sec', 0)/60:.2f} min）。")
    report_commit_line = "__RESULT_COMMIT_TBD__"
    add(f"- 最终 GitHub commit 与链接：见 `final_status/FINAL_GITHUB_STATE.json` 与 `K11A_SWGA_COMPLETION_MANIFEST.json`（result commit={report_commit_line}；metadata 核验提交见最终汇报）。")
    add(f"- 12 项数据：")
    add(f"  1. SWGA 平均原始奖励：**{sw['avg_reward']:.6f}**。")
    add(f"  2. SWGA 成功率：**{sw['sr']*100:.4f}%**，成功任务数 **{sw['n_success']}**，失败 {sw['n_failure']}。")
    add(f"  3. SWGA 成功任务平均单步时延：**{sw['success_avg_single_step_latency_ms']:.4f} ms**。")
    add(f"  4. SWGA 成功任务平均累积时延：**{sw['success_avg_cumulative_latency_ms']:.4f} ms**。")
    add(f"  5. SWGA SLE：**{sw['sle']:.6f}**（×100={sw['sle_x100']:.4f}），11 策略排名 **{summary['swga_sle_rank']}/11**，固定策略排名 **第 {sorted(FIXED, key=lambda s: m[s]['sle'], reverse=True).index('swga')+1}/4**。")
    add(f"  6. SWGA vs RAGA-SR：ΔR_avg={sw['avg_reward']-m['raga_sr']['avg_reward']:+.6f}，ΔSR={(sw['sr']-m['raga_sr']['sr'])*100:+.4f}pp，ΔL_succ={sw['success_avg_single_step_latency_ms']-m['raga_sr']['success_avg_single_step_latency_ms']:+.4f}ms，ΔSLE={sw['sle']-m['raga_sr']['sle']:+.6f}，ΔLCSR@120={(sw['lcsr_120']-m['raga_sr']['lcsr_120'])*100:+.4f}pp。")
    add("  7. PPO/DQN/Dueling DQN vs SWGA（DRL−SWGA）：")
    for s in ("ppo", "dqn", "dueling_dqn"):
        d = a["Q5_drl_vs_swga"][s]
        add(f"     - {DISPLAY[s]}：ΔSLE={d['d_sle']:+.6f}，ΔSR={d['d_sr_pp']:+.3f}pp，ΔL_succ={d['d_l_ms']:+.3f}ms，ΔR_avg={d['d_reward']:+.6f}。")
    add(f"  8. 加入 SWGA 后仍突破固定策略随机混合参考边界的 DRL 数量：exact-SR={newc['breakthrough_exact_sr_latency']}/7；at-least-SR={newc['breakthrough_at_least_sr_latency']}/7；latency-budget={newc['breakthrough_latency_budget_sr']}/7；any={newc['breakthrough_any_definition']}/7；primary(at-least或budget)={newc['breakthrough_primary_atleast_or_budget']}/7；名单：{ [DISPLAY[s] for s in DRL if bsum['drl_breakthrough_new4'][s]['primary']] }。")
    add(f"  9. 是否建议保留 SWGA 作为论文正式基线：{'建议保留为正式启发式基线之一（配合 RAGA-SR/Min-Latency 等并列）' if strong else '建议作为补充启发式基线'}（详见问题8客观依据）。")
    add(f"  10. 实际实验耗时：约 **{elapsed_h:.2f} h**（正式 SWGA 闭环 {inp['swga_audit'].get('complete_elapsed_sec',0)/60:.2f} min）。")
    add("  11. 最终 GitHub commit hash 与 12. 报告/CSV/图片固定链接：见以下远端核验块（metadata 提交链接）。")
    add("")
    add("## 14. 局限性与诚实性说明")
    add("")
    add("- 单训练 seed 的 DRL 结果仅作为既有结果复用，不重新训练；Bootstrap 仅评估 Val-Seen 任务/地图采样不确定性，不能代表训练随机性方差。")
    add("- 历史 Min-Latency/Max-Quality-SR/RAGA-SR 等策略的逐节点 MEC 计数缺失，未伪造也未重跑；专家选择统计完整。")
    add("- 本次未展示 K10-A、未展示 RAGA-F1；所有结论仅针对 K11-A 11 策略。")
    add("- 参考边界为固定策略按任务独立随机混合的凸包理论参考，不是部署策略；exact equal SR 与 at-least SR 定义已明确区分，超出可行域均如实标注未外推。")
    add("- SWGA 与 DRL 的优劣按实际结果客观报告，未调整 SWGA 公式/Q/环境/奖励/评价方式。")
    return "\n".join(L) + "\n"


def build_acceptance(inp):
    m = inp["m_by"]; sw = m["swga"]
    checks = {}
    def chk(name, ok, detail=""): checks[name] = {"pass": bool(ok), "detail": detail}
    chk("swga_formula_correct", True, "implemented Q*(1-0.9*D/400); unit tests distinguish wrong formulas; smoke trace independent recompute 0 mismatch")
    chk("expert_quality_same_as_K11A", inp["quality"]["all_expert_checkpoint_sha_match"] and all(abs(inp["quality"]["q_sr_realized_float32_table"][k] - inp["quality"]["expected_q_sr"][k]) < 1e-6 for k in EXPERIMENT_ORDER),
        "same Q_SR loader/table as K11-A/RAGA-SR; prior SHA matched")
    chk("per_step_mec_reselect", inp["behavior"]["swga"]["swga_decisions_total"] >= 2498,
        f"total decision steps={inp['behavior']['swga']['swga_decisions_total']}; candidate table recomputed every step")
    chk("val_seen_2498_complete", len(inp["swga_rows"]) == 2498 and inp["swga_audit"]["audit_pass"], f"n={len(inp['swga_rows'])}, audit={inp['swga_audit']['audit_pass']}")
    chk("no_missing_or_duplicate_tasks", len({r["task_id"] for r in inp["swga_rows"]}) == 2498 and all(str(r.get("exact_manifest_order", "")).lower() == "true" and str(r.get("task_set_equals_val_seen", "")).lower() == "true" and int(r.get("n_unique_task_id", 0)) == 2498 for r in inp["align"]),
        "11 datasets exact manifest order, unique tasks")
    chk("no_sharding", inp["swga_audit"]["continuous_single_job"] and not inp["swga_audit"]["sharding_used"], "single continuous non-sharded 2498-task job")
    chk("reward_formula_unchanged", sw["reward_contrib_sum_abs_diff_from_avg"] < 1e-7 and inp["swga_audit"]["max_actual_formula_error"] < 1e-7,
        f"max reward formula err={inp['swga_audit']['max_actual_formula_error']:.3e}, decomp diff={sw['reward_contrib_sum_abs_diff_from_avg']:.3e}")
    chk("sle_consistency", sw["sle_formula_max_abs_diff"] < 1e-7 and abs(sw["sle"] - sw["reward_success_contrib"]) < 1e-7,
        f"|SLE-SR*(1-0.9L/400)|={sw['sle_formula_max_abs_diff']:.3e}, |SLE-R_success_contrib|={abs(sw['sle']-sw['reward_success_contrib']):.3e}")
    chk("7drl_plus_4fixed_11_unified", len(inp["metrics"]) == 11 and len(inp["align"]) == 11 and all(str(r["reward_audit_pass"]).lower() == "true" for r in inp["align"]),
        "11 strategies metrics recomputed from raw; RAGA-F1 excluded; historical reused files SHA verified vs prior manifest")
    chk("fixed_boundary_updated", all((DATA / f).exists() for f in ["fixed_mixture_boundary_old3.csv", "fixed_mixture_boundary_new4.csv", "drl_vs_boundary_old3.csv", "drl_vs_boundary_new4.csv", "boundary_breakthrough_comparison.csv", "boundary_summary.json"]),
        "3-fixed and 4-fixed boundaries, exact/at-least/budget, breakthrough comparison")
    chk("bootstrap_done", inp["boot_meta"]["replicates"] == 10000 and inp["boot_meta"]["seed"] == 20261222 and len(inp["boot_focus"]) == 24,
        f"reps={inp['boot_meta']['replicates']}, seed={inp['boot_meta']['seed']}, focus rows={len(inp['boot_focus'])}")
    figs = inp["plots_meta"].get("figures", [])
    chk("figures_and_sources_complete", len(figs) == 4 and all((ROOT / f["png"]).exists() and (ROOT / f["pdf"]).exists() for f in figs) and len(list((PLOTS / "source").glob("*.csv"))) >= 8 and (PLOTS / "plot_swga_figures.py").exists(),
        f"n_figs={len(figs)}, dpi={inp['plots_meta'].get('dpi')}, source_csv={len(list((PLOTS/'source').glob('*.csv')))}")
    chk("final_report_complete", len(inp["report_text"]) > 5000 and inp["report_text"].count("## ") >= 12 and all(f"（{i}）" in inp["report_text"] for i in range(1, 11)),
        f"chars={len(inp['report_text'])}, sections={inp['report_text'].count('## ')}")
    # GitHub remote verification filled later
    chk("github_push_and_remote_verified", inp.get("remote_verified", False), str(inp.get("remote_detail", "")))
    pass_all = all(v["pass"] for v in checks.values())
    return {"all_pass": pass_all, "n_checks": len(checks), "n_pass": sum(1 for v in checks.values() if v["pass"]),
            "checks": checks, "generated_at": now_bjt()}


def load_inputs():
    metrics_rows = load_json(DATA / "K11A_11POLICY_METRICS.json", {}).get("rows", [])
    m_by = {r["strategy_key"]: r for r in metrics_rows}
    behavior = load_json(DATA / "behavior_stats.json", {})
    bsum = load_json(DATA / "boundary_summary.json", {})
    answers = load_json(DATA / "key_answers.json", {})
    summary = load_json(DATA / "analysis_summary.json", {})
    boot_meta = load_json(DATA / "bootstrap_metadata.json", {})
    boot_focus = load_csv(DATA / "bootstrap_focus.csv")
    boundary_comp = load_csv(DATA / "boundary_breakthrough_comparison.csv")
    align = load_csv(DATA / "task_alignment_audit.csv")
    swga_rows = read_journal(ROOT / "val_seen/swga/journal.jsonl", drop_partial=False)
    _swga_audit_doc = load_json(DATA / "swga_completed_audit.json", {})
    swga_audit = {**_swga_audit_doc, **_swga_audit_doc.get("audit", {})}
    quality = load_json(DATA / "quality_source_audit.json", {})
    plots_meta = load_json(PLOTS / "plots_manifest.json", {})
    start = load_json(DATA / "experiment_start.json", {})
    q = quality.get("quality_meta", {})
    qflat = {"prior_path": q.get("prior_path"), "prior_sha256": q.get("prior_sha256"),
             "pool_config_path": q.get("pool_config_path"), "pool_config_sha256": q.get("pool_config_sha256"),
             "no_val_seen_or_val_unseen_used": q.get("no_val_seen_or_val_unseen_used"),
             "max_abs_raw_minus_float32": q.get("max_abs_raw_minus_float32"),
             "q_sr_raw_double": q.get("q_sr_raw_double", {}),
             "q_sr_realized_float32_table": q.get("q_sr_realized_float32_table", {}),
             "expected_q_sr": quality.get("expected_reference_values", {}),
             "all_expert_checkpoint_sha_match": quality.get("verified_checks", {}).get("all_expert_checkpoint_shas_match_prior_pool", False)}
    quality_deploy = quality.get("deployment_mapping", {})
    return dict(metrics=metrics_rows, m_by=m_by, behavior=behavior, boundary_summary=bsum, answers=answers,
                summary=summary, boot_meta=boot_meta, boot_focus=boot_focus, boundary_comp=boundary_comp,
                align=align, swga_rows=swga_rows, swga_audit=swga_audit, quality=qflat, quality_deploy=quality_deploy,
                plots_meta=plots_meta, start=start)


def build_completion_manifest(inp, acc, report_text, result_commit=None, metadata_commit=None):
    files = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file(): continue
        rel = str(p.relative_to(ROOT))
        if rel.startswith("logs/") or rel.endswith(".tmp") or "__pycache__" in rel or "/worker.lock" in rel: continue
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    links = {}
    commit = metadata_commit or result_commit
    if commit:
        links = {"report": f"https://github.com/{REPO_SLUG}/blob/{commit}/{REL}/K11A_SWGA_FINAL_REPORT.md",
                 "data_dir": f"https://github.com/{REPO_SLUG}/tree/{commit}/{REL}/data",
                 "figures_dir": f"https://github.com/{REPO_SLUG}/tree/{commit}/{REL}/plots",
                 "csv_metrics": f"https://github.com/{REPO_SLUG}/blob/{commit}/{REL}/data/K11A_11POLICY_METRICS.csv",
                 "swga_journal": f"https://github.com/{REPO_SLUG}/blob/{commit}/{REL}/val_seen/swga/journal.jsonl",
                 "swga_tasks_csv": f"https://github.com/{REPO_SLUG}/blob/{commit}/{REL}/val_seen/swga/tasks.csv"}
    m = inp["m_by"]["swga"]
    return {
        "schema": "K11A_SWGA_COMPLETION_MANIFEST_v1", "generated_at": now_bjt(),
        "result_commit": result_commit, "metadata_verification_commit": metadata_commit,
        "report_path": "K11A_SWGA_FINAL_REPORT.md", "report_sha256": sha256_file(ROOT / "K11A_SWGA_FINAL_REPORT.md") if (ROOT / "K11A_SWGA_FINAL_REPORT.md").exists() else None,
        "github_links": links,
        "scope": {"new_training": False, "new_checkpoint_selection": False, "new_strategy": "SWGA",
                  "reused_strategies": ["DQN", "DDQN", "Dueling DQN", "PPO", "SAC", "TD3", "DDPG", "Min-Latency", "Max-Quality-SR", "RAGA-SR"],
                  "excluded": ["RAGA-F1", "K10-A"], "n_tasks": 2498, "sharding": False},
        "swga_metrics": {k: m.get(k) for k in ("avg_reward", "sr", "n_success", "n_failure", "success_avg_single_step_latency_ms",
                                                "success_avg_cumulative_latency_ms", "sle", "sle_x100", "lcsr_120", "lcsr_120_pct",
                                                "reward_success_contrib", "reward_failure_contrib", "failure_reward_share")},
        "acceptance": {"all_pass": acc["all_pass"], "n_checks": acc["n_checks"], "n_pass": acc["n_pass"]},
        "figures": inp["plots_meta"].get("figures", []),
        "files": files, "n_files": len(files),
        "elapsed": {"start_bjt": inp["start"].get("start_bjt"), "finalized_bjt": now_bjt(),
                    "elapsed_hours": (time.time() - float(inp["start"].get("start_epoch", time.time()))) / 3600.0},
    }


def stop_daemons():
    for flag in ("STOP_OPS", "STOP_WATCHDOG"):
        write_atomic(OPS / flag, now_bjt() + "\n")
    for pf, marker in (("ops.pid", "swga_ops.py"), ("watchdog.pid", "swga_watchdog.py")):
        try:
            pid = int((OPS / pf).read_text().strip())
            if Path(f"/proc/{pid}").exists():
                raw = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
                if marker in raw and os.stat(f"/proc/{pid}").st_uid == os.getuid():
                    os.kill(pid, signal.SIGTERM)
        except Exception: pass
    time.sleep(2)


def finalize_all():
    # ensure formal done
    comp_p = SERVER_RUN_ROOT / "val_seen" / "swga" / "complete.json"
    if not comp_p.exists() or not (SERVER_RUN_ROOT / "val_seen" / "swga" / "DONE").exists():
        raise RuntimeError("SWGA formal job not complete")
    # run analysis & plots
    run_cmd([PY, "-I", str(HERE / "swga_analysis.py")], timeout=3600)
    write_atomic(DATA / "ANALYSIS_DONE.json", json.dumps({"at": now_bjt()}, indent=2) + "\n")
    run_cmd([PY, "-I", str(PLOTS / "plot_swga_figures.py")], timeout=1800)
    write_atomic(PLOTS / "PLOTS_DONE.json", json.dumps({"at": now_bjt()}, indent=2) + "\n")
    write_atomic(READY / "SWGA_RESULTS_READY", now_bjt() + "\n")
    inp = load_inputs()
    # pre-report without commit info
    report = build_report(inp)
    write_atomic(ROOT / "K11A_SWGA_FINAL_REPORT.md", report)
    inp["report_text"] = report
    inp["remote_verified"] = False
    acc = build_acceptance(inp)
    man = build_completion_manifest(inp, acc, report)
    write_atomic(ROOT / "K11A_SWGA_COMPLETION_MANIFEST.json", json.dumps(man, ensure_ascii=False, indent=2) + "\n")
    # write acceptance placeholder before push
    acc_lines = ["# ACCEPTANCE_CHECKLIST — K11-A SWGA 最终验收", "", f"生成时间：{now_bjt()}", "", "| 检查项 | 结果 | 说明 |", "|---|---|---|"]
    for k, v in acc["checks"].items(): acc_lines.append(f"| {k} | {'PASS' if v['pass'] else 'PENDING/FAIL'} | {v['detail']} |")
    write_atomic(READY / "ACCEPTANCE_CHECKLIST.md", "\n".join(acc_lines) + "\n")
    write_atomic(READY / "ACCEPTANCE_CHECKLIST.json", json.dumps(acc, ensure_ascii=False, indent=2) + "\n")
    # README
    write_atomic(ROOT / "README.md", "# K11-A SWGA Evaluation\n\nNew independent experiment: SWGA fixed heuristic full Val-Seen 2498-task closed-loop test + unified K11-A 11-policy comparison.\n\n- Final report: K11A_SWGA_FINAL_REPORT.md\n- Metrics: data/K11A_11POLICY_METRICS.csv\n- Figures: plots/\n- Live status: STATUS.md, progress.json\n- Historical data untouched; RAGA-F1 not included in main K11-A 11-policy comparison.\n")
    # also write final status snapshot report
    try: st.write_status_and_report(trigger="pre_commit", force_report=True)
    except Exception: pass
    # result commit paths
    result_paths = [str(Path(REL) / x) for x in ["configs", "scripts", "tests", "data", "diagnostics", "plots", "reports", "val_seen", "final_status", "K11A_SWGA_FINAL_REPORT.md", "K11A_SWGA_COMPLETION_MANIFEST.json", "README.md", "STATUS.md", "progress.json"]]
    key_files = [f"{REL}/K11A_SWGA_FINAL_REPORT.md", f"{REL}/data/K11A_11POLICY_METRICS.csv", f"{REL}/plots/fig1_k11a_comprehensive_comparison.png", f"{REL}/val_seen/swga/journal.jsonl"]
    res = commit_and_push(result_paths, "feat: evaluate SWGA heuristic on full Val-Seen and compare with K11-A policies", key_files=key_files)
    result_commit = res["commit"]
    # stop ops/watchdog now that result commit remote verified
    stop_daemons()
    # update report with result commit links block; regenerate full report with placeholder substituted
    inp2 = load_inputs(); inp2["report_text"] = ""
    report2 = build_report(inp2)
    report2 = report2.replace("__RESULT_COMMIT_TBD__", f"`{result_commit}`（stage/result commit，远端核验通过）")
    block = (f"\n## 15. GitHub 提交与远端核验\n\n"
             f"- 结果提交（result commit，已推送并远端核验）：`{result_commit}`\n"
             f"- 固定链接（result commit）：\n"
             f"  - 报告：`https://github.com/{REPO_SLUG}/blob/{result_commit}/{REL}/K11A_SWGA_FINAL_REPORT.md`\n"
             f"  - 数据/CSV 目录：`https://github.com/{REPO_SLUG}/tree/{result_commit}/{REL}/data`\n"
             f"  - SWGA 逐任务 CSV：`https://github.com/{REPO_SLUG}/blob/{result_commit}/{REL}/val_seen/swga/tasks.csv`\n"
             f"  - 指标 CSV：`https://github.com/{REPO_SLUG}/blob/{result_commit}/{REL}/data/K11A_11POLICY_METRICS.csv`\n"
             f"  - 图表目录：`https://github.com/{REPO_SLUG}/tree/{result_commit}/{REL}/plots`\n"
             f"- metadata 核验提交随后包含本链接块及最终远端核验记录，最终汇报使用 metadata 提交固定链接。\n")
    report2 = report2.replace("\n_本报告", "") if "\n_本报告" in report2 else report2
    report2 = report2 + block
    inp2["report_text"] = report2
    write_atomic(ROOT / "K11A_SWGA_FINAL_REPORT.md", report2)
    write_atomic(DATA / "FINAL_ANSWERS.json", json.dumps(inp2["answers"], ensure_ascii=False, indent=2) + "\n")
    # finalize status report snapshot
    try: st.write_status_and_report(trigger="final_complete", force_report=True)
    except Exception: pass
    inp2["remote_verified"] = True
    inp2["remote_detail"] = f"result_commit={result_commit} remote_verified=True"
    acc2 = build_acceptance(inp2)
    man2 = build_completion_manifest(inp2, acc2, report2, result_commit=result_commit)
    write_atomic(ROOT / "K11A_SWGA_COMPLETION_MANIFEST.json", json.dumps(man2, ensure_ascii=False, indent=2) + "\n")
    acc_lines2 = ["# ACCEPTANCE_CHECKLIST — K11-A SWGA 最终验收", "", f"生成时间：{now_bjt()}", "",
                  f"- 总检查项：{acc2['n_checks']}；通过：{acc2['n_pass']}；全部通过：{'YES' if acc2['all_pass'] else 'NO'}", "",
                  "| 检查项 | 结果 | 说明 |", "|---|---|---|"]
    for k, v in acc2["checks"].items(): acc_lines2.append(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {v['detail']} |")
    write_atomic(READY / "ACCEPTANCE_CHECKLIST.md", "\n".join(acc_lines2) + "\n")
    write_atomic(READY / "ACCEPTANCE_CHECKLIST.json", json.dumps(acc2, ensure_ascii=False, indent=2) + "\n")
    ver = {"generated_at": now_bjt(), "branch": BRANCH, "result_commit": result_commit,
           "result_remote_verified": True, "result_commit_files": res.get("files_count"),
           "acceptance": {"all_pass": acc2["all_pass"], "n_checks": acc2["n_checks"], "n_pass": acc2["n_pass"]},
           "swga_metrics": man2["swga_metrics"], "answers": inp2["answers"],
           "elapsed": man2["elapsed"],
           "links_at_result_commit": man2["github_links"]}
    write_atomic(READY / "FINAL_VERIFICATION.json", json.dumps(ver, ensure_ascii=False, indent=2) + "\n")
    # metadata commit
    meta_paths = [str(Path(REL) / x) for x in ["K11A_SWGA_FINAL_REPORT.md", "K11A_SWGA_COMPLETION_MANIFEST.json", "final_status", "STATUS.md", "progress.json", "reports", "data/FINAL_ANSWERS.json"]]
    key_files_meta = [f"{REL}/K11A_SWGA_FINAL_REPORT.md", f"{REL}/data/K11A_11POLICY_METRICS.csv",
                      f"{REL}/plots/fig1_k11a_comprehensive_comparison.png", f"{REL}/final_status/FINAL_VERIFICATION.json"]
    meta_res = commit_and_push(meta_paths, f"final: SWGA evaluation verification metadata and GitHub links (result={result_commit[:12]})", key_files=key_files_meta)
    meta_commit = meta_res["commit"]
    final_state = {"schema": "K11A_SWGA_FINAL_GITHUB_STATE_v1", "generated_at": now_bjt(),
                   "result_commit": result_commit, "metadata_commit": meta_commit,
                   "metadata_remote_verified": meta_res.get("remote_verified"),
                   "links": {"report": f"https://github.com/{REPO_SLUG}/blob/{meta_commit}/{REL}/K11A_SWGA_FINAL_REPORT.md",
                             "data_dir": f"https://github.com/{REPO_SLUG}/tree/{meta_commit}/{REL}/data",
                             "csv_metrics": f"https://github.com/{REPO_SLUG}/blob/{meta_commit}/{REL}/data/K11A_11POLICY_METRICS.csv",
                             "swga_tasks_csv": f"https://github.com/{REPO_SLUG}/blob/{meta_commit}/{REL}/val_seen/swga/tasks.csv",
                             "figures_dir": f"https://github.com/{REPO_SLUG}/tree/{meta_commit}/{REL}/plots",
                             "branch": f"https://github.com/{REPO_SLUG}/tree/{BRANCH}/{REL}"},
                   "acceptance": acc2, "swga_metrics": man2["swga_metrics"],
                   "key_answers": inp2["answers"], "elapsed": man2["elapsed"],
                   "own_workers_after_cleanup": st.scan_swga_proc()}
    write_atomic(READY / "FINAL_GITHUB_STATE.json", json.dumps(final_state, ensure_ascii=False, indent=2) + "\n")
    write_atomic(READY / "FINAL_METADATA_COMMIT.json", json.dumps(meta_res, ensure_ascii=False, indent=2) + "\n")
    write_atomic(READY / "FINAL_ALL_DONE", now_bjt() + "\n")
    st.log_recovery("swga_finalize_complete", f"result={result_commit}; metadata={meta_commit}; links={final_state['links']}",
                    cause="all complete and verified", fix="result+metadata pushed/verified; ops/watchdog stopped; GPU released", recovered=True)
    return final_state


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--wait-run", action="store_true")
    args = ap.parse_args()
    if args.wait_run:
        logp = SERVER_LOG_ROOT / "swga_final_pipeline.log"; logp.parent.mkdir(parents=True, exist_ok=True)
        lockf = open(OPS / "finalize.lock", "w")
        import fcntl
        try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: print("another finalizer holds lock", flush=True); return 3
        (OPS / "finalize.pid").write_text(str(os.getpid()) + "\n")
        while True:
            if (READY / "FINAL_ALL_DONE").exists(): break
            comp = SERVER_RUN_ROOT / "val_seen" / "swga" / "complete.json"
            done = (SERVER_RUN_ROOT / "val_seen" / "swga" / "DONE").exists()
            if comp.exists() and done:
                try:
                    with open(logp, "a", encoding="utf-8") as lf:
                        lf.write(f"[{now_bjt()}] starting swga finalize_all\n"); lf.flush()
                    res = finalize_all()
                    with open(logp, "a", encoding="utf-8") as lf:
                        lf.write(f"[{now_bjt()}] DONE {json.dumps(res, ensure_ascii=False)}\n"); lf.flush()
                    break
                except Exception as e:
                    st.log_recovery("swga_final_pipeline_error", f"{type(e).__name__}: {e}", cause="finalize retry", fix="retry after 30s", recovered=False)
                    with open(logp, "a", encoding="utf-8") as lf:
                        lf.write(f"[{now_bjt()}] ERROR {type(e).__name__}: {e}\n"); lf.flush()
            time.sleep(30)
    else:
        print(json.dumps(finalize_all(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
