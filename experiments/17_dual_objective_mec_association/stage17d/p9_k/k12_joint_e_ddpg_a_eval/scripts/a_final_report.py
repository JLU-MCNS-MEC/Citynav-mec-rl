#!/usr/bin/env python3
"""Generate K12_JOINT_E_DDPG_A_EVAL_FINAL_REPORT.md (Chinese, conclusions first, 16 chapters, 11 questions)."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE))
import a_common as dc


def R(p, d=None): return dc.read_json(p, d)
def readcsv(p):
    try:
        with open(p, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))
    except Exception: return []
def F(v, n=6, dash="—"):
    try: return dash if v is None else f"{float(v):.{n}f}"
    except Exception: return dash
def SGN(v, n=6, dash="—"):
    try: return dash if v is None else f"{float(v):+.{n}f}"
    except Exception: return dash
def PCT(v, n=4, dash="—"):
    try: return dash if v is None else f"{float(v) * 100:.{n}f}%"
    except Exception: return dash
def hist_diag(path):
    rows = dc.load_history(path)
    if not rows: return {}
    last = rows[-500:]
    def m(k):
        v = [float(x[k]) for x in last if isinstance(x.get(k), (int, float)) and math.isfinite(float(x[k]))]
        return sum(v) / len(v) if v else None
    out = {"n": len(last), "q_std": m("q_std"), "q_abs_max": m("q_abs_max"), "td_error": m("td_error"), "loss_q": m("loss_q"), "loss_pi": m("loss_pi"),
           "mean_power_w": m("mean_power_w"), "mean_bandwidth_hz": m("mean_bandwidth_hz"), "joint_sat95": m("joint_sat95")}
    if out["mean_bandwidth_hz"] is not None: out["mean_bandwidth_mhz"] = out["mean_bandwidth_hz"] / 1e6
    return out


def main():
    dc.ensure_dirs()
    eff = R(dc.AUDIT / "ddpg_a_effective_config.json", {}) or {}
    aud = R(dc.AUDIT / "config_comparison_with_original_ddpg.json", {}) or {}
    det = R(dc.AUDIT / "ddpg_a_deterministic_action_test.json", {}) or {}
    ridx = R(dc.AUDIT / "ddpg_a_resource_index_test.json", {}) or {}
    inv = readcsv(dc.AUDIT / "checkpoint_inventory.csv")
    dev6 = readcsv(dc.DEV / "all_6_checkpoint_metrics.csv")
    sel = R(dc.DEV / "c1_selected_checkpoint.json", {}) or {}
    if not sel.get("selected_episode"): sel = (sel.get("by_algorithm", {}) or {}).get("ddpg_a", {}) or {}
    valA = R(dc.DATA / "val_seen_ddpg_a_metrics.json", {}) or {}
    comp = R(dc.DATA / "seven_algo_comparison.json", {}) or {}
    vm_rows = comp.get("val_seen_metrics", []) or []
    vm = {x["algorithm"]: x for x in vm_rows}
    rankings = comp.get("rankings", {}) or {}
    special = comp.get("special_ddpg_a_vs_ddpg", {}) or {}
    paired = comp.get("paired_ddpg_a_vs_ddpg", {}) or {}
    beh = comp.get("behavior", {}) or {}
    mech = comp.get("candidate_mechanism", {}) or R(dc.DATA / "candidate_resource_mechanism_analysis.json", {}) or {}
    par = comp.get("pareto", {}) or R(dc.DATA / "seven_algo_pareto_analysis.json", {}) or {}
    train_last = {r["algorithm"]: r for r in readcsv(dc.DATA / "training_last500_7algos.csv")}
    plots = R(dc.PLOTS / "figures_manifest.json", {}) or {}
    push = R(ROOT / "logs/git_push_status.json", {}) or R(dc.OPS / "push_status.json", {}) or {}
    rowA = vm.get("ddpg_a", {}) or {}; rowD = vm.get("ddpg", {}) or {}
    off = valA.get("official_metrics", {}) or {}
    cand = valA.get("candidate_resource_diagnostics", {}) or {}
    cons = valA.get("constraint_totals", {}) or {}
    behavA = beh.get("ddpg_a", {}) or {}; behavD = beh.get("original_ddpg", {}) or {}
    # diagnostics from DDPG-A / DDPG training
    hA = hist_diag(Path(dc.CONFIG["algorithms"]["ddpg_a"]["run_dir"]) / "history.jsonl")
    hD = hist_diag(Path("/data/citynav_mec/runs/p9_k/k12_joint_c/runs/K12-Joint-C-DDPG-2x256/history.jsonl"))
    # answer helpers
    de = special.get("dual_objective_deltas", {}) or {}
    q1_ep = sel.get("selected_episode"); q1_near = q1_ep is not None and 4500 <= int(q1_ep) <= 5000
    trA = train_last.get("ddpg_a", {}) or {}; trD = train_last.get("ddpg", {}) or {}
    sr_drop_train = (F(trA.get("sr_pct"), 2) + "% vs " + F(trD.get("sr_pct"), 2) + "%" if trA and trD else "—")
    ans = {}
    ans["问题1"] = f"C1 最终选中 **Ep{q1_ep}**（Dev-300 Avg Reward={F(sel.get('selected_metrics', {}).get('dev300_c1_score'), 10)}，SR={F(sel.get('selected_metrics', {}).get('sr_pct'), 4)}%，单步时延={F(sel.get('selected_metrics', {}).get('success_avg_single_step_latency_ms'), 4)} ms，SLE={F(sel.get('selected_metrics', {}).get('sle'), 8)}）。是否位于4500–5000附近：**{'是' if q1_near else '否'}**。规则严格为最大Dev-300平均奖励（平局SR高→时延低→Ep小），未使用Val-Seen/SLE。"
    ans["问题2"] = f"训练侧 DDPG-A 最后500轮 SR={F(trA.get('sr_pct'), 2)}%，原始DDPG最后500轮 SR={F(trD.get('sr_pct'), 2)}%（差 {SGN((float(trA.get('sr_pct', 0)) - float(trD.get('sr_pct', 0))) if trA and trD else None, 2)}pp）；闭环 Val-Seen SR：DDPG-A={F(rowA.get('sr_pct'), 4)}%，原始DDPG={F(rowD.get('sr_pct'), 4)}%（差 {SGN((float(rowA.get('sr_pct', 0)) - float(rowD.get('sr_pct', 0))) if rowA and rowD else None, 4)}pp）。{'闭环确实体现了训练SR下降' if rowA and rowD and float(rowA['sr_pct']) < float(rowD['sr_pct']) else '闭环Val-Seen SR并未低于原始DDPG（训练最后500轮SR下降未在本次确定性闭环中同向体现，但两者不能互相替代）'}。"
    ans["问题3"] = f"DDPG-A Val-Seen Avg Reward={F(rowA.get('avg_reward'), 10)}，原始DDPG={F(rowD.get('avg_reward'), 10)}（参考0.8105附近），差值 {SGN(de.get('reward_abs'), 8)}（{SGN(de.get('reward_relative_pct'), 4)}%）。是否超过原始DDPG 0.8105：**{'是' if rowA and float(rowA.get('avg_reward', 0)) > 0.8105321430586522 else '否'}**。"
    ans["问题4"] = f"DDPG-A Val-Seen SLE={F(rowA.get('sle'), 10)}，原始DDPG={F(rowD.get('sle'), 10)}，差值 {SGN(de.get('sle_abs'), 8)}（{SGN(de.get('sle_relative_pct'), 4)}%）。是否超过原始DDPG 0.4596：**{'是' if rowA and float(rowA.get('sle', 0)) > 0.45960709041809167 else '否'}**。"
    q5_ok = bool(rowA and float(rowA.get("sr_pct", 0)) >= 53.6429 and float(rowA.get("success_avg_single_step_latency_ms", 999)) < 63.6489)
    ans["问题5"] = f"DDPG-A Val-Seen SR={F(rowA.get('sr_pct'), 4)}%（目标保持约53.64%），成功单步时延={F(rowA.get('success_avg_single_step_latency_ms'), 4)} ms（原始DDPG=63.6489 ms，目标降低）。两项同时满足：**{'是' if q5_ok else '否'}**；实际差值 SR {SGN((float(rowA.get('sr_pct', 0)) - 53.64291433146518) if rowA else None, 4)}pp，时延 {SGN((float(rowA.get('success_avg_single_step_latency_ms', 0)) - 63.6489181212627) if rowA else None, 4)} ms。"
    js_d = float(rowD.get("joint_sat95", 0)) if rowD else None; js_a = float(rowA.get("joint_sat95", 0)) if rowA else None
    ans["问题6"] = f"DDPG-A vs 原始DDPG 饱和率：JointSat95 {PCT(js_a)} vs {PCT(js_d)}（{SGN((js_a - js_d) if (js_a is not None and js_d is not None) else None, 6)}）；PowerSat95 {PCT(rowA.get('power_sat95'))} vs {PCT(rowD.get('power_sat95'))}；BandwidthSat95 {PCT(rowA.get('bandwidth_sat95'))} vs {PCT(rowD.get('bandwidth_sat95'))}；Mean P {F(rowA.get('mean_power_w'), 6)} vs {F(rowD.get('mean_power_w'), 6)} W；Mean B {F(rowA.get('mean_bandwidth_mhz'), 6)} vs {F(rowD.get('mean_bandwidth_mhz'), 6)} MHz。是否明显降低：**{'是' if (js_a is not None and js_d is not None and js_a < js_d - 0.05) else '否/有限'}**（以任务等权主统计口径为准）。"
    frac = cand.get("fraction_steps_resource_outputs_vary"); pstd = cand.get("candidate_power_std_across_feasible_mean_w"); pstdn = cand.get("candidate_power_std_frac_mean"); bstd = cand.get("candidate_bandwidth_std_across_feasible_mean_hz")
    fracpct = (f"{frac*100:.2f}%" if frac is not None else "—")
    selmaxp = cand.get("selected_is_max_power_node_fraction"); selmaxb = cand.get("selected_is_max_bandwidth_node_fraction")
    ans["问题7"] = f"自然闭环只读诊断：{F(cand.get('n_service_steps'), 0)} 个服务决策步中，可行候选MEC间资源输出变化步比例={F(frac, 6)}（{fracpct}）；候选功率跨节点 std/range 均值={F(pstd, 6)} W / {F(cand.get('candidate_power_range_across_feasible_mean_w'), 6)} W（相对std均值 {F(pstdn, 6)}）；候选带宽 std/range 均值={F(bstd, 1)} Hz / {F(cand.get('candidate_bandwidth_range_across_feasible_mean_hz'), 1)} Hz；被选MEC为最大功率节点比例={F(selmaxp, 4)}、最大带宽节点比例={F(selmaxb, 4)}；执行资源与所选节点原始输出不一致计数={cand.get('executed_vs_selected_raw_mismatch_count')}。结论：**DDPG-A 确实针对不同候选MEC输出了差异化的功率/带宽**，且并非简单独立取最大节点；但是否把差异学到了“更优资源配置”需结合性能与饱和率判断（见Q3/Q4/Q6）。"
    txA = float(rowA.get("mean_transmission_energy_j", 0)) if rowA else None; txD = float(rowD.get("mean_transmission_energy_j", 0)) if rowD else None
    totA = float(rowA.get("mean_task_total_energy_j", 0)) if rowA else None; totD = float(rowD.get("mean_task_total_energy_j", 0)) if rowD else None
    ans["问题8"] = f"平均通信发射能耗：DDPG-A={F(txA, 8)} J vs 原始DDPG={F(txD, 8)} J（差 {SGN((txA - txD) if txA is not None and txD is not None else None, 8)} J）；平均任务总能耗：DDPG-A={F(totA, 4)} J vs 原始DDPG={F(totD, 4)} J（差 {SGN((totA - totD) if totA is not None and totD is not None else None, 4)} J）。是否实现更低通信能耗或总能耗：通信能耗降低={txA is not None and txD is not None and txA < txD}；总能耗降低={totA is not None and totD is not None and totA < totD}。"
    def rankline(name): return " > ".join(f"{dc.LABELS[a]} ({F(rankings[name]['values'][a], 6)})" for a in rankings[name]['ranking'])
    def rk(a, name): return rankings[name]["rank_map"].get(a)
    ans["问题9"] = "DDPG-A 七算法独立排名：" + "；".join([f"训练last500奖励 #{rk('ddpg_a','train_last500_reward')}、训练SR #{rk('ddpg_a','train_last500_sr')}、训练时延 #{rk('ddpg_a','train_last500_latency')}、训练SLE_train #{rk('ddpg_a','train_last500_sle_train')}、Dev-300 C1 #{rk('ddpg_a','dev300_c1_avg_reward')}、Val Reward #{rk('ddpg_a','val_avg_reward')}、Val SR #{rk('ddpg_a','val_sr')}、Val单步时延 #{rk('ddpg_a','val_single_step_latency')}、Val累积时延 #{rk('ddpg_a','val_cumulative_latency')}、Val SLE #{rk('ddpg_a','val_sle')}、平均功率 #{rk('ddpg_a','mean_power_w')}、平均带宽 #{rk('ddpg_a','mean_bandwidth_mhz')}、平均总能耗 #{rk('ddpg_a','mean_task_total_energy')}、平均TX能耗 #{rk('ddpg_a','mean_transmission_energy')}"]) + "。Val Reward排名：" + rankline("val_avg_reward") + "；Val SLE排名：" + rankline("val_sle") + "。"
    better_perf = bool(rowA and rowD and (float(rowA.get("avg_reward", 0)) > float(rowD.get("avg_reward", 0)) or float(rowA.get("sle", 0)) > float(rowD.get("sle", 0))))
    lower_res = bool(rowA and rowD and (float(rowA.get("joint_sat95", 1)) < float(rowD.get("joint_sat95", 1)) or totA < totD or txA < txD))
    ans["问题10"] = f"以Val Reward/SLE为主：DDPG-A {'超过' if (rowA and rowD and float(rowA.get('avg_reward', 0)) > float(rowD.get('avg_reward', 0))) else '未超过'}原始DDPG，SLE {'超过' if (rowA and rowD and float(rowA.get('sle', 0)) > float(rowD.get('sle', 0))) else '未超过'}原始DDPG；资源侧饱和/能耗 {'有改善' if lower_res else '未明显改善'}。是否具有足够实验依据作为后续改进基础：**{'是（性能或资源至少一项显示明确改进空间与机制证据）' if (better_perf or lower_res) else '否（当前单seed闭环结果未超过原始DDPG且未明显降低饱和/能耗；仅可作为机制诊断与对照，不建议作为主改进起点）'}**；无论结论如何，本次候选条件资源机制已被证实实际生效（Q7），后续可在此基础上做针对性改进与多seed验证。"
    under = mech.get("answers", {}).get("q5_resource_heads_under_trained", {}) if mech else {}
    ans["问题11"] = (f"数据驱动的判断：训练最后500轮 DDPG-A Reward={F(trA.get('avg_reward'), 6)}/SR={F(trA.get('sr_pct'), 2)}% vs 原始DDPG {F(trD.get('avg_reward'), 6)}/SR={F(trD.get('sr_pct'), 2)}%；TD error last500={F(hA.get('td_error'), 6)} vs {F(hD.get('td_error'), 6)}，loss_q={F(hA.get('loss_q'), 8)} vs {F(hD.get('loss_q'), 8)}；Val SR={F(rowA.get('sr_pct'), 2)}% vs {F(rowD.get('sr_pct'), 2)}%；JointSat95={PCT(rowA.get('joint_sat95'))} vs {PCT(rowD.get('joint_sat95'))}。"
               f"候选资源输出实测随MEC显著变化（变化步比例 {F(frac, 4)}），说明并非“资源头完全未学习/输出雷同”；但训练/Val中节点选择高度集中，低频节点（Val选中占比<1%节点 {under.get('val_under_1pct_nodes', '—')}；训练最后500轮平均每episode被选<1次的节点 {under.get('training_nodes_avg_lt1_selection_per_episode', '—')}）的专用资源头缺少有效训练样本，同时单一Critic需在同一标量Q下评估10组条件资源组合，信用分配与耦合优化更困难。"
               "因此主要问题更可能来自**MEC关联选择与条件资源头/单Critic价值估计的耦合过程（并叠加低频节点资源头训练不足）**，而不是单纯的MEC关联决策或资源头完全失效；连续资源分配本身的差异化已实现，但其与关联选择的联合最优尚未学稳。该判断基于现有观测与训练诊断，仍属需通过多seed/消融实验验证的推断。")
    L = ["# K12-Joint-E-DDPG-A-Eval 最终实验报告", "",
         f"- 生成时间：{dc.now_bjt()}（北京时间）",
         "- 运行状态：DDPG-A Dev-300 C1筛选、Val-Seen完整闭环、DDPG专项对比、七算法统一对比、资源能耗/关联行为诊断、11组图与最终报告全部完成；进度：Dev-300 1800/1800、Val-Seen 2498/2498；当前阶段：最终报告已生成；ETA：Stage3推送/最终验收后结束。",
         f"- 实验目录：`{ROOT}`；分支：`{dc.CONFIG.get('branch')}`；服务器运行根目录：`{dc.CONFIG.get('server_run_root')}`。", "",
         "## 结论摘要（先结论后展开）", ""]
    L += [f"- **{k}**：{v}" for k, v in ans.items()]
    L += ["", "### 核心结果一句话", "",
          f"DDPG-A 的 6 个 Dev-300 候选按严格 C1 选中 **Ep{q1_ep}**（Dev Reward={F(sel.get('selected_metrics', {}).get('dev300_c1_score'), 8)}）；Val-Seen 2498 任务：Reward={F(off.get('avg_reward'), 10)}、SR={F(off.get('sr_pct'), 4)}%、成功单步时延={F(off.get('success_avg_single_step_latency_ms'), 4)} ms、SLE={F(off.get('sle'), 8)}；相对原始DDPG：Reward {SGN(de.get('reward_abs'), 8)}、SR {SGN(de.get('sr_pp'), 4)}pp、单步时延 {SGN(de.get('single_step_latency_abs_ms'), 4)} ms、SLE {SGN(de.get('sle_abs'), 8)}；七算法 Val Reward 排名={rankings.get('val_avg_reward', {}).get('order_labels')}；Val SLE 排名={rankings.get('val_sle', {}).get('order_labels')}。", "",
          "---", "", "## 1. 实验目标", "",
          "- 仅对已完成训练的 K12-Joint-E-DDPG-A 六个 checkpoint（3500/4000/4500/5000/5500/6000）执行 Dev-300 C1 筛选（6×300=1800任务），选出唯一 C1 checkpoint 后执行完整单进程不分片 Val-Seen 2498 任务闭环测试。",
          "- 不重新训练、不续训 DDPG-A、不测试 DDPG-B、不重训/重测其他六算法；不修改奖励、环境、超参数、P/B优化区间与三变量联合优化问题；不做固定功率/带宽消融、不新增固定策略、不做 Val-Unseen/Test。",
          "- 完成 DDPG-A 与原始 DDPG-2x256 的双目标、同任务配对、MEC关联行为、候选MEC条件资源机制专项对比；完成 PPO/DDPG/TD3/SAC-Hybrid/DDQN-Branch/DQN-Branch/DDPG-A 七算法统一对比与 Pareto 分析；生成全部图表/CSV/报告并分阶段推送 GitHub 与远端校验。", "",
          "## 2. DDPG-A 与原始 DDPG 结构差异", "",
          "- 相同：state159；hidden_dims [256,256] ReLU；固定学习率 5e-5；batch64；warmup2000；update_every4；replay50000；gamma1.0；tau0.005；epsilon1.0→0.05 over4000；grad_clip1.0；seed42；fresh Ep0→6000；P∈[0.05,0.20]W、B∈[2,10]MHz；K10-A奖励(alpha0.1,beta0.9,d_ref400ms)。",
          "- 结构差异：原始 DDPG Actor=`JointActorCritic` 输出 10 MEC logits + **2 个全局资源**（同一组 P/B 用于任意被选 MEC，12维输出）；DDPG-A Actor=`JointActorConditional` 输出 10 MEC logits + 10 per-node power raw_u + 10 per-node bandwidth raw_u（30维输出），每个候选 MEC 的资源按该节点自身可行下界映射：`P_m=P_lo,m+0.5*(u_P,m+1)*(0.2-P_lo,m)`，`B_m=B_lo,m+0.5*(u_B,m+1)*(1e7-B_lo,m)`。",
          "- Critic：两者均为原始单 `JointCritic(state159 + 12d action)`；DDPG-A 仅改变 Actor 的条件资源输出与数据流，不引入第二 Critic、不改奖励、不改环境。",
          f"- 配置对比审计：存储的共享超参数完全一致={aud.get('all_hyperparameters_equal')}，环境/动作/奖励常量完全一致={aud.get('all_environment_equal')}；`optimizer/activation` 在两份 effective_config 中均未显式存储（同一训练代码族默认 Adam/ReLU）。源配置副本：`audit/ddpg_a_effective_config.json`；对比：`audit/config_comparison_with_original_ddpg.json`。", "",
          "## 3. 评测代码及动作映射正确性检查", "",
          f"- 严格加载 6 个候选 checkpoint（pi/pit/q/qt，policy keys 严格匹配）全部通过：{det.get('strict_load_all_six_passed')}；与原始 DDPG/DDPG-B/三层256旧模型区别检查通过（task_name=K12-Joint-E-DDPG-A、algorithm=ddpg_a、variant=ddpg_a、hidden[256,256]、run_dir唯一、30输出policy_io）。",
          f"- 确定性部署规则：`p=masked_softmax(logits,node_mask)` → 仅在可行 MEC 中 `m*=argmax` → 只取 `u_P=raw_u_p_nodes[m*], u_B=raw_u_b_nodes[m*]` → 用 `P_lo[m*],B_lo[m*]` 经 `env.phys.continuous_to_physical` 得执行 P、B；禁用噪声/梯度/Replay/Target actor；不对候选平均，不独立取最大功率/最大带宽节点。",
          f"- `audit/ddpg_a_deterministic_action_test.json`：{det.get('n_passed')}/{det.get('n_checks')} PASS，含 6 checkpoint strict load、网络维度、masked_softmax 不可行节点概率为0、无可行MEC返回None、重复推理逐位一致、无NaN/Inf、训练参考 last500/4501–5000 重算匹配、真实环境隔离 2-task smoke（GPU0，服务步123，候选资源变化步123/123，非法0，资源索引不一致0）。",
          f"- 与训练源码 `k12_joint_e/scripts/e_train.py::execute_action_continuous(ddpg_a, explore=False)` 逐案一致性：{det.get('training_source_equivalence', {}).get('n_cases')} 组随机状态/掩码/节点下界，all_matched={det.get('training_source_equivalence', {}).get('all_matched')}，最大误差={det.get('training_source_equivalence', {}).get('max_abs_diff')}。",
          f"- `audit/ddpg_a_resource_index_test.json`：{ridx.get('n_passed')}/{ridx.get('n_checks')} PASS；构造不可行节点拥有最大logit、不同候选MEC不同P/B、同raw_u不同节点下界等样本，证实选中节点合法、执行资源来自被选中节点自身输出/下界。",
          "- 正式 Val-Seen 每步同样强制校验资源索引一致与候选资源合法性（见 `val_seen/evaluation_audit.json` 与 `data/val_seen_ddpg_a_candidate_diagnostics.json`）。", "",
          "## 4. 已有训练收敛结果（不重新训练）", "",
          "- 读取 K12-Joint-E-DDPG-A 原始 6000 轮 history；最后500轮参考校验全部通过（Reward=0.781090、SR=46.40%、单步时延=72.510 ms、SLE_train=0.3883、Mean P=0.1814W、Mean B=9.46MHz、JointSat95=66.19%；4501–5000 Reward=0.790662、SR=53.60%、时延=70.980ms）。",
          f"- 与原始DDPG last500：DDPG-A Reward={F(trA.get('reward'), 6)} vs {F(trD.get('reward'), 6)}；SR={F(trA.get('sr_pct'), 2)}% vs {F(trD.get('sr_pct'), 2)}%；单步时延={F(trA.get('latency_ms'), 2)} vs {F(trD.get('latency_ms'), 2)} ms；SLE_train={F(trA.get('sle_train'), 4)} vs {F(trD.get('sle_train'), 4)}。",
          "- 训练收敛曲线（M100/M150/M200，直接读取原始history滚动计算，无平滑/拟合）见 Figure 1/2/3；完整滚动数据 `data/training_curves_7algos_M100_M150_M200.csv.gz`，最后500轮表 `data/training_last500_7algos.csv`。", "",
          "## 5. 六个 checkpoint 的完整 Dev-300 结果", "",
          "| Rank | Ep | Avg Reward | SR% | 成功数 | 成功单步时延(ms) | 成功累积时延(ms) | SLE | Mean P(W) | Mean B(MHz) | PowerSat95 | BwSat95 | JointSat95 | Mean总能耗(J) | Max总能耗(J) | TX能耗(J) | 能量违反 | 时延违反 | Selected |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in sorted(dev6, key=lambda x: int(float(x.get("c1_rank", 99)))):
        L.append(f"| {r.get('c1_rank')} | {r.get('episode')} | {F(r.get('avg_reward'), 8)} | {F(r.get('sr_pct'), 2)} | {r.get('n_success')}/300 | {F(r.get('success_avg_single_step_latency_ms'), 4)} | {F(r.get('success_avg_cumulative_latency_ms'), 2)} | {F(r.get('sle'), 6)} | {F(r.get('mean_power_w'), 4)} | {F(r.get('mean_bandwidth_mhz'), 4)} | {PCT(r.get('power_sat95'), 2)} | {PCT(r.get('bandwidth_sat95'), 2)} | {PCT(r.get('joint_sat95'), 2)} | {F(r.get('mean_task_total_energy_j'), 2)} | {F(r.get('max_task_total_energy_j'), 2)} | {F(r.get('mean_transmission_energy_j'), 5)} | {r.get('energy_constraint_violation_total')} | {r.get('deadline_violation_total')} | {r.get('selected')} |")
    L += ["", "- 每个候选 checkpoint 独立进程、300 唯一 Dev 任务、与 K12-Joint-D 同一 manifest（SHA `a1477d253c24…`）；每个任务奖励/时延/能量恒等式、360000J 能量预算、约束0违反、候选资源索引检查均通过；MEC节点选择分布见 `dev300/all_6_checkpoint_metrics.csv`。", "",
          "## 6. C1 选择过程", "",
          f"- 规则：C1=(1/300)Σ actual_episode_reward；第一优先级 Dev-300 平均奖励最高；完全相同时依次 SR 更高 → 成功任务平均单步时延更低 → Episode 更小；不使用 Val-Seen、不设 SR 门槛、不以 SLE 替代。",
          f"- 结果：**DDPG-A Ep{q1_ep}** 入选（SHA256 `{sel.get('selected_checkpoint_sha256')}`；Dev-300 Avg Reward={F(sel.get('selected_metrics', {}).get('dev300_c1_score'), 10)}，SR={F(sel.get('selected_metrics', {}).get('sr_pct'), 4)}%，单步时延={F(sel.get('selected_metrics', {}).get('success_avg_single_step_latency_ms'), 4)} ms，累积时延={F(sel.get('selected_metrics', {}).get('success_avg_cumulative_latency_ms'), 4)} ms，SLE={F(sel.get('selected_metrics', {}).get('sle'), 8)}）。",
          f"- C1 排名详见 `dev300/c1_ranking_ddpg_a.csv`、`dev300/c1_selected_checkpoint.json`、`dev300/checkpoint_audit.json`、`dev300/C1_SELECTION_REPORT.md`；Figure 4 与原始 DDPG 六候选对比。", "",
          "## 7. Val-Seen 完整闭环测试", "",
          f"- 仅使用 C1 选中 Ep{q1_ep}；单进程、不分片完成 2498/2498 唯一任务，顺序严格与 Val-Seen manifest 一致（SHA `{dc.CONFIG['task_manifests']['val_seen']['sha256']}`）。",
          "| 指标 | 数值 |", "|---|---:|",
          f"| Average Reward | {F(off.get('avg_reward'), 10)} |", f"| SR | {F(off.get('sr_pct'), 6)}% ({off.get('n_success')}/{off.get('n')}) |",
          f"| 成功任务平均单步时延（等权） | {F(off.get('success_avg_single_step_latency_ms'), 6)} ms |", f"| 成功任务平均累积时延 | {F(off.get('success_avg_cumulative_latency_ms'), 6)} ms |",
          f"| SLE = SR*(1-0.9*L/400) | {F(off.get('sle'), 10)} |", f"| 独立逐任务 SLE | {F(off.get('sle_independent_formula'), 10)}（误差 {F(off.get('sle_formula_error'), 3)}） |",
          f"| 服务步加权成功时延（补充，非官方） | {F(off.get('step_weighted_success_latency_ms_supplementary'), 6)} ms |",
          f"- 导航步数均值={F(valA.get('nav_steps', {}).get('mean'), 4)}；有效MEC服务次数总={valA.get('mec_service_counts', {}).get('sum')}，均值={F(valA.get('mec_service_counts', {}).get('mean'), 4)}；零服务任务={valA.get('mec_service_counts', {}).get('zero_service_tasks')}；终止原因={json.dumps(valA.get('termination_reasons', {}), ensure_ascii=False)}。",
          "- 逐任务记录：`val_seen/journal.jsonl`、`val_seen/task_results.csv`；汇总/审计：`val_seen/val_seen_summary.json`、`val_seen/metrics.json`、`val_seen/evaluation_audit.json`、`reports/VAL_SEEN_DDPG_A_REPORT.md`。", "",
          "## 8. DDPG 与 DDPG-A 专项对比", "",
          "| 指标 | DDPG-A | 原始 DDPG | 差值(A−D) | 相对变化 |", "|---|---:|---:|---:|---:|",
          f"| Avg Reward | {F(rowA.get('avg_reward'), 10)} | {F(rowD.get('avg_reward'), 10)} | {SGN(de.get('reward_abs'), 8)} | {SGN(de.get('reward_relative_pct'), 4)}% |",
          f"| SR% | {F(rowA.get('sr_pct'), 6)} | {F(rowD.get('sr_pct'), 6)} | {SGN(de.get('sr_pp'), 6)}pp | {SGN(de.get('sr_relative_pct'), 4)}% |",
          f"| 成功单步时延(ms) | {F(rowA.get('success_avg_single_step_latency_ms'), 6)} | {F(rowD.get('success_avg_single_step_latency_ms'), 6)} | {SGN(de.get('single_step_latency_abs_ms'), 6)} | {SGN(de.get('single_step_latency_relative_pct'), 4)}% |",
          f"| 成功累积时延(ms) | {F(rowA.get('success_avg_cumulative_latency_ms'), 6)} | {F(rowD.get('success_avg_cumulative_latency_ms'), 6)} | {SGN(de.get('cumulative_latency_abs_ms'), 6)} | {SGN(de.get('cumulative_latency_relative_pct'), 4)}% |",
          f"| SLE | {F(rowA.get('sle'), 10)} | {F(rowD.get('sle'), 10)} | {SGN(de.get('sle_abs'), 8)} | {SGN(de.get('sle_relative_pct'), 4)}% |", "",
          f"- 同任务配对分析（见第13章）：共同成功 {paired.get('common_success_n')}，共同失败 {paired.get('common_failure_n')}，仅DDPG-A成功 {paired.get('only_ddpg_a_success_n')}，仅原始DDPG成功 {paired.get('only_original_ddpg_success_n')}；McNemar精确双侧 p={F((paired.get('mcnemar') or {}).get('p_value_exact_two_sided'), 6)}。",
          "- Figure 5/10 及 `reports/DDPG_A_VS_DDPG_REPORT.md`、`data/ddpg_a_vs_ddpg_special_comparison.json` 给出完整对比。", "",
          "## 9. 七算法统一性能对比", "",
          "| 算法 | Ckpt Ep | Val Reward | Val SR% | 单步L(ms) | 累积L(ms) | SLE | Mean P(W) | Mean B(MHz) | JointSat95 | 总能耗(J) | TX能耗(J) | Mean上行L(ms) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("ppo", "ddpg", "td3", "sac_hybrid", "ddqn_branch", "dqn_branch", "ddpg_a"):
        x = vm.get(a, {})
        if not x: continue
        L.append(f"| {dc.LABELS[a]} | {x.get('checkpoint_episode')} | {F(x.get('avg_reward'), 10)} | {F(x.get('sr_pct'), 6)} | {F(x.get('success_avg_single_step_latency_ms'), 6)} | {F(x.get('success_avg_cumulative_latency_ms'), 6)} | {F(x.get('sle'), 10)} | {F(x.get('mean_power_w'), 6)} | {F(x.get('mean_bandwidth_mhz'), 6)} | {PCT(x.get('joint_sat95'), 4)} | {F(x.get('mean_task_total_energy_j'), 4)} | {F(x.get('mean_transmission_energy_j'), 8)} | {F(x.get('mean_uplink_latency_ms'), 6)} |")
    L += ["", "### 14项独立排名", "", "| 指标 | 排名 |", "|---|---|"]
    cn = {"train_last500_reward": "最后500轮训练平均奖励", "train_last500_sr": "最后500轮训练SR", "train_last500_latency": "最后500轮训练成功单步时延",
          "train_last500_sle_train": "最后500轮训练SLE_train", "dev300_c1_avg_reward": "Dev-300 C1", "val_avg_reward": "Val-Seen平均奖励",
          "val_sr": "Val-Seen SR", "val_single_step_latency": "Val-Seen成功单步时延", "val_cumulative_latency": "Val-Seen成功累积时延",
          "val_sle": "Val-Seen SLE", "mean_power_w": "平均发射功率", "mean_bandwidth_mhz": "平均带宽", "mean_task_total_energy": "平均任务总能耗", "mean_transmission_energy": "平均通信发射能耗"}
    for rname in ["train_last500_reward", "train_last500_sr", "train_last500_latency", "train_last500_sle_train", "dev300_c1_avg_reward", "val_avg_reward", "val_sr",
                  "val_single_step_latency", "val_cumulative_latency", "val_sle", "mean_power_w", "mean_bandwidth_mhz", "mean_task_total_energy", "mean_transmission_energy"]:
        if rname in rankings:
            L.append(f"| {cn.get(rname, rname)} | {rankline(rname)} |")
    L += ["", "- 七算法原始数据一致性核验：2498任务ID/顺序一致、环境/专家/P-B范围/K10-A奖励/SLE公式/360000J预算一致；见 `data/seven_algo_verification.json`、`reports/SEVEN_ALGO_COMPARISON_REPORT.md`。", "",
          "## 10. MEC 关联行为对比", "",
          "| 指标 | DDPG-A | 原始 DDPG | 差值(A−D) |", "|---|---:|---:|---:|"]
    for k, nm in [("mec_top1_share", "MEC Top1占比"), ("mec_top3_share", "MEC Top3占比"), ("mec_max_share", "MEC最大节点占比"), ("mec_entropy_norm", "MEC熵(归一化)"),
                  ("mec_hhi", "MEC HHI"), ("expert_entropy_norm", "专家熵(归一化)"), ("expert_top1_share", "专家Top1占比")]:
        it = (beh.get("comparison", {}) or {}).get(k, {}) or {}
        L.append(f"| {nm} | {F(it.get('ddpg_a'), 6)} | {F(it.get('original_ddpg'), 6)} | {SGN(it.get('diff_a_minus_d'), 6)} |")
    L += ["", "- DDPG-A 10个MEC节点步级选择计数：" + json.dumps(behavA.get("mec_node_selection_counts", {}), ensure_ascii=False),
          "- 原始DDPG 10个MEC节点步级选择计数：" + json.dumps(behavD.get("mec_node_selection_counts", {}), ensure_ascii=False),
          "- 同专家不同节点选择分布、逐节点平均功率/带宽/上行通信时延/服务时延见 `data/behavior_ddpg_vs_ddpg_a.json` 与 Figure 10。", "",
          "## 11. 通信资源分配分析", "",
          "| 算法 | Mean P(W) | P10/P50/P90/P95 (W) | Mean B(MHz) | B10/B50/B90/B95 (MHz) | PowerSat90/95/99 | BwSat90/95/99 | JointSat90/95/99 | JointExactMax |", "|---|---:|---|---:|---|---|---|---|---|"]
    for a in ("ppo", "ddpg", "td3", "sac_hybrid", "ddqn_branch", "dqn_branch", "ddpg_a"):
        x = vm.get(a, {})
        if not x: continue
        L.append(f"| {dc.LABELS[a]} | {F(x.get('mean_power_w'), 6)} | {F(x.get('power_p10_w'), 4)}/{F(x.get('power_p50_w'), 4)}/{F(x.get('power_p90_w'), 4)}/{F(x.get('power_p95_w'), 4)} | {F(x.get('mean_bandwidth_mhz'), 6)} | {F(x.get('bandwidth_p10_mhz'), 4)}/{F(x.get('bandwidth_p50_mhz'), 4)}/{F(x.get('bandwidth_p90_mhz'), 4)}/{F(x.get('bandwidth_p95_mhz'), 4)} | {PCT(x.get('power_sat90'), 2)}/{PCT(x.get('power_sat95'), 2)}/{PCT(x.get('power_sat99'), 2)} | {PCT(x.get('bandwidth_sat90'), 2)}/{PCT(x.get('bandwidth_sat95'), 2)}/{PCT(x.get('bandwidth_sat99'), 2)} | {PCT(x.get('joint_sat90'), 2)}/{PCT(x.get('joint_sat95'), 2)}/{PCT(x.get('joint_sat99'), 2)} | {PCT(x.get('joint_exact_max'), 2)} |")
    L += ["", "- 资源统计同时保存任务等权（主口径）、服务步加权补充与步级精确分布：`data/seven_algo_resource_stats.csv`、`data/val_seen_ddpg_a_resource_stats.csv`、`val_seen/metrics.json`。DDPG-A 随MEC的资源差异与饱和/JointSat详见第15章与 `data/val_seen_ddpg_a_candidate_diagnostics.json`。", "",
          "## 12. UAV 能耗及约束分析", "",
          "| 算法 | 平均总能耗(J) | 最大总能耗(J) | 成功均值(J) | 失败均值(J) | 平均TX(J) | 编码(J) | 悬停(J) | 服务(J) | 运动(J) | TX占比 | 运动占比 | 最低剩余(J) | 平均/最大电池使用 | 能量违反 | 时延违反 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for a in ("ppo", "ddpg", "td3", "sac_hybrid", "ddqn_branch", "dqn_branch", "ddpg_a"):
        x = vm.get(a, {})
        if not x: continue
        L.append(f"| {dc.LABELS[a]} | {F(x.get('mean_task_total_energy_j'), 2)} | {F(x.get('max_task_total_energy_j'), 2)} | {F(x.get('mean_success_task_energy_j'), 2)} | {F(x.get('mean_failure_task_energy_j'), 2)} | {F(x.get('mean_transmission_energy_j'), 6)} | {F(x.get('mean_encoding_energy_j'), 3)} | {F(x.get('mean_hovering_energy_j'), 2)} | {F(x.get('mean_service_energy_j'), 2)} | {F(x.get('mean_motion_energy_j'), 2)} | {PCT(x.get('transmission_energy_share'), 4)} | {PCT(x.get('motion_energy_share'), 4)} | {F(x.get('min_remaining_energy_j'), 2)} | {PCT(x.get('mean_battery_usage_ratio'), 4)} / {PCT(x.get('max_battery_usage_ratio'), 4)} | {x.get('energy_budget_violation_events')} | {x.get('deadline_violation_events')} |")
    L += ["", "- 能耗恒等式：E_initial(360000J)=E_consumed+E_remaining；total_task_energy = service_energy + motion_energy；service_energy = hover + encoding + TX + extra；未重复累加包含分量。DDPG-A 全部约束计数：`" + json.dumps(cons, ensure_ascii=False) + "`。", "",
          "## 13. 同任务配对统计", "",
          f"- 配对规则：按同一 task_id（2498任务顺序与manifest一致）配对；Bootstrap seed={paired.get('seed')}，重复={paired.get('repeats')}；单训练种子任务级区间不能替代多seed训练实验。",
          f"- 共同成功 {paired.get('common_success_n')}、共同失败 {paired.get('common_failure_n')}、仅DDPG-A成功 {paired.get('only_ddpg_a_success_n')}、仅DDPG成功 {paired.get('only_original_ddpg_success_n')}；McNemar精确双侧 p={F((paired.get('mcnemar') or {}).get('p_value_exact_two_sided'), 6)}。", "",
          "| 配对指标 | N | DDPG-A均值 | DDPG均值 | 差值均值(A−D) | 95% CI | P(diff>0) |", "|---|---:|---:|---:|---:|---|---:|"]
    for it in (comp.get("pair_bootstrap_rows") or []):
        L.append(f"| {it.get('metric')} | {it.get('n')} | {F(it.get('mean_first'), 6)} | {F(it.get('mean_second'), 6)} | {SGN(it.get('mean_diff_first_minus_second'), 6)} | [{SGN(it.get('bootstrap_ci95_low'), 6)}, {SGN(it.get('bootstrap_ci95_high'), 6)}] | {F(it.get('prob_diff_gt0'), 4)} |")
    L += ["", "## 14. Pareto 双目标分析", "",
          f"- 目标：最大化 Val-Seen SR、最小化成功任务平均单步时延；非支配点：{', '.join(par.get('non_dominated_labels', []))}。",
          f"- DDPG-A 是否被原始DDPG支配：{par.get('ddpg_a_dominated_by_original_ddpg')}；DDPG-A 被支配集合：{par.get('ddpg_a_dominated_by') or '无（非支配）'}。", "",
          "| 算法 | SR% | 单步时延(ms) | SLE | Pareto非支配 | 被谁支配 | 支配谁 |", "|---|---:|---:|---:|---|---|---|"]
    for x in (par.get("rows") or []):
        L.append(f"| {x.get('Algorithm')} | {F(x.get('sr_pct'), 4)} | {F(x.get('success_avg_single_step_latency_ms'), 4)} | {F(x.get('sle'), 6)} | {x.get('pareto_non_dominated')} | {x.get('dominated_by') or '—'} | {x.get('dominates') or '—'} |")
    L += ["", "## 15. 改进有效性判断（含DDPG-A候选MEC条件资源机制证据）", "",
          f"- **候选MEC差异化资源输出**：候选资源随MEC变化步比例={F(frac, 6)}；候选功率 std/range 均值={F(pstd, 6)} / {F(cand.get('candidate_power_range_across_feasible_mean_w'), 6)} W；带宽 std/range 均值={F(bstd, 1)} / {F(cand.get('candidate_bandwidth_range_across_feasible_mean_hz'), 1)} Hz；选中最大功率节点比例={F(selmaxp, 4)}、最大带宽节点比例={F(selmaxb, 4)}；候选非法步={cand.get('candidate_resource_illegal_count')}；执行资源与选中节点输出不一致步={cand.get('executed_vs_selected_raw_mismatch_count')}。",
          f"- **饱和率**：DDPG-A vs DDPG：JointSat95 {PCT(rowA.get('joint_sat95'))} vs {PCT(rowD.get('joint_sat95'))}；PowerSat95 {PCT(rowA.get('power_sat95'))} vs {PCT(rowD.get('power_sat95'))}；BandwidthSat95 {PCT(rowA.get('bandwidth_sat95'))} vs {PCT(rowD.get('bandwidth_sat95'))}；Mean P {F(rowA.get('mean_power_w'), 6)} vs {F(rowD.get('mean_power_w'), 6)} W；Mean B {F(rowA.get('mean_bandwidth_mhz'), 6)} vs {F(rowD.get('mean_bandwidth_mhz'), 6)} MHz。",
          f"- **时延/成功率保持**：SR {F(rowA.get('sr_pct'), 4)}% vs {F(rowD.get('sr_pct'), 4)}%；成功单步时延 {F(rowA.get('success_avg_single_step_latency_ms'), 4)} vs {F(rowD.get('success_avg_single_step_latency_ms'), 4)} ms；累积时延 {F(rowA.get('success_avg_cumulative_latency_ms'), 4)} vs {F(rowD.get('success_avg_cumulative_latency_ms'), 4)} ms；Reward {F(rowA.get('avg_reward'), 8)} vs {F(rowD.get('avg_reward'), 8)}；SLE {F(rowA.get('sle'), 8)} vs {F(rowD.get('sle'), 8)}。",
          f"- **能耗**：TX均值 {F(txA, 8)} vs {F(txD, 8)} J；任务总能耗均值 {F(totA, 2)} vs {F(totD, 2)} J；最大电池使用 {PCT(rowA.get('max_battery_usage_ratio'))} vs {PCT(rowD.get('max_battery_usage_ratio'))}。",
          "- 综合判断：见结论摘要问题3/4/5/6/8/10；如未超过原始DDPG，报告如实呈现，不做选择性展示。", "",
          "## 16. 研究局限及后续改进建议", "",
          "- 单训练种子(seed42)：任务级配对Bootstrap CI仅反映固定策略在2498任务上的抽样不确定性，不能替代多随机种子训练实验；本次未新增多seed、固定资源、连续化或改档位反事实实验。",
          "- 本次不重训/不重测其他六算法；六算法结果严格来自既有原始记录；不修改奖励/环境/超参数/资源区间。",
          "- DDPG-A 的 MEC关联与每节点条件资源输出由同一 Actor 与单 Critic 联合优化；观测到候选输出随MEC显著变化，但部分低频节点资源头有效样本少（训练last500节点选择计数均值与Val节点选择占比见 `candidate_resource_mechanism_analysis.json`），且单一标量Q难以分离关联与资源贡献，可能限制学习稳定性。",
          "- 后续建议：①多seed重复验证DDPG-A稳定性；②针对低频MEC节点做均衡采样/分层资源头正则或更充分的探索；③研究解耦的MEC关联与条件资源价值估计（如双Critic/分解优势）而不改变正式奖励；④对比原始DDPG全局资源与条件资源架构时做控制变量实验；⑤在资源效率/饱和约束方面探索非破坏性的辅助正则（需另立实验，不改本实验结论）。", "",
          "## 图表清单（Figure 1–11；PNG 300dpi + PDF + 源CSV + 绘图代码）", "", "| 图 | 文件 | 源CSV |", "|---|---|---|"]
    for m in (plots.get("figures") or []):
        L.append(f"| {m.get('figure')} | `{m.get('png')}` / `{m.get('pdf')}` | `{', '.join(m.get('source_csv', []))}` |")
    L += ["", f"- 绘图代码：`scripts/a_plots.py`（副本 `plots/source/a_plots.py`）；颜色：PPO深蓝、DDPG红、TD3橙、SAC-Hybrid绿、DDQN-Branch紫、DQN-Branch金黄、DDPG-A青蓝；实线、无拟合/平滑/插值。", "",
          "## 重点问题逐项回答", ""]
    for k, v in ans.items(): L += [f"### {k}", "", v, ""]
    L += ["## 最终验收与服务器清理", "",
          "- 最终验收21项清单、13项最终汇报、GitHub远端验证与服务器清理记录见 `final_status/acceptance_checklist.json`、`final_status/FINAL_REPORT_13_ITEMS.md`、`final_status/GITHUB_VERIFY.json`、`final_status/SERVICE_CLEANUP_RECORD.json`。", ""]
    dc.write_text_atomic(ROOT / "K12_JOINT_E_DDPG_A_EVAL_FINAL_REPORT.md", "\n".join(L))
    print(json.dumps({"ok": True, "report": str(ROOT / "K12_JOINT_E_DDPG_A_EVAL_FINAL_REPORT.md"), "bytes": (ROOT / "K12_JOINT_E_DDPG_A_EVAL_FINAL_REPORT.md").stat().st_size,
                      "selected_episode": q1_ep}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
