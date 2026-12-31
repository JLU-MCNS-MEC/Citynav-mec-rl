#!/usr/bin/env python3
"""Stage1A independent DDQN-Branch completion analysis, report and Fig1 (4000 vs 6000)."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import s_common as dc
import s_analysis as sa
import s_train_export as ste
def main():
    a="ddqn_branch"; rows=sa.load_rows(sa.HIST[a]); eps=[int(r.get("episode",-1)) for r in rows]
    if len(rows)!=6000 or eps!=list(range(1,6001)): raise SystemExit(f"history invalid n={len(rows)}")
    src=Path(dc.CONFIG["algorithms"][a]["source_history"]); sl=src.read_text(encoding="utf-8").splitlines(); cl=sa.HIST[a].read_text(encoding="utf-8").splitlines()[:4000]
    if sl!=cl: raise SystemExit("DDQN prefix modified")
    ws=[]
    for x,y in sa.WINDOWS:
        w=sa.window_metrics(rows,x,y); w["algorithm"]=a; w["Algorithm"]=dc.LABELS[a]; ws.append(w)
    flat=[]
    for r in ws:
        rr={k:v for k,v in r.items() if k not in ("mec_selection_counts","mec_selection_share","expert_selection_counts","power_slot_counts","power_slot_share","bandwidth_slot_counts","bandwidth_slot_share","missing_historically_unsaved_fields")}
        for k in ("mec_selection_counts","mec_selection_share","expert_selection_counts","power_slot_counts","power_slot_share","bandwidth_slot_counts","bandwidth_slot_share"): rr[k]=json.dumps(r[k],ensure_ascii=False)
        flat.append(rr)
    dc.write_csv(ROOT/"training/window_metrics_ddqn_branch.csv",flat)
    dc.write_json_atomic(ROOT/"training/window_metrics_ddqn_branch.json",{"time":dc.now_bjt(),"experiment":dc.EXP,"algorithm":a,"windows":ws})
    by={w["window"]:w for w in ws}; w3500=by["3501-4000"]; w4500=by["4501-5000"]; w5500=by["5501-6000"]
    def diff(u,v):
        keys=["avg_reward","sr","sr_pct","success_single_step_latency_ms","success_cumulative_latency_ms","sle_train","mean_power_w","mean_bandwidth_mhz","joint_sat95","joint_exact_max","max_node_share","node_entropy_norm","td_error_abs_mean","td_error_p95_mean","loss_q","q_mean","q_std","online_target_action_agreement_rate","online_target_mae_feasible","mean_total_service_energy_j"]
        return {k:(float(v[k])-float(u[k])) if (u.get(k) is not None and v.get(k) is not None) else None for k in keys}
    brows=sa.load_rows(sa.BASE[a]) if sa.BASE[a].exists() else []; b_last=sa.summary_raw(brows[-500:]) if brows else {}
    # rolling diagnostics
    r200=[]; r100=[]; s200=[]; l200=[]
    for i,row in enumerate(rows):
        sl=rows[max(0,i-199):i+1] if i>=199 else None
        r200.append(float(np.mean([float(x["episode_reward"]) for x in sl])) if sl else None)
        sl100=rows[max(0,i-99):i+1] if i>=99 else None
        r100.append(float(np.mean([float(x["episode_reward"]) for x in sl100])) if sl100 else None)
        s200.append(float(np.mean([1.0 if x.get("success") else 0.0 for x in sl])) if sl else None)
        if sl:
            ls=[sa.row_lat_success(x) for x in sl if x.get("success") and sa.row_lat_success(x) is not None]; l200.append(float(np.mean(ls)) if ls else None)
        else: l200.append(None)
    def slope(arr,tail=1000):
        xs=[i for i in range(len(arr)-tail,len(arr)) if arr[i] is not None]; ys=[arr[i] for i in xs]
        return float(np.polyfit(np.asarray(xs,float),np.asarray(ys,float),1)[0]) if len(xs)>=10 else None
    def mdd(arr):
        peak=-1e9; worst=0.0; at=None
        for i,v in enumerate(arr):
            if v is None: continue
            if v>peak: peak=v
            dd=peak-v
            if dd>worst: worst=dd; at=i+1
        return float(worst),at
    m200dd,at200=mdd(r200); m100dd,at100=mdd(r100)
    best500=max((float(np.mean([float(x["episode_reward"]) for x in rows[i:i+500]])),i+1) for i in range(0,5501,500))
    late={"m200_reward_slope_last1000_per_ep":slope(r200,1000),"m100_reward_slope_last1000_per_ep":slope(r100,1000),
      "m200_sr_slope_last1000_per_ep":slope(s200,1000),"m200_latency_slope_last1000_per_ep":slope(l200,1000),
      "m200_max_drawdown_ep200_6000":m200dd,"m200_max_drawdown_at_episode":at200,"m100_max_drawdown_ep100_6000":m100dd,"m100_max_drawdown_at_episode":at100,
      "best500_reward":best500[0],"best500_start_episode":best500[1],"last500_reward":w5500["avg_reward"],"best500_minus_last500":best500[0]-w5500["avg_reward"],
      "last500_minus_prev500_reward":w5500["avg_reward"]-by["5001-5500"]["avg_reward"],
      "last100_reward":float(np.mean([r["episode_reward"] for r in rows[-100:]])) if rows else None,
      "last100_sr":float(np.mean([1.0 if r.get("success") else 0.0 for r in rows[-100:]])),
      "last100_latency":sa.m([sa.row_lat_success(r) for r in rows[-100:] if r.get("success")]),
      "hard_collapse_detected":bool((w5500["avg_reward"]<w3500["avg_reward"]-0.05) or (w5500["sr"]<w3500["sr"]-0.10) or (w5500["success_single_step_latency_ms"] and w3500["success_single_step_latency_ms"] and w5500["success_single_step_latency_ms"]>w3500["success_single_step_latency_ms"]*1.25) or (m200dd>0.15))}
    branch={"power_slot_share_last500":w5500.get("power_slot_share"),"bandwidth_slot_share_last500":w5500.get("bandwidth_slot_share"),"mec_selection_share_last500":w5500.get("mec_selection_share"),
      "power_any_slot_gt_0.95":bool(w5500.get("power_slot_share") and max(w5500["power_slot_share"])>0.95),"bandwidth_any_slot_gt_0.95":bool(w5500.get("bandwidth_slot_share") and max(w5500["bandwidth_slot_share"])>0.95),
      "mec_ever_ignored_nodes":([i for i,x in enumerate(w5500.get("mec_selection_share") or []) if x==0.0]),
      "max_node_share_last500":w5500.get("max_node_share"),"node_entropy_norm_last500":w5500.get("node_entropy_norm"),
      "power_selection_entropy_last500":w5500.get("power_selection_entropy"),"bandwidth_selection_entropy_last500":w5500.get("bandwidth_selection_entropy"),
      "joint_action_coverage_last500":w5500.get("joint_action_coverage_episode_mean"),"feasible_action_coverage_last500":w5500.get("feasible_action_coverage_episode_mean")}
    base_info={"path":str(sa.BASE[a]),"rows":len(brows),"last500":b_last,
      "delta_last500_reward":(w5500["avg_reward"]-b_last.get("avg_reward")) if b_last else None,
      "delta_last500_sr_pct":(w5500["sr_pct"]-b_last.get("sr_pct")) if b_last else None,
      "delta_last500_latency":(w5500["success_single_step_latency_ms"]-b_last.get("success_single_step_latency_ms")) if b_last else None,
      "delta_last500_sle_train":(w5500["sle_train"]-b_last.get("sle_train")) if b_last else None}
    comp={"time":dc.now_bjt(),"experiment":dc.EXP,"algorithm":a,"training_completed_episode":6000,"done":dc.read_json(Path(dc.CONFIG["algorithms"][a]["run_dir"])/"DONE",{}),
      "prefix_ep1_4000_identical":True,"source_history_sha256":dc.sha256_file(src),"new_history_sha256":dc.sha256_file(sa.HIST[a]),
      "windows_3501_4000":w3500,"windows_4501_5000":w4500,"windows_5501_6000":w5500,
      "delta_4501_5000_minus_3501_4000":diff(w3500,w4500),"delta_5501_6000_minus_3501_4000":diff(w3500,w5500),"delta_5501_6000_minus_4501_5000":diff(w4500,w5500),
      "post4000_vs_prefix":{"1_4000":sa.window_metrics(rows,1,4000),"4001_6000":sa.window_metrics(rows,4001,6000),"5501_6000":w5500},
      "late_diagnostics":late,"branch_diagnostics":branch,"baseline":base_info,"all_windows":ws,
      "checkpoint_manifest":"training/checkpoint_manifest_ddqn_branch.json"}
    dc.write_json_atomic(ROOT/"training/comparison_ddqn_branch.json",comp)
    def f(v,n=6): return "—" if v is None else f"{float(v):.{n}f}"
    dr=comp["delta_5501_6000_minus_3501_4000"]
    L=["# Stage1A 完成报告 — K12-Joint-E-DDQN-Branch-6000（续训 Ep4001–6000）","",f"- 生成时间：{dc.now_bjt()}（北京时间）",
       f"- 运行状态：DDQN-Branch续训已完成；进度：6000/6000（新增2000/2000），DONE episode=6000 updates={comp['done'].get('updates')} global_step={comp['done'].get('global_step')}；当前阶段：Stage1A已导出；ETA：DQN-Branch仍训练，后续Dev-300/Val-Seen待执行。",
       "- 范围：DDQN-Branch Ep4000完整状态续训至Ep6000；前缀Ep1–4000与原始K12-Joint-E逐行一致；true Double DQN目标未改变；未新增闭环测试结果（C1/Val-Seen后续单独执行）。","",
       "## 最后500轮（Ep5501–6000）原始统计与对比","",
       "| 指标 | DDQN-Branch Ep5501-6000 | 3501-4000 | DDQN-Original last500 |","|---|---:|---:|---:|",
       f"| Avg Reward | {f(w5500['avg_reward'],8)} | {f(w3500['avg_reward'],8)} | {f(b_last.get('avg_reward'),8)} |",
       f"| SR% | {f(w5500['sr_pct'],4)} | {f(w3500['sr_pct'],4)} | {f(b_last.get('sr_pct'),4)} |",
       f"| 成功单步时延(ms) | {f(w5500['success_single_step_latency_ms'],4)} | {f(w3500['success_single_step_latency_ms'],4)} | {f(b_last.get('success_single_step_latency_ms'),4)} |",
       f"| 成功累积时延(ms) | {f(w5500['success_cumulative_latency_ms'],2)} | {f(w3500['success_cumulative_latency_ms'],2)} | {f(b_last.get('success_cumulative_latency_ms'),2)} |",
       f"| SLE_train | {f(w5500['sle_train'],8)} | {f(w3500['sle_train'],8)} | {f(b_last.get('sle_train'),8)} |",
       f"| Mean P(W) | {f(w5500['mean_power_w'],6)} | {f(w3500['mean_power_w'],6)} | — |",
       f"| Mean B(MHz) | {f(w5500['mean_bandwidth_mhz'],4)} | {f(w3500['mean_bandwidth_mhz'],4)} | — |",
       f"| JointSat95 | {f((w5500['joint_sat95'] or 0)*100,2)}% | {f((w3500['joint_sat95'] or 0)*100,2)}% | — |",
       f"| Mean总能耗(J) | {f(w5500['mean_total_service_energy_j'],4)} | {f(w3500['mean_total_service_energy_j'],4)} | — |",
       f"| Q mean / std | {f(w5500['q_mean'],6)} / {f(w5500['q_std'],6)} | {f(w3500['q_mean'],6)} / {f(w3500['q_std'],6)} | — |",
       f"| TD abs mean | {f(w5500['td_error_abs_mean'],6)} | {f(w3500['td_error_abs_mean'],6)} | — |",
       f"| Epsilon | {f(w5500['epsilon_mean'],6)} | {f(w3500['epsilon_mean'],6)} | — |","",
       f"- 3501–4000 → 5501–6000 Δ: Reward {dr['avg_reward']:+.6f}, SR {dr['sr_pct']:+.4f}pp, 单步时延 {dr['success_single_step_latency_ms']:+.4f} ms, SLE_train {dr['sle_train']:+.6f}",
       f"- 4501–5000 相对3501–4000 Δ Reward {comp['delta_4501_5000_minus_3501_4000']['avg_reward']:+.6f}, SR {comp['delta_4501_5000_minus_3501_4000']['sr_pct']:+.4f}pp",
       f"- 相对 DDQN-Original last500 Δ: Reward {base_info['delta_last500_reward']:+.6f}, SR {base_info['delta_last500_sr_pct']:+.4f}pp, 时延 {base_info['delta_last500_latency']:+.4f} ms, SLE_train {base_info['delta_last500_sle_train']:+.6f}","",
       "## 12窗口完整统计（原始算术平均，无平滑）","",
       "| 区间 | N | Avg Reward | SR% | 单步L(ms) | 成功累积L(ms) | SLE_train | Mean P(W) | Mean B(MHz) | JointSat95 | Q mean | Q std | TD abs | loss_q | Epsilon |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in ws:
        L.append(f"| {w['window']} | {w['n']} | {f(w['avg_reward'],8)} | {f(w['sr_pct'],4)} | {f(w['success_single_step_latency_ms'],4)} | {f(w['success_cumulative_latency_ms'],2)} | {f(w['sle_train'],8)} | {f(w['mean_power_w'],6)} | {f(w['mean_bandwidth_mhz'],4)} | {f((w['joint_sat95'] or 0)*100,2)}% | {f(w['q_mean'],6)} | {f(w['q_std'],6)} | {f(w['td_error_abs_mean'],6)} | {f(w['loss_q'],8)} | {f(w['epsilon_mean'],6)} |")
    L += ["","## 收敛与退化诊断","",
          f"- M200最后1000轮斜率={f(late['m200_reward_slope_last1000_per_ep'],10)}/ep；M200最大回撤={f(late['m200_max_drawdown_ep200_6000'],6)}（ep{late['m200_max_drawdown_at_episode']}）；best500={f(late['best500_reward'],6)}（起点ep{late['best500_start_episode']}）；best500−last500={f(late['best500_minus_last500'],6)}；last500−prev500={late['last500_minus_prev500_reward']:+.6f}；最后100轮 Reward={f(late['last100_reward'],6)}、SR={f(late['last100_sr']*100,2)}%、时延={f(late['last100_latency'],2)} ms；硬坍塌判定={late['hard_collapse_detected']}。",
          f"- Epsilon全程到达下限0.05；last500 epsilon均值={f(w5500['epsilon_mean'],6)}；Q/TD稳定性last500：q_std={f(w5500['q_std'],6)}，q_abs_max={f(w5500['q_abs_max'],6)}，TD abs={f(w5500['td_error_abs_mean'],6)}，TD P95={f(w5500['td_error_p95_mean'],6)}，loss_q={f(w5500['loss_q'],8)}，online-target动作一致率={f(w5500['online_target_action_agreement_rate'],4)}。",
          f"- 分支分布last500：power_slot_share={branch['power_slot_share_last500']}；bandwidth_slot_share={branch['bandwidth_slot_share_last500']}；MEC shares={branch['mec_selection_share_last500']}；max_node_share={f(branch['max_node_share_last500'],4)}；ignored_nodes={branch['mec_ever_ignored_nodes']}；power_single_slot>95%={branch['power_any_slot_gt_0.95']}；bandwidth_single_slot>95%={branch['bandwidth_any_slot_gt_0.95']}。",
          f"- 关键判断：Q1续训后是否提升：{'有提升' if dr['avg_reward']>0.005 else ('基本持平' if abs(dr['avg_reward'])<=0.005 else '下降')}（Reward {dr['avg_reward']:+.6f}）；Q2 SR变化 {dr['sr_pct']:+.4f}pp；Q3 单步时延变化 {dr['success_single_step_latency_ms']:+.4f} ms；Q4 后期坍塌/hard_collapse={late['hard_collapse_detected']}；Q5 Epsilon长期触界=否（下限0.05是既定衰减终点，非异常clamp）；Q6 MEC是否过度集中={'是' if (w5500['max_node_share'] or 0)>0.8 else '否'}；Q7 资源是否逼近上限：Mean P={f(w5500['mean_power_w'],4)}W, Mean B={f(w5500['mean_bandwidth_mhz'],4)}MHz, JointSat95={f((w5500['joint_sat95'] or 0)*100,2)}%；Q8 6000 vs 4000 训练指标净变化见上表，最终收益需结合Dev-300/Val-Seen。","",
          "## 产物","",
          "- 逐Episode: `training/per_episode_ddqn_branch.csv.gz`；滚动窗口: `training/rolling_m100/150/200_ddqn_branch.csv.gz`",
          "- 更新统计: `training/update_stats_ddqn_branch.json`, `training/update_sample_ddqn_branch.csv.gz`；资源/能量: `training/resource_energy_stats_ddqn_branch.csv`",
          "- 12窗口: `training/window_metrics_ddqn_branch.csv/.json`；完整对比: `training/comparison_ddqn_branch.json`",
          "- checkpoint manifest: `training/checkpoint_manifest_ddqn_branch.json`（含原Ep3500/4000与新Ep4500/5000/5500/6000及路径/SHA/完整状态字段）",
          "- 4000与6000对比图: `plots/figures/fig1_ddqn_branch_continuation.png/pdf`，源CSV `plots/source/fig1_ddqn_branch_continuation_source.csv`",
          "- 前缀验证: `training/prefix_history_verify_ddqn_branch.json`；续训加载报告: 服务器 run dir `resume_load_report.json`",""]
    dc.write_text_atomic(ROOT/"reports/STAGE1A_ddqn_branch_REPORT.md","\n".join(L))
    # Figure 1
    import s_plots as sp
    sp.setup(); td=sp.load_td(); sp.fig1(td)
    dc.write_json_atomic(ROOT/"plots/figures_manifest_stage1a.json",{"time":dc.now_bjt(),"experiment":dc.EXP,"figures":sp.MAN})
    print(json.dumps({"ok":True,"last500":{k:w5500.get(k) for k in ["avg_reward","sr_pct","success_single_step_latency_ms","sle_train","q_mean","q_std","td_error_abs_mean","epsilon_mean"]},"delta":{k:dr[k] for k in ["avg_reward","sr_pct","success_single_step_latency_ms","sle_train"]},"figure":[m["figure"] for m in sp.MAN]},ensure_ascii=False,indent=1))
    return 0
if __name__=="__main__": sys.exit(main())
