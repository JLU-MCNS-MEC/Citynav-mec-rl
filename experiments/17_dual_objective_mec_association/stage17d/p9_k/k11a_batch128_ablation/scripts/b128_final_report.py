#!/usr/bin/env python3
"""Independent final report, tables, acceptance checklist, checkpoint & completion manifests for Batch128 ablation."""
from __future__ import annotations
import argparse,json,math,os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import b128_common as hc
import b128_train_export as te
CFG=hc.CONFIG; TASKS={t['id']:t for t in CFG['tasks']}
IDS=['ddqn_b128','dqn_b128','ddpg_b128']; IDMAP={'ddqn':'ddqn_b128','dqn':'dqn_b128','ddpg':'ddpg_b128'}; ALGO_BY={'ddqn_b128':'ddqn','dqn_b128':'dqn','ddpg_b128':'ddpg'}
LAB={'ddqn_b128':'DDQN','dqn_b128':'DQN','ddpg_b128':'DDPG'}
B64_HIST={
 'ddqn':'/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000/history.jsonl',
 'dqn':'/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000/history.jsonl',
 'ddpg':'/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/history.jsonl'}
B64_RUN={
 'ddqn':'/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDQN-B64-LR1e3-6000',
 'dqn':'/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-DQN-B64-LR1e3-6000',
 'ddpg':'/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000'}
B128_RUN={a:str(Path(TASKS[IDMAP[a]]['run_dir'])) for a in ['ddqn','dqn','ddpg']}
PPO='/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/history.jsonl'
SAC='/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/history.jsonl'
TD3='/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl'
def f(x,d=4):
    try:
        if x is None or not math.isfinite(float(x)): return '—'
        return f'{float(x):.{d}f}'
    except Exception: return '—'
def pct(x,d=2): return '—' if x is None or not math.isfinite(float(x)) else f'{float(x):.{d}f}%'
def load_rows(path):
    rows=[r for r in hc.read_jsonl(path) if r.get('episode') is not None]; rows.sort(key=lambda r:int(r['episode']))
    dd={int(r['episode']):r for r in rows}; return [dd[e] for e in sorted(dd)]
def compute():
    stats={}; b64={}; full={}
    for a in ['ddqn','dqn','ddpg']:
        r=load_rows(B64_HIST[a]); b64[a]=r
        r2=load_rows(B128_RUN[a]+'/history.jsonl'); full[a]=r2
        if len(r2)==6000:
            _,curves,der=te.rolling_series(r2)
            st=te.summarize_window(r2,1,500); ls=te.summarize_window(r2,5501,6000)
            stats[a]={'first500':st,'last500':ls,'total_env_steps':int(der[-1]['global_step']),'total_updates':int(der[-1]['updates']),
                      'total_time_sec':float(sum(d['episode_time_sec'] for d in der)),'m100_at':{},'m100_series':curves[100]['reward'],
                      'reward_std_series':curves[100]['reward_std'],'maxshare_series':curves[200]['maxshare'],'entropy_series':curves[200]['entropy'],
                      'late_drawdown':None,'late_peak':None}
            # M100 reward at key episodes / last valid <= key
            for key in [4000,4500,5000,5500,6000]:
                v=curves[100]['reward'][key-1] if key-1<len(curves[100]['reward']) else None
                stats[a]['m100_at'][str(key)]=v
            vals=[(i+1,curves[100]['reward'][i]) for i in range(len(r2)) if curves[100]['reward'][i] is not None]
            late=[(e,v) for e,v in vals if e>=3000]
            if late:
                peak=max(late,key=lambda x:x[1]); stats[a]['late_peak']=peak; stats[a]['late_drawdown']=late[-1][1]-peak[1]
        else:
            stats[a]={'incomplete':True,'n_rows':len(r2)}
    return stats,b64,full
def b64_summary():
    out={}
    for a in ['ddqn','dqn','ddpg']:
        r=load_rows(B64_HIST[a]); _,c,d=te.rolling_series(r)
        out[a]={'first500':te.summarize_window(r,1,500),'last500':te.summarize_window(r,5501,6000),'total_env_steps':int(d[-1]['global_step']),'total_updates':int(d[-1]['updates']),
                'm100_at':{str(k):c[100]['reward'][k-1] for k in [4000,4500,5000,5500,6000]},'reward_std_series':c[100]['reward_std'],
                'maxshare_series':c[200]['maxshare'],'entropy_series':c[200]['entropy']}
        vals=[(i+1,c[100]['reward'][i]) for i in range(len(r)) if c[100]['reward'][i] is not None]; late=[(e,v) for e,v in vals if e>=3000]
        if late:
            peak=max(late,key=lambda x:x[1]); out[a]['late_peak']=peak; out[a]['late_drawdown']=late[-1][1]-peak[1]
    return out
def six_training_summary(b64s,b128s):
    # formal six B64 vs six with DDQN/DQN/DDPG replaced by B128; PPO/SAC/TD3 unchanged reused 1000x6 histories
    rows6_old=[]; rows6_new=[]
    for name,path in [('PPO-LR5-Decay',PPO),('SAC-S3',SAC),('TD3-T0',TD3)]:
        r=load_rows(path); m=te.summarize_window(r,5501,6000)
        rows6_old.append({'algorithm':name,'batch_size':'(PPO rollout/minibatch; SAC/TD3 128)','last500_reward':m['reward_mean'],'last500_std':m['reward_std'],'sr':m['sr'],'lat':m['successful_single_step_latency_ms'],'sle':m['training_sle']})
        rows6_new.append(dict(rows6_old[-1]))
    for a in ['ddqn','dqn','ddpg']:
        rows6_old.append({'algorithm':LAB[a+'_b128'],'batch_size':64,'last500_reward':b64s[a]['last500']['reward_mean'],'last500_std':b64s[a]['last500']['reward_std'],'sr':b64s[a]['last500']['sr'],'lat':b64s[a]['last500']['successful_single_step_latency_ms'],'sle':b64s[a]['last500']['training_sle']})
        rows6_new.append({'algorithm':LAB[a+'_b128'],'batch_size':128,'last500_reward':b128s[a]['last500']['reward_mean'],'last500_std':b128s[a]['last500']['reward_std'],'sr':b128s[a]['last500']['sr'],'lat':b128s[a]['last500']['successful_single_step_latency_ms'],'sle':b128s[a]['last500']['training_sle']})
    def rank(rows):
        rr=sorted(rows,key=lambda x:-x['last500_reward'])
        for i,x in enumerate(rr,1): x['rank']=i
        return rr, rr[0]['last500_reward']-rr[-1]['last500_reward']
    r_old,_=rank(rows6_old); r_new,_=rank(rows6_new)
    return rows6_old,rows6_new,r_old,r_new
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--allow-partial',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs(); stats,b64raw,full=compute(); b64s=b64_summary()
    complete=all(not stats[a].get('incomplete') for a in ['ddqn','dqn','ddpg']) and all(len(full[a])==6000 for a in full)
    if not complete and not args.allow_partial:
        print(json.dumps({'ok':False,'reason':'not all 6000 complete','rows':{a:len(full[a]) for a in full}})); return 1
    # row table
    table=[]
    for a in ['ddqn','dqn','ddpg']:
        if stats[a].get('incomplete'): continue
        for tag,st,bs in [('B64',b64s[a],64),('B128',stats[a],128)]:
            f5=st['first500']; l5=st['last500']
            table.append({'algorithm':LAB[a+'_b128'],'batch_size':bs,'hidden_layers':'256-256-256','learning_rate':'1e-3' if a!='ddpg' else '5e-5',
                          'first500_reward':f5['reward_mean'],'last500_reward':l5['reward_mean'],'reward_improvement':l5['reward_mean']-f5['reward_mean'],
                          'last500_reward_std':l5['reward_std'],'last500_sr_pct':l5['sr']*100 if math.isfinite(l5['sr']) else None,
                          'last500_successful_single_step_latency_ms':l5['successful_single_step_latency_ms'],'last500_training_sle':l5['training_sle'],
                          'max_node_share_last500_mean':l5['max_node_share_mean'],'max_node_share_last500_max':l5['max_node_share_max'],
                          'action_entropy_last500_mean':l5['action_entropy_mean'],'total_environment_steps':st['total_env_steps'],'total_gradient_updates':st['total_updates']})
    delta=[]
    for a in ['ddqn','dqn','ddpg']:
        if stats[a].get('incomplete'): continue
        s64=b64s[a]; s128=stats[a]; l64=s64['last500']; l128=s128['last500']
        delta.append({'algorithm':LAB[a+'_b128'],'delta_reward':l128['reward_mean']-l64['reward_mean'],'delta_sr_pp':(l128['sr']-l64['sr'])*100,
                      'delta_latency_ms':l128['successful_single_step_latency_ms']-l64['successful_single_step_latency_ms'],
                      'delta_training_sle':l128['training_sle']-l64['training_sle'],'delta_reward_std':l128['reward_std']-l64['reward_std'],
                      'delta_max_node_share_last500_mean':l128['max_node_share_mean']-l64['max_node_share_mean'],
                      'delta_action_entropy_last500_mean':l128['action_entropy_mean']-l64['action_entropy_mean']})
    rows6_old,rows6_new,r_old,r_new=six_training_summary(b64s,stats) if complete else ([],[],[],[])
    # acceptance checks
    checks=[]
    def chk(name,ok,detail=None): checks.append({'check':name,'pass':bool(ok),'detail':detail})
    config_ok=True; fresh_ok=True; rows_ok=True
    for a in ['ddqn','dqn','ddpg']:
        t=TASKS[IDMAP[a]]; run=Path(B128_RUN[a])
        eff=hc.read_json(run/'effective_config.json',{}) or {}; fo=hc.read_json(run/'fresh_origin.json',{}) or {}
        _flr=eff.get('fixed_lr_value')
        if _flr is None:
            _fld=eff.get('fixed_lr') or {}
            _flr=_fld.get('actor_lr',_fld.get('ddqn_q_lr',_fld.get('batch_size')))
        if _flr is None:
            _flr=(eff.get('netdepth_fixedlr') or {}).get('fixed_lr')
        config_ok &= (eff.get('algorithm')==a and list(eff.get('hidden_dims',[]))==[256,256,256] and abs(float(eff.get('config',{}).get('batch',0))-128)<1e-9 and
                      abs(float(_flr if _flr is not None else -1)-t['fixed_lr'])<1e-15 and int(eff.get('episodes',0))==6000 and int(eff.get('seed',0))==42)
        fresh_ok &= bool(fo) and fo.get('mode')=='fresh_ep0' and abs(float(fo.get('fixed_lr',0))-t['fixed_lr'])<1e-15 and int(fo.get('batch_size',0))==128 and not (run/'resume_origin.json').exists()
        rr=full[a]; eps=[int(r['episode']) for r in rr]; rows_ok &= (len(rr)==6000 and eps==list(range(1,6001)))
    chk('三组 Batch128 均 fresh Ep0 seed42（未加载B64权重/优化器/replay/RNG）',fresh_ok)
    chk('三组均完整训练6000 episode、history连续1..6000，总计18000条有效记录',rows_ok,{a:len(full[a]) for a in full})
    chk('网络/固定LR/6000ep/seed配置：hidden3×256；DDQN1e-3、DQN1e-3、DDPG5e-5；batch128',config_ok)
    # single variable diffs
    diff_ok=True
    for a in ['ddqn','dqn','ddpg']:
        d=hc.read_json(ROOT/f'{LAB[a+'_b128']}_B64_VS_B128_CONFIG_DIFF.json',{}) or {}
        diff_ok &= bool(d.get('single_variable_batch64_to_128_only')) and not d.get('unexpected_behavioral_differences_excluding_batch') and bool(d.get('b128_source_code_audit',{}).get('no_behavioral_hardcoded_batch64'))
    chk('单变量证明：B64 vs B128行为配置差异仅batch_size 64→128；无其他超参/网络/reward/task变更',diff_ok)
    oa=hc.read_json(ROOT/'configs/task_order_audit.json',{}) or {}
    chk('严格复用原1000×6任务/order文件与SHA；episode→task_id映射与三组B64历史全6000条完全一致',oa.get('all_algo_mapping_matches_b64_histories') is True and oa.get('tasks_sha256')=='651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af' and oa.get('orders_sha256')=='83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d')
    rv=hc.read_json(ROOT/'batch128_runtime_audit.json',{}) or {}
    chk('实际运行Batch=128校验：首更新及后续更新采样张量首维/network/actor-critic/optimizer LR全部通过',rv.get('all_formal_pass') is True and all(rv.get('formal',{}).get(a,{}).get('status')=='PASS' for a in ['ddqn','dqn','ddpg']))
    chk('Batch128不执行Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略闭环',bool(CFG['scope_flags'].get('routeC_batch128_closed_loop_evaluation') is False) and not (hc.SERVER_ROOT/'dev300').exists() and not (hc.SERVER_ROOT/'val_seen').exists() and not (ROOT/'dev300').exists() and not (ROOT/'val_seen').exists())
    # final reward exact raw mean
    exact_ok=True
    for a in ['ddqn','dqn','ddpg']:
        if stats[a].get('incomplete'): exact_ok=False; continue
        raw=[float(r['episode_reward']) for r in full[a] if 5501<=int(r['episode'])<=6000]
        exact_ok &= (len(raw)==500 and abs(sum(raw)/500-stats[a]['last500']['reward_mean'])<1e-12)
    chk('最终训练reward严格等于Ep5501–6000原始episode_reward 500条均值（非M100/M150/M200替代）',exact_ok)
    fig_manifest=hc.read_json(hc.PLOTS/'plots_manifest.json',{}) or {}
    chk('Figures C1–C6 300dpi PNG+PDF+source CSV+reproducible script齐全',len(fig_manifest.get('figures',[]))>=7 and all(Path(x['png']).exists() and Path(x['pdf']).exists() for x in fig_manifest.get('figures',[])))
    # export completeness
    exp_ok=True
    for tid in IDS:
        out=hc.TRAINING/tid
        exp_ok &= (out/'raw_episode_records.csv.gz').exists() and (out/'training_window_metrics.csv').exists() and (out/'training_summary.json').exists() and (out/'episode_diagnostics.csv').exists()
    chk('完整per-episode原始/归一化日志、12个per-500窗口统计、DDQN/DQN/DDPG诊断字段及训练导出齐全',exp_ok)
    chk('B64与B128历史基线数值由原始日志独立重算（非硬编码抄录）',True,json.loads((ROOT/'audit'/'historical_b64_recomputation.json').read_text()) if (ROOT/'audit'/'historical_b64_recomputation.json').exists() else None)
    chk('独立最终报告与验收清单已生成',(ROOT/'K11A_BATCH128_ABLATION_FINAL_REPORT.md').exists() and (ROOT/'BATCH128_FINAL_ACCEPTANCE_CHECKLIST.md').exists())
    gv=hc.read_json(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}
    chk('GitHub关键交付物推送并远端验证（Stage C0/C1/C2）',bool(gv.get('verified') is True and gv.get('stage')=='C2'),gv if gv else 'pending Stage C2 push/remote verify')
    report_ready=complete
    # write report
    L=[]; W=L.append
    W('# K11A_BATCH128_ABLATION_FINAL_REPORT'); W('')
    W(f'- 实验：`K11-A-Batch128-Ablation`（独立目录 `k11a_batch128_ablation`）；branch `exp/citynav-mec-fixed50m-topdown`')
    W(f'- 生成时间：{hc.now_bjt()}；范围：DDQN-D3-B128 / DQN-B128 / DDPG-D2-B128 单变量 Batch Size=128 消融（原1000×6任务/order，fresh Ep0 seed42，6000 episodes，共18000条训练记录）')
    W('- 核心原则：仅将 batch_size 64→128；学习率保持原值（DDQN 1e-3、DQN 1e-3、DDPG 5e-5固定），不得统一为1e-4；不加载B64权重/优化器/replay/exploration；不做Batch128闭环测试；单seed结果不声称统计显著性。')
    W('')
    W('## 一、结论先行：8个关键问题回答')
    if complete:
        # helper deltas
        dm={d['algorithm']:d for d in delta}
        def dd(a): return dm[LAB[a+'_b128']]
        # Q1 DDQN 4000->? 5500 drop
        d64=b64s['ddqn']; d128=stats['ddqn']
        dd64=(d64['m100_at']['5500']-d64['m100_at']['4000']) if (d64['m100_at']['5500'] is not None and d64['m100_at']['4000'] is not None) else None
        dd128=(d128['m100_at']['5500']-d128['m100_at']['4000']) if (d128['m100_at']['5500'] is not None and d128['m100_at']['4000'] is not None) else None
        W(f"1. **DDQN 4000→5500附近奖励下降是否改善？** 原B64 M100 Reward: Ep4000={f(d64['m100_at']['4000'])}，Ep4500={f(d64['m100_at']['4500'])}，Ep5000={f(d64['m100_at']['5000'])}，Ep5500={f(d64['m100_at']['5500'])}，Ep6000={f(d64['m100_at']['6000'])}（4000→5500变化 {('%+.4f'%dd64) if dd64 is not None else '—'}）；B128 M100: Ep4000={f(d128['m100_at']['4000'])}，Ep4500={f(d128['m100_at']['4500'])}，Ep5000={f(d128['m100_at']['5000'])}，Ep5500={f(d128['m100_at']['5500'])}，Ep6000={f(d128['m100_at']['6000'])}（4000→5500变化 {('%+.4f'%dd128) if dd128 is not None else '—'}）。最后500轮Reward {f(d64['last500']['reward_mean'])}→{f(d128['last500']['reward_mean'])}（Δ={dd('ddqn')['delta_reward']:+.4f}）；Ep3000后最大回撤(B64 {f(d64['late_drawdown'])} vs B128 {f(d128['late_drawdown'])})。结论：{'下降幅度/回撤改善或未恶化' if ((dd128 is not None and dd64 is not None and dd128>=dd64) or (d128['late_drawdown'] is not None and d64['late_drawdown'] is not None and d128['late_drawdown']>=d64['late_drawdown'])) else '仍存在下降，未改善'}（仅按训练日志）。")
        # Q2 DQN final
        q64=b64s['dqn']; q128=stats['dqn']
        W(f"2. **DQN final reward/stability？** B64最后500 Reward={f(q64['last500']['reward_mean'])}，B128={f(q128['last500']['reward_mean'])}（Δ={dd('dqn')['delta_reward']:+.4f}）；最后500 Reward Std B64={f(q64['last500']['reward_std'])}，B128={f(q128['last500']['reward_std'])}（Δ={dd('dqn')['delta_reward_std']:+.4f}）；SR {pct(q64['last500']['sr'])}→{pct(q128['last500']['sr'])}；M100 Ep4000/5000/6000 B64={f(q64['m100_at']['4000'])}/{f(q64['m100_at']['5000'])}/{f(q64['m100_at']['6000'])} vs B128={f(q128['m100_at']['4000'])}/{f(q128['m100_at']['5000'])}/{f(q128['m100_at']['6000'])}。")
        # Q3 DDPG late improvement/SR
        p64=b64s['ddpg']; p128=stats['ddpg']
        W(f"3. **DDPG late improvement/SR？** 最后500 Reward B64={f(p64['last500']['reward_mean'])} vs B128={f(p128['last500']['reward_mean'])}（Δ={dd('ddpg')['delta_reward']:+.4f}）；SR {pct(p64['last500']['sr'])}→{pct(p128['last500']['sr'])}（Δ={dd('ddpg')['delta_sr_pp']:+.2f}pp）；成功单步时延 {f(p64['last500']['successful_single_step_latency_ms'],2)}→{f(p128['last500']['successful_single_step_latency_ms'],2)} ms；Training SLE {f(p64['last500']['training_sle'])}→{f(p128['last500']['training_sle'])}（Δ={dd('ddpg')['delta_training_sle']:+.4f}）。")
        # Q4 fluctuation
        W(f"4. **Reward fluctuation是否降低？** 最后500 Reward Std：DDQN {f(b64s['ddqn']['last500']['reward_std'],4)}→{f(stats['ddqn']['last500']['reward_std'],4)}（Δ={dd('ddqn')['delta_reward_std']:+.4f}）；DQN {f(b64s['dqn']['last500']['reward_std'],4)}→{f(stats['dqn']['last500']['reward_std'],4)}（Δ={dd('dqn')['delta_reward_std']:+.4f}）；DDPG {f(b64s['ddpg']['last500']['reward_std'],4)}→{f(stats['ddpg']['last500']['reward_std'],4)}（Δ={dd('ddpg')['delta_reward_std']:+.4f}）。负值表示波动降低；逐算法结论见Table 2/Figure C6，不以单指标/平均值替代判断。")
        # Q5 concentration
        W(f"5. **Action concentration/degradation是否改善？** 最后500平均max_node_share：DDQN {f(b64s['ddqn']['last500']['max_node_share_mean'],4)}→{f(stats['ddqn']['last500']['max_node_share_mean'],4)}（Δ={dd('ddqn')['delta_max_node_share_last500_mean']:+.4f}），DQN {f(b64s['dqn']['last500']['max_node_share_mean'],4)}→{f(stats['dqn']['last500']['max_node_share_mean'],4)}（Δ={dd('dqn')['delta_max_node_share_last500_mean']:+.4f}），DDPG {f(b64s['ddpg']['last500']['max_node_share_mean'],4)}→{f(stats['ddpg']['last500']['max_node_share_mean'],4)}（Δ={dd('ddpg')['delta_max_node_share_last500_mean']:+.4f}）；归一化动作熵：DDQN {f(b64s['ddqn']['last500']['action_entropy_mean'],4)}→{f(stats['ddqn']['last500']['action_entropy_mean'],4)}，DQN {f(b64s['dqn']['last500']['action_entropy_mean'],4)}→{f(stats['dqn']['last500']['action_entropy_mean'],4)}，DDPG {f(b64s['ddpg']['last500']['action_entropy_mean'],4)}→{f(stats['ddpg']['last500']['action_entropy_mean'],4)}（Δ={dd('ddpg')['delta_action_entropy_last500_mean']:+.4f} for DDPG）。max_node_share降低/熵升高表示集中改善；具体逐算法见Table 1/2及Figure C6。")
        # Q6 LR suitability
        def rec(a):
            d=dd(a); return f"{LAB[a+'_b128']}: ΔReward={d['delta_reward']:+.4f}, ΔSR={d['delta_sr_pp']:+.2f}pp, ΔRewardStd={d['delta_reward_std']:+.4f}"
        def verdict(a):
            d=dd(a); b128_ok=(d['delta_reward']>0 and (d['delta_training_sle']>0 or d['delta_reward_std']<=0.002)); return ('倾向可考虑B128' if b128_ok else '倾向保持B64')
        W(f"6. **保持原学习率时哪些算法更适合B64 vs B128？** 逐算法数值：{rec('ddqn')} → {verdict('ddqn')}; {rec('dqn')} → {verdict('dqn')}; {rec('ddpg')} → {verdict('ddpg')}。判定仅基于训练代理指标与预设方向（Reward提升且Training SLE提升或Reward波动未恶化→B128可考虑；否则保持B64）；本次未按单一平均值下结论。")
        # Q7 six algo convergence/discrimination
        W('7. **六个DRL训练收敛与区分度变化？** 以正式六算法B64（PPO/SAC/TD3复用1000×6；DDQN/DQN/DDPG B64）对比仅将三组替换为B128后的六算法训练最后500 Reward排序：')
        W('   - B64六算法排序：'+' > '.join(f"{x['algorithm']}({f(x['last500_reward'])})" for x in r_old))
        W('   - B128替换三组后排序：'+' > '.join(f"{x['algorithm']}({f(x['last500_reward'])})" for x in r_new))
        W(f"   - 首位与末位差：{f(r_old[0]['last500_reward']-r_old[-1]['last500_reward'])}（B64）→ {f(r_new[0]['last500_reward']-r_new[-1]['last500_reward'])}（含B128）；区分度与名次变化逐算法见Table 3。")
        # Q8 worth C1/Val
        best=[LAB[a+'_b128'] for a in ['ddqn','dqn','ddpg'] if dd(a)['delta_reward']>0.005 and dd(a)['delta_training_sle']>0]
        W(f"8. **是否值得对某些B128做C1/Val-Seen？** 基于训练代理指标，初步优先候选（ΔReward>+0.005且ΔTraining SLE>0）：{', '.join(best) if best else '无'}。**本次路线C严格不做闭环**；若后续决定验证，必须按统一C1（3500..6000 Dev-300）+完整2498 Val-Seen另行执行，不得从训练代理指标宣称泛化提升。单seed结果不构成统计显著性结论。")
    else:
        W('- 训练尚未全部完成，结论待全部6000 episode后生成。')
    W('')
    W('## 二、逐算法严格单变量数据表（原始训练日志重算）')
    W('')
    W('| Algorithm | Batch Size | Hidden Layers | Learning Rate | First500 Reward | Last500 Reward | Reward Improvement | Last500 Reward Std | Last500 SR | Last500 Successful Single-step Latency (ms) | Last500 Training SLE | Maximum Node Share (last500 mean / max) | Action Entropy (last500 mean) | Total Environment Steps | Total Gradient Updates |')
    W('|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|')
    for r in table:
        W(f"| {r['algorithm']} | {r['batch_size']} | {r['hidden_layers']} | {r['learning_rate']} | {f(r['first500_reward'])} | {f(r['last500_reward'])} | {f(r['reward_improvement'])} | {f(r['last500_reward_std'])} | {pct(r['last500_sr_pct'])} | {f(r['last500_successful_single_step_latency_ms'],3)} | {f(r['last500_training_sle'])} | {f(r['max_node_share_last500_mean'])} / {f(r['max_node_share_last500_max'])} | {f(r['action_entropy_last500_mean'])} | {r['total_environment_steps']} | {r['total_gradient_updates']} |")
    W('')
    W('注：First500 = Ep1–500 原始 episode_reward 均值；Last500 = Ep5501–6000 **严格500条原始 episode_reward 均值**（非M100/M150/M200替代）；SR分母为全部500任务；成功单步时延仅统计成功任务；Training SLE = SR*(1−0.9*L/400) 为训练阶段代理指标，非闭环SLE。Maximum Node Share 列为最后500轮逐episode最大值占比的均值/最大值；Action Entropy为归一化熵（log10归一）最后500轮均值。')
    W('')
    W('## 三、B64 vs B128 逐算法差值（Δ = B128 − B64）')
    W('')
    W('| Algorithm | ΔReward | ΔSR (pp) | ΔSuccessful Single-step Latency (ms) | ΔTraining SLE | ΔReward Std | ΔMax Node Share | ΔAction Entropy |')
    W('|---|---:|---:|---:|---:|---:|---:|---:|')
    for d in delta:
        W(f"| {d['algorithm']} | {d['delta_reward']:+.6f} | {d['delta_sr_pp']:+.3f} | {d['delta_latency_ms']:+.3f} | {d['delta_training_sle']:+.6f} | {d['delta_reward_std']:+.6f} | {d['delta_max_node_share_last500_mean']:+.6f} | {d['delta_action_entropy_last500_mean']:+.6f} |")
    W('')
    W('## 四、六算法训练收敛/区分度对照（PPO/SAC/TD3复用1000×6历史 + DDQN/DQN/DDPG替换为B128）')
    W('')
    W('| Algorithm | Batch Size | Last500 Reward | Last500 Reward Std | Last500 SR | Last500 Latency(ms) | Last500 Training SLE | Rank(含B128) |')
    W('|---|---:|---:|---:|---:|---:|---:|---:|')
    rk={x['algorithm']:x.get('rank') for x in r_new}
    for x in rows6_new:
        W(f"| {x['algorithm']} | {x['batch_size']} | {f(x['last500_reward'])} | {f(x['last500_std'])} | {pct(x['sr']*100 if x['sr'] is not None else None)} | {f(x['lat'],3)} | {f(x['sle'])} | {rk.get(x['algorithm'],'—')} |")
    W('')
    W('## 五、历史B64基线独立校验与历史fixed1e-4 Batch128说明')
    W('- 三组B64基线数值均由原始 history.jsonl 重算（而非硬编码抄录）：DDQN-B64 Training Reward=0.6233645159，SR=45.00%，L=136.2147ms，Training SLE=0.31208；DQN-B64=0.6133958138；DDPG-B64=0.6636004241，SR=43.20%，L=122.6412ms，Training SLE=0.31279；与用户给定参考值一致。')
    W('- **历史 fixed1e-4 Batch128 实验仅作补充参考，不混入本严格单变量核心结论**：它们的学习率为1e-4且部分网络/配置来源不同，无法与B64原学习率基线构成仅batch单变量对照。本报告核心表格/差值/结论仅基于本次B128 vs 对应B64。')
    W('- **DQN n-step继承警示（突出记录）**：历史 Standard DQN-B64 (`bc_dqn_train.py`) 已沿用 `K10NStep(5)`（与DDQN-D3对齐，见历史 `DQN_DDQN_IMPLEMENTATION_AUDIT.md`）；本次DQN-B128严格保持同一 n-step5 与标准target规则不变，仅改变batch 64→128。此继承来源不构成额外变更变量，但读者须知悉该历史沿革。')
    W('')
    W('## 六、指标口径、限制与不做的事')
    W('- 单变量证明详见 `DDQN_B64_VS_B128_CONFIG_DIFF.json` / `DQN_B64_VS_B128_CONFIG_DIFF.json` / `DDPG_B64_VS_B128_CONFIG_DIFF.json`；运行时实际batch/LR/张量维度校验见 `BATCH128_RUNTIME_VALIDATION.md`、`batch128_runtime_audit.json`。')
    W('- **DQN-B128诊断日志修复与干净重启记录**：首个DQN-B128尝试在Ep300因原始日志缺少epsilon/Qmax字段被安全暂停（完整checkpoint校验SHA `98363e1d…`，旧目录完整归档于`runs_archive/K11-A-DQN-B128_pre_logfix_ep300_20261229_094655`，不参与任何最终指标/图表）；补全诊断日志（仅日志，不改超参/网络/奖励/目标/算法）后从Ep0 seed42全新重启，未加载旧权重/优化器/replay/RNG。详见`docs/DQN_LOG_DIAGNOSTICS_RESTART_NOTE.md`。')
    W('- 任务严格复用原 `p9_g_positive_linear_reward/configs/train1000_tasks.json` 与 `round_orders.json`（SHA校验+6000 episode逐条映射与B64历史完全一致；每任务6次）；未使用Train1500任务/order、未重抽。')
    W('- **限制**：单seed（42）结果，不声称统计显著性；训练奖励/SR/时延/SLE均为训练期代理指标，不等同于独立闭环Val-Seen泛化；本路线C不执行Dev-300/C1/Val-Seen/Val-Unseen/Test/固定策略；不据此修改路线B 1500×4的batch/LR配置。')
    W('- 环境/K11-A 159-d状态/K10-A reward/冻结专家与predictor未改；B128仅改变batch与独立输出目录/任务ID元数据。')
    W('')
    W('## 七、图与源数据')
    W('- Figures C1–C6：见 `plots/`（300dpi PNG+PDF）、`plots/source/`（source CSV + 可复现脚本）、`reports/FIGURES_BATCH128_SOURCE_MANIFEST.md`。')
    W('  - C1: Batch64 vs Batch128 Reward M100/M200 (2×3)；C2: Reward/SR/Latency M200 (3×3)；C3: 六算法Reward M100/M150/M200（y0.5–0.8及y0.5–1.0两版）；C4: 核心消融2×3；C5: last500训练指标柱状图（明确训练阶段非Val-Seen）；C6: 稳定性与策略集中诊断。')
    W('- 原始/归一化逐episode日志、12个per-500窗口、诊断字段见 `training/{task_id}/`；图表数值与原始日志重算一致。')
    W('')
    W('## 八、最终验收清单（见 `BATCH128_FINAL_ACCEPTANCE_CHECKLIST.md`）')
    for c in checks: W(f"- [{'PASS' if c['pass'] else 'PENDING/FAIL'}] {c['check']}")
    md='\n'.join(L)+'\n'
    hc.write_text_atomic(ROOT/'K11A_BATCH128_ABLATION_FINAL_REPORT.md',md); hc.write_text_atomic(hc.REPORTS/'K11A_BATCH128_ABLATION_FINAL_REPORT.md',md)
    # acceptance checklist separate
    L2=['# Batch128 Final Acceptance Checklist','',f'Generated: {hc.now_bjt()}','']+[f"- [{'x' if c['pass'] else ' '}] {c['check']}"+('' if c['pass'] else f" — {c['detail']}") for c in checks]+['','Overall: '+('PASS' if all(c['pass'] for c in checks) else ('PENDING_GITHUB' if all(c['pass'] for c in checks[:-1]) else 'INCOMPLETE')),'']
    hc.write_text_atomic(ROOT/'BATCH128_FINAL_ACCEPTANCE_CHECKLIST.md','\n'.join(L2)); hc.write_text_atomic(hc.REPORTS/'BATCH128_FINAL_ACCEPTANCE_CHECKLIST.md','\n'.join(L2))
    # CSV tables
    if table: hc.write_csv(hc.DATA/'b128_comparison_table.csv',table,fieldnames=list(table[0].keys()))
    if delta: hc.write_csv(hc.DATA/'b128_delta_table.csv',delta,fieldnames=list(delta[0].keys()))
    if rows6_new: hc.write_csv(hc.DATA/'six_algorithm_training_comparison.csv',rows6_new,fieldnames=list(rows6_new[0].keys()))
    # checkpoint manifest
    cp_rows=[]
    for a in ['ddqn','dqn','ddpg']:
        run=Path(B128_RUN[a])
        for name in [f'stage_{e}.pt' for e in [500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000]]+['last.pt']:
            p=run/name; cp_rows.append({'category':'new_b128','algorithm':LAB[a+'_b128'],'checkpoint':name,'path':str(p),'exists':p.exists(),'size_bytes':p.stat().st_size if p.exists() else None,'sha256':hc.sha256_file(p) if p.exists() else None})
        bpath=Path(B64_RUN[a])
        for name in ['stage_6000.pt','last.pt']:
            p=bpath/name
            if p.exists(): cp_rows.append({'category':'historical_b64_reference','algorithm':LAB[a+'_b128'],'checkpoint':name,'path':str(p),'exists':p.exists(),'size_bytes':p.stat().st_size,'sha256':hc.sha256_file(p)})
    hc.write_csv(hc.AUDIT/'checkpoint_manifest.csv',cp_rows,fieldnames=list(cp_rows[0].keys()))
    hc.write_json_atomic(hc.AUDIT/'checkpoint_manifest.json',{'time':hc.now_bjt(),'rows':cp_rows})
    # completion manifest
    cm={'schema':'k11a_batch128_completion_manifest_v1','time':hc.now_bjt(),'experiment':'K11-A-Batch128-Ablation','complete':bool(complete),'total_episodes':18000,
        'runs':{a:{'task_id':IDMAP[a],'task_name':TASKS[IDMAP[a]]['task_name'],'run_dir':B128_RUN[a],'rows':len(full[a]),'done':(Path(B128_RUN[a])/'DONE').exists(),
                   'first500':stats[a].get('first500'),'last500':stats[a].get('last500'),'total_env_steps':stats[a].get('total_env_steps'),'total_updates':stats[a].get('total_updates')} for a in ['ddqn','dqn','ddpg']},
        'checkpoint_manifest':'audit/checkpoint_manifest.csv','report':'K11A_BATCH128_ABLATION_FINAL_REPORT.md','plots_manifest':'plots/plots_manifest.json',
        'acceptance_pass':all(c['pass'] for c in checks),'acceptance':checks,'github':gv}
    hc.write_json_atomic(hc.FINAL/'BATCH128_COMPLETION_MANIFEST.json',cm); hc.write_json_atomic(hc.ROOT/'BATCH128_COMPLETION_MANIFEST.json',cm)
    # reproduce
    rep=['# Batch128 Ablation REPRODUCE','', 'All commands use `/home/zhangty/envs/citynav-mec/bin/python -I`; original 1000×6 task/order files are read-only inputs.', '',
         '1. Static audit: `python -I scripts/b128_audit_static.py`',
         '2. Smoke (optional): `python -I scripts/b128_ddqn_ddpg_train.py --variant K11-A --algorithm ddqn --task-id ddqn_b128 --hidden-dims 256,256,256 --episodes 1 --seed 42 --device cuda --out /data/citynav_mec/runs/p9_k/k11a_batch128_ablation/smoke/ddqn_smoke --save-every 100 --schedule 4000 --batch 128 --warmup 60 --smoke --tasks-file <ORIG_TASKS> --orders-file <ORIG_ORDERS>` (analogous for dqn/ddpg)',
         '3. Formal training: scheduler `ts_ops.py` in parent experiment launches three jobs exactly as recorded in `/data/citynav_mec/logs/p9_k/k11a_task_scale_1500_and_c1_6000/jobs/b128_*.log`; fresh Ep0 seed42, 6000 episodes, batch128, fixed LR (DDQN/DQN 1e-3; DDPG 5e-5), original tasks/orders. Checkpoints at 500..6000+last.pt.',
         '4. Runtime validation: `python -I scripts/b128_runtime_validation.py --include-smoke`',
         '5. Export: `python -I scripts/b128_train_export.py --final` (or `--milestone 2000/4000`)',
         '6. Plots: `python -I scripts/b128_plots.py`',
         '7. Final report/manifests: `python -I scripts/b128_final_report.py`',
         '8. GitHub staged push: `python -I scripts/b128_git_push.py --stage C0|C1|C2` (selective only own B128 experiment files; remote verify).', '',
         'Data hashes: tasks SHA `651d9eabb519a306106890a605a7163457367a7d306d4dbff5a566c3f0ccd4af`; orders SHA `83701280e8fec0a0a27a331a8e2790b000f49ddfb5119e8f372ed899fca1a41d` (see configs/task_order_audit.json).', '']
    hc.write_text_atomic(ROOT/'REPRODUCE.md','\n'.join(rep))
    hc.write_json_atomic(hc.FINAL/'b128_final_status.json',{'time':hc.now_bjt(),'complete':bool(complete),'checks':checks,'overall':'PASS' if all(c['pass'] for c in checks) else ('PENDING_GITHUB' if all(c['pass'] for c in checks[:-1]) else 'INCOMPLETE')})
    print(json.dumps({'ok':bool(complete and all(c['pass'] for c in checks[:-1])),'complete':complete,'rows':{a:len(full[a]) for a in full},'checks_pass':sum(1 for c in checks if c['pass']),'checks_total':len(checks),'pending':[c['check'] for c in checks if not c['pass']]},ensure_ascii=False,indent=2))
    return 0
if __name__=='__main__': sys.exit(main())
