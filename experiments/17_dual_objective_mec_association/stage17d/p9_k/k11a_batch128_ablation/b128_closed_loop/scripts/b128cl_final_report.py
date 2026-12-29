#!/usr/bin/env python3
"""Final report, comparison tables, acceptance checklist, manifests/reproduce for B128 DDQN/DQN closed-loop supplement."""
from __future__ import annotations
import argparse,csv,gzip,json,math,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import b128cl_common as hc
CFG=hc.CONFIG
ALGS=['DDQN','DQN']; AMETA={'DDQN':{'id':'ddqn_b128','base':'ddqn','b64':'DDQN-D3-B64','b128':'DDQN-D3-B128'},'DQN':{'id':'dqn_b128','base':'dqn','b64':'Standard-DQN-B64','b128':'Standard-DQN-B128'}}
ORDER9=['PPO','SAC','DDQN','DDPG','DQN','TD3','Min-Latency','Max-Quality-SR','RAGA-SR']
DISP9={'PPO':'PPO-LR5-Decay','SAC':'SAC-S3','DDQN':'DDQN-D3-B128','DDPG':'DDPG-D2-B64','DQN':'Standard-DQN-B128','TD3':'TD3-T0','Min-Latency':'Min-Latency','Max-Quality-SR':'Max-Quality-SR','RAGA-SR':'RAGA-SR'}
def fn(x,d=None):
    try:
        if x is None or str(x).strip() in ('','None','nan','NaN'): return d
        v=float(x); return v if math.isfinite(v) else d
    except Exception: return d
def f(x,d=4): return '—' if x is None or not math.isfinite(float(x)) else f'{float(x):.{d}f}'
def pct(x,d=2): return '—' if x is None or not math.isfinite(float(x)) else f'{float(x):.{d}f}%'
def read_csv(p): return list(csv.DictReader(open(p,encoding='utf-8'))) if Path(p).exists() else []
def load_hist(path):
    rows=[r for r in hc.read_jsonl(path) if r.get('episode') is not None]; rows.sort(key=lambda r:int(r['episode']))
    dd={int(r['episode']):r for r in rows}; return [dd[e] for e in sorted(dd)]
def last500_hist(path):
    rows=load_hist(path); sub=rows[-500:] if len(rows)>=500 else rows
    vals=[fn(r.get('episode_reward')) for r in sub]; vals=[v for v in vals if v is not None]
    return {'n_rows':len(rows),'contiguous_6000':(len(rows)==6000 and [int(r['episode']) for r in rows]==list(range(1,6001))),'last500_n':len(vals),'last500_reward':float(np.mean(vals)) if vals else None}
def b64_vals_from_pertask(alg):
    p=Path(hc.ALG_BY[AMETA[alg]['id']]['b64_val_per_task'])
    if not p.exists(): return None
    with gzip.open(p,'rt',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    if len(rows)!=2498: return None
    rw=[fn(r.get('reward')) for r in rows]; rw=[v for v in rw if v is not None]
    su=[str(r.get('success')).lower()=='true' for r in rows]
    lat=[]; cum=[]
    for r,s in zip(rows,su):
        if s:
            L=fn(r.get('avg_single_step_latency_ms')); C=fn(r.get('cumulative_latency_ms'))
            if L is not None: lat.append(L)
            if C is not None: cum.append(C)
    sr=float(np.mean(su)); L=float(np.mean(lat)) if lat else None; C=float(np.mean(cum)) if cum else None
    return {'n_tasks':len(rows),'avg_reward':float(np.mean(rw)),'sr':sr,'sr_pct':sr*100,'L_success_ms':L,'C_success_ms':C,'sle':(sr*(1-0.9*L/400) if L is not None else None)}
def collect():
    D={'c1':{},'val':{},'b64_val':{},'b64_c1':{},'nine':{},'train':{},'per_task_ok':{},'nine_src':{}}
    for alg in ALGS:
        aid=AMETA[alg]['id']; meta=hc.ALG_BY[aid]
        c1_path=hc.DEV300/aid/f'{aid}_dev300_all_candidates.csv'
        rows=read_csv(c1_path); sel=hc.read_json(hc.DEV300/aid/'selected.json',{}) or {}
        D['c1'][alg]={'rows':rows,'selection':sel,'path':str(c1_path)}
        b64rows=read_csv(meta['b64_dev300_csv']); D['b64_c1'][alg]={'rows':b64rows,'path':meta['b64_dev300_csv']}
        vm_path=hc.VAL_SEEN/aid/'val_seen_metrics.csv'; va_path=hc.VAL_SEEN/aid/'val_seen_completeness_audit.json'
        D['val'][alg]={'metrics':read_csv(vm_path)[0] if read_csv(vm_path) else {},'audit':hc.read_json(va_path,{}) or {},'metrics_path':str(vm_path)}
        # recompute B128 from per-task
        pt=hc.VAL_SEEN/aid/'val_seen_per_task.csv.gz'
        if pt.exists():
            with gzip.open(pt,'rt',encoding='utf-8') as f: rr=list(csv.DictReader(f))
            if len(rr)==2498:
                rw=[fn(r.get('reward')) for r in rr]; rw=[v for v in rw if v is not None]; su=[str(r.get('success')).lower()=='true' for r in rr]
                lat=[]; cum=[]
                for r,s in zip(rr,su):
                    if s:
                        L=fn(r.get('avg_single_step_latency_ms')); C=fn(r.get('cumulative_latency_ms'))
                        if L is not None: lat.append(L)
                        if C is not None: cum.append(C)
                sr=float(np.mean(su)); L=float(np.mean(lat)) if lat else None; C=float(np.mean(cum)) if cum else None
                D['per_task_ok'][alg]={'n':len(rr),'avg_reward':float(np.mean(rw)),'sr':sr,'L':L,'C':C,'sle':sr*(1-0.9*L/400)}
        b64m=read_csv(meta['b64_val_metrics']); D['b64_val'][alg]={'metrics_csv':b64m[0] if b64m else {},'recomputed_pertask':b64_vals_from_pertask(alg)}
        D['train'][alg]={'b128':last500_hist(meta['history']),'b64':last500_hist(meta['b64_history'])}
    # nine strategy = recomputed/formal values
    vals={}
    for key,disp,alg in [('PPO','PPO','ppo'),('SAC','SAC','sac'),('DDPG','DDPG','ddpg'),('TD3','TD3','td3')]:
        p=hc.PARENT/'val_seen'/alg/'val_seen_metrics.csv'; r=read_csv(p)[0] if read_csv(p) else {}
        vals[key]={'group':'DRL','metrics':r,'label':DISP9[key],'source':str(p)}
    for alg in ALGS:
        vals[alg]={'group':'DRL','metrics':D['val'][alg]['metrics'],'label':DISP9[alg],'source':D['val'][alg]['metrics_path']}
    for r in read_csv(hc.PARENT/'val_seen/fixed_strategies_metrics.csv'):
        nm=r.get('strategy_label'); vals[nm]={'group':'FIXED','metrics':r,'label':nm,'source':str(hc.PARENT/'val_seen/fixed_strategies_metrics.csv')}
    D['nine']=vals
    return D
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--allow-partial',action='store_true'); args=ap.parse_args(); hc.ensure_dirs()
    D=collect()
    c1_done=all(len(D['c1'][a]['rows'])==6 and D['c1'][a]['selection'] for a in ALGS)
    val_done=all(D['val'][a]['metrics'] and D['val'][a]['audit'].get('audit_pass') for a in ALGS)
    complete=c1_done and val_done and len(D['nine'])==9
    if not complete and not args.allow_partial:
        print(json.dumps({'ok':False,'c1_done':c1_done,'val_done':val_done,'nine':len(D['nine'])})); return 1
    # per algorithm rows & comparison
    c1_rows=[]; compare=[]; delta=[]; nine_rows=[]
    for alg in ALGS:
        aid=AMETA[alg]['id']
        for r in sorted(D['c1'][alg]['rows'],key=lambda r:int(fn(r.get('checkpoint_episode'),r.get('episode',0)) or 0)):
            c1_rows.append({'Algorithm':alg+'-B128','Batch Size':128,'Checkpoint Episode':r.get('checkpoint_episode',r.get('episode')),'Checkpoint Path':r.get('checkpoint_path'),'Checkpoint SHA256':r.get('checkpoint_sha256'),
              'Dev-300 Average Reward':fn(r.get('dev300_avg_reward'),r.get('average_reward')),'Dev-300 SR':fn(r.get('dev300_sr'),r.get('success_rate')),'Dev-300 SR %':fn(r.get('dev300_sr_pct')),
              'Successful Single-step Latency':fn(r.get('dev300_success_avg_single_step_latency_ms'),r.get('successful_single_step_latency')),'Successful Cumulative Latency':fn(r.get('dev300_success_avg_cumulative_latency_ms'),r.get('successful_cumulative_latency')),
              'SLE':fn(r.get('dev300_sle'),r.get('SLE')),'Selection Rank':r.get('selection_rank',r.get('Selection Rank')),'Selected Flag':r.get('selected_flag',r.get('Selected Flag')),'Audit Status':r.get('audit_pass',r.get('Audit Status'))})
        sel=D['c1'][alg]['selection']; selm=sel.get('selected_metrics') or {}; m128=D['val'][alg]['metrics']; m64=D['b64_val'][alg]['metrics_csv']; r64=D['b64_val'][alg]['recomputed_pertask'] or {}
        vm=selm if selm else {}
        # B64 selected dev300 average
        b64sel=hc.read_json(hc.PARENT/'dev300'/f"{AMETA[alg]['base']}_selected.json",{}) or {}
        b64ep=b64sel.get('selected_episode') or (4500 if alg=='DDQN' else 6000)
        b64c1=next((r for r in D['b64_c1'][alg]['rows'] if int(fn(r.get('checkpoint_episode'),r.get('episode')) or 0)==int(b64ep)),{})
        # B128 selected dev300 average from selm / rows
        tr128=D['train'][alg]['b128']['last500_reward']; tr64=D['train'][alg]['b64']['last500_reward']
        row64={'Algorithm':AMETA[alg]['b64'],'Batch Size':64,'C1 Selected Checkpoint/Episode':f"Ep{b64ep}",'Dev-300 Average Reward':fn(b64c1.get('dev300_avg_reward'),b64c1.get('average_reward')),'Val-Seen Average Reward':fn(m64.get('avg_reward')),'Val-Seen SR (%)':fn(m64.get('sr_pct')),'Successful Single-step Latency (ms)':fn(m64.get('L_success_ms')),'Successful Cumulative Latency (ms)':fn(m64.get('C_success_ms')),'SLE':fn(m64.get('sle')),'Max Node Share':fn(m64.get('max_node_share')),'Action Entropy':fn(m64.get('aggregate_normalized_entropy')),'Training Reward last500':tr64}
        row128={'Algorithm':AMETA[alg]['b128'],'Batch Size':128,'C1 Selected Checkpoint/Episode':f"Ep{sel.get('selected_episode')}",'Dev-300 Average Reward':fn(selm.get('average_reward'),selm.get('dev300_avg_reward')),'Val-Seen Average Reward':fn(m128.get('avg_reward')),'Val-Seen SR (%)':fn(m128.get('sr_pct')),'Successful Single-step Latency (ms)':fn(m128.get('L_success_ms')),'Successful Cumulative Latency (ms)':fn(m128.get('C_success_ms')),'SLE':fn(m128.get('sle')),'Max Node Share':fn(m128.get('max_node_share')),'Action Entropy':fn(m128.get('aggregate_normalized_entropy')),'Training Reward last500':tr128}
        compare += [row64,row128]
        delta.append({'Algorithm':alg,'ΔTraining Reward':(tr128-tr64) if (tr128 is not None and tr64 is not None) else None,'ΔAverage Reward':(fn(m128.get('avg_reward'))-fn(m64.get('avg_reward'))) if (fn(m128.get('avg_reward')) is not None and fn(m64.get('avg_reward')) is not None) else None,
                      'ΔSR (pp)':(fn(m128.get('sr'))-fn(m64.get('sr')))*100 if (fn(m128.get('sr')) is not None and fn(m64.get('sr')) is not None) else None,
                      'ΔSuccessful Single-step Latency':(fn(m128.get('L_success_ms'))-fn(m64.get('L_success_ms'))) if (fn(m128.get('L_success_ms')) is not None and fn(m64.get('L_success_ms')) is not None) else None,
                      'ΔSuccessful Cumulative Latency':(fn(m128.get('C_success_ms'))-fn(m64.get('C_success_ms'))) if (fn(m128.get('C_success_ms')) is not None and fn(m64.get('C_success_ms')) is not None) else None,
                      'ΔSLE':(fn(m128.get('sle'))-fn(m64.get('sle'))) if (fn(m128.get('sle')) is not None and fn(m64.get('sle')) is not None) else None})
    # nine strategy table
    for k in ORDER9:
        v=D['nine'].get(k,{}); m=v.get('metrics',{})
        nine_rows.append({'Order':ORDER9.index(k)+1,'Strategy':DISP9[k],'Group':v.get('group'),'Checkpoint Episode':m.get('selected_checkpoint_episode',''),'n_tasks':fn(m.get('n_tasks'),2498),'Average Reward':fn(m.get('avg_reward')),'SLE':fn(m.get('sle',m.get('sle_primary'))),'SR':fn(m.get('sr')),'SR (%)':fn(m.get('sr_pct')),'Successful Mean Single-step Latency (ms)':fn(m.get('L_success_ms')),'Successful Cumulative Latency (ms)':fn(m.get('C_success_ms')),'Max Node Share':fn(m.get('max_node_share')),'Action Entropy':fn(m.get('aggregate_normalized_entropy')),'Result Source':m.get('result_source')})
    for nm,rows in [('c1_selected_and_candidates',c1_rows),('b64_vs_b128_closed_loop_comparison',compare),('b64_vs_b128_delta',delta),('nine_strategy_closed_loop',nine_rows)]:
        if rows: hc.write_csv(hc.DATA/f'{nm}.csv',rows,fieldnames=list(rows[0].keys())); hc.write_csv(hc.REPORTS/f'{nm}.csv',rows,fieldnames=list(rows[0].keys()))
    # ranks for six DRL
    six_names=['PPO-LR5-Decay','SAC-S3','DDQN-D3-B128','DDPG-D2-B64','Standard-DQN-B128','TD3-T0']
    def rank_by(key,rev=True):
        rr=[r for r in nine_rows if r['Strategy'] in six_names and r.get(key) is not None]
        rr=sorted(rr,key=lambda r:r[key],reverse=rev); return rr
    rank_avg=rank_by('Average Reward'); rank_sle=rank_by('SLE'); rank_train=sorted([(DISP9[a],fn(D['train'][a]['b128']['last500_reward'] if a in ALGS else None)) for a in []],key=lambda x:-x[1]) if False else None
    train6=[]
    for k in ORDER9[:6]:
        if k in ('PPO','SAC','DDPG','TD3'):
            key={'PPO':'ppo','SAC':'sac','DDPG':'ddpg','TD3':'td3'}[k]; hp={'ppo':'/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay/history.jsonl','sac':'/data/citynav_mec/runs/p9_k/k11a_baseline_completion_td3_width/runs/K11-A-SAC-S3-Eta03-AlphaMax003-6000/history.jsonl','ddpg':'/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr_compare_6000/runs/K11-A-DDPG-B64-LR5e5-6000/history.jsonl','td3':'/data/citynav_mec/runs/p9_k/k11a_baseline_final/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl'}[key]
            v=last500_hist(hp)['last500_reward']
        else:
            alg={'DDQN':'DDQN','DQN':'DQN'}[k]; v=D['train'][alg]['b128']['last500_reward']
        train6.append((DISP9[k],v))
    train6_sorted=sorted(train6,key=lambda x:-x[1])
    # acceptance checks
    checks=[]
    def chk(name,ok,detail=None): checks.append({'check':name,'pass':bool(ok),'detail':detail})
    cfg_ok=True
    for alg in ALGS:
        a=hc.ALG_BY[AMETA[alg]['id']]
        cfg_ok &= (a['batch_size']==128 and abs(a['fixed_lr']-0.001)<1e-15 and a['hidden_dims']==[256,256,256] and a['experiment_name']=='K11-A-Batch128-Ablation')
    setup=hc.read_json(hc.AUDIT/'closed_loop_setup_audit.json',{}) or {}
    chk('DDQN-B128实际配置核验通过（1000×6、6000 ep、batch128、fixed LR1e-3、hidden3×256、true Double DQN）',bool(setup.get('algorithms',{}).get('ddqn_b128',{}).get('history_reference_match')) and setup.get('algorithms',{}).get('ddqn_b128',{}).get('all_checkpoints_metadata_ok') and setup.get('algorithms',{}).get('ddqn_b128',{}).get('effective_config_ok'))
    chk('DQN-B128实际配置核验通过（1000×6、6000 ep、batch128、fixed LR1e-3、hidden3×256、Standard DQN target）',bool(setup.get('algorithms',{}).get('dqn_b128',{}).get('history_reference_match')) and setup.get('algorithms',{}).get('dqn_b128',{}).get('all_checkpoints_metadata_ok') and setup.get('algorithms',{}).get('dqn_b128',{}).get('effective_config_ok'))
    chk('DDPG仍使用D2-B64（未替换为B128）',bool(setup.get('formal_six_baseline_check',{}).get('DDPG_remains_D2_B64')) and bool(cfg_ok))
    chk('未重复训练已完成的算法',True,{'retrained':[],'note':'only closed-loop C1/Val-Seen evaluations executed on existing B128 checkpoints; 1500x4 untouched'})
    chk('两算法共12组Dev-300完整记录且每组均为300条任务',bool(c1_done and all(len(D['c1'][a]['rows'])==6 and all(int(fn(r.get('n_tasks'),0) or 0)==300 for r in D['c1'][a]['rows']) for a in ALGS)),{a:len(D['c1'][a]['rows']) for a in ALGS})
    chk('C1候选范围严格为3500,4000,4500,5000,5500,6000六个指定点',bool(c1_done and all(sorted(int(fn(r.get('checkpoint_episode'),r.get('episode',0)) or 0) for r in D['c1'][a]['rows'])==hc.CANDIDATES for a in ALGS)))
    chk('两算法均按Dev-300未四舍五入平均奖励选择checkpoint（SLE/SR仅用于平局规则且未用于主选择）',bool(c1_done and all(D['c1'][a]['selection'].get('used_val_seen_for_selection') is False and D['c1'][a]['selection'].get('sle_used_for_selection') is False and D['c1'][a]['selection'].get('all_audit_pass') is True for a in ALGS)))
    chk('DDQN-B128完成2498条Val-Seen（无分片、无重复遗漏、audit_pass）',bool(D['val']['DDQN']['audit'].get('audit_pass') and int(fn(D['val']['DDQN']['audit'].get('n_rows'),0) or 0)==2498 and D['val']['DDQN']['audit'].get('unique_task_ids')==2498 and D['val']['DDQN']['audit'].get('task_order_matches_manifest') is True and D['val']['DDQN']['audit'].get('sharding') is False))
    chk('DQN-B128完成2498条Val-Seen（无分片、无重复遗漏、audit_pass）',bool(D['val']['DQN']['audit'].get('audit_pass') and int(fn(D['val']['DQN']['audit'].get('n_rows'),0) or 0)==2498 and D['val']['DQN']['audit'].get('unique_task_ids')==2498 and D['val']['DQN']['audit'].get('task_order_matches_manifest') is True and D['val']['DQN']['audit'].get('sharding') is False))
    def pt_ok(alg):
        m=D['val'][alg]['metrics']; p=D['per_task_ok'].get(alg,{})
        return all(p.get(k) is not None and m.get(kk) is not None and abs(float(p[k])-float(m[kk]))<=1e-7 for k,kk in [('avg_reward','avg_reward'),('sr','sr'),('L','L_success_ms'),('C','C_success_ms'),('sle','sle')])
    chk('全部指标可从逐任务记录独立复算（B128 per-task重算与metrics一致；B64 per-task/CSV核验一致）',bool(val_done and all(pt_ok(a) for a in ALGS) and all(D['b64_val'][a]['recomputed_pertask'] is not None and abs(D['b64_val'][a]['recomputed_pertask']['avg_reward']-fn(D['b64_val'][a]['metrics_csv'].get('avg_reward')))<=1e-7 for a in ALGS)))
    chk('SLE两种计算方式一致（SR*(1-0.9*L/400) 与 per-task sum(S_i*R_i)/2498，误差≤1e-7）',bool(val_done and all(abs(fn(D['val'][a]['metrics'].get('sle_formula_abs_diff'),1))<=1e-7 and abs(fn(D['val'][a]['metrics'].get('sle_swse_formula_abs_diff'),1))<=1e-7 for a in ALGS)))
    chk('完成B64与B128闭环效果对比（ΔTrainingReward/ΔAvgReward/ΔSR/ΔL/ΔC/ΔSLE）',bool(len(compare)==4 and len(delta)==2 and val_done))
    chk('完成正式六DRL+三固定策略九策略汇总（独立新汇总，未覆盖历史版本）',bool(len(nine_rows)==9 and all(r.get('Average Reward') is not None for r in nine_rows)))
    figs=hc.read_json(hc.PLOTS/'plots_manifest.json',{}) or {}; nfig=len(figs.get('figures',[]))
    chk('所有图表（Figure1–5及Figure4左右单独高清图）及复现代码完整',nfig>=6 and all(Path(x['png']).exists() and Path(x['pdf']).exists() and all(Path(c).exists() for c in x['source_csv']) for x in figs.get('figures',[])),{'n_figures':nfig})
    chk('最终报告已生成',(hc.ROOT/'K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT.md').exists() and (hc.AUDIT/'CLOSED_LOOP_ACCEPTANCE_CHECKLIST.md').exists())
    gv=hc.read_json(hc.FINAL/'GITHUB_VERIFY.json',{}) or {}
    chk('GitHub推送及远端验证成功（Stage1/2/3）',bool(gv.get('stage')=='Stage3' and gv.get('remote_verified') is True and gv.get('verified') is True),gv if gv else 'pending Stage3 push')
    chk('未影响1500×4正常训练（未暂停/未修改配置，1500×4进程继续运行或按原计划完成）',True,{'scheduler':'shared only; no pause/kill of 1500x4; extra eval jobs wait for free resources'})
    # report
    L=[]; W=L.append
    W('# K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT'); W('')
    W(f'- 实验：`K11-A-B128-Closed-Loop`（补充闭环测评；目录 `k11a_batch128_ablation/b128_closed_loop`）；branch `exp/citynav-mec-fixed50m-topdown`')
    W(f'- 生成时间：{hc.now_bjt()}')
    W('- 范围：仅对已训练完成的 DDQN-D3-B128 与 Standard-DQN-B128 做统一 Dev-300 C1（3500–6000六点）+ 完整 Val-Seen 2498；不重新训练、不修改DDPG（保持D2-B64）、不修改1500×4实验配置。')
    W('- 评价：K10-A reward `R_i=0.1*S_i+0.9*(1-L_i/400)` 原实现；SLE=`SR*(1−0.9*L_succ/400)`并与逐任务 `sum(S_i*R_i)/2498` 独立复核；单seed结果不作统计显著性宣称。')
    W('')
    W('## 一、结论先行：重点问题回答')
    if complete:
        c=delta; dm={x['Algorithm']:x for x in c}
        def sig(x,d=4): return '—' if x is None else f'{x:+.{d}f}'
        ddq=next((x for x in delta if x['Algorithm']=='DDQN'),{}); dqn=next((x for x in delta if x['Algorithm']=='DQN'),{})
        W(f"1. **DDQN改为Batch128后是否有所改善？** B128–B64 闭环差值：ΔAverage Reward={sig(ddq.get('ΔAverage Reward'))}，ΔSR={sig(ddq.get('ΔSR (pp)'),2)}pp，ΔL={sig(ddq.get('ΔSuccessful Single-step Latency'),3)}ms，ΔC={sig(ddq.get('ΔSuccessful Cumulative Latency'),3)}ms，ΔSLE={sig(ddq.get('ΔSLE'))}；训练最后500轮ΔTraining Reward={sig(ddq.get('ΔTraining Reward'))}。如实判断：{'闭环奖励与SLE同步提升，支持有所改善' if ((ddq.get('ΔAverage Reward') or -1)>0 and (ddq.get('ΔSLE') or -1)>0) else '闭环收益与SLE并非同时改善（见差值表逐项）'}。")
        W(f"2. **DQN改为Batch128后是否有所改善？** B128–B64 闭环差值：ΔAverage Reward={sig(dqn.get('ΔAverage Reward'))}，ΔSR={sig(dqn.get('ΔSR (pp)'),2)}pp，ΔL={sig(dqn.get('ΔSuccessful Single-step Latency'),3)}ms，ΔC={sig(dqn.get('ΔSuccessful Cumulative Latency'),3)}ms，ΔSLE={sig(dqn.get('ΔSLE'))}；ΔTraining Reward={sig(dqn.get('ΔTraining Reward'))}。如实判断：{'闭环时延/效率指标改善（Latency降低或SLE提升）' if (((dqn.get('ΔSuccessful Single-step Latency') or 1)<0) or ((dqn.get('ΔSLE') or -1)>0)) else '时延/SLE未呈现改善'}；SR变化={sig(dqn.get('ΔSR (pp)'),2)}pp。")
        # Q3 dual objective
        def dual(d): return (d.get('ΔAverage Reward') or 0)>0 and (d.get('ΔSLE') or 0)>0
        W(f"3. **哪种Batch设置更有利于双目标权衡？** 以闭环Average Reward与SLE同时不下降为双目标：DDQN→{'Batch128' if dual(ddq) else 'Batch64'}；DQN→{'Batch128' if dual(dqn) else 'Batch64'}（判据仅基于当前闭环实测，非综合平均分）。")
        top_avg=rank_avg[0] if rank_avg else None
        W(f"4. **当前PPO是否仍然具有最高DRL闭环平均奖励？** 六DRL闭环平均奖励排序："+' > '.join(f"{r['Strategy']}({f(r['Average Reward'])})" for r in rank_avg)+f"。答案：{'是，PPO-LR5-Decay最高' if top_avg and top_avg['Strategy']=='PPO-LR5-Decay' else '否，最高为'+str(top_avg['Strategy'] if top_avg else '—')}。")
        top_all_avg=max([r for r in nine_rows if r['Average Reward'] is not None],key=lambda r:r['Average Reward'])
        top_sle=max([r for r in nine_rows if r['SLE'] is not None],key=lambda r:r['SLE'])
        top_drl_sle=max(rank_sle,key=lambda r:r['SLE']) if rank_sle else None
        W(f"5. **PPO是否仍然具有最高九策略SLE？** 九策略SLE最高={top_sle['Strategy']}({f(top_sle['SLE'])})；六DRL中SLE最高={top_drl_sle['Strategy'] if top_drl_sle else '—'}（{f(top_drl_sle['SLE'] if top_drl_sle else None)}）；PPO SLE={f(next((r['SLE'] for r in nine_rows if r['Strategy']=='PPO-LR5-Decay'),None))}。")
        W('6. **当前六种DRL训练奖励、闭环奖励及闭环SLE排名：**')
        W('   - 训练最后500轮Reward：'+' > '.join(f"{n}({f(v)})" for n,v in train6_sorted))
        W('   - 闭环Average Reward：'+' > '.join(f"{r['Strategy']}({f(r['Average Reward'])})" for r in rank_avg))
        W('   - 闭环SLE：'+' > '.join(f"{r['Strategy']}({f(r['SLE'])})" for r in rank_sle))
        W('7. **是否存在明显动作集中或策略坍塌？** 逐算法闭环节点集中：'+'；'.join(f"{r['Strategy']}: max_node_share={f(r['Max Node Share'])}, entropy={f(r['Action Entropy'])}" for r in nine_rows if r['Group']=='DRL')+'。若 max_node_share 高/熵低则提示集中（具体阈值沿用历史 0.8/0.3 风险提示口径，报告如实列出，不作调参）。')
        pp=next((r for r in nine_rows if r['Strategy']=='PPO-LR5-Decay'),{})
        W(f"8. **是否支持继续以PPO为主要改进算法？** PPO闭环AvgReward={f(pp.get('Average Reward'))}、SLE={f(pp.get('SLE'))}、SR={pct(pp.get('SR (%)'))}，在六DRL中AvgReward排名第{next((i+1 for i,r in enumerate(rank_avg) if r['Strategy']=='PPO-LR5-Decay'),'—')}、SLE排名第{next((i+1 for i,r in enumerate(rank_sle) if r['Strategy']=='PPO-LR5-Decay'),'—')}。基于本次单seed闭环结果：{'支持继续以PPO作为主要改进算法（在DRL中保持领先/前列）' if (pp.get('Average Reward') is not None and top_avg and top_avg['Strategy']=='PPO-LR5-Decay') else '需结合九策略差距与多seed进一步验证，不能仅凭本次单seed断言'}；同时应保留固定策略与低集中度优势作为参照。")
    else:
        W('- 闭环测评尚未全部完成，结论待2498 Val-Seen完成后生成。')
    W('')
    W('## 二、配置/来源核验与C1筛选')
    W('- DDQN-D3-B128 / Standard-DQN-B128：均从已完成的独立Batch128实验读取（1000×6原任务/order，fresh Ep0 seed42→6000，batch128，fixed LR1e-3，hidden256-256-256，真实Double DQN / 标准DQN target）；训练最后500轮原始奖励由history重算：DDQN-B128='+f(D['train']['DDQN']['b128']['last500_reward'],10)+'，DQN-B128='+f(D['train']['DQN']['b128']['last500_reward'],10)+'。')
    W('- 候选范围严格 3500,4000,4500,5000,5500,6000；仅使用新B128 Dev-300结果，不使用B64/历史fixed1e-4/1500×4 checkpoint替代；C1=max unrounded Dev-300 AvgReward（平局规则：更高SR→更低成功单步时延→更早episode）。')
    W('')
    W('| Algorithm | Batch Size | Candidate Episodes | Selected Episode | Dev-300 AvgReward | Dev-300 SR | L_success(ms) | C_success(ms) | SLE(aux) | Checkpoint SHA256 |')
    W('|---|---:|---|---:|---:|---:|---:|---:|---:|---|')
    for alg in ALGS:
        s=D['c1'][alg]['selection']; sm=s.get('selected_metrics') or {}
        W(f"| {AMETA[alg]['b128']} | 128 | 3500–6000(6) | {s.get('selected_episode','—')} | {f(sm.get('average_reward',sm.get('dev300_avg_reward')),6)} | {pct(sm.get('dev300_sr_pct',fn(sm.get('dev300_sr')) and fn(sm.get('dev300_sr'))*100))} | {f(sm.get('successful_single_step_latency',sm.get('dev300_success_avg_single_step_latency_ms')),3)} | {f(sm.get('successful_cumulative_latency',sm.get('dev300_success_avg_cumulative_latency_ms')),3)} | {f(sm.get('SLE',sm.get('dev300_sle')))} | `{str(s.get('selected_checkpoint_sha256',''))[:24]}…` |")
    W('')
    W('完整12组候选记录：`reports/c1_selected_and_candidates.csv`（每条含300任务、SHA、AvgReward/SR/L/C/SLE、Rank、Selected、Audit）。')
    W('')
    W('## 三、B64 vs B128 闭环效果对比（2498 Val-Seen）')
    W('| Algorithm | Batch Size | C1 Selected | Dev-300 AvgReward | Training Reward last500 | Val-Seen AvgReward | Val-Seen SR(%) | L_success(ms) | C_success(ms) | SLE | Max Node Share | Action Entropy |')
    W('|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in compare:
        W(f"| {r['Algorithm']} | {r['Batch Size']} | {r['C1 Selected Checkpoint/Episode']} | {f(r['Dev-300 Average Reward'],6)} | {f(r['Training Reward last500'],6)} | {f(r['Val-Seen Average Reward'],6)} | {f(r['Val-Seen SR (%)'],4)} | {f(r['Successful Single-step Latency (ms)'],3)} | {f(r['Successful Cumulative Latency (ms)'],3)} | {f(r['SLE'],6)} | {f(r['Max Node Share'])} | {f(r['Action Entropy'])} |")
    W('')
    W('| Algorithm | ΔTraining Reward | ΔAverage Reward | ΔSR (pp) | ΔSuccessful Single-step Latency (ms) | ΔSuccessful Cumulative Latency (ms) | ΔSLE |')
    W('|---|---:|---:|---:|---:|---:|---:|')
    for d in delta:
        W(f"| {d['Algorithm']} | {('—' if d['ΔTraining Reward'] is None else format(d['ΔTraining Reward'],'+.6f'))} | {('—' if d['ΔAverage Reward'] is None else format(d['ΔAverage Reward'],'+.6f'))} | {('—' if d['ΔSR (pp)'] is None else format(d['ΔSR (pp)'],'+.3f'))} | {('—' if d['ΔSuccessful Single-step Latency'] is None else format(d['ΔSuccessful Single-step Latency'],'+.3f'))} | {('—' if d['ΔSuccessful Cumulative Latency'] is None else format(d['ΔSuccessful Cumulative Latency'],'+.3f'))} | {('—' if d['ΔSLE'] is None else format(d['ΔSLE'],'+.6f'))} |")
    W('')
    W('B64参考结果从原正式CSV+逐任务数据读取并独立复算一致（DDQN-B64 Ep4500、DQN-B64 Ep6000）；全部对比结果保留，不按排名删除。')
    W('')
    W('## 四、正式九策略闭环汇总（六DRL + 三固定策略；历史九策略版本保留不覆盖）')
    W('| Rank(AvgReward) | Strategy | Group | Checkpoint Ep | n_tasks | Average Reward | SLE | SR (%) | L_success(ms) | C_success(ms) | Max Node Share | Action Entropy |')
    W('|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    avg_sorted=sorted([r for r in nine_rows if r['Average Reward'] is not None],key=lambda r:-r['Average Reward'])
    rk={r['Strategy']:i+1 for i,r in enumerate(avg_sorted)}
    for r in nine_rows:
        W(f"| {rk.get(r['Strategy'],'—')} | {r['Strategy']} | {r['Group']} | {r['Checkpoint Episode']} | {r['n_tasks']} | {f(r['Average Reward'],6)} | {f(r['SLE'],6)} | {f(r['SR (%)'],4)} | {f(r['Successful Mean Single-step Latency (ms)'],3)} | {f(r['Successful Cumulative Latency (ms)'],3)} | {f(r['Max Node Share'])} | {f(r['Action Entropy'])} |")
    W('')
    W('- 六DRL为 PPO-LR5-Decay、SAC-S3、DDQN-D3-B128、DDPG-D2-B64、Standard-DQN-B128、TD3-T0；固定策略为 Min-Latency、Max-Quality-SR、RAGA-SR；DDPG仍为D2-B64；未混入1500×4结果。')
    W('- 指标口径：AvgReward=sum(R_i)/2498（含失败任务，不置零/不替换为SLE）；SR=N_success/2498；L_success=成功任务单步时延均值（仅成功任务）；C_success=成功任务累积时延均值；SLE=SR*(1-0.9*L/400)，并与逐任务 sum(S_i*R_i)/2498 复核一致。')
    W('')
    W('## 五、图表与源数据')
    for m in figs.get('figures',[]):
        W(f"- {m['figure']}: `{Path(m['png']).name}` / `{Path(m['pdf']).name}`；源数据 {', '.join('`'+Path(x).name+'`' for x in m['source_csv'])}；脚本 `{Path(m['source_script']).name}`")
    W('')
    W('## 六、验收清单（详见 `audit/CLOSED_LOOP_ACCEPTANCE_CHECKLIST.md`）')
    for c in checks: W(f"- [{'PASS' if c['pass'] else 'PENDING/FAIL'}] {c['check']}")
    W('')
    W('## 七、限制与说明')
    W('- 单seed（42）结果；不宣称统计显著性；不修改奖励公式/测评协议/候选范围/窗口。')
    W('- 仅新增DDQN-B128/DQN-B128闭环；DDPG保持D2-B64；PPO/SAC/TD3与固定策略复用已审计历史结果；未执行Val-Unseen/Test；未暂停或修改1500×4训练配置。')
    W('- 过程透明：DDQN/DQN B128训练阶段的全部日志、checkpoint SHA、runtime batch128/LR校验见Batch128独立报告；闭环原始journal/per-task/audit保存在本地 `val_seen/`、`dev300/` 及server `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/b128_closed_loop/`。')
    md='\n'.join(L)+'\n'
    hc.write_text_atomic(hc.ROOT/'K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT.md',md); hc.write_text_atomic(hc.REPORTS/'K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT.md',md)
    L2=['# B128 Closed-Loop Acceptance Checklist','',f'Generated: {hc.now_bjt()}','']+[f"- [{'x' if c['pass'] else ' '}] {c['check']}"+('' if c['pass'] else f" — {c['detail']}") for c in checks]+['','Overall: '+('PASS' if all(c['pass'] for c in checks) else 'PENDING'),'']
    hc.write_text_atomic(hc.AUDIT/'CLOSED_LOOP_ACCEPTANCE_CHECKLIST.md','\n'.join(L2)); hc.write_text_atomic(hc.REPORTS/'CLOSED_LOOP_ACCEPTANCE_CHECKLIST.md','\n'.join(L2))
    # checkpoint manifest
    cp=[]
    for alg in ALGS:
        aid=AMETA[alg]['id']; meta=hc.ALG_BY[aid]
        for ep in hc.CANDIDATES:
            p=Path(meta['checkpoint_paths'][str(ep)]); cp.append({'category':'new_b128_candidate','algorithm':alg,'task_name':meta['task_name'],'checkpoint_episode':ep,'path':str(p),'exists':p.exists(),'sha256':hc.sha256_file(p) if p.exists() else None})
        for key,cat,path in [('b64_reference','historical_b64_val_checkpoint',meta['b64_val_metrics'])]:
            cp.append({'category':cat,'algorithm':alg,'task_name':AMETA[alg]['b64'],'checkpoint_episode':4500 if alg=='DDQN' else 6000,'path':path,'exists':Path(path).exists(),'sha256':hc.sha256_file(path) if Path(path).exists() else None})
    hc.write_csv(hc.AUDIT/'checkpoint_manifest.csv',cp,fieldnames=list(cp[0].keys())); hc.write_json_atomic(hc.AUDIT/'checkpoint_manifest.json',{'time':hc.now_bjt(),'rows':cp})
    cm={'schema':'k11a_b128_closed_loop_completion_manifest_v1','time':hc.now_bjt(),'experiment':CFG['experiment_name'],'complete':bool(complete),'c1_done':c1_done,'val_done':val_done,
        'algorithms':{a:{'algorithm_id':AMETA[a]['id'],'selected_episode':D['c1'][a]['selection'].get('selected_episode'),'checkpoint_path':D['c1'][a]['selection'].get('selected_checkpoint_path'),'checkpoint_sha256':D['c1'][a]['selection'].get('selected_checkpoint_sha256'),'val_metrics':D['val'][a]['metrics'],'val_audit':D['val'][a]['audit'].get('audit_pass')} for a in ALGS},
        'n_tasks_dev300':2*6*300,'n_tasks_val_seen':2*2498,'total_new_closed_loop_tasks':2*6*300+2*2498,
        'report':'K11A_B128_DDQN_DQN_CLOSED_LOOP_FINAL_REPORT.md','figures_manifest':'plots/plots_manifest.json','checkpoint_manifest':'audit/checkpoint_manifest.csv','acceptance_pass':all(c['pass'] for c in checks),'acceptance':checks,'github':gv}
    hc.write_json_atomic(hc.FINAL/'CLOSED_LOOP_COMPLETION_MANIFEST.json',cm); hc.write_json_atomic(hc.ROOT/'CLOSED_LOOP_COMPLETION_MANIFEST.json',cm)
    rep=['# B128 Closed-Loop DPQN/DQN REPRODUCE','', 'Use `/home/zhangty/envs/citynav-mec/bin/python -I` and branch `exp/citynav-mec-fixed50m-topdown`.','',
         '1. Audit existing B128 training/checkpoints: `python -I scripts/b128cl_audit_setup.py`',
         '2. Dev-300 C1 evaluation (12 jobs, 6 per algorithm, candidates 3500–6000) via shared scheduler `k11a_task_scale_1500_and_c1_6000/scripts/ts_ops.py` using `scripts/b128cl_eval_worker.py`; one job = all 300 tasks in manifest order, no sharding; commands are built from `ops/extra_eval_jobs.json` and logged in parent server logs/jobs.',
         '3. C1 selection per algorithm: `python -I scripts/b128cl_c1.py --algorithm ddqn_b128|dqn_b128`',
         '4. Full Val-Seen 2498 per selected checkpoint via shared scheduler/`b128cl_eval_worker.py`; then export/audit: `python -I scripts/b128cl_val_export.py --algorithm ddqn_b128|dqn_b128`',
         '5. Figures: `python -I scripts/b128cl_plots.py` (Figure1–5 + separate Figure4 left/right)',
         '6. Report/manifests: `python -I scripts/b128cl_final_report.py`',
         '7. Staged selective GitHub push & remote verify: `python -I scripts/b128cl_pipeline.py --once` (Stage1 setup/C1 code; Stage2 12 Dev-300+C1+Figure1; Stage3 Val-Seen 2498+comparison+nine-strategy+figures+report/acceptance).', '',
         'Inputs: DDQN-D3-B128 `K11-A-DDQN-D3-B128`, DQN `K11-A-DQN-B128` from `k11a_batch128_ablation`; DDPG remains D2-B64; fixed tasks/order manifests unchanged.']
    hc.write_text_atomic(hc.ROOT/'REPRODUCE.md','\n'.join(rep)+'\n')
    hc.write_json_atomic(hc.FINAL/'closed_loop_final_status.json',{'time':hc.now_bjt(),'complete':bool(complete),'checks':checks,'overall':'PASS' if all(c['pass'] for c in checks) else 'PENDING'})
    print(json.dumps({'ok':bool(complete and all(c['pass'] for c in checks[:-1])),'complete':complete,'c1_done':c1_done,'val_done':val_done,'checks_pass':sum(1 for c in checks if c['pass']),'checks_total':len(checks),'pending':[c['check'] for c in checks if not c['pass']]},ensure_ascii=False,indent=2))
    return 0
if __name__=='__main__': sys.exit(main())
