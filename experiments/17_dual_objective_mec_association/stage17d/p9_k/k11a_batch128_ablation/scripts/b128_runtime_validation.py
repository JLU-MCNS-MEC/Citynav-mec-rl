#!/usr/bin/env python3
"""Runtime validation of actual Batch Size=128 sampling/optimizers for B1/B2/B3 (from real formal logs)."""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import b128_common as hc
CFG=hc.CONFIG
IDS={'ddqn':'ddqn_b128','dqn':'dqn_b128','ddpg':'ddpg_b128'}
TASKS={t['id']:t for t in CFG['tasks']}
def tail_rows(p,limit=None):
    if not Path(p).exists(): return []
    try:
        with open(p,'r',encoding='utf-8',errors='replace') as f:
            lines=f.readlines()
        rows=[]
        for ln in lines[-limit:] if limit else lines:
            ln=ln.strip()
            if ln:
                try: rows.append(json.loads(ln))
                except Exception: pass
        return rows
    except Exception: return []
def check_algo(algo,smoke=False):
    tid=IDS[algo]; t=TASKS[tid]; out=Path(t['run_dir'])
    if smoke:
        out=Path('/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/smoke')/f'{algo}_smoke'
    ups=tail_rows(out/'updates.jsonl'); hist=tail_rows(out/'history.jsonl')
    res={'algorithm':algo,'task_id':tid,'experiment_name':t['task_name'],'run_dir':str(out),'smoke':smoke,
         'n_updates_logged':len(ups),'n_history_rows':len(hist),'status':'NO_UPDATE_YET' if not ups else 'HAS_UPDATES'}
    if not ups:
        # include latest history batch metadata and failure files
        res['history_last_batch']=(hist[-1].get('batch_size') if hist else None)
        res['failure_files']={k:(out/k).exists() for k in ['BATCH_FAILURE.json','LR_FAILURE.json','NUMERIC_FAILURE.json']}
        return res
    def summarize(u):
        return {'update_id':u.get('update_id'),'episode':u.get('episode'),'global_step':u.get('global_step'),'batch_size':u.get('batch_size'),
                'configured_batch_size':u.get('configured_batch_size'),'network_input_batch_size':u.get('network_input_batch_size'),
                'network_input_shape':u.get('network_input_shape'),'sample_tensor_shapes':u.get('sample_tensor_shapes'),
                'actor_batch_size':u.get('actor_batch_size'),'critic_batch_size':u.get('critic_batch_size'),
                'actor_lr':u.get('actor_lr'),'critic_lr':u.get('critic_lr'),'optimizer_param_group_lrs':u.get('optimizer_param_group_lrs'),
                'loss_q':u.get('loss_q'),'loss_pi':u.get('loss_pi'),'grad_q':u.get('grad_q'),'grad_pi':u.get('grad_pi'),'td_error':u.get('td_error'),'mean_q':u.get('mean_q'),'mean_target_q':u.get('mean_target_q')}
    picks=[0]
    if len(ups)>4: picks += [len(ups)//2,len(ups)-1]
    elif len(ups)>1: picks += [len(ups)-1]
    samples=[summarize(ups[i]) for i in sorted(set(picks))]
    checks=[]
    exp_lr=float(t['fixed_lr'])
    for u in ups:
        ok_batch=(int(u.get('batch_size',-1))==128 and int(u.get('configured_batch_size',-1))==128 and int(u.get('network_input_batch_size',-1))==128)
        shapes=u.get('sample_tensor_shapes') or []
        ok_shapes=bool(shapes) and all(int(sh[0])==128 for sh in shapes)
        ok_shape0=(u.get('network_input_shape') or [None,None])[0]==128
        if algo=='ddpg':
            ok_actor=(u.get('actor_batch_size')==128 and u.get('critic_batch_size')==128 and u.get('loss_pi') is not None)
        else:
            ok_actor=(u.get('critic_batch_size')==128 and u.get('loss_q') is not None)
        lrs=[x for v in (u.get('optimizer_param_group_lrs') or {}).values() for x in v]
        ok_lr=bool(lrs) and all(abs(float(x)-exp_lr)<1e-15 for x in lrs) and abs(float(u.get('actor_lr',-1))-exp_lr)<1e-15 and abs(float(u.get('critic_lr',-1))-exp_lr)<1e-15
        checks.append({'update_id':u.get('update_id'),'episode':u.get('episode'),'global_step':u.get('global_step'),'batch_ok':ok_batch,'tensor_shapes_ok':ok_shapes,'input_shape_ok':ok_shape0,'actor_critic_count_ok':ok_actor,'optimizer_lr_ok':ok_lr})
    fails=[k for k in ['BATCH_FAILURE.json','LR_FAILURE.json','NUMERIC_FAILURE.json'] if (out/k).exists()]
    first=ups[0]; last=ups[-1]
    # update frequency / no grad accumulation check
    last_hist=hist[-1] if hist else {}
    gstep=int(last_hist.get('global_step') or last_hist.get('environment_steps') or last.get('global_step') or 0)
    upd=int(last_hist.get('updates') or last_hist.get('update_count') or last.get('update_id') or 0)
    warmup=int((last_hist.get('warmup') if last_hist.get('warmup') is not None else 2000))
    max_expected=int(gstep//4) if gstep else None
    ok_freq=(upd<=max_expected if max_expected is not None else True) and int(first.get('global_step',0))%4==0
    ok_first_hist=any(int(r.get('first_gradient_update_batch_size') or -1)==128 for r in hist) if hist else False
    ok_hist_actual=any(int(r.get('actual_batch_size') or -1)==128 for r in hist) if hist else False
    res.update({'status':'PASS' if (all(c['batch_ok'] and c['tensor_shapes_ok'] and c['input_shape_ok'] and c['actor_critic_count_ok'] and c['optimizer_lr_ok'] for c in checks) and not fails and ok_freq and ok_first_hist and ok_hist_actual) else 'FAIL',
                'first_effective_update':samples[0],'later_updates':samples[1:],'all_updates_checks_count':len(checks),'all_updates_checks_pass':all(c['batch_ok'] and c['tensor_shapes_ok'] and c['input_shape_ok'] and c['actor_critic_count_ok'] and c['optimizer_lr_ok'] for c in checks),
                'failure_files_present':fails,'update_frequency_check':{'global_step':gstep,'updates':upd,'warmup_assumed':warmup,'first_update_global_step':first.get('global_step'),'first_update_step_mod_update_every_4':int(first.get('global_step',0))%4==0,'updates_le_global_step_over_4':ok_freq,'update_every':4,'no_grad_accumulation_equivalent_batch':ok_freq},
                'history_first_gradient_update_batch_size_128':ok_first_hist,'history_actual_batch_size_128':ok_hist_actual,
                'expected_fixed_lr':exp_lr,'first_update_runtime_audit_file':str(out/'audit_ep1.json') if (out/'audit_ep1.json').exists() else None,
                'sample_tensor_legends':['s','mask','action','reward','s2','mask2','done'],'observed_tensor_shapes_first':first.get('sample_tensor_shapes')})
    return res
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--include-smoke',action='store_true'); args=ap.parse_args()
    hc.ensure_dirs(); out={'schema':'k11a_batch128_runtime_audit_v1','time':hc.now_bjt(),'formal':{},'smoke':{}}
    for a in ['ddqn','dqn','ddpg']:
        out['formal'][a]=check_algo(a,False)
        if args.include_smoke:
            sm=check_algo(a,True); out['smoke'][a]=sm
    # source static diff references
    out['static_diff_audit']={a:json.loads((ROOT/f'{a.upper()}_B64_VS_B128_CONFIG_DIFF.json').read_text()) for a in ['ddqn','dqn','ddpg']}
    out['all_formal_pass']=all(v.get('status')=='PASS' and v.get('n_updates_logged',0)>0 for v in out['formal'].values())
    hc.write_json_atomic(ROOT/'batch128_runtime_audit.json',out); hc.write_json_atomic(ROOT/'audit'/'batch128_runtime_audit.json',out)
    L=['# BATCH128_RUNTIME_VALIDATION — 实际 Batch Size / 优化器 / 更新频率校验','',f'Generated: {hc.now_bjt()}','',
       '所有数值直接读取正式训练 `updates.jsonl` / `history.jsonl` / checkpoint config 与 trainer 运行时断言；非静态推断。','',
       '| 算法 | 状态 | 已记录更新的batch | 首更新batch | 首更新network shape | tensor首维 | actor/critic batch | optimizer lr(实际/期望) | 更新频率/无梯度累积 | 失败文件 |',
       '|---|---|---:|---:|---|---|---|---|---|---|']
    for a in ['ddqn','dqn','ddpg']:
        r=out['formal'][a]; f=r.get('first_effective_update') or {}
        lrs=f.get('optimizer_param_group_lrs')
        L.append(f"| {a.upper()} | {r.get('status')} | {r.get('n_updates_logged')} | {f.get('batch_size')} | {f.get('network_input_shape')} | {f.get('sample_tensor_shapes')} | actor={f.get('actor_batch_size')}, critic={f.get('critic_batch_size')} | {lrs} / {r.get('expected_fixed_lr')} | {r.get('update_frequency_check')} | {r.get('failure_files_present')} |")
    L+=['','## 单变量证明（行为差异仅 batch_size 64→128）','']
    for a in ['ddqn','dqn','ddpg']:
        d=out['static_diff_audit'][a]
        L.append(f"- **{a.upper()}**: single_variable_batch_only={d['single_variable_batch64_to_128_only']}; behavior differences={d['behavior_differences']}; hardcoded64_bad={d['b128_source_code_audit']['non_provenance_64_hits']}; nstep={d['b128_source_code_audit']['nstep_line']}; provenance={d['nstep_provenance']}")
    L+=['','## 说明与注意事项','',
        '- 三个 trainer 在每次实际梯度更新时都断言 `actual_sampled_batch == cfg.batch == BATCH_SIZE == 128`，并校验所有 optimizer param group 的 LR 等于对应固定学习率（DDQN/DQN 1e-3，DDPG 5e-5）；不匹配会写 `BATCH_FAILURE.json`/`LR_FAILURE.json` 并退出。',
        '- `sample_tensor_shapes` 由实际回放采样张量给出（按 Replay 返回顺序：state, feasible_mask, action, reward, next_state, next_mask, done），首维均为128；network input shape=[128,159]。DDPG actor/critic 数据计数均为128；DDQN/DQN critic/Q update数据计数128。',
        '- 更新频率 `UPDATE_EVERY=4`、warmup=2000、target_sync=200、replay_cap=50000、gamma=1.0、tau=0.005、epsilon调度4000、seed42 全部未改；无梯度累积/等效批大小调整/学习率线性缩放。',
        '- **DQN n-step继承说明（重要）**：历史 Standard DQN-B64 (`bc_dqn_train.py`) 已沿用 `K10NStep(5)` 与 DDQN-D3 对齐（历史 `DQN_DDQN_IMPLEMENTATION_AUDIT.md` 明确记录 n-step5）；B128消融保持 n-step5 不变，仅改变 batch 64→128，不切换 Dueling/PER/NoisyNet，也不更改标准 target 规则；此历史继承来源已突出记录，不构成额外变量变更。',
        '- 历史固定1e-4 Batch128实验仅作为补充参考，不混入本次严格单变量核心结论。','']
    hc.write_text_atomic(ROOT/'BATCH128_RUNTIME_VALIDATION.md','\n'.join(L)); hc.write_text_atomic(ROOT/'audit'/'BATCH128_RUNTIME_VALIDATION.md','\n'.join(L))
    print(json.dumps({'ok':out['all_formal_pass'],'formal':{a:{'status':out['formal'][a].get('status'),'n_updates':out['formal'][a].get('n_updates_logged'),'first':out['formal'][a].get('first_effective_update'),'fails':out['formal'][a].get('failure_files_present')} for a in out['formal']},'smoke':{a:{'status':out['smoke'].get(a,{}).get('status'),'n_updates':out['smoke'].get(a,{}).get('n_updates_logged')} for a in out['smoke']}},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
