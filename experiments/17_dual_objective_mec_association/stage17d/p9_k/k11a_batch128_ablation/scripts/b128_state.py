#!/usr/bin/env python3
"""Independent Batch128 progress snapshot/monitor (reads raw run logs + shared ops state; no new services)."""
from __future__ import annotations
import json,math,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; sys.path.insert(0,str(HERE))
import b128_common as hc
import b128_train_export as te
CFG=hc.CONFIG; IDS=['ddqn_b128','dqn_b128','ddpg_b128']; LAB={'ddqn_b128':'DDQN-D3-B128','dqn_b128':'DQN-B128','ddpg_b128':'DDPG-D2-B128'}
def main():
    hc.ensure_dirs(); out={'time':hc.now_bjt(),'experiment':'K11-A-Batch128-Ablation','runs':{}}
    L=['【K11-A Batch128 消融实验独立状态】',f'时间：{hc.now_bjt()}','']
    ops=hc.read_json('/data/citynav_mec/runs/p9_k/k11a_task_scale_1500_and_c1_6000/ops/ops_state.json',{}) or {}
    for tid in IDS:
        rows,_=te.load_rows(tid); s=te.rolling_series(rows) if rows else (None,None,None)
        n=len(rows); ep=s[0] if s[0] else []
        der=s[2] if s[2] else []
        r=[x for x in (te.fn(z.get('episode_reward')) for z in rows) if x is not None]
        m100=te.summarize_window(rows,max(1,n-99),n) if n else {}
        lat=[x for x in (te.fn(z.get('success_single_step_latency_ms')) for z in rows[-100:] if z.get('success')) if x is not None]
        su=[1.0 if z.get('success') else 0.0 for z in rows[-100:]]
        speed=None
        if n>=2:
            ts=[te.fn(z.get('episode_time_sec'),0.0) or 0.0 for z in rows[-50:]]; speed=60.0*len(ts)/sum(ts) if sum(ts)>0 else None
        eta=(6000-n)/speed if speed else None
        e=ops.get('jobs',{}).get(f'b128:{tid}',{})
        out['runs'][tid]={'episode':n,'pct':n/6000*100,'status':e.get('status','RUNNING' if n else 'PENDING'),'gpu':e.get('gpu'),'pid':e.get('pid'),
                          'm100_reward':m100.get('reward_mean'),'m100_sr':m100.get('sr'),'m100_lat':m100.get('successful_single_step_latency_ms'),'m100_sle':m100.get('training_sle'),
                          'last_actual_batch_size':te.fn(rows[-1].get('actual_batch_size')) if rows else None,
                          'learning_rate':te.fn(rows[-1].get('learning_rate')) if rows else None,'speed_ep_per_min':speed,'eta_min':eta,
                          'total_env_steps':int(der[-1]['global_step']) if der else 0,'total_updates':int(der[-1]['updates']) if der else 0}
        L.append(f"- {LAB[tid]}：{n}/6000（{n/6000*100:.2f}%）状态={out['runs'][tid]['status']} GPU{e.get('gpu')}；M100 Reward={out['runs'][tid]['m100_reward']} SR={out['runs'][tid]['m100_sr']} L={out['runs'][tid]['m100_lat']}；实际Batch={out['runs'][tid]['last_actual_batch_size']} LR={out['runs'][tid]['learning_rate']}；速度={speed} ep/min；ETA={eta} min")
    hc.write_json_atomic(hc.MONITOR/'progress.json',out); hc.write_text_atomic(hc.MONITOR/'latest.md','\n'.join(L)+'\n')
    print(json.dumps({'ok':True,'runs':{k:{kk:v[kk] for kk in ['episode','status','m100_reward','eta_min']} for k,v in out['runs'].items()}},ensure_ascii=False))
if __name__=='__main__': main()
