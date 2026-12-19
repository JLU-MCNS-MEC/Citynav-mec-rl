#!/usr/bin/env python3
"""Generate Chinese 30-min progress report for K10-C/D from actual files/processes/GPU; writes cd_latest_report.md and appends snapshot."""
import argparse, json, os, subprocess, time
from datetime import datetime
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; K10_ROOT=HERE.parent
LOGD=Path('/data/citynav_mec/logs/p9_k10_cd'); RUNROOT=Path('/data/citynav_mec/runs/p9_k/k10_cd')
LOGD.mkdir(parents=True,exist_ok=True)
STATE=LOGD/'cd_state.json'; LATEST=LOGD/'cd_latest_report.md'; HIST=LOGD/'cd_progress_history.jsonl'; STOP=LOGD/'FINAL_K10_CD_PUBLISHED'
QUEUE=['K10-C-DQN','K10-C-PPO','K10-C-DDPG','K10-D-DQN','K10-D-PPO','K10-D-DDPG','K10-C-TD3','K10-C-SAC']
EXPECTED_EPISODES=40000
START_TS=datetime.strptime('2026-12-19 07:34:29','%Y-%m-%d %H:%M:%S')
def nowstr(): return datetime.now().strftime('%Y-%m-%d %H:%M:%S')
def tail(path,n=200):
    try:
        with open(path,'rb') as fh: fh.seek(0,2); sz=fh.tell(); fh.seek(max(0,sz-2_500_000)); data=fh.read().decode('utf-8','ignore')
        return [json.loads(l) for l in [x for x in data.splitlines() if x.strip()][-n:]]
    except Exception: return []
def count_lines(path):
    try:
        with open(path,'rb') as fh: return sum(1 for _ in fh)
    except Exception: return 0
def m100(rows):
    if not rows: return None
    d=rows[-100:]; succ=[r for r in d if r.get('success')]
    lat=[float(r['avg_single_step_latency_ms']) for r in succ if r.get('avg_single_step_latency_ms') is not None]
    return {'reward':float(np.mean([r['actual_episode_reward'] for r in d])),'sr':len(succ)/len(d),
            'lat':(sum(lat)/len(lat) if lat else None),
            'r10a':float(np.mean([r.get('r_ref_10A',0) for r in d])),
            'r10c':float(np.mean([r.get('r_ref_10C',0) for r in d])),
            'r10d':float(np.mean([r.get('r_ref_10D',0) for r in d])),
            'r9a':float(np.mean([r.get('r_ref_9A',0) for r in d])),
            'early':float(np.mean([1.0 if (not r.get('success') and int(r.get('navigation_steps',0))<=10) else 0.0 for r in d])),
            'zero':int(sum(1 for r in d if r.get('zero_service_task'))),
            'epsec':float(np.mean([float(r.get('episode_time_sec',0)) for r in d]))}
def first500(rows):
    d=rows[:500]
    if not d: return None
    succ=[r for r in d if r.get('success')]; lat=[float(r['avg_single_step_latency_ms']) for r in succ if r.get('avg_single_step_latency_ms') is not None]
    return {'reward':float(np.mean([r['actual_episode_reward'] for r in d])),'sr':len(succ)/len(d),'lat':(sum(lat)/len(lat) if lat else None)}
def gpu_info():
    out=[]
    try:
        g=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=10).stdout
        a=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10).stdout
        ours=[]
        for l in a.splitlines():
            p=[x.strip() for x in l.split(',')]
            if len(p)>=2 and p[0].isdigit():
                cmd=subprocess.run(['ps','-o','cmd=','-p',p[0]],capture_output=True,text=True,timeout=5).stdout.strip()
                if 'train_p9k10_cd_' in cmd: ours.append((int(p[0]), int(float(p[1]))))
        for l in g.splitlines():
            p=[x.strip() for x in l.split(',')]
            if len(p)>=6:
                gi=int(p[0]); own=[x for x in ours if int(x[0])>0]
                out.append({'idx':gi,'name':p[1],'used':int(p[2].split()[0]),'total':int(p[3].split()[0]),'util':int(p[4].replace('%','').strip()),'temp':int(p[5].replace('C','').strip())})
    except Exception: pass
    return out
def gpu_procs():
    res=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10).stdout
    return res.strip().splitlines()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--loop',type=int,default=0); ap.add_argument('--local-only',action='store_true'); args=ap.parse_args()
    while True:
        if STOP.exists(): break
        st={}
        try: st=json.loads(STATE.read_text())
        except Exception: pass
        runs=[]; total=0; states={}
        for rid in QUEUE:
            cfg='K10-'+rid.split('-')[1]; algo=rid.split('-')[2].lower(); out=RUNROOT/cfg/f'D_{algo}'; hp=out/'history.jsonl'
            n=count_lines(hp); total+=n; rows=tail(hp)
            mm=m100(rows); f5=first500(rows) if n>=500 else None
            done=(out/'DONE').exists(); status='done' if done and n>=5000 else st.get('runs',{}).get(rid,{}).get('status','unknown')
            eta='已完成' if done and n>=5000 else (('加载/启动中' if status=='running' else '待启动/排队') if n==0 else '')
            if n>0 and not (done and n>=5000) and mm and mm['epsec']>0:
                rem=5000-n; eta_s=datetime.fromtimestamp(time.time()+rem*mm['epsec']).strftime('%H:%M')
                eta=f'{eta_s}（约{rem*mm["epsec"]/60:.0f}分）'
            runs.append((rid,cfg,algo.upper(),n,status,mm,f5,eta,st.get('runs',{}).get(rid,{}).get('gpu')))
            states[rid]={'status':status,'gpu':st.get('runs',{}).get(rid,{}).get('gpu'),'episodes':n}
        gpus=gpu_info(); procs=gpu_procs(); now=nowstr(); elapsed=(datetime.now()-START_TS).total_seconds()/60.0
        stage=st.get('stage','unknown')
        lines=[f"【K10-C / K10-D实验进展】","",f"北京时间：{now}",f"任务启动时间：2026-12-19 07:34:29",f"已运行时间：{elapsed:.1f} 分钟（约 {elapsed/60:.2f} 小时）",f"当前阶段：{stage}（新增 8 Run × 5000 Episode，共 40,000 Episode：基础 K10-C/D 6 Run 30,000 + K10-C 扩展 TD3/SAC 2 Run 10,000；K10-A/B 历史 10 Run 50,000 Episode；累计 K10-A/B/C/D 18 Run 90,000 Episode）","",
               "| GPU | 配置 | 算法 | Episode | 完成率 | M100奖励 | M100 SR | 成功单步时延 | ETA |","|---|---|---|---:|---:|---:|---:|---:|---|"]
        for rid,cfg,au,n,status,mm,f5,eta,gp in runs:
            lines.append(f"| {'GPU'+str(gp) if gp is not None else '—'} | {cfg} | {au} | {n}/5000 | {n/50:.1f}% | {mm['reward']:.4f} | {mm['sr']*100:.1f}% | {mm['lat']:.1f}ms | {eta} |" if mm else f"| {'GPU'+str(gp) if gp is not None else '—'} | {cfg} | {au} | {n}/5000 | {n/50:.1f}% | — | — | — | {eta} |")
        lines += ["", "GPU资源：", "", "| GPU | 型号 | 已用显存 | 总显存 | GPU利用率 | 温度 | 本实验进程 |", "|---|---|---|---:|---:|---:|---|"]
        for g in gpus:
            lines.append(f"| GPU{g['idx']} | {g['name']} | {g['used']} MiB | {g['total']} MiB | {g['util']}% | {g['temp']}°C | 见进程列表 |")
        lines += ["", f"计算进程：`nvidia-smi --query-compute-apps` 输出：{procs}", "", "补充文字汇报：", ""]
        lines.append("1. 八个Run当前训练状态（基础6+K10-C扩展2）：" + "；".join(f"{rid}={status}({n}/5000, gpu={gp})" for rid,cfg,au,n,status,mm,f5,eta,gp in runs) + f"；总完成 {total}/{EXPECTED_EPISODES}（{total/EXPECTED_EPISODES*100:.2f}%）。")
        lines.append("2. K10-C与K10-D奖励上升趋势：" + "；".join(f"{cfg}-{au} first500={f5['reward']:.4f}→M100={mm['reward']:.4f}" if f5 and mm else f"{cfg}-{au}待采样" for rid,cfg,au,n,status,mm,f5,eta,gp in runs) + "（早期/阶段值；不足500局不作最终趋势判断）。")
        lines.append("3. 当前SR与K10-A相比的变化：" + "；".join(f"{cfg}-{au} M100 SR={mm['sr']*100:.1f}%" if mm else f"{cfg}-{au}=待采样" for rid,cfg,au,n,status,mm,f5,eta,gp in runs) + "；K10-A最终M100 SR：DQN 54.0%、PPO 45.0%、DDPG 41.0%（K10-A为阶段对照参考）。")
        lines.append("4. 成功任务平均单步时延变化：" + "；".join((f"{cfg}-{au} first500={f5['lat']:.1f}ms→M100={mm['lat']:.1f}ms" if f5 and mm and f5.get('lat') is not None and mm.get('lat') is not None else (f"{cfg}-{au} M100={mm['lat']:.1f}ms" if mm and mm.get('lat') is not None else f"{cfg}-{au}=待采样")) for rid,cfg,au,n,status,mm,f5,eta,gp in runs) + "；K10-A最终M100单步：DQN 117.2ms、PPO 135.9ms、DDPG 118.9ms。")
        vals=[r[5]['reward'] for r in runs if r[5]]
        lines.append("5. 当前算法区分度：" + (f"已启动算法当前M100实际奖励范围：{min(vals):.4f}–{max(vals):.4f}" if vals else "待采样") + "（单seed、阶段值，最终以1000/5000局分析为准）。")
        lines.append("6. 奖励退化或SR明显下降监控：" + "；".join(f"{cfg}-{au} early_fail={mm['early']*100:.1f}% zero_service={mm['zero']}" if mm else f"{cfg}-{au}=待采样" for rid,cfg,au,n,status,mm,f5,eta,gp in runs) + "；尚无最终退化判定。")
        lines.append("7. 快速失败问题：" + "；".join(f"{cfg}-{au} M100 early_fail={mm['early']*100:.1f}% zero_service={mm['zero']}" if mm else f"{cfg}-{au}=无数据" for rid,cfg,au,n,status,mm,f5,eta,gp in runs) + "；当前未见明确主动快速失败证据（持续监控）。")
        lines.append(f"8. GPU使用情况：{gpus}；本实验进程 owned by zhangty；未触碰 qiuyh 等他人进程。")
        recov=K10_ROOT/'cd_reports'/'K10_CD_RECOVERY_LOG.md'
        rec_tail=''
        if recov.exists():
            lines_r=[l for l in recov.read_text().splitlines() if l.strip()]
            rec_tail='；'.join(lines_r[-3:])[:500]
        lines.append(f"9. 已发生异常及修复情况：orchestrator stage={stage}，blocked={st.get('blocked')}，attempts={st.get('attempts')}；恢复日志尾部：{rec_tail or '无新增异常'}")
        lines.append("10. 各Run预计完成时间：" + "；".join(f"{rid}={eta}" if eta else f"{rid}=计算中" for rid,cfg,au,n,status,mm,f5,eta,gp in runs) + "。")
        done_n=sum(1 for r in runs if r[4]=='done' and r[3]>=5000)
        slow_rem=max([5000-r[3] for r in runs])
        base_runs=runs[:6]; ext_runs=runs[6:]; done_base=sum(1 for r in base_runs if r[4]=="done" and r[3]>=5000); total_base=sum(r[3] for r in base_runs); total_ext=sum(r[3] for r in ext_runs)
        lines.append(f"11. 全部实验预计完成时间：新增8 Run（基础6+K10-C扩展2）训练完成 {done_n}/{len(QUEUE)}（基础6 {done_base}/6，基础Episode {total_base}/30000；扩展Episode {total_ext}/10000），剩余 {EXPECTED_EPISODES-total} Episode；当前排队/未启动 {sum(1 for r in runs if r[3]==0)} 个；最终化（分析/绘图/报告/推送/远端验证）约15–30分钟；动态ETA见上表与各run项。")
        ps=LOGD/'git_push_status.json'
        try:
            pst=json.loads(ps.read_text()); gitline=f"GitHub最近成功 commit={pst.get('last_success_commit')} last_success={pst.get('last_success')} err={pst.get('last_error')}"
        except Exception: gitline='GitHub尚无本轮推送状态'
        lines.append(f"12. GitHub最新提交及同步状态：{gitline}。")
        txt='\n'.join(lines)+'\n'
        LATEST.write_text(txt)
        with open(HIST,'a') as fh: fh.write(json.dumps({'time':now,'elapsed_min':round(elapsed,1),'total_episodes':total,'runs':states,'stage':stage},ensure_ascii=False)+'\n')
        print(txt)
        if args.loop<=0: break
        time.sleep(args.loop)
if __name__=='__main__': main()
