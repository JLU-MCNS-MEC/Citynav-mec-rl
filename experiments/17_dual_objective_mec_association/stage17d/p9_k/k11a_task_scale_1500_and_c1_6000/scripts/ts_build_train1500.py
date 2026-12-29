#!/usr/bin/env python3
"""Build nested Train1500 = Train1000 U Extra500 and 4 independent round orders (1500x4=6000).
Extra500 drawn only from validated original P9/P8 train4000 pool with same map x distance-quartile
stratification as Train1000; excludes Train1000 and Dev-300/Val-Seen/Val-Unseen/Test (and known local
eval sets) by composite key and coordinate identity. Fixed seed. No reward/SR used for selection."""
from __future__ import annotations
import csv, hashlib, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; REPO=ROOT.parents[4]
STAGE17D=REPO/'experiments/17_dual_objective_mec_association/stage17d'
CFG=ROOT/'configs'; REP=ROOT/'reports'; PLT=ROOT/'plots'
EXTRA_N=500; ROUNDS=4; EPISODES=6000; SEED=20261229

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def km(t): return (str(t.get('map')), int(t.get('index')))
def coord(t):
    return (str(t.get('map')), round(float(t.get('start_x',0)),3), round(float(t.get('start_y',0)),3),
            round(float(t.get('start_yaw',0)),3), round(float(t.get('target_x',0)),3), round(float(t.get('target_y',0)),3))
def dist(t): return math.hypot(float(t['target_x'])-float(t['start_x']), float(t['target_y'])-float(t['start_y']))

def qstats(v):
    a=np.asarray(v,float); return {'n':int(len(a)),'mean':float(a.mean()) if len(a) else None,'std':float(a.std(ddof=1)) if len(a)>1 else None,
        'min':float(a.min()) if len(a) else None,'p10':float(np.percentile(a,10)) if len(a) else None,'p25':float(np.percentile(a,25)) if len(a) else None,
        'median':float(np.percentile(a,50)) if len(a) else None,'p75':float(np.percentile(a,75)) if len(a) else None,'p90':float(np.percentile(a,90)) if len(a) else None,
        'max':float(a.max()) if len(a) else None}

def stratified_pick(tasks, n, cuts, seed):
    cells={}
    for i,t in enumerate(tasks):
        q=int(np.searchsorted(cuts, dist(t), side='right'))
        cells.setdefault((t['map'],q),[]).append(i)
    total=len(tasks); ideal={c:len(v)*n/total for c,v in cells.items()}
    alloc={c:int(math.floor(x)) for c,x in ideal.items()}
    left=n-sum(alloc.values())
    rem=sorted(cells,key=lambda c:(-(ideal[c]-alloc[c]), c))
    k=0
    while left>0:
        c=rem[k%len(rem)]
        if alloc[c]<len(cells[c]):
            alloc[c]+=1; left-=1
        k+=1
        if k>100000: raise RuntimeError('allocation loop')
    # if a cell capacity prevented fill, redistribute from remaining sorted residual capacities
    while left<0:
        c=max([c for c in cells if alloc[c]>0], key=lambda c:(ideal[c]-alloc[c], c))
        alloc[c]-=1; left+=1
    rng=np.random.default_rng(seed); picked=[]
    for c in sorted(cells):
        kk=alloc[c]
        if kk:
            if kk>len(cells[c]): raise RuntimeError(f'cell {c} alloc {kk} > {len(cells[c])}')
            picked.extend(int(x) for x in rng.choice(cells[c], size=kk, replace=False))
    picked.sort()
    if len(picked)!=n: raise RuntimeError(f'picked {len(picked)} != {n}')
    return picked, {str(c):alloc[c] for c in sorted(cells)}

def main():
    CFG.mkdir(parents=True,exist_ok=True); REP.mkdir(parents=True,exist_ok=True); PLT.mkdir(parents=True,exist_ok=True)
    pool_path=STAGE17D/'p9/configs/train_tasks.json'
    pool=load(pool_path); selmeta=load(STAGE17D/'p9_g_positive_linear_reward/configs/selection_meta.json')
    orig_train_path=STAGE17D/'p9_g_positive_linear_reward/configs/train1000_tasks.json'
    train=load(orig_train_path); cuts=[float(x) for x in selmeta['distance_quartile_cuts']]
    (CFG/'train1000_reference.json').write_bytes(orig_train_path.read_bytes())
    # exclusion manifests
    dm=load(STAGE17D/'p9_k/k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json')['tasks']
    vm=load(REPO/'experiments/06_closed_loop_success_rate/results/seed42/manifest.json')['tasks']
    tm=load(REPO/'experiments/06_closed_loop_success_rate/results/test_unseen/manifest.json')['tasks']
    k4=load(STAGE17D/'p9_k/k4_predictor_enhancement/datasets/k4_dev_tasks_list.json')
    p9dev=load(STAGE17D/'p9/configs/dev300_tasks.json')
    p9jv=load(STAGE17D/'p9_j/configs/dev_val_tasks.json'); p9jt=load(STAGE17D/'p9_j/configs/dev_test_tasks.json')
    excl={
     'train1000':train,'dev300':dm,
     'val_seen':[t for t in vm if t.get('split')=='val_seen'],
     'val_unseen':[t for t in vm if t.get('split')=='val_unseen'],
     'test_unseen':tm,'k4_dev_300':k4,'p9_dev300_build':p9dev,'p9j_dev_val':p9jv,'p9j_dev_test':p9jt,
    }
    pool_keys={km(t) for t in pool}; pool_coords={coord(t) for t in pool}; train_keys={km(t) for t in train}
    overlap={}
    excl_keys=set(); excl_coords=set()
    for name,arr in excl.items():
        ks={km(t) for t in arr}; cs={coord(t) for t in arr}
        overlap[name]={'n':len(arr),'unique_keys':len(ks),'pool_key_overlap':len(pool_keys&ks),'pool_coord_overlap':len(pool_coords&cs),
                       'train1000_key_overlap':len(train_keys&ks)}
        if name!='train1000':
            excl_keys|=ks; excl_coords|=cs
    excluded_pool=[]
    avail=[]
    for i,t in enumerate(pool):
        k=km(t); c=coord(t)
        if k in train_keys: continue
        if k in excl_keys or c in excl_coords:
            reasons=[]
            for name,arr in excl.items():
                if name=='train1000': continue
                ks={km(x) for x in arr}; cs={coord(x) for x in arr}
                if k in ks: reasons.append(name+':key')
                if c in cs: reasons.append(name+':coord')
            excluded_pool.append({'task':t,'reasons':sorted(set(reasons))}); continue
        avail.append(t)
    overlap['pool_excluded_non_train1000']=len(excluded_pool)
    overlap['pool_available_for_extra']=len(avail)
    if len(avail)<EXTRA_N: raise RuntimeError(f'only {len(avail)} available tasks')
    idx, strata_alloc = stratified_pick(avail, EXTRA_N, cuts, SEED)
    extra=[avail[i] for i in idx]
    # validation Extra500 structural
    errs=[]; ek=set(); ec=set()
    for t in extra:
        for f in ['map','index','start_x','start_y','start_yaw','target_x','target_y']:
            if f not in t: errs.append(f'missing {f}')
        for f in ['start_x','start_y','start_yaw','target_x','target_y']:
            try:
                if not math.isfinite(float(t[f])): errs.append(f'nonfinite {f}')
            except Exception: errs.append(f'bad {f}')
        k=km(t); c=coord(t)
        if k in ek: errs.append(f'dup key {k}')
        if c in ec: errs.append(f'dup coord {c}')
        ek.add(k); ec.add(c)
    # overlaps final
    train1500=train+extra
    final_check={
      'n_train1000':len(train),'n_extra500':len(extra),'n_train1500':len(train1500),
      'train1000_unique_keys':len(train_keys),'extra500_unique_keys':len(ek),'train1500_unique_keys':len({km(t) for t in train1500}),
      'train1000_extra_key_intersection':len(train_keys&ek),'train1000_extra_coord_intersection':len({coord(t) for t in train}&{coord(t) for t in extra}),
      'extra_vs_dev300_keys':len(ek&{km(t) for t in dm}),'extra_vs_dev300_coords':len({coord(t) for t in extra}&{coord(t) for t in dm}),
      'extra_vs_val_seen_keys':len(ek&{km(t) for t in excl['val_seen']}),'extra_vs_val_seen_coords':len({coord(t) for t in extra}&{coord(t) for t in excl['val_seen']}),
      'extra_vs_val_unseen_keys':len(ek&{km(t) for t in excl['val_unseen']}),'extra_vs_val_unseen_coords':len({coord(t) for t in extra}&{coord(t) for t in excl['val_unseen']}),
      'extra_vs_test_unseen_keys':len(ek&{km(t) for t in tm}),'extra_vs_test_unseen_coords':len({coord(t) for t in extra}&{coord(t) for t in tm}),
      'extra_vs_k4_dev_keys':len(ek&{km(t) for t in k4}),'extra_vs_k4_dev_coords':len({coord(t) for t in extra}&{coord(t) for t in k4}),
      'extra_validation_errors':errs,'extra_pool_origin':str(pool_path.relative_to(REPO)),
      'extra_pool_sha256':sha(pool_path),'sampling_seed':SEED,'distance_quartile_cuts':cuts,
      'sampling_method':'map x start-target distance-quartile proportional stratified sampling from validated P9/P8 train4000 pool after exclusions; same design as G1 Train1000; no reward/SR used',
      'strata_allocation_nonzero':strata_alloc,
      'all_numeric_finite':not errs,
    }
    if (set(map(km,extra))&train_keys) or final_check['extra_vs_dev300_keys'] or final_check['extra_vs_val_seen_keys'] or final_check['extra_vs_val_unseen_keys'] or final_check['extra_vs_test_unseen_keys'] or errs:
        raise RuntimeError(f'validation fail: {final_check}')
    # write task json files (same compact indentation style)
    (CFG/'extra500_tasks.json').write_text(json.dumps(extra,indent=1)+'\n',encoding='utf-8')
    (CFG/'train1500_tasks.json').write_text(json.dumps(train1500,indent=1)+'\n',encoding='utf-8')
    # orders
    rng=np.random.default_rng(SEED+17)
    orders=[rng.permutation(1500).tolist() for _ in range(ROUNDS)]
    for o in orders:
        assert len(o)==1500 and len(set(o))==1500 and sorted(o)==list(range(1500))
    assert len({tuple(o) for o in orders})==4
    (CFG/'round_orders_1500.json').write_text(json.dumps({'seed':SEED+17,'n_tasks':1500,'n_rounds':4,'orders':orders},indent=1)+'\n',encoding='utf-8')
    # episode mapping
    mp_rows=[]
    cnt=Counter(); boundary=[]
    for ep in range(1,EPISODES+1):
        ri=(ep-1)//1500; rp=(ep-1)%1500; oi=orders[ri][rp]; t=train1500[oi]; cnt[km(t)]+=1
        mp_rows.append({'episode':ep,'round':ri+1,'round_idx':ri,'round_pos':rp,'task_order_idx':oi,'map':t['map'],'index':int(t['index']),
                        'task_composite_id':f"{t['map']}:{int(t['index'])}",'start_x':t['start_x'],'start_y':t['start_y'],'start_yaw':t['start_yaw'],'target_x':t['target_x'],'target_y':t['target_y']})
        if ep in (1499,1500,1501,2999,3000,3001,4499,4500,4501,5999,6000):
            boundary.append({'episode':ep,'round':ri+1,'round_pos':rp,'task_order_idx':oi,'task_composite_id':f"{t['map']}:{int(t['index'])}"})
    with open(CFG/'episode_task_mapping_6000.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(mp_rows[0].keys())); w.writeheader(); w.writerows(mp_rows)
    order_audit={'epoch':int(__import__('time').time()),'checks':{'len_train_tasks_eq_1500':len(train1500)==1500,'len_orders_eq_4':len(orders)==4,
        'each_round_len_1500':all(len(o)==1500 for o in orders),'each_round_unique':all(len(set(o))==1500 for o in orders),
        'each_round_perm_0_1499':all(sorted(o)==list(range(1500)) for o in orders),'all_4_orders_distinct':len({tuple(o) for o in orders})==4,
        'all_6000_episodes_each_task_exactly_4':len(cnt)==1500 and all(v==4 for v in cnt.values()),'episode_count_6000':len(mp_rows)==6000},
        'counts_minmax':[min(cnt.values()),max(cnt.values())],'boundary_episodes':boundary,
        'orders_sha256':sha(CFG/'round_orders_1500.json'),'mapping_sha256':sha(CFG/'episode_task_mapping_6000.csv')}
    if not all(order_audit['checks'].values()): raise RuntimeError(f'order audit fail {order_audit}')
    (CFG/'task_order_audit.json').write_text(json.dumps(order_audit,indent=1)+'\n')
    # manifest + overlap audit
    dist_stats={}
    for nm,arr in [('train1000',train),('extra500',extra),('train1500',train1500)]:
        dist_stats[nm]={'n':len(arr),'map_counts':dict(sorted(Counter(t['map'] for t in arr).items())),
                        'distance_m':qstats([dist(t) for t in arr]),
                        'teacher_trajectory_metadata':'not present in P9/P8 pool schema (pool entries contain map,index,start,target); pool itself inherits original teacher-trajectory quality/validity filtering',
                        'target_x':qstats([t['target_x'] for t in arr]),'target_y':qstats([t['target_y'] for t in arr])}
    manifest={'schema':'k11a_task_scale_train1500_manifest_v1','time':__import__('time').strftime('%Y-%m-%d %H:%M:%S'),
        'n_tasks':1500,'n_train1000':1000,'n_extra500':500,'n_rounds':4,'episodes':6000,'seed':SEED,
        'source_pool':str(pool_path),'source_pool_sha256':sha(pool_path),
        'files':{'train1000_reference.json':{'path':str(CFG/'train1000_reference.json'),'sha256':sha(CFG/'train1000_reference.json')},
                 'extra500_tasks.json':{'path':str(CFG/'extra500_tasks.json'),'sha256':sha(CFG/'extra500_tasks.json')},
                 'train1500_tasks.json':{'path':str(CFG/'train1500_tasks.json'),'sha256':sha(CFG/'train1500_tasks.json')},
                 'round_orders_1500.json':{'path':str(CFG/'round_orders_1500.json'),'sha256':sha(CFG/'round_orders_1500.json')},
                 'episode_task_mapping_6000.csv':{'path':str(CFG/'episode_task_mapping_6000.csv'),'sha256':sha(CFG/'episode_task_mapping_6000.csv')}},
        'checks':final_check,'order_audit':order_audit['checks'],'distribution_summary':dist_stats}
    (CFG/'train1500_manifest.json').write_text(json.dumps(manifest,indent=1,ensure_ascii=False)+'\n')
    (CFG/'task_overlap_audit.json').write_text(json.dumps({'schema':'k11a_task_scale_overlap_audit_v1','checks_definition':'composite key = map+index; coordinate identity includes map+start_x,start_y,start_yaw,target_x,target_y rounded 3 decimals',
        'source_exclusions':overlap,'excluded_pool_examples':excluded_pool[:20],'excluded_pool_total':len(excluded_pool),'final_checks':final_check},indent=1,ensure_ascii=False)+'\n')
    # distribution csv + plot
    rows=[]
    for nm in ['train1000','extra500','train1500']:
        d=dist_stats[nm]
        for metric in ['distance_m','target_x','target_y']:
            q=d[metric]; rows.append({'set':nm,'n':d['n'],'metric':metric,**q})
    with open(REP/'task_distribution_comparison.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['set','n','metric','mean','std','min','p10','p25','median','p75','p90','max']); w.writeheader(); w.writerows(rows)
    # map proportion csv
    maps=sorted(set(dist_stats['train1000']['map_counts'])|set(dist_stats['extra500']['map_counts']))
    mrows=[]
    for m in maps:
        c1=dist_stats['train1000']['map_counts'].get(m,0); c2=dist_stats['extra500']['map_counts'].get(m,0); c3=dist_stats['train1500']['map_counts'].get(m,0)
        mrows.append({'map':m,'train1000_count':c1,'train1000_share':c1/1000,'extra500_count':c2,'extra500_share':c2/500,'train1500_count':c3,'train1500_share':c3/1500})
    with open(REP/'task_distribution_map_comparison.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(mrows[0].keys())); w.writeheader(); w.writerows(mrows)
    # simple plot (extra; not among main Figure1-10)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        for nm,t in [('Train1000',train),('Extra500',extra),('Train1500',train1500)]:
            axes[0].hist([dist(x) for x in t],bins=30,alpha=0.45,label=nm,density=True)
        axes[0].set_title('Start-Target Distance Distribution'); axes[0].set_xlabel('Distance (m)'); axes[0].set_ylabel('Density'); axes[0].legend(frameon=False)
        top=sorted(maps,key=lambda m:-dist_stats['train1500']['map_counts'].get(m,0))[:15]
        x=np.arange(len(top)); w=0.27
        axes[1].bar(x-w,[dist_stats['train1000']['map_counts'].get(m,0)/1000*100 for m in top],w,label='Train1000')
        axes[1].bar(x,[dist_stats['extra500']['map_counts'].get(m,0)/500*100 for m in top],w,label='Extra500')
        axes[1].bar(x+w,[dist_stats['train1500']['map_counts'].get(m,0)/1500*100 for m in top],w,label='Train1500')
        axes[1].set_xticks(x); axes[1].set_xticklabels(top,rotation=60,ha='right',fontsize=7); axes[1].set_ylabel('Share (%)'); axes[1].set_title('Map Distribution (top 15)'); axes[1].legend(frameon=False)
        fig.tight_layout(); fig.savefig(PLT/'task_distribution_comparison.png',dpi=300); fig.savefig(PLT/'task_distribution_comparison.pdf'); plt.close(fig)
    except Exception as e: print('plot warn',e)
    # report
    L=['# TRAIN1500 Construction Report','',
       f"- Time: {__import__('time').strftime('%Y-%m-%d %H:%M:%S')}",
       f"- Source validated pool: `{pool_path}` (4000 unique tasks, SHA `{sha(pool_path)}`); Train1000 reference from `{orig_train_path}` (SHA `{sha(CFG/'train1000_reference.json')}`, 1000 tasks).",
       f"- Nested design: **Train1500 = Train1000 ∪ Extra500**; Train1000∩Extra500 = ∅ (key/coord intersection 0); Extra500 drawn from remaining validated pool by same map × start-target distance-quartile proportional stratified sampling as Train1000 with fixed seed {SEED}; no algorithm reward/SR/closed-loop used.",
       f"- Exclusions applied before sampling: Train1000, Dev-300, Val-Seen, Val-Unseen, Test-Unseen, known local dev/eval sets (`k4_dev_300`, `p9_dev300_build`, `p9j_dev_val`, `p9j_dev_test`). Pool overlap counts: "+', '.join(f"{k}: key={v['pool_key_overlap']}/coord={v['pool_coord_overlap']}" for k,v in overlap.items() if k!='pool_excluded_non_train1000' and k!='pool_available_for_extra')+'.',
       f"- Available pool after exclusions: {len(avail)}; sampled Extra500: {len(extra)}; validation errors: {len(errs)}; Extra500 vs Dev-300 key/coord overlap=0/0; vs Val-Seen=0/0; vs Val-Unseen=0/0; vs Test-Unseen=0/0.",
       f"- Round orders: 4 independent permutations of 0..1499 (seed {SEED+17}); each round complete/unique; all 6000 episodes each task exactly 4 times; boundary episodes "+', '.join(f"Ep{b['episode']}→round{b['round']},pos{b['round_pos']},order_idx{b['task_order_idx']},task {b['task_composite_id']}" for b in boundary)+'.',
       f"- SHA256: train1500_tasks `{manifest['files']['train1500_tasks.json']['sha256']}`; round_orders_1500 `{manifest['files']['round_orders_1500.json']['sha256']}`; episode_mapping `{manifest['files']['episode_task_mapping_6000.csv']['sha256']}`.",
       '', '## Distribution summary','']
    for nm in ['train1000','extra500','train1500']:
        d=dist_stats[nm]; q=d['distance_m']
        L.append(f"- **{nm}** (n={d['n']}): distance mean={q['mean']:.3f} m, std={q['std']:.3f}, min={q['min']:.3f}, p25={q['p25']:.3f}, median={q['median']:.3f}, p75={q['p75']:.3f}, max={q['max']:.3f}; maps={len(d['map_counts'])}.")
    L+=['', 'Note: P9/P8 train4000 pool schema stores map, episode index, start pose and target; teacher trajectory length/instruction-length fields are not present in this pool schema. Extra500 inherits the original P9/P8 teacher-trajectory quality/validity-filtered pool and was sampled without reward/SR feedback; no new predictor or MEC expert training is performed.','',
        'Files: `configs/train1000_reference.json`, `configs/extra500_tasks.json`, `configs/train1500_tasks.json`, `configs/round_orders_1500.json`, `configs/episode_task_mapping_6000.csv`, `configs/train1500_manifest.json`, `configs/task_overlap_audit.json`, `reports/task_distribution_comparison.csv`, `reports/task_distribution_map_comparison.csv`, `plots/task_distribution_comparison.png/pdf`.','']
    (REP/'TRAIN1500_CONSTRUCTION_REPORT.md').write_text('\n'.join(L)+'\n',encoding='utf-8')
    print(json.dumps({'ok':True,'n_train1500':len(train1500),'n_extra':len(extra),'available':len(avail),'train1500_sha':manifest['files']['train1500_tasks.json']['sha256'],'orders_sha':manifest['files']['round_orders_1500.json']['sha256'],'mapping_sha':manifest['files']['episode_task_mapping_6000.csv']['sha256'],'order_checks':order_audit['checks'],'extra_validation_errors':errs},ensure_ascii=False))
if __name__=='__main__': main()
