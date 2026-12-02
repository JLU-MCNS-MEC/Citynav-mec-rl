import argparse,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; P8=HERE.parent; REPO=P8.parents[3]
for p in [P8/"rewards",REPO/"experiments/17_dual_objective_mec_association/stage17c",REPO/"experiments/17_dual_objective_mec_association/src",REPO/"experiments/17_dual_objective_mec_association/stage17d/p6",REPO/"experiments/16_cumulative_e2e_association/p1",REPO/"experiments/12_hetero_mec_association/scripts"]:
    sys.path.insert(0,str(p))
import train17c as base
from tasks_p6 import splits
from reward_p8 import RewardP8
POL=["random","max_rate","min_latency","max_quality","fixed_large"]
def choose(pol,env,pool,rng):
    rows=env.candidate_table(); feas=[i for i,r in enumerate(rows) if r["feasible"]]
    if not feas: return None
    if pol=="random": return int(rng.choice(feas))
    if pol=="max_rate": return max(feas,key=lambda i:rows[i]["latency"]["uplink_rate_bps"])
    if pol=="min_latency": return min(feas,key=lambda i:rows[i]["latency"]["d_coll_ms"])
    if pol=="max_quality": return max(feas,key=lambda i:(pool.quality[rows[i]["model_type"]],-rows[i]["latency"]["d_coll_ms"]))
    if pol=="fixed_large":
        c=[i for i in feas if rows[i]["model_type"]=="large"]
        return min(c,key=lambda i:rows[i]["latency"]["d_coll_ms"]) if c else min(feas,key=lambda i:rows[i]["latency"]["d_coll_ms"])
    raise ValueError(pol)
ap=argparse.ArgumentParser(); ap.add_argument("--policy",required=True,choices=POL); ap.add_argument("--device",default="cuda"); ap.add_argument("--out",required=True); args=ap.parse_args()
pool=base.load_pool("p4",args.device); cfg=base.load_config(str(REPO/"experiments/17_dual_objective_mec_association/configs/default.json"))
env=base.EpisodeEnv17(base.build_deployment_by_map(),args.device,pool.models,base.load_norm(),cfg,flops_map=pool.flops,state_e2e_from_pool=True,step_cap=cfg.max_steps)
rng=np.random.default_rng(42); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
rows=[]
for task in splits()["dev300"]:
    env.start(task); rew=RewardP8(); rew.reset(env); done=False; total=0.0
    while not done:
        a=choose(args.policy,env,pool,rng); _,done,info=env.step(a); total+=rew.step(env,info,done)
    rows.append({"task_index":int(task["index"]),"success":bool(env.success),"reward":total,"steps":int(env.step_idx),"d_sum_ms":float(env.cumulative_coll_latency_ms)})
    if len(rows)%50==0: print(args.policy,len(rows),flush=True)
(out/"history.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
summ={"policy":args.policy,"n":len(rows),"sr":float(np.mean([r["success"] for r in rows])),"reward":float(np.mean([r["reward"] for r in rows])),"delay_ms":float(np.mean([r["d_sum_ms"] for r in rows])),"steps":float(np.mean([r["steps"] for r in rows]))}
(out/"summary.json").write_text(json.dumps(summ,indent=2)); print(summ)
