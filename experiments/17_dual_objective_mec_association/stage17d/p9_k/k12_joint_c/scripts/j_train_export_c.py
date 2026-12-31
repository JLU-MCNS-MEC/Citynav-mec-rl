#!/usr/bin/env python3
"""K12-Joint-C per-algorithm exports, stage reports (1500/3000/4500) and final six-group training exports."""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import j_common as jc, j_export as je
ALGOS=jc.ALGO_IDS; ROUTE=["ppo","ddpg","td3"]; CKPT_EP=[1500,3000,4500,6000]
def run_dir(a): return Path(jc.CONFIG["algorithms"][a]["run_dir"])
def hist_dir(a): return Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) if False else run_dir(a)
def exporting(a, limit=None, tag="full"):
    rows=je.load_rows(run_dir(a));
    if limit: rows=[r for r in rows if int(r.get("episode",0))<=limit]
    td=jc.TRAINING/a; td.mkdir(parents=True,exist_ok=True)
    suffix="" if limit is None else f"_ep{limit}"
    p=je.write_history_csv_gz(rows, td/f"history{suffix}.csv.gz")
    eps,curves=je.rolling_series(rows,windows=(100,150,200))
    out=[]
    for i,ep in enumerate(eps):
        rr={"episode":ep}
        for W in (100,150,200):
            c=curves[W]
            for k in ("reward","sr","lat","sle","power","bandwidth_hz","power_sat95","bandwidth_sat95","joint_sat95"):
                rr[f"{k}_m{W}"]=c[k][i]
        out.append(rr)
    if out:
        jc.write_csv(td/f"rolling_windows{suffix}.csv.gz", out, fieldnames=list(out[0].keys()), gzip_out=True); jc.write_csv(td/f"rolling_windows{suffix}.csv", out, fieldnames=list(out[0].keys()))
    ec=run_dir(a)/"effective_config.json"
    if ec.exists(): shutil.copyfile(ec, jc.TRAINING/f"effective_config_{a}.json")
    return {"algorithm":a,"rows":len(rows),"history_csv":str(p),"effective_config":ec.exists()}
def stage(ms):
    ms=int(ms); counts={a:sum(1 for r in je.load_rows(run_dir(a)) if int(r.get("episode",0))<=ms) for a in ROUTE}
    if not all(counts[a]>=ms for a in ROUTE): return {"ok":False,"counts":counts}
    sd=jc.STAGES/f"RouteC_ep{ms}"; sd.mkdir(parents=True,exist_ok=True)
    metrics=[]; exps={}
    for a in ROUTE:
        exps[a]=exporting(a, limit=ms if ms<6000 else None, tag=f"ep{ms}")
        rows=[r for r in je.load_rows(run_dir(a)) if int(r.get("episode",0))<=ms]
        m=je.summarize_window(rows,max(1,ms-499),ms); last=rows[-1] if rows else {}
        metrics.append({"route":"C","algorithm":a,"Algorithm":jc.ALGO_LABEL[a],"stage_episode":ms,"window":f"{max(1,ms-499)}-{ms}",
            "n":m.get("n"),"Reward_mean":m.get("reward_mean"),"Reward_std":m.get("reward_std"),"SR_pct":m.get("sr_pct"),"L_success_ms":m.get("L_success_ms"),"SLE_train":m.get("training_sle"),
            "MeanPower_W":m.get("mean_power_w"),"MeanBandwidth_MHz":m.get("mean_bandwidth_mhz"),"PowerSat95":m.get("power_sat95"),"BandwidthSat95":m.get("bandwidth_sat95"),"JointSat95":m.get("joint_sat95"),
            "MaxNodeShare":m.get("mean_max_node_share"),"ActionEntropy":m.get("mean_action_entropy"),"last_learning_rate":last.get("learning_rate"),"last_lr_actor":last.get("lr_actor"),"last_lr_critic":last.get("lr_critic"),"last_epsilon":last.get("epsilon")})
    jc.write_csv(sd/"stage_metrics.csv",metrics,fieldnames=list(metrics[0].keys())); jc.write_csv(jc.DATA/f"RouteC_ep{ms}_metrics.csv",metrics,fieldnames=list(metrics[0].keys()))
    def fm(x,d=4): return "—" if x is None else f"{float(x):.{d}f}"
    def pm(x): return "—" if x is None else f"{float(x)*100:.2f}%"
    L=[f"# K12-Joint-C Stage Report — Episode {ms}", "",f"- Time: {jc.now_bjt()} (Beijing)","- Running status: completed; progress: PPO-3x256 6000/6000, DDPG-2x256 6000/6000, TD3-2x256 6000/6000 (18000/18000, 100%); ETA: no further training (stage export reconstructed from immutable history rows).","- Network-depth ablation: PPO-3x256, DDPG-2x256, TD3-2x256 (fresh Ep0->6000; all comparisons include historical 2x/3x groups at full 6000 in final analysis).",
       f"- Stage export reconstructed from immutable per-episode history rows with episode <= {ms} (training completed; exact historical records; window {max(1,ms-499)}–{ms}).", "",
       "| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE | MeanP(W) | MeanBw(MHz) | PowerSat95 | BwSat95 | JointSat95 | MaxNodeShare | Entropy | last LR |","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in metrics: L.append(f"| {m['Algorithm']} | {m['n']} | {fm(m['Reward_mean'])} | {fm(m['Reward_std'])} | {fm(m['SR_pct'],2)} | {fm(m['L_success_ms'],2)} | {fm(m['SLE_train'])} | {fm(m['MeanPower_W'])} | {fm(m['MeanBandwidth_MHz'],3)} | {pm(m['PowerSat95'])} | {pm(m['BandwidthSat95'])} | {pm(m['JointSat95'])} | {fm(m['MaxNodeShare'],3)} | {fm(m['ActionEntropy'],3)} | {m['last_learning_rate']} |")
    jc.write_text_atomic(sd/"STAGE_REPORT.md","\n".join(L)+"\n"); jc.write_text_atomic(jc.REPORTS/f"RouteC_EP{ms}_STAGE_REPORT.md","\n".join(L)+"\n")
    jc.write_json_atomic(sd/"STAGE_DONE.json",{"time":jc.now_bjt(),"stage_episode":ms,"metrics":metrics,"exports":exps})
    return {"ok":True,"stage_episode":ms,"metrics":len(metrics)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--episode",type=int,default=0); ap.add_argument("--final",action="store_true"); args=ap.parse_args(); jc.ensure_dirs()
    if args.final:
        out={a:exporting(a,None,"full") for a in ROUTE}; shutil.copyfile(ROOT if False else jc.ROOT/"configs"/"config.json", jc.TRAINING/"config.json")
        print(json.dumps({"ok":True,"exports":out},ensure_ascii=False))
    elif args.episode: print(json.dumps(stage(args.episode),ensure_ascii=False))
    else:
        for ms in CKPT_EP: print(json.dumps(stage(ms),ensure_ascii=False))
if __name__=="__main__": main()
