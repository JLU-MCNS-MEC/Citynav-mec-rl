#!/usr/bin/env python3
"""P9-K3: eight-strategy Val-Seen report, CSV and plots."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P9K=Path(__file__).resolve().parents[1]
K3=Path("/data/citynav_mec/runs/p9_k/k3")
OUT=P9K/"k3_closed_loop"
CSV=Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_revised/reports/P9G_VALSEEN_EVAL.csv")
COL={"dqn":"#2a78d6","sac":"#eb6834","ppo":"#1baf7a","td3":"#6250d6","ddpg":"#8c564b"}

def k2row(a):
    rows=[json.loads(l) for l in (K3/a/"shard0/journal.jsonl").read_text().splitlines() if l.strip()]
    sr=float(np.mean([r["success"] for r in rows])); d=float(np.mean([r["d_sum_ms"] for r in rows]))
    ds=float(np.mean([r["d_sum_ms"] for r in rows if r["success"]])) if any(r["success"] for r in rows) else float("nan")
    df=float(np.mean([r["d_sum_ms"] for r in rows if not r["success"]])) if any(not r["success"] for r in rows) else float("nan")
    return {"name":f"K2-{a.upper()}","reward":0.01*sr+0.99*(1-d/80000),"sr":sr,
            "d":d,"dsr":d/sr,"dsucc":ds,"dfail":df,"steps":float(np.mean([r["steps"] for r in rows])),
            "energy":float(np.mean([r["energy_j"] for r in rows])),"ne":float(np.mean([r["ne_m"] for r in rows])),
            "regret":float(np.mean([r["regret_mean"] for r in rows]))}

def main():
    fixed=[]
    for r in csv.DictReader(CSV.open()):
        if r["method"] not in ("max_quality","weighted05","min_latency"): continue
        sr=float(r["sr"]); d=float(r["d_sum_ms"])
        fixed.append({"name":{"max_quality":"Max-Quality","weighted05":"Weighted05","min_latency":"Min-Latency"}[r["method"]],
                      "reward":0.01*sr+0.99*(1-d/80000),"sr":sr,"d":d,"dsr":d/sr,
                      "dsucc":float(r["d_sum_success_ms"]),"dfail":float("nan"),
                      "steps":float("nan"),"energy":float("nan"),"ne":float("nan"),"regret":float("nan")})
    rows=fixed+[k2row(a) for a in ("dqn","sac","ppo","td3","ddpg")]
    with (OUT/"P9_K3_VALSEEN_TABLE.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L=["# P9-K3 K2 五算法完整 Val-Seen 闭环评价","",
       "数据：2498 条 Val-Seen 任务；评价口径 Reward = 0.01·SR + 0.99·(1−D/80000)，",
       "D 为全体任务平均累积协作时延，SR 加权 E2E = D/SR。历史固定策略由 P9-G 汇总重算。","",
       "| 策略 | Reward | SR | 累积 E2E | SR加权 E2E | SR≥50% |","|---|---:|---:|---:|---:|---|"]
    for r in rows:
        L.append(f"| {r['name']} | {r['reward']:.4f} | {r['sr']*100:.2f}% | {r['d']/1000:.3f} s | {r['dsr']/1000:.3f} s | {'是' if r['sr']>=0.5 else '否'} |")
    L+=["","## 补充指标（K2）","","| 算法 | 成功任务时延 | 失败任务时延 | 步数 | 能量 J | NE m | Regret ms |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows[3:]:
        L.append(f"| {r['name']} | {r['dsucc']:.0f} | {r['dfail']:.0f} | {r['steps']:.1f} | {r['energy']:.0f} | {r['ne']:.1f} | {r['regret']:.1f} |")
    L+=["","## 结论","",
        "- 无 K2 算法满足 SR≥50%；DQN 47.0%、DDPG 44.8% 最高。",
        "- K2 的 Reward 优势来自更短累积时延/更快失败；SAC/TD3/DDPG Reward 超过 Weighted05，但 SR 低 10–21pp。",
        "- SR 加权 E2E 仅 DDPG（14.70 s）略优于 Weighted05（14.75 s），仍高于 Min-Latency（13.33 s）。",
        "- K3 结果仅用于评价，不回流 K4-D/K5 的预测器训练、模型选择、奖励或状态设计。"]
    (OUT/"P9_K3_VALSEEN_RESULTS.md").write_text("\n".join(L)+"\n")
    # plots
    names=[r["name"] for r in rows]
    def bar(vals,title,fn,fmt,ref=None):
        fig,ax=plt.subplots(figsize=(10,4.6)); fig.patch.set_facecolor("#fcfcfb")
        colors=["#898781"]*3+[COL[a] for a in ("dqn","sac","ppo","td3","ddpg")]
        b=ax.bar(range(len(rows)),vals,color=colors,width=.68)
        for i,v in enumerate(vals): ax.text(i,v,fmt(v),ha="center",va="bottom",fontsize=8)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels(names,rotation=25,ha="right",fontsize=8)
        ax.set_title(title,fontsize=12); ax.spines[["top","right"]].set_visible(False)
        if ref is not None: ax.axhline(ref,color="#d03b3b",ls="--",lw=.9)
        fig.tight_layout(); fig.savefig(OUT/"plots"/fn,dpi=160); plt.close(fig)
    bar([r["reward"] for r in rows],"Reward (Val-Seen, 2498)","k3_reward.png",lambda v:f"{v:.4f}")
    bar([r["sr"]*100 for r in rows],"Success rate (%)","k3_sr.png",lambda v:f"{v:.1f}",ref=50)
    bar([r["d"]/1000 for r in rows],"Cumulative E2E (s)","k3_e2e.png",lambda v:f"{v:.2f}")
    bar([r["dsr"]/1000 for r in rows],"SR-weighted E2E (s)","k3_dsr.png",lambda v:f"{v:.2f}")
    print("wrote report, csv and plots")

if __name__=="__main__": main()
