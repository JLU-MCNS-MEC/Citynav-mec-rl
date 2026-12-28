#!/usr/bin/env python3
"""Offline TD3 deterministic-actor collapse probe for K11-A-TD3-SAC-Hyperparam.

Fixed probe set (identical to the prior TD3 consistency audit):
    torch.manual_seed(20261228); X = torch.randn(500, 159)
It evaluates ONLY saved actor checkpoints, with NO environment rollout and no
Dev-300 / C1 / Val-Seen / Val-Unseen / Test / closed-loop evaluation.
Checkpoints: Ep3000/3500/4000/4500/5000 for T0 (reference) and T1/T2.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import hp_common as hc
from hp_nets_netdepth import ActorCriticNetDepth

CHECKPOINTS=[3000,3500,4000,4500,5000]
DEPLOY=["small","medium","ts","tm","large"]*2  # action 0..9 -> node 0..9 expert type
NODES=[f"node{i}" for i in range(10)]
EXPERTS=["small","medium","ts","tm","large"]
COLLAPSE_MAX_SHARE=0.80
COLLAPSE_ENTROPY=0.30  # normalized action entropy (0..1)

def checkpoint_path(run_dir,ep):
    rd=Path(run_dir)
    cand=[rd/f"stage_{ep}.pt",rd/"checkpoints"/f"milestone_{ep}.pt",rd/f"milestone_{ep}.pt",rd/f"ep{ep}.pt"]
    # last.pt is only a valid source for the final ep if it records that episode
    for p in cand:
        if p.exists(): return p
    for p in rd.glob(f"*{ep}*.pt"):
        return p
    return None

def load_actor(run_dir,ep,hidden_dims=(256,256,256),state_dim=159,n_act=10):
    p=checkpoint_path(run_dir,ep)
    if p is None: return None,None,None
    try:
        ck=torch.load(p,map_location="cpu",weights_only=False)
        ep_ck=int(ck.get("episode",ep))
        if ep_ck!=int(ep):
            # Do not silently use a mismatched checkpoint.
            return None,None,{"path":str(p),"error":f"checkpoint episode {ep_ck} != requested {ep}"}
        pol=ck.get("policy") or {}
        sd=pol.get("pi") if isinstance(pol,dict) else None
        if sd is None: return None,None,{"path":str(p),"error":"missing policy.pi"}
        net=ActorCriticNetDepth(state_dim=state_dim,hidden_dims=tuple(hidden_dims),n_act=n_act)
        # policy.pi may be a raw state_dict or a wrapped dict; normalize keys.
        if isinstance(sd,dict) and "state_dict" in sd and isinstance(sd["state_dict"],dict): sd=sd["state_dict"]
        try:
            net.load_state_dict(sd,strict=True)
        except Exception:
            # Some older save formats may include pi./v. prefixes; strip safely only if exact keys are absent.
            alt={ (k[3:] if k.startswith("pi.") else k):v for k,v in sd.items() if (k[3:] if k.startswith("pi.") else k) in net.state_dict() }
            net.load_state_dict(alt,strict=True)
        net.eval()
        return net,p,{"episode":ep_ck,"sha256":hc.sha256_file(p),"path":str(p),"size_bytes":Path(p).stat().st_size}
    except Exception as e:
        return None,p,{"path":str(p),"error":f"{type(e).__name__}: {e}"}

def normalized_entropy(counts):
    c=np.asarray(counts,dtype=float); total=c.sum()
    if total<=0: return 0.0
    p=c[c>0]/total
    if len(c)<=1: return 0.0
    return float(-(p*np.log(p)).sum()/np.log(len(c)))

def analyze(actions,probs=None, logits_margin=None):
    n=len(actions); counts=np.bincount(actions,minlength=10).astype(int)
    shares=counts.astype(float)/max(n,1)
    expert_counts={e:0 for e in EXPERTS}
    for i,c in enumerate(counts): expert_counts[DEPLOY[i]]+=int(c)
    expert_shares={e:expert_counts[e]/max(n,1) for e in EXPERTS}
    max_share=float(shares.max()); ent=normalized_entropy(counts)
    top_nodes=sorted([{"node":NODES[i],"count":int(counts[i]),"share":float(shares[i]),"expert":DEPLOY[i]} for i in range(10)],key=lambda x:-x["count"])[:3]
    return {
        "n_states":int(n),"action_counts":[int(x) for x in counts],"node_shares":{NODES[i]:float(shares[i]) for i in range(10)},
        "unique_actions":int((counts>0).sum()),"max_node_share":max_share,"top_nodes":top_nodes,
        "normalized_action_entropy":ent,
        "expert_counts":expert_counts,"expert_shares":expert_shares,
        "collapse_risk_flag":bool(max_share>=COLLAPSE_MAX_SHARE or ent<=COLLAPSE_ENTROPY),
        "risk_thresholds":{"max_node_share_ge":COLLAPSE_MAX_SHARE,"normalized_action_entropy_le":COLLAPSE_ENTROPY},
        "note":"risk flag is a descriptive threshold on the offline fixed Gaussian probe (diagnostic only; not a closed-loop result)",
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--once",action="store_true"); args=ap.parse_args()
    hc.ensure_dirs()
    torch.manual_seed(20261228)
    X=torch.randn(500,int(hc.CONFIG["common"]["state_dim"]),dtype=torch.float32)
    refs=hc.CONFIG["references"]
    tasks_meta={
        "T0":{"label":"T0 TD3 3x256 fixed1e-4 B128 (Ep1-5000)","run_dir":refs["T0"]["run_dir"],"hidden_dims":refs["T0"]["hidden_dims"]},
        "T1":{"label":"T1 TD3 3x256 LR5e-5 B128","run_dir":hc.TASK_BY_ID["T1"]["run_dir"],"hidden_dims":[256,256,256]},
        "T2":{"label":"T2 TD3 3x256 LR1e-4 B64","run_dir":hc.TASK_BY_ID["T2"]["run_dir"],"hidden_dims":[256,256,256]},
    }
    records=[]; per_label={}; missing=[]; errors=[]
    for tid in ("T0","T1","T2"):
        m=tasks_meta[tid]; per_label[tid]={"label":m["label"],"checkpoints":{}}
        for ep in CHECKPOINTS:
            net,p,meta=load_actor(m["run_dir"],ep,hidden_dims=m.get("hidden_dims") or (256,256,256),state_dim=X.shape[1],n_act=10)
            if net is None:
                rec={"label_id":tid,"label":m["label"],"episode":ep,"available":False,"meta":meta or {}}
                (missing if (meta is None or "error" not in meta) else errors).append({"label_id":tid,"episode":ep,"meta":meta})
                per_label[tid]["checkpoints"][str(ep)]=rec
                continue
            with torch.no_grad():
                logits,v=net(X)
                probs=torch.softmax(logits,dim=-1)
                actions=logits.argmax(dim=-1).cpu().numpy().astype(int)
                max_prob=probs.max(dim=-1).values.cpu().numpy()
                srt=torch.sort(logits,dim=-1,descending=True).values
                margin=(srt[:,0]-srt[:,1]).cpu().numpy()
                lstd=logits.std(dim=-1).cpu().numpy()
                vv=v.cpu().numpy()
            an=analyze(actions)
            rec={"label_id":tid,"label":m["label"],"episode":ep,"available":True,"checkpoint":meta,
                 "deterministic_actions":actions.tolist(),
                 "deterministic_probs_summary":{"max_prob_mean":float(max_prob.mean()),"max_prob_min":float(max_prob.min()),"top1_top2_logit_margin_mean":float(margin.mean()),"logits_std_mean":float(lstd.mean())},
                 "value_summary":{"value_mean":float(vv.mean()),"value_std":float(vv.std())},
                 **an}
            records.append(rec); per_label[tid]["checkpoints"][str(ep)]=rec
    # pairwise agreement within task and across tasks at same checkpoint
    agreement={"within_task":{}, "across_task":{}}
    avail={(tid,ep):per_label[tid]["checkpoints"][str(ep)] for tid in ("T0","T1","T2") for ep in CHECKPOINTS if per_label[tid]["checkpoints"].get(str(ep),{}).get("available")}
    for tid in ("T0","T1","T2"):
        eps=[e for e in CHECKPOINTS if (tid,e) in avail]
        for i in range(len(eps)):
            for j in range(i+1,len(eps)):
                a=np.array(avail[(tid,eps[i])]["deterministic_actions"]); b=np.array(avail[(tid,eps[j])]["deterministic_actions"])
                agreement["within_task"][f"{tid}_{eps[i]}_vs_{eps[j]}"]=float((a==b).mean())
    for ep in CHECKPOINTS:
        tids=[t for t in ("T0","T1","T2") if (t,ep) in avail]
        for i in range(len(tids)):
            for j in range(i+1,len(tids)):
                a=np.array(avail[(tids[i],ep)]["deterministic_actions"]); b=np.array(avail[(tids[j],ep)]["deterministic_actions"])
                agreement["across_task"][f"{tids[i]}_vs_{tids[j]}_ep{ep}"]=float((a==b).mean())
    out={
        "schema":"k11a_td3_offline_probe_v1","time":hc.now_bjt(),
        "experiment":hc.EXP,"probe_set":{"seed":20261228,"shape":[500,int(X.shape[1])],"construction":"torch.manual_seed(20261228); torch.randn(500,159)","environment_rollouts":False},
        "checkpoints":CHECKPOINTS,"labels":{k:{"label":v["label"],"run_dir":v["run_dir"]} for k,v in tasks_meta.items()},
        "available_count":len(records),"expected_count":15,"missing":missing,"errors":errors,
        "agreement":agreement,
        "summary":{tid:{"available_episodes":[ep for ep in CHECKPOINTS if per_label[tid]["checkpoints"].get(str(ep),{}).get("available")],
                        "max_node_share":{str(ep):per_label[tid]["checkpoints"][str(ep)].get("max_node_share") for ep in CHECKPOINTS if per_label[tid]["checkpoints"].get(str(ep),{}).get("available")},
                        "normalized_action_entropy":{str(ep):per_label[tid]["checkpoints"][str(ep)].get("normalized_action_entropy") for ep in CHECKPOINTS if per_label[tid]["checkpoints"].get(str(ep),{}).get("available")},
                        "collapse_risk_flag":{str(ep):per_label[tid]["checkpoints"][str(ep)].get("collapse_risk_flag") for ep in CHECKPOINTS if per_label[tid]["checkpoints"].get(str(ep),{}).get("available")}}
                   for tid in ("T0","T1","T2")},
        "records":records,
        "per_label":per_label,
    }
    hc.write_json_atomic(hc.DATA/"td3_offline_probe.json",out)
    # flat CSV for audit
    rows=[]
    for r in records:
        rows.append({"time":out["time"],"label_id":r["label_id"],"label":r["label"],"episode":r["episode"],
                     "checkpoint_path":r["checkpoint"]["path"],"checkpoint_sha256":r["checkpoint"]["sha256"],
                     "max_node_share":r["max_node_share"],"normalized_action_entropy":r["normalized_action_entropy"],
                     "unique_actions":r["unique_actions"],"collapse_risk_flag":r["collapse_risk_flag"],
                     "top1_node":r["top_nodes"][0]["node"],"top1_share":r["top_nodes"][0]["share"],
                     "probe_n_states":r["n_states"],"probe_definition":"torch.manual_seed(20261228); randn(500,159); deterministic argmax logits"})
    if rows: hc.write_csv(hc.AUDIT/"td3_offline_probe.csv",rows)
    # brief markdown report under reports/ (kept out of stage-specific report; final report incorporates)
    lines=["# TD3 离线确定性 Actor 坍缩探针（固定探针集，无环境交互）","",
           f"- 生成时间：{out['time']}",
           f"- 固定探针：`torch.manual_seed(20261228); torch.randn(500,159)`；可用检查点 {len(records)}/15。",
           "- 说明：探针只评估保存的 Actor 在固定高斯状态样本上的确定性 `argmax` 动作，不进行 Dev-300/C1/Val-Seen/Val-Unseen/Test/闭环测试。",
           "- 风险阈值（描述性）：max_node_share ≥ 0.80 或 归一化动作熵 ≤ 0.30。","",
           "| 任务 | Episode | 最大节点选择比例 | 归一化动作熵 | 唯一动作数 | top1节点 | 风险标记 |","|---|---:|---:|---:|---:|---|---|"]
    for r in rows:
        lines.append(f"| {r['label_id']} | {r['episode']} | {r['max_node_share']:.4f} | {r['normalized_action_entropy']:.4f} | {r['unique_actions']} | {r['top1_node']} ({r['top1_share']:.3f}) | {'是' if r['collapse_risk_flag'] else '否'} |")
    if len(records)<15:
        lines+=["",f"尚未覆盖全部15个检查点：missing={len(missing)}，errors={len(errors)}。"]
    hc.write_text_atomic(hc.REPORTS/"TD3_OFFLINE_PROBE_DIAGNOSTICS.md","\n".join(lines)+"\n")
    print(json.dumps({"ok":True,"available":len(records),"expected":15,"output":str(hc.DATA/"td3_offline_probe.json")},ensure_ascii=False))
    return 0

if __name__=="__main__":
    sys.exit(main())
