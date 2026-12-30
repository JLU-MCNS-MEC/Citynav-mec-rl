#!/usr/bin/env python3
"""Generate Diagnostic Figures 1-17 (PNG300dpi + PDF + source CSV + reproducible script) from real diagnostic outputs."""
from __future__ import annotations
import csv, json, math, shutil, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d_common as dc

CB = {"dqn": "#E67E22", "ddqn": "#6A3D9A", "sac": "#2E8B57", "ppo": "#1F4E79", "ddpg": "#C2185B", "td3": "#5F7A8A"}
LABEL = {"dqn": "DQN", "ddqn": "DDQN", "sac": "SAC", "ppo": "PPO", "ddpg": "DDPG", "td3": "TD3"}
MAN = []
plt.rcParams.update({"axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.7, "font.size": 10, "axes.titlesize": 12,
    "axes.labelsize": 10.5, "legend.fontsize": 8.5, "figure.titlesize": 14, "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 2.2})
def style(ax, title="", xlab="", ylab=""):
    ax.set_facecolor("white"); ax.grid(True, color="#dddddd", linewidth=0.7, alpha=0.9)
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    if title: ax.set_title(title)
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    ax.tick_params(labelsize=9)
def save_fig(fig, fid, stem, csvs):
    png=dc.PLOTS/f"{stem}.png"; pdf=dc.PLOTS/f"{stem}.pdf"; src=dc.SRC/f"{stem}_source.py"
    fig.savefig(png,dpi=300); fig.savefig(pdf); plt.close(fig); shutil.copyfile(__file__,src)
    MAN.append({"figure":fid,"stem":stem,"png":str(png),"pdf":str(pdf),"source_csv":[str(x) for x in csvs],"source_script":str(src),"dpi":300,"time":dc.now_bjt()})
def wcsv(name, rows):
    p=dc.SRC/name; p.parent.mkdir(parents=True,exist_ok=True)
    if rows: dc.write_csv(p,rows,fields=list(rows[0].keys()))
    else: p.write_text("",encoding="utf-8")
    return p
def rolling(rows, W=200):
    eps=np.array([int(r.get("episode",0)) for r in rows]); rew=np.array([float(r.get("episode_reward",0.0)) for r in rows]); sr=np.array([1.0 if r.get("success") else 0.0 for r in rows])
    lat=np.array([float(r["success_single_step_latency_ms"]) if r.get("success") and r.get("success_single_step_latency_ms") is not None else np.nan for r in rows])
    pw=np.array([float(r.get("mean_power_w",np.nan)) for r in rows]); bw=np.array([float(r.get("mean_bandwidth_hz",np.nan))/1e6 for r in rows]); js=np.array([float(r.get("joint_sat95",np.nan))*100 for r in rows])
    out={"reward":np.full(len(rows),np.nan),"sr":np.full(len(rows),np.nan),"lat":np.full(len(rows),np.nan),"power":np.full(len(rows),np.nan),"bw":np.full(len(rows),np.nan),"joint_sat95":np.full(len(rows),np.nan)}
    for i in range(W-1,len(rows)):
        sl=slice(i+1-W,i+1); out["reward"][i]=np.nanmean(rew[sl]); out["sr"][i]=100*np.mean(sr[sl]); out["lat"][i]=np.nanmean(lat[sl]) if np.isfinite(lat[sl]).any() else np.nan; out["power"][i]=np.nanmean(pw[sl]); out["bw"][i]=np.nanmean(bw[sl]); out["joint_sat95"][i]=np.nanmean(js[sl])
    return eps,out

def main():
    t0=time.time(); dc.ensure_dirs(); dc.SRC.mkdir(parents=True,exist_ok=True); MAN.clear()
    # ---------- Figure 1: DQN/DDQN/SAC original vs restored 3x3 ----------
    algos=["dqn","ddqn","sac"]; pairs={"dqn":("DPN old","K12-Joint-A-DQN-Standard-B128","DQN new","K12-Joint-B-DQN-Original"),
        "ddqn":("DDQN old","K12-Joint-A-DDQN-D3-B128","DDQN new","K12-Joint-B-DDQN-Original"),
        "sac":("SAC old","K12-Joint-A-SAC-S3","SAC new","K12-Joint-B-SAC-Original")}
    hist_old={a:dc.load_history(dc.A_RUNS[a]) for a in algos}; hist_new={a:dc.load_history(dc.B_RUNS[a]) for a in algos}
    rows_f1=[]
    for a in algos:
        for tag,rows in (("old",hist_old[a]),("new",hist_new[a])):
            eps,c=rolling(rows,200)
            for i,e in enumerate(eps): rows_f1.append({"algorithm":a,"Algorithm":LABEL[a],"configuration":tag,"episode":int(e),"reward_m200":c["reward"][i],"sr_pct_m200":c["sr"][i],"latency_m200_ms":c["lat"][i]})
    c1=wcsv("fig01_reward_sr_latency_old_vs_new_source.csv",rows_f1)
    fig,axes=plt.subplots(3,3,figsize=(17,12.5),sharex=True)
    for ri,a in enumerate(algos):
        eo,co=rolling(hist_old[a],200); en,cn=rolling(hist_new[a],200)
        for ci,(key,title,ylab) in enumerate([("reward","Reward M200","Reward"),("sr","Success Rate M200 (%)","SR (%)"),("lat","Successful-task avg single-step latency M200 (ms)","Latency (ms)")]):
            ax=axes[ri,ci]
            for eps,c,color,lab,ls in ((eo,co,"#7F8C8D",f"{LABEL[a]} original (K12-A)",'-'),(en,cn,CB[a],f"{LABEL[a]} restored (K12-B)",'-')):
                xs=[eps[i] for i,v in enumerate(c[key]) if np.isfinite(v)]; ys=[v for v in c[key] if np.isfinite(v)]
                if xs: ax.plot(xs,ys,color=color,linewidth=2.2,linestyle=ls,label=lab)
            style(ax,f"{LABEL[a]} — {title}","Episode",ylab); ax.set_xlim(0,4000); ax.legend(loc="best",frameon=False,fontsize=8)
    fig.suptitle("Figure 1. DQN/DDQN/SAC original vs restored hyperparameter configurations — M200 training curves (Ep1–4000)",y=0.995); fig.tight_layout(); save_fig(fig,"Figure1","fig01_reward_sr_latency_old_vs_new_m200",[c1])
    # ---------- Figure 2: exploration ----------
    d1=json.load(open(dc.DATA/"d1_all_summaries.json"))["summaries"]; b1={s["algorithm"]:s for s in d1 if s["experiment"]=="K12-Joint-B"}
    rows_f2=[]; fig,axes=plt.subplots(2,3,figsize=(17,9.5),sharex=True)
    for ri,a in enumerate(["dqn","ddqn"]):
        wins=b1[a]["windows_500"]; xs=[(int(w["window"].split("-")[0])+int(w["window"].split("-")[1]))/2 for w in wins]
        eps=[w["theoretical_random_explore_proportion"] for w in wins]; act=[w["actual_random_exploration_proportion"] for w in wins]; H=[w["joint_action_entropy"] for w in wins]; ne=[w["effective_action_count"] for w in wins]
        for i,w in enumerate(wins): rows_f2.append({"algorithm":a,"episode_center":xs[i],"window":w["window"],"epsilon_theoretical":eps[i],"actual_exploration":w["actual_random_exploration_proportion"],"joint_entropy":H[i],"effective_actions":ne[i]})
        axes[ri,0].plot(xs,eps,color="#7F8C8D",label="theoretical ε"); axes[ri,0].plot(xs,act,color=CB[a],label="actual exploration rate")
        axes[ri,1].plot(xs,H,color=CB[a]); axes[ri,2].plot(xs,ne,color=CB[a])
        style(axes[ri,0],f"{LABEL[a]} — ε vs actual exploration","Episode","Proportion"); axes[ri,0].set_ylim(0,1.05)
        style(axes[ri,1],f"{LABEL[a]} — joint 240-action entropy","Episode","H_joint (nats)"); axes[ri,1].set_ylim(0,math.log(240)*1.05)
        style(axes[ri,2],f"{LABEL[a]} — effective action count","Episode","N_eff = exp(H)"); axes[ri,2].set_ylim(0,240)
        for ci in range(3): axes[ri,ci].set_xlim(0,4000); axes[ri,ci].legend(loc="best",frameon=False) if ci==0 else None
    fig.suptitle("Figure 2. DQN/DDQN joint-action exploration: ε vs actual exploration, joint entropy and effective action count",y=0.995); fig.tight_layout(); c2=wcsv("fig02_exploration_source.csv",rows_f2); save_fig(fig,"Figure2","fig02_dqn_ddqn_exploration_epsilon_entropy_effective_actions",[c2])
    # ---------- Figure 3: 240-action access heatmaps 2x3 ----------
    rows_f3=[]; fig,axes=plt.subplots(2,3,figsize=(20,9))
    for ri,a in enumerate(["dqn","ddqn"]):
        mats=b1[a]["resource_matrices"]
        for ci,(tag,title) in enumerate([("exploration","Random exploration"),("greedy","Greedy decisions"),("overall","All actions")]):
            arr=np.array(mats[tag]["joint_pb_by_mec"],np.float64).reshape(10,24); tot=arr.sum(); freq=arr/tot if tot>0 else arr
            im=axes[ri,ci].imshow(np.log10(freq+1e-9),aspect="auto",cmap="viridis",vmin=-5,vmax=0)
            axes[ri,ci].set_title(f"{LABEL[a]} — {title} (n={int(tot)})"); axes[ri,ci].set_ylabel("MEC node (0–9)" if ci==0 else ""); axes[ri,ci].set_xlabel("Joint resource index p*6+b (P × B)")
            axes[ri,ci].set_yticks(range(10)); axes[ri,ci].set_xticks([p*6+b for p in range(4) for b in [0,2,5]]); axes[ri,ci].set_xticklabels([f"P{pi+1}/B{bi+1}" for pi in range(4) for bi in [0,2,5]],rotation=45,fontsize=7)
            fig.colorbar(im,ax=axes[ri,ci],fraction=0.046,pad=0.03,label="log10 frequency")
            for m in range(10):
                for p in range(4):
                    for b in range(6):
                        rows_f3.append({"algorithm":a,"decision_type":tag,"mec":m,"power_w":dc.P_SET_W[p],"bandwidth_mhz":dc.B_SET_MHZ[b],"count":int(round(arr[m,p*6+b])),"frequency":float(freq[m,p*6+b])})
    fig.suptitle("Figure 3. DQN/DDQN 240-action access heatmaps: random exploration, greedy decisions, and all actions (10 MEC × 24 resource combos)",y=0.995); fig.tight_layout(); c3=wcsv("fig03_joint_action_heatmaps_source.csv",rows_f3); save_fig(fig,"Figure3","fig03_dqn_ddqn_joint_240_action_heatmaps",[c3])
    # ---------- Figure 4: bandwidth distribution by 4 cycles ----------
    rows_f4=[]; fig,axes=plt.subplots(2,4,figsize=(20,8))
    for ri,a in enumerate(["dqn","ddqn"]):
        p5=b1[a]["resource_distributions_per500"]
        for ci,(w1,w2,title) in enumerate([("1-500","501-1000","Ep1–1000"),("1001-1500","1501-2000","Ep1001–2000"),("2001-2500","2501-3000","Ep2001–3000"),("3001-3500","3501-4000","Ep3001–4000")]):
            d1_=p5[w1]; d2_=p5[w2]; n1=d1_["n"]; n2=d2_["n"]
            probs=[]; ws=[]
            for b in dc.B_SET_MHZ:
                p1=d1_["bandwidth_mhz_dist"][str(b)]; p2=d2_["bandwidth_mhz_dist"][str(b)]; probs.append((p1*n1+p2*n2)/max(n1+n2,1)); ws.append(f"{b}")
                rows_f4.append({"algorithm":a,"cycle":title,"bandwidth_mhz":b,"proportion":probs[-1]})
            axes[ri,ci].bar(range(6),probs,color=CB[a],alpha=0.85)
            style(axes[ri,ci],f"{LABEL[a]} — {title}","Bandwidth (MHz)","Selection proportion" if ci==0 else ""); axes[ri,ci].set_xticks(range(6)); axes[ri,ci].set_xticklabels(ws); axes[ri,ci].set_ylim(0,1)
    fig.suptitle("Figure 4. DQN/DDQN bandwidth selection distribution across four 1000-episode training cycles",y=0.995); fig.tight_layout(); c4=wcsv("fig04_bandwidth_distribution_cycles_source.csv",rows_f4); save_fig(fig,"Figure4","fig04_dqn_ddqn_bandwidth_distribution_by_cycle",[c4])
    # ---------- Figure 5: 4x6 joint heatmaps first/last 500 explore/greedy ----------
    rows_f5=[]; fig,axes=plt.subplots(2,4,figsize=(20,8))
    all_freq=[]
    first500_mats={}
    for a in ["dqn","ddqn"]:
        mat_ex=np.zeros((10,4,6),np.int64); mat_gr=np.zeros((10,4,6),np.int64)
        for r in dc.iter_steps(dc.B_RUNS[a]):
            if int(r.get("episode",0))>500: continue
            aid=r.get("action_id")
            if aid is None: continue
            m,pi,bi=__import__("importlib").import_module("j_action").decode_joint_action(int(aid))
            if bool(r.get("exploration_flag",(r.get("raw_policy_output") or {}).get("exploration",False))): mat_ex[m,pi,bi]+=1
            else: mat_gr[m,pi,bi]+=1
        first500_mats[a]={"first500_exploration":mat_ex.tolist(),"first500_greedy":mat_gr.tolist()}
    for a in ["dqn","ddqn"]:
        for tag in ["first500_exploration","first500_greedy","last500_exploration","last500_greedy"]:
            if tag in first500_mats[a]: raw=np.array(first500_mats[a][tag],np.float64)
            else: raw=np.array(b1[a]["resource_matrices"][tag]["joint_pb_by_mec"],np.float64)
            arr=raw.sum(axis=0)/max(raw.sum(),1)
            all_freq.append(arr); rows_f5.append({"algorithm":a,"slice":tag,"power_w":dc.P_SET_W,"bandwidth_mhz":dc.B_SET_MHZ,"matrix":json.dumps(arr.tolist())})
    vmax=max(float(np.max(x)) for x in all_freq)
    for ri,a in enumerate(["dqn","ddqn"]):
        for ci,(tag,title) in enumerate([("first500_exploration","First 500 — exploration"),("first500_greedy","First 500 — greedy"),("last500_exploration","Last 500 — exploration"),("last500_greedy","Last 500 — greedy")]):
            if tag in first500_mats[a]: raw=np.array(first500_mats[a][tag],np.float64)
            else: raw=np.array(b1[a]["resource_matrices"][tag]["joint_pb_by_mec"],np.float64)
            arr=raw.sum(axis=0); arr=arr/max(arr.sum(),1)
            im=axes[ri,ci].imshow(arr,aspect="auto",cmap="magma",vmin=0,vmax=vmax); axes[ri,ci].set_title(f"{LABEL[a]} — {title}")
            axes[ri,ci].set_xticks(range(6)); axes[ri,ci].set_xticklabels([str(b) for b in dc.B_SET_MHZ]); axes[ri,ci].set_yticks(range(4)); axes[ri,ci].set_yticklabels([str(p) for p in dc.P_SET_W]); axes[ri,ci].set_xlabel("Bandwidth (MHz)"); axes[ri,ci].set_ylabel("Power (W)" if ci==0 else "")
            fig.colorbar(im,ax=axes[ri,ci],fraction=0.046,pad=0.03,label="Joint frequency")
    fig.suptitle("Figure 5. DQN/DDQN 4×6 power–bandwidth joint distribution: first 500 vs last 500, exploration vs greedy (unified color scale)",y=0.995); fig.tight_layout(); c5=wcsv("fig05_power_bandwidth_joint_heatmaps_source.csv",rows_f5); save_fig(fig,"Figure5","fig05_dqn_ddqn_power_bandwidth_4x6_first_last500",[c5])
    # ---------- Figure 6: Q physics learning across checkpoints ----------
    qrows=list(csv.DictReader(open(dc.DATA/"d2_checkpoint_metrics.csv"))); rows_f6=[]
    fig,axes=plt.subplots(1,4,figsize=(20,5.2),sharex=True)
    specs=[("bandwidth_nondecreasing_rate","BW non-decreasing rate"),("power_nondecreasing_rate","Power non-decreasing rate"),("spearman_Q_vs_neg_service_latency_mean","Spearman(Q, −service latency)"),("min_bandwidth_highest_q_rate","Min-B highest-Q rate")]
    for ci,(key,title) in enumerate(specs):
        for a in ["dqn","ddqn"]:
            sub=[r for r in qrows if r["algorithm"]==a]; xs=[int(r["checkpoint_episode"]) for r in sub]; ys=[float(r[key]) if r.get(key) not in (None,"","nan") else np.nan for r in sub]
            axes[ci].plot(xs,ys,color=CB[a],marker="o",markersize=4,label=LABEL[a])
            for x,y in zip(xs,ys): rows_f6.append({"algorithm":a,"checkpoint_episode":x,"metric":key,"value":y})
        style(axes[ci],title,"Checkpoint episode","Metric" if ci==0 else ""); axes[ci].set_xlim(0,4000); axes[ci].legend(loc="best",frameon=False)
    fig.suptitle("Figure 6. Q-value physical-law learning across checkpoints (public fixed 9,992-state set)",y=1.02); fig.tight_layout(); c6=wcsv("fig06_q_physics_learning_source.csv",rows_f6); save_fig(fig,"Figure6","fig06_dqn_ddqn_q_physics_learning_by_checkpoint",[c6])
    # ---------- Figure 7: representative states Q vs latency ----------
    rep=json.load(open(dc.DATA/"d2_representative_cases.json")); rows_f7=[]
    fig,axes=plt.subplots(4,3,figsize=(18,14),sharex=True)
    order=[("dqn","DQN"),("ddqn","DDQN")]
    for hi,(a,an) in enumerate(order):
        for ci,case_tag in enumerate(["best","median","worst"]):
            cases=[c for c in rep["cases"] if c["algorithm"]==a and c["case"]==case_tag]
            if not cases: continue
            c=cases[0]; xs=list(range(6)); qv=np.array(c["q_values"]); lv=np.array(c["physical_latency_ms"])
            axq=axes[hi*2,ci]; axq.plot(xs,qv,color=CB[a],marker="o",label="Q(s,a)"); style(axq,f"{an} {case_tag}: Q (MEC {c['mec']}, P={c['power_w']}W, ρ={c['spearman_Q_vs_neg_latency']:.2f})","","Q value" if ci==0 else ""); axq.set_xticks(xs)
            axl=axes[hi*2+1,ci]; axl.plot(xs,lv,color="#7F8C8D",marker="s",label="Physical latency"); style(axl,f"{an} {case_tag}: physical service latency","Bandwidth (MHz)","Latency (ms)" if ci==0 else ""); axl.set_xticks(xs); axl.set_xticklabels([str(b) for b in dc.B_SET_MHZ]); axl.set_xlabel("Bandwidth (MHz)")
            for i in range(6): rows_f7.append({"algorithm":a,"case":case_tag,"state_id":c["state_id"],"mec":c["mec"],"power_w":c["power_w"],"bandwidth_mhz":dc.B_SET_MHZ[i],"q_value":float(qv[i]),"physical_latency_ms":float(lv[i]),"spearman":c["spearman_Q_vs_neg_latency"]})
    fig.suptitle("Figure 7. Representative real states (transparent rule: best/median/worst BW Spearman cases at Ep4000, same state set for DQN/DDQN)",y=0.995); fig.tight_layout(); c7=wcsv("fig07_representative_state_q_latency_source.csv",rows_f7); save_fig(fig,"Figure7","fig07_dqn_ddqn_representative_q_vs_latency",[c7])
    # ---------- Figure 8: Q error, online/target, gap, latency regret ----------
    rows_f8=[]; fig,axes=plt.subplots(2,2,figsize=(14,9.5))
    specs=[("td_error_abs_standard_mean","TD error |q−target| mean"),("online_target_mean_abs_diff","Online–Target Q MAE"),("top1_top2_q_gap_mean","Top-1/Top-2 Q gap mean"),("latency_regret_mean_ms","Latency Regret mean (ms)")]
    for ax,(key,title) in zip(axes.ravel(),specs):
        for a in ["dqn","ddqn"]:
            sub=[r for r in qrows if r["algorithm"]==a]; xs=[int(r["checkpoint_episode"]) for r in sub]; ys=[]
            for r in sub:
                v=r.get(key); ys.append(float(v) if v not in (None,"","nan") else np.nan); rows_f8.append({"algorithm":a,"checkpoint_episode":xs[-1] if False else int(r["checkpoint_episode"]),"metric":key,"value":ys[-1]})
            ax.plot(xs,ys,color=CB[a],marker="o",markersize=4,label=LABEL[a])
        style(ax,title,"Checkpoint episode",""); ax.legend(loc="best",frameon=False)
    fig.suptitle("Figure 8. DQN/DDQN value estimation error, Online/Target difference, action-value gap and Latency Regret across checkpoints",y=0.995); fig.tight_layout(); c8=wcsv("fig08_value_error_online_target_regret_source.csv",rows_f8); save_fig(fig,"Figure8","fig08_dqn_ddqn_value_error_and_regret_curves",[c8])
    # ---------- Figure 9: credit assignment ----------
    cr=list(csv.DictReader(open(dc.DATA/"d2b_credit_assignment.csv"))); rows_f9=[]
    fig,axes=plt.subplots(1,3,figsize=(19,5.5))
    bins=["1-10","11-20","21-40","41-60","61-100","101-150","151-200","201+"]
    for a in ["dqn","ddqn"]:
        sub={r["nav_step_bin"]:r for r in cr if r["algorithm"]==a}; xs=list(range(len(bins)))
        def val(r,k):
            try: return float(r[k]) if r.get(k) not in (None,"","nan") else np.nan
            except Exception: return np.nan
        for k,k2,lab in [("abs_immediate_latency_reward_mean",None,"|r_lat|"),("latency_reward_diff_B2MHz_vs_B10MHz_fixed_P_mean",None,"Δr(B2↔B10)"),("latency_reward_diff_Pmin_vs_Pmax_fixed_B_mean",None,"Δr(Pmin↔Pmax)")]:
            axes[0].plot(xs,[val(sub.get(b,{}),k) for b in bins],color=CB[a],marker="o",label=f"{LABEL[a]} {lab}")
            for i,b in enumerate(bins): rows_f9.append({"algorithm":a,"nav_step_bin":b,"panel":"immediate_reward_scales","series":lab,"value":val(sub.get(b,{}),k)})
        axes[1].plot(xs,[val(sub.get(b,{}),"td_error_abs_updates_mapped_mean") for b in bins],color=CB[a],marker="o",label=f"{LABEL[a]} |TD|"); axes[1].plot(xs,[val(sub.get(b,{}),"q_action_range_updates_mapped_mean") for b in bins],color=CB[a],linestyle="--",marker="s",label=f"{LABEL[a]} Q range")
        for i,b in enumerate(bins):
            rows_f9.append({"algorithm":a,"nav_step_bin":b,"panel":"td_q_scale","series":"abs_td_error","value":val(sub.get(b,{}),"td_error_abs_updates_mapped_mean")}); rows_f9.append({"algorithm":a,"nav_step_bin":b,"panel":"td_q_scale","series":"q_action_range","value":val(sub.get(b,{}),"q_action_range_updates_mapped_mean")})
        axes[2].plot(xs,[val(sub.get(b,{}),"ratio_mean_dR_B_to_mean_abs_td_error") for b in bins],color=CB[a],marker="o",label=f"{LABEL[a]} Δr_B/|TD|"); axes[2].plot(xs,[val(sub.get(b,{}),"ratio_mean_dR_P_to_mean_abs_td_error") for b in bins],color=CB[a],linestyle="--",marker="s",label=f"{LABEL[a]} Δr_P/|TD|")
        for i,b in enumerate(bins):
            rows_f9.append({"algorithm":a,"nav_step_bin":b,"panel":"ratio_reward_diff_to_td","series":"dR_B_over_absTD","value":val(sub.get(b,{}),"ratio_mean_dR_B_to_mean_abs_td_error")}); rows_f9.append({"algorithm":a,"nav_step_bin":b,"panel":"ratio_reward_diff_to_td","series":"dR_P_over_absTD","value":val(sub.get(b,{}),"ratio_mean_dR_P_to_mean_abs_td_error")})
    for ax,title,ylab in zip(axes,["Immediate latency reward and resource-change reward differences","TD error and Q action-range scale","Resource reward difference / |TD error|"],["Reward magnitude","Magnitude","Ratio"]):
        style(ax,title,"Navigation step bin",ylab); ax.set_yscale("log"); ax.set_xticks(range(len(bins))); ax.set_xticklabels(bins,rotation=35); ax.legend(loc="best",frameon=False,fontsize=7.5)
    fig.suptitle("Figure 9. Reward credit assignment: step-bin immediate reward amplitudes vs TD/Q value scales (K10-A reward)",y=1.02); fig.tight_layout(); c9=wcsv("fig09_credit_assignment_source.csv",rows_f9); save_fig(fig,"Figure9","fig09_reward_credit_assignment_step_bins",[c9])
    # ---------- Figure 10: SAC temperature/entropy ----------
    blocks=list(csv.DictReader(open(dc.DATA/"d3_sac_temperature_blocks500.csv"))) if (dc.DATA/"d3_sac_temperature_blocks500.csv").exists() else []
    Bblocks=[r for r in blocks if "K12-Joint-B" in r["label"]]; rows_f10=[]
    sac_hist=dc.load_history(dc.B_RUNS["sac"]); eps_h,ch=rolling(sac_hist,200)
    fig,axes=plt.subplots(2,3,figsize=(18,9.5))
    def bparse(w): a,b=w.split("-"); return (int(a)+int(b))/2
    xs=[bparse(r["window"]) for r in Bblocks]
    panels=[(axes[0,0],"alpha_mean","Alpha",r["alpha_mean"] if False else "alpha_mean"),(axes[0,1],"entropy_mean","Actual vs Target entropy",None),(axes[0,2],"entropy_gap_mean","Entropy gap",None)]
    for ax,key,title in [(axes[0,0],"alpha_mean","Alpha"),(axes[0,1],"entropy_mean","Actual vs Target entropy"),(axes[0,2],"entropy_gap_mean","Entropy gap")]:
        ys=[float(r[key]) for r in Bblocks]; ax.plot(xs,ys,color=CB["sac"],marker="o",label=title)
        if key=="entropy_mean":
            yt=[float(r["target_entropy_mean"]) for r in Bblocks]; ax.plot(xs,yt,color="#7F8C8D",marker="s",label="Target entropy H_target"); 
            for x,y,z in zip(xs,ys,yt): rows_f10.append({"panel":"entropy_vs_target","episode_window_center":x,"actual_entropy":y,"target_entropy":z})
        else:
            for x,y in zip(xs,ys): rows_f10.append({"panel":key,"episode_window_center":x,"value":y})
        style(ax,title,"Episode window center","Value"); ax.legend(loc="best",frameon=False)
    for ci,(key,title,ylab) in enumerate([("power","Mean Power M200","Power (W)"),("bw","Mean Bandwidth M200","Bandwidth (MHz)"),("reward","Reward M200","Reward")]):
        ax=axes[1,ci]; ax.plot(eps_h,ch[key],color=CB["sac"],label=f"SAC {title}")
        for i,e in enumerate(eps_h):
            if np.isfinite(ch[key][i]): rows_f10.append({"panel":key,"episode_window_center":float(e),"value":float(ch[key][i])})
        style(ax,title,"Episode",ylab); ax.set_xlim(0,4000); ax.legend(loc="best",frameon=False)
    fig.suptitle("Figure 10. SAC-Original (K12-B) temperature/entropy mechanism (500-episode update blocks) and resource/reward training curves",y=0.995); fig.tight_layout(); c10=wcsv("fig10_sac_temperature_entropy_source.csv",rows_f10); save_fig(fig,"Figure10","fig10_sac_temperature_entropy_diagnostics",[c10])
    # ---------- Figure 11: probability-density coordinates ----------
    dens=json.load(open(dc.DATA/"d3_probability_density_audit.json")); rows_f11=[]
    fig,axes=plt.subplots(1,3,figsize=(18,5.5))
    lp=dens["log_prob_cases"]; vals=[lp["CaseA_physical_W_Hz"]["mean"],lp["CaseB_physical_W_MHz"]["mean"],lp["CaseC_normalized_no_affine_scale"]["mean"]]
    axes[0].bar(range(3),vals,color=["#1F4E79","#E67E22","#6A3D9A"]); axes[0].set_xticks(range(3)); axes[0].set_xticklabels(["A: W/Hz","B: W/MHz","C: normalized"],rotation=15); style(axes[0],"Log-probability by density coordinate","Case","mean log π(a|s)")
    for i,v in enumerate(vals): rows_f11.append({"panel":"log_prob_mean","case":["A_W_Hz","B_W_MHz","C_normalized"][i],"value":v})
    obj=dens["actor_objective_cases_on_stored_actions"]; vals2=[obj["objective_A_formal"],obj["objective_B_MHz"],obj["objective_C_normalized"]]
    axes[1].bar(range(3),vals2,color=["#1F4E79","#E67E22","#6A3D9A"]); axes[1].set_xticks(range(3)); axes[1].set_xticklabels(["A: W/Hz","B: W/MHz","C: normalized"],rotation=15); style(axes[1],"Actor objective on identical stored actions","Case","α logπ(a|s) − Q")
    for i,v in enumerate(vals2): rows_f11.append({"panel":"actor_objective","case":["A_W_Hz","B_W_MHz","C_normalized"][i],"value":v})
    shifts=[dens["bellman_target_value_shifts"]["alpha_times_log1e6_MHz_case_B"],dens["bellman_target_value_shifts"]["alpha_times_neg_log_sc_Hz_case_C_vs_A_mean"]]
    axes[2].bar(range(2),shifts,color=["#E67E22","#6A3D9A"]); axes[2].set_xticks(range(2)); axes[2].set_xticklabels(["B−A: α·log(1e6)","C−A: α(−log sp−logsb)"],rotation=15); style(axes[2],"Value/target shifts vs formal A","Shift","Δ value")
    for i,v in enumerate(shifts): rows_f11.append({"panel":"value_shift_vs_A","case":["B_minus_A","C_minus_A"][i],"value":v})
    fig.suptitle("Figure 11. SAC probability-density coordinate audit: log probability, actor objective, and Bellman-value shifts",y=1.02); fig.tight_layout(); c11=wcsv("fig11_sac_density_coordinate_source.csv",rows_f11); save_fig(fig,"Figure11","fig11_sac_density_coordinate_comparison",[c11])
    # ---------- Figure 12: SAC random vs deterministic ----------
    ra=list(csv.DictReader(open(dc.DATA/"d3_random_vs_deterministic_actions.csv"))); rows_f12=[]
    fig,axes=plt.subplots(2,3,figsize=(18,9.5))
    variants=["A_random_MEC_random_resource","B_deterministic_MEC_gaussian_mean_resource","C_sampled_MEC_deterministic_mean_resource","D_deterministic_MEC_random_resource","E_deterministic_MEC_min_latency_feasible_resource"]
    vlabel={"A_random_MEC_random_resource":"A random MEC + random res","B_deterministic_MEC_gaussian_mean_resource":"B det. MEC + Gaussian mean","C_sampled_MEC_deterministic_mean_resource":"C sampled MEC + mean res","D_deterministic_MEC_random_resource":"D det. MEC + random res","E_deterministic_MEC_min_latency_feasible_resource":"E det. MEC + min-latency res"}
    specs=[("mean_power_w","Mean Power (W)"),("mean_bandwidth_mhz","Mean Bandwidth (MHz)"),("mean_service_latency_ms","Mean Service Latency (ms)"),("mean_critic_qmin","Mean Critic Qmin"),("joint_sat95_rate","Joint Sat95 rate"),("physical_feasible_rate","Physical feasible rate")]
    for ax,(key,title) in zip(axes.ravel(),specs):
        for vi,var in enumerate(variants):
            xs=[]; ys=[]
            for r in ra:
                ep=int(r["checkpoint_episode"]); v=r.get(f"{var}__{key}")
                if v not in (None,"","nan"):
                    xs.append(ep); ys.append(float(v)); rows_f12.append({"variant":var,"checkpoint_episode":ep,"metric":key,"value":float(v)})
            ax.plot(xs,ys,marker="o",markersize=4,label=vlabel[var],color=plt.cm.tab10(vi))
        style(ax,title,"Checkpoint episode",""); ax.legend(loc="best",frameon=False,fontsize=7)
    fig.suptitle("Figure 12. SAC stochastic vs deterministic action behavior (real replay states; offline physical/critic calculations, no navigation rollout)",y=0.995); fig.tight_layout(); c12=wcsv("fig12_sac_random_vs_deterministic_source.csv",rows_f12); save_fig(fig,"Figure12","fig12_sac_random_vs_deterministic_actions",[c12])
    # ---------- Figure 13: six-algorithm counterfactual cases ----------
    d4=json.load(open(dc.DATA/"d4_counterfactual_summary.json")); rows_f13=[]
    CASES=["Case0_original","Case1_fixed_0.1W_5MHz","Case2_max_power_only","Case3_max_bandwidth_only","Case4_both_max","Case5_feasible_min_immediate_latency_same_mec"]
    clabel=["0 original","1 fixed 0.1W/5MHz","2 max P only","3 max B only","4 both max","5 min-latency feasible"]
    by_algo={res["algorithm"]:res for res in d4["results"] if res["tag"]=="Ep1-4000" and res.get("n_steps",0)>0}
    fig,axes=plt.subplots(2,3,figsize=(18,9.5))
    for ax,aid in zip(axes.ravel(),["dqn","ddqn","sac","ppo","ddpg","td3"]):
        g=by_algo[aid]["groups"]["overall_Ep1-4000"]; vals=[g[k]["service_latency_ms"]["mean"] for k in CASES]
        ax.bar(range(6),vals,color=[CB[aid]]*6,alpha=0.85)
        for i,v in enumerate(vals):
            if v is not None: ax.text(i,v,f"{v:.1f}\n(n={g[CASES[i]]['n_feasible']})",ha="center",va="bottom",fontsize=7)
            rows_f13.append({"algorithm":aid,"case":CASES[i],"mean_service_latency_ms":v,"n_feasible":g[CASES[i]]["n_feasible"],"n_group":int(sum(g[k]["n_feasible"] for k in CASES)/6) if False else None})
        style(ax,f"{LABEL[aid]} — mean service latency by case","Case","Latency (ms)" if aid=="dqn" else ""); ax.set_xticks(range(6)); ax.set_xticklabels(clabel,rotation=35,fontsize=7.5); ax.set_ylim(0,max(v for v in vals if v is not None)*1.18)
    fig.suptitle("Figure 13. Six algorithms same-state resource counterfactual (Ep1–4000 real service decisions; same MEC/state, only P/B changed; feasible-sample means annotated n)",y=0.995); fig.tight_layout(); c13=wcsv("fig13_counterfactual_cases_source.csv",rows_f13); save_fig(fig,"Figure13","fig13_six_algorithms_resource_counterfactual_cases",[c13])
    # ---------- Figure 14: decomposition contributions ----------
    rows_f14=[]; decom=list(csv.DictReader(open(dc.DATA/"d4_decomposition.csv")))
    fig,axes=plt.subplots(1,3,figsize=(18,5.5))
    for ax,(key,title) in zip(axes,[("power_contrib_mean_ms","Power contribution (ms)"),("bandwidth_contrib_mean_ms","Bandwidth contribution (ms)"),("total_improvement_mean_ms","Resource optimization loss = total improvement (ms)")]):
        vals=[]; labels=[]
        for aid in ["dqn","ddqn","sac","ppo","ddpg","td3"]:
            sub=[r for r in decom if r["algorithm"]==aid and r["tag"]=="Ep1-4000" and r["group"]=="overall_Ep1-4000"]
            v=float(sub[0][key]) if sub and sub[0].get(key) not in (None,"","nan") else np.nan; vals.append(v); labels.append(LABEL[aid]); rows_f14.append({"algorithm":aid,"metric":key,"value":v})
        ax.bar(range(6),vals,color=[CB[a] for a in ["dqn","ddqn","sac","ppo","ddpg","td3"]])
        for i,v in enumerate(vals):
            if np.isfinite(v): ax.text(i,v,f"{v:.2f}",ha="center",va="bottom",fontsize=7.5)
        style(ax,title,"Algorithm","ms"); ax.set_xticks(range(6)); ax.set_xticklabels(labels)
    fig.suptitle("Figure 14. Six-algorithm power/bandwidth contributions and total resource latency improvement (common feasible real steps, Ep1–4000)",y=1.02); fig.tight_layout(); c14=wcsv("fig14_resource_contribution_decomposition_source.csv",rows_f14); save_fig(fig,"Figure14","fig14_six_algorithms_power_bandwidth_contributions",[c14])
    # ---------- Figure 15: ResourceRegret / AssociationRegret ----------
    sr=json.load(open(dc.DATA/"d4_state_regret_summary.json"))["summary"]; rows_f15=[]
    fig,axes=plt.subplots(1,2,figsize=(15,5.5))
    for pi,stat in enumerate(["mean","median"]):
        ax=axes[pi]; xs=np.arange(6); rr=[]; ar=[]; labs=[]
        for i,aid in enumerate(["dqn","ddqn","sac","ppo","ddpg","td3"]):
            s=sr[aid]; rr.append(s["ResourceRegret_ms"][stat]); ar.append(s["AssociationLatencyRegret_ms"][stat]); labs.append(f"{LABEL[aid]}\n({s['n_states']})")
            rows_f15.append({"algorithm":aid,"statistic":stat,"ResourceRegret_ms":rr[-1],"AssociationLatencyRegret_ms":ar[-1],"TotalLatencyRegret_ms":s["TotalLatencyRegret_ms"][stat],"n_states":s["n_states"],"episode_range":s["episode_range"]})
        w=0.36; ax.bar(xs-w/2,rr,w,label="ResourceRegret",color="#2C7FB8"); ax.bar(xs+w/2,ar,w,label="AssociationLatencyRegret",color="#D95F0E")
        style(ax,f"Same-state regret decomposition — {stat}","Algorithm","Latency regret (ms)"); ax.set_xticks(xs); ax.set_xticklabels(labs,fontsize=8); ax.legend(loc="best",frameon=False)
    fig.suptitle("Figure 15. Six-algorithm ResourceRegret vs AssociationLatencyRegret (offline_states real states; policy-selected action; DQN/DDQN/SAC Ep500–4000, PPO/DDPG/TD3 Ep4500–6000)",y=1.02); fig.tight_layout(); c15=wcsv("fig15_resource_association_regret_source.csv",rows_f15); save_fig(fig,"Figure15","fig15_six_algorithms_resource_association_regret",[c15])
    # ---------- Figure 16: six-algo resource M200 curves Ep1-4000 ----------
    rows_f16=[]; fig,axes=plt.subplots(1,3,figsize=(19,5.8))
    for aid in ["dqn","ddqn","sac","ppo","ddpg","td3"]:
        rows=dc.load_history(dc.B_RUNS[aid]); rows=[r for r in rows if int(r.get("episode",0))<=4000]; eps,c=rolling(rows,200)
        for key,ax,ylab in (("power",axes[0],"Power (W)"),("bw",axes[1],"Bandwidth (MHz)"),("lat",axes[2],"Successful-task avg single-step latency (ms)")):
            xs=[eps[i] for i,v in enumerate(c[key]) if np.isfinite(v)]; ys=[v for v in c[key] if np.isfinite(v)]
            if xs: ax.plot(xs,ys,color=CB[aid],label=LABEL[aid])
            for i,e in enumerate(eps):
                if np.isfinite(c[key][i]): rows_f16.append({"algorithm":aid,"episode":int(e),"metric":key,"value":float(c[key][i])})
    for ax,title,ylab in zip(axes,["Average Power M200","Average Bandwidth M200","Successful-task Average Single-step Latency M200"],["Power (W)","Bandwidth (MHz)","Latency (ms)"]):
        style(ax,title,"Episode",ylab); ax.set_xlim(0,4000); ax.legend(loc="best",frameon=False,fontsize=8)
    fig.suptitle("Figure 16. Six algorithms resource selection M200 curves (Ep1–4000 unified)",y=1.02); fig.tight_layout(); c16=wcsv("fig16_six_algorithm_resource_m200_source.csv",rows_f16); save_fig(fig,"Figure16","fig16_six_algorithms_resource_selection_m200",[c16])
    # ---------- Figure 17: state info ----------
    st=json.load(open(dc.DATA/"d5_state_info.json"))["step_comparisons"]; od=list(csv.DictReader(open(dc.DATA/"d5_state_info_offline_order.csv"))); rows_f17=[]
    fig,axes=plt.subplots(1,2,figsize=(16,5.8))
    st_primary=[r for r in st if r.get("tag","Ep1-4000")=="Ep1-4000"]
    xs=np.arange(len(st_primary)); vals1=[]; vals2=[]; labs=[]
    for i,r in enumerate(st_primary):
        mae=r["actual_minus_reference"]["mae"]; mae2=r["max_minus_reference"]["mae"]; vals1.append(mae); vals2.append(mae2); labs.append(f"{LABEL[r['algorithm']]}\n{n_short(r.get('n_steps'))}"); rows_f17.append({"panel":"step_latency_mae","algorithm":r["algorithm"],"metric":"actual_minus_ref_mae_ms","value":mae}); rows_f17.append({"panel":"step_latency_mae","algorithm":r["algorithm"],"metric":"max_minus_ref_mae_ms","value":mae2})
    w=0.36; axes[0].bar(xs-w/2,vals1,w,label="|actual − reference| MAE",color="#2C7FB8"); axes[0].bar(xs+w/2,vals2,w,label="|max-resource − reference| MAE",color="#D95F0E"); style(axes[0],"Reference latency feature error vs actual/max latency","Algorithm","MAE (ms)"); axes[0].set_xticks(xs); axes[0].set_xticklabels(labs,fontsize=8); axes[0].legend(loc="best",frameon=False,fontsize=8)
    xs2=np.arange(6); sp=[float(r["reference_vs_resource_changed_mec_spearman_mean"]) for r in od]; pa=[float(r["pairwise_mec_order_agreement_rate"]) for r in od]; mn=[float(r["reference_min_node_equals_actual_resource_min_node_rate"]) for r in od]
    for i,r in enumerate(od):
        rows_f17.append({"panel":"mec_order","algorithm":r["algorithm"],"n_states":r["n_states"],"episode_range":r["episode_range"],"spearman":sp[i],"pairwise_agreement":pa[i],"min_node_agreement":mn[i]})
    axes[1].plot(xs2,sp,"o-",label="10-node Spearman",color="#2C7FB8"); axes[1].plot(xs2,pa,"s-",label="pairwise order agreement",color="#D95F0E"); axes[1].plot(xs2,mn,"^-",label="min-node agreement",color="#31A354"); style(axes[1],"MEC latency ordering: reference vs resource-changed","Algorithm","Rate / correlation"); axes[1].set_xticks(xs2); axes[1].set_xticklabels([LABEL[a] for a in ["dqn","ddqn","sac","ppo","ddpg","td3"]]); axes[1].set_ylim(-0.05,1.05); axes[1].legend(loc="best",frameon=False,fontsize=8)
    fig.suptitle("Figure 17. 159-d state reference latency vs actual/maximum-resource latency and MEC ranking consistency (PPO/DDPG/TD3 offline ordering only Ep4500–6000)",y=1.02); fig.tight_layout(); c17=wcsv("fig17_state_information_source.csv",rows_f17); save_fig(fig,"Figure17","fig17_159d_state_reference_vs_actual_latency",[c17])
    dc.write_json(dc.PLOTS/"plots_manifest.json",{"time":dc.now_bjt(),"figures":MAN})
    print(json.dumps({"ok":True,"n_figures":len(MAN),"stems":[m["stem"] for m in MAN],"elapsed":round(time.time()-t0,1)},ensure_ascii=False))

def n_short(x):
    try: return f"{int(float(x))}"
    except Exception: return "?"
if __name__=="__main__": main()
