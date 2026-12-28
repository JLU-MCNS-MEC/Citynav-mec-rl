#!/usr/bin/env python3
"""Training-curve figures (300dpi PNG + PDF + source CSV + script) for K11-A-SAC-Entropy-PPO-F.
Five-algorithm (D1/D2 + baseline TD3/SAC/PPO-LR5-Decay), six-algorithm (+PPO-F),
PPO family (Original PPO, PPO-LR5-Decay, PPO-C, PPO-F), and PPO-F asymmetry diagnostics.
All series are real training histories; no extrapolation or fabricated data.
"""
from __future__ import annotations
import argparse, json, math, shutil, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import sf_common as sc
import sf_metrics as sm

CFG=sc.CONFIG; DPI=300
COL={"ddqn":"#0072B2","ddpg":"#D55E00","td3":"#009E73","sac":"#CC79A7","ppo":"#000000","ppof":"#6A3D9A"}
FIVE_LAB={"ddqn":"DDQN 3×256 B64 fixed LR 5e-5","ddpg":"DDPG 3×256 B64 fixed LR 5e-5",
          "td3":"TD3 3×256 fixed LR 1e-4","sac":"SAC 3×256 fixed LR 1e-4",
          "ppo":"PPO"}
SIX_LAB=dict(FIVE_LAB); SIX_LAB.update({"ppof":"PPO-F (dual-value + asym clip)"})
FAM_LAB={"ppo_orig":"Original PPO","ppo_lr5":"PPO-LR5-Decay","ppo_c":"PPO-C","ppof":"PPO-F"}

def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"axes.labelsize":9,
        "legend.fontsize":7.4,"xtick.labelsize":8,"ytick.labelsize":8,"axes.grid":True,"grid.color":"#D9D9D9",
        "grid.linewidth":0.6,"grid.alpha":0.8,"axes.edgecolor":"#555555","axes.linewidth":0.8,
        "lines.linewidth":1.5,"lines.linestyle":"-","legend.frameon":True,"legend.framealpha":0.95,
        "legend.edgecolor":"#CCCCCC","figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"})

def save_fig(fig,base):
    png=sc.PLOTS/f"{base}.png"; pdf=sc.PLOTS/f"{base}.pdf"
    fig.savefig(png,dpi=DPI,bbox_inches="tight",facecolor="white")
    fig.savefig(pdf,bbox_inches="tight",facecolor="white"); plt.close(fig)
    return {"png":str(png),"pdf":str(pdf),"png_bytes":png.stat().st_size,"pdf_bytes":pdf.stat().st_size,"dpi":DPI}

def copy_script(name):
    try:
        dst=sc.SRC/name; shutil.copy2(Path(__file__),dst)
        shutil.copy2(HERE/"sf_metrics.py",sc.SRC/"sf_metrics.py")
        return str(dst)
    except Exception:
        return None

def load_cfg_series():
    b=CFG["baseline_comparison"]
    p=CFG["ppo_f"]
    paths={"ddqn":b["d1_ddqn_5e5_history"],"ddpg":b["d2_ddpg_5e5_history"],"td3":b["td3_3layer_fixed1e4_history"],
           "sac":b["sac_3layer_fixed1e4_history"],"ppo":b["ppo_lr5_decay_history"],
           "ppof":p["run_dir"]+"/history.jsonl",
           "ppo_orig":p["original_ppo_history"],"ppo_lr5":p["baseline_ppo_lr5_decay_history"],"ppo_c":p["baseline_ppo_c_history"]}
    out={}
    for k,path in paths.items():
        rows=sm.load_history(path)
        # 6000-episode training comparison window (Original PPO historical run has 7000 rows; keep Ep<=6000)
        rows=[r for r in rows if r["episode"]<=6000]
        if not rows: raise RuntimeError(f"missing/empty history {k}: {path}")
        rolls=sm.rolling_series(rows,(100,150,200))
        out[k]={"key":k,"path":path,"rows":rows,"roll":rolls}
    return out

def reward_ylim(series_list, keys, Ws=(100,150,200), preferred=(0.48,0.75)):
    vals=[]
    for s in series_list:
        for W in Ws:
            vals += [v for v in s["roll"][W]["reward"] if v is not None]
    vals=[x for x in vals if math.isfinite(float(x))]
    if not vals: return preferred, None, None, False
    mn=min(vals); mx=max(vals)
    if preferred[0]<=mn and mx<=preferred[1]: return preferred, mn, mx, False
    lo=math.floor((min(preferred[0], mn-0.02))*100.0)/100.0
    hi=math.ceil((max(preferred[1], mx+0.02))*100.0)/100.0
    return (max(0.0,lo),hi), mn, mx, True

def latency_hi(series_list, Ws=(100,200)):
    vals=[]
    for s in series_list:
        for W in Ws:
            vals += [v for v in s["roll"][W]["lat"] if v is not None]
    mx=max(vals) if vals else 200.0
    return math.ceil(mx/25.0)*25.0

def write_curve_source(series_list, keys, basename, Ws=(100,150,200), labels=None):
    src=[]
    for k in keys:
        s=series_list[k]; rws=s["rows"]; roll=s["roll"]
        for i,r in enumerate(rws):
            src.append({"series_key":k,"series_label":(labels or {}).get(k,k),"episode":r["episode"],
                        "reward_m100":roll[100]["reward"][i] if 100 in roll else None,
                        "reward_m150":roll[150]["reward"][i] if 150 in roll else None,
                        "reward_m200":roll[200]["reward"][i] if 200 in roll else None,
                        "sr_m100_pct":(roll[100]["sr"][i]*100 if 100 in roll and roll[100]["sr"][i] is not None else None),
                        "sr_m200_pct":(roll[200]["sr"][i]*100 if 200 in roll and roll[200]["sr"][i] is not None else None),
                        "success_latency_m100_ms":roll[100]["lat"][i] if 100 in roll else None,
                        "success_latency_m200_ms":roll[200]["lat"][i] if 200 in roll else None,
                        "success_cumulative_m100_ms":roll[100]["cum"][i] if 100 in roll else None})
    p=sc.SRC/f"{basename}_source.csv"
    sc.write_csv(p,src,fieldnames=list(src[0].keys()) if src else None)
    return p

def panel_2x3(series_list, keys, labels, colors, title, caption, base, ylim_reward, all_series_for_ylim=None, xmax=6000):
    """2x3: rows M100/M200; cols Reward / SR / success single-step latency."""
    s_list=all_series_for_ylim or [series_list[k] for k in keys]
    srcp=write_curve_source(series_list,keys,base,labels=labels)
    lhi=latency_hi(s_list,(100,200))
    fig,axes=plt.subplots(2,3,figsize=(18.0,9.0),sharex=False)
    for ri,W in enumerate((100,200)):
        for ci,metric in enumerate(("reward","sr","lat")):
            ax=axes[ri,ci]
            for k in keys:
                s=series_list[k]; rws=s["rows"]; roll=s["roll"][W]
                vals=roll[metric]
                pts=[(r["episode"],v*100.0 if metric=="sr" and v is not None else v) for r,v in zip(rws,vals) if v is not None]
                if pts: ax.plot([p[0] for p in pts],[p[1] for p in pts],color=colors[k],lw=1.55,linestyle="-",label=labels[k])
            ax.set_xlim(0,xmax)
            if metric=="reward":
                ax.set_ylim(*ylim_reward); ax.set_ylabel("Training episode reward (rolling mean)"); ax.set_title(f"({chr(97+ri*3+ci)}) Reward M{W}")
            elif metric=="sr":
                ax.set_ylim(0,100); ax.set_ylabel("Success rate (%)"); ax.set_title(f"({chr(97+ri*3+ci)}) SR M{W} (%)")
            else:
                ax.set_ylim(0,lhi); ax.set_ylabel("Success mean single-step latency (ms)"); ax.set_title(f"({chr(97+ri*3+ci)}) Success single-step latency M{W} (ms)")
            ax.set_xlabel("Episode")
    axes[0,0].legend(loc="lower right",fontsize=7.1)
    axes[1,0].legend(loc="lower right",fontsize=7.1)
    fig.suptitle(title,fontsize=11,y=1.005)
    fig.text(0.5,-0.015,caption,ha="center",va="top",fontsize=8.0,wrap=True)
    fig.tight_layout()
    meta=save_fig(fig,base); meta.update({"source_csv":str(srcp),"script":copy_script(base+"_script.py"),"ylim_reward":list(ylim_reward),"xlim":[0,xmax],"caption":caption})
    return meta

def panel_reward_windows(series_list, keys, labels, colors, title, caption, base, ylim_reward, all_series_for_ylim=None, xmax=6000):
    s_list=all_series_for_ylim or [series_list[k] for k in keys]
    srcp=write_curve_source(series_list,keys,base,labels=labels)
    fig,axes=plt.subplots(1,3,figsize=(18.0,4.8),sharex=True)
    for ci,W in enumerate((100,150,200)):
        ax=axes[ci]
        for k in keys:
            s=series_list[k]; rws=s["rows"]; roll=s["roll"][W]["reward"]
            pts=[(r["episode"],v) for r,v in zip(rws,roll) if v is not None]
            if pts: ax.plot([p[0] for p in pts],[p[1] for p in pts],color=colors[k],lw=1.55,linestyle="-",label=labels[k])
        ax.set_xlim(0,xmax); ax.set_ylim(*ylim_reward); ax.set_xlabel("Episode"); ax.set_ylabel("Training episode reward (rolling mean)")
        ax.set_title(f"({'abc'[ci]}) Reward M{W}")
    axes[0].legend(loc="lower right",fontsize=7.0)
    fig.suptitle(title,fontsize=11,y=1.02)
    fig.text(0.5,-0.04,caption,ha="center",va="top",fontsize=8.0,wrap=True)
    fig.tight_layout()
    meta=save_fig(fig,base); meta.update({"source_csv":str(srcp),"script":copy_script(base+"_script.py"),"ylim_reward":list(ylim_reward),"xlim":[0,xmax],"caption":caption})
    return meta

def caption_common(extra=""):
    c=("Solid lines = real training-history rolling curves (no extrapolation). PPO in the five/six-algorithm plots is K11-A-PPO-LR5-Decay: "
       "ActorCritic17 shared trunk [256,256] ReLU (pi 10 / v 1; 109,579 params), LR linear 5e-4→1e-4 over Ep1–4000 then constant 1e-4 Ep4001–6000; "
       "other PPO settings inherited from Original PPO. All curves are training-only (no closed-loop evaluation).")
    if extra: c += " " + extra
    return c

def make_five_algo():
    style(); sc.ensure_dirs(); S=load_cfg_series()
    keys=["ddqn","ddpg","td3","sac","ppo"]
    for k in keys:
        n=len(S[k]["rows"])
        if n<6000: raise RuntimeError(f"{k} history has only {n} rows (<6000); cannot make 6000-episode figure yet")
    sl=[S[k] for k in keys]
    yr,mn,mx,adj=reward_ylim(sl,keys)
    cap=caption_common(f"X=0–6000. Reward y-axis zoom: [{yr[0]:.3f}, {yr[1]:.3f}] (actual plotted rolling-reward range [{mn:.4f}, {mx:.4f}]). DDQN/DDPG are D1/D2 (3×256, Batch64, fixed LR5e-5; strict resumed 5000→6000 keeping state). TD3/SAC are historical 3×256 fixed LR1e-4 6000-episode runs (read-only); PPO is PPO-LR5-Decay.")
    out={}
    out["fig1"]=panel_2x3(S,keys,FIVE_LAB,COL,"K11-A Five-Algorithm 6000-Episode Training Comparison — Reward / SR / Success Latency (M100 & M200)",cap,"fig1_five_algo_training_2x3",yr,all_series_for_ylim=sl)
    out["fig2"]=panel_reward_windows(S,keys,FIVE_LAB,COL,"K11-A Five-Algorithm 6000-Episode Reward Convergence (M100 / M150 / M200)",cap,"fig2_five_algo_reward_windows",yr,all_series_for_ylim=sl)
    sc.write_json_atomic(sc.PLOTS/"five_algo_plots_manifest.json",{"time":sc.now_bjt(),"figures":out,"reward_actual_range":[mn,mx],"reward_y_adjusted":adj,"caption":cap,"keys":keys})
    return out

def make_six_algo():
    style(); sc.ensure_dirs(); S=load_cfg_series()
    keys=["ddqn","ddpg","td3","sac","ppo","ppof"]
    for k in keys:
        n=len(S[k]["rows"])
        if n<6000: raise RuntimeError(f"{k} history has only {n} rows (<6000); six-alg plots require PPO-F 6000 complete")
    sl=[S[k] for k in keys]
    yr,mn,mx,adj=reward_ylim(sl,("ddqn","ddpg","td3","sac","ppo"),(100,150,200))
    # include PPO-F actual range in y range, to draw all honestly
    pfvals=[]
    for W in (100,150,200): pfvals += [v for v in S["ppof"]["roll"][W]["reward"] if v is not None]
    if pfvals:
        pmn=min(pfvals); pmx=max(pfvals); yr=(min(yr[0], math.floor((pmn-0.02)*100)/100.0), max(yr[1], math.ceil((pmx+0.02)*100)/100.0)); mn=min(mn,pmn); mx=max(mx,pmx)
    cap=caption_common(f"PPO-F = ActorCriticDualValue17 [256,256] shared trunk, dual value heads V_S/V_L, weighted additive branch decomposition, joint normalized advantage A_joint=A_S+A_L, fixed per-rollout asymmetric classification (Type I 0.8/1.1; Type II 0.9/1.2; else 0.8/1.2), LR linear 5e-4→1e-4 over Ep1–4000 then 1e-4; training-only 6000 episodes (C1/Val-Seen cancelled by user scope change). X=0–6000. Reward y-axis [{yr[0]:.2f}, {yr[1]:.2f}] (actual range [{mn:.4f}, {mx:.4f}]).")
    out={}
    out["fig1"]=panel_2x3(S,keys,SIX_LAB,COL,"K11-A Six-Algorithm 6000-Episode Training Comparison (+PPO-F) — Reward / SR / Success Latency (M100 & M200)",cap,"fig_six_algo_training_2x3",yr,all_series_for_ylim=sl)
    out["fig2"]=panel_reward_windows(S,keys,SIX_LAB,COL,"K11-A Six-Algorithm 6000-Episode Reward Convergence (+PPO-F; M100 / M150 / M200)",cap,"fig_six_algo_reward_windows",yr,all_series_for_ylim=sl)
    sc.write_json_atomic(sc.PLOTS/"six_algo_plots_manifest.json",{"time":sc.now_bjt(),"figures":out,"reward_actual_range":[mn,mx],"caption":cap,"keys":keys})
    return out

def make_ppo_family():
    style(); sc.ensure_dirs(); S=load_cfg_series()
    keys=["ppo_orig","ppo_lr5","ppo_c","ppof"]
    for k in keys:
        n=len(S[k]["rows"])
        if n<6000: raise RuntimeError(f"{k} history has only {n} rows (<6000); PPO-family plot requires all 6000")
    sl=[S[k] for k in keys]
    yr,mn,mx,adj=reward_ylim(sl,keys,(100,150,200))
    cap=("Solid lines = real training histories restricted to Ep1–6000 (no extrapolation). Original PPO: ActorCritic17 [256,256] shared trunk, "
         "historical 7000-episode extension truncated at Ep6000 for this 6000-episode comparison. PPO-LR5-Decay: same [256,256] ActorCritic17, LR linear 5e-4→1e-4 over Ep1–4000 then 1e-4. "
         "PPO-C: historical PPO improvement variant C (real history, no modification). PPO-F: dual-value ActorCriticDualValue17 [256,256], weighted dual-advantage asymmetric clipping, LR 5e-4→1e-4 over Ep1–4000 then 1e-4. "
         f"X=0–6000. Reward y-axis [{yr[0]:.3f}, {yr[1]:.3f}] (actual plotted range [{mn:.4f}, {mx:.4f}]). Training-only; no closed-loop evaluation for PPO-F.")
    out={}
    out["fig"]=panel_2x3(S,keys,FAM_LAB,{"ppo_orig":"#000000","ppo_lr5":"#D55E00","ppo_c":"#0072B2","ppof":"#6A3D9A"},"K11-A PPO Family Training Comparison — Original PPO / PPO-LR5-Decay / PPO-C / PPO-F (M100 & M200)",cap,"fig_ppo_family_training_2x3",yr,all_series_for_ylim=sl)
    sc.write_json_atomic(sc.PLOTS/"ppo_family_plots_manifest.json",{"time":sc.now_bjt(),"figures":out,"reward_actual_range":[mn,mx],"caption":cap,"keys":keys})
    return out

def rolling_mean(vals,W=100):
    out=[]; buf=[]
    for v in vals:
        buf.append(v)
        if len(buf)>W: buf.pop(0)
        vv=[x for x in buf if x is not None]
        out.append(float(np.mean(vv)) if vv else None)
    return out

def make_ppo_f_diag():
    style(); sc.ensure_dirs()
    path=Path(CFG["ppo_f"]["run_dir"])/"history.jsonl"
    rows=sm.load_history(path)
    if len(rows)<6000: raise RuntimeError(f"PPO-F history has only {len(rows)} rows; diagnostics final requires 6000")
    def arr(k): return [r.get(k) for r in rows]
    panels=[
      ("Asymmetric vs original clip fraction","fraction",[("asym_trigger","Asym clip actual trigger",rolling_mean(arr("asym_trigger"))),
                                                             ("orig_clip_theory","Original clip theoretical",rolling_mean(arr("orig_clip_theory")))],["#0072B2","#D55E00"]),
      ("Advantage sign-conflict and type fractions","fraction",[("typeI_frac","Type I fraction",rolling_mean(arr("typeI_frac"))),
                                                               ("typeII_frac","Type II fraction",rolling_mean(arr("typeII_frac"))),
                                                               ("other_type_frac","Other fraction",rolling_mean(arr("other_type_frac"))),
                                                               ("sign_conflict_frac","A_S/A_L sign conflict",rolling_mean(arr("sign_conflict_frac")))],["#0072B2","#D55E00","#009E73","#6A3D9A"]),
      ("Approx KL divergence","KL",[("approx_kl","approx_kl (rolling 100)",rolling_mean(arr("approx_kl")))],["#0072B2"]),
      ("Policy-gradient difference vs original clipped loss","norm",[("policy_grad_diff","grad diff norm (rolling 100)",rolling_mean(arr("policy_grad_diff")))],["#0072B2"]),
      ("Policy entropy","entropy",[("policy_entropy_pf","policy_entropy (rolling 100)",rolling_mean(arr("policy_entropy_pf")))],["#0072B2"]),
      ("Dual value losses","loss",[("loss_vs","V_S MSE loss",rolling_mean(arr("loss_vs"))),
                                    ("loss_vl","V_L MSE loss",rolling_mean(arr("loss_vl"))),
                                    ("value_loss","combined value loss",rolling_mean(arr("value_loss")))],["#0072B2","#D55E00","#009E73"])]
    # source CSV all raw episode diagnostics
    src=[]
    for r in rows:
        src.append({k:r.get(k) for k in ("episode","asym_trigger","orig_clip_theory","typeI_frac","typeII_frac","other_type_frac","sign_conflict_frac",
                                         "approx_kl","policy_grad_diff","policy_entropy_pf","loss_vs","loss_vl","value_loss","learning_rate")})
    srcp=sc.SRC/"fig_ppo_f_asymmetry_diagnostics_source.csv"
    sc.write_csv(srcp,src,fieldnames=list(src[0].keys()))
    fig,axes=plt.subplots(2,3,figsize=(18.0,8.8),sharex=True)
    for i,(title,ylabel,series,colors) in enumerate(panels):
        ax=axes[i//3,i%3]
        for (key,lab,vals),c in zip(series,colors):
            pts=[(r["episode"],v) for r,v in zip(rows,vals) if v is not None]
            if pts: ax.plot([p[0] for p in pts],[p[1] for p in pts],color=c,lw=1.4,linestyle="-",label=lab)
        if key=="approx_kl" or i==2: pass
        if title.startswith("Approx KL"):
            ax.axhline(0.02,color="#7F7F7F",lw=1.0,ls="--",label="target_kl=0.02 (reference)")
        ax.set_title(f"({'abcdef'[i]}) {title}"); ax.set_ylabel(ylabel); ax.set_xlabel("Episode"); ax.set_xlim(0,6000)
        if i in (0,1,5): ax.legend(loc="best",fontsize=7.0)
        if i==2: ax.legend(loc="best",fontsize=7.0)
    fig.suptitle("K11-A PPO-F training mechanism diagnostics (rolling 100 episodes; raw fields from real history)",fontsize=10.5)
    fig.tight_layout()
    meta=save_fig(fig,"fig_ppo_f_asymmetry_diagnostics")
    meta.update({"source_csv":str(srcp),"script":copy_script("fig_ppo_f_asymmetry_diagnostics_script.py"),
                 "note":"Rolling 100-episode means of real per-episode logged last-PPO-update diagnostics; no synthetic points. Classification fixed per rollout."})
    sc.write_json_atomic(sc.PLOTS/"ppo_f_diag_plot_manifest.json",{"time":sc.now_bjt(),"figure":meta})
    return meta

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--only",choices=["five","six","ppo_family","ppo_f_diag","all"],default="all"); args=ap.parse_args()
    out={}
    if args.only in ("five","all"):
        try: out["five"]=make_five_algo()
        except Exception as e:
            out["five_error"]=f"{type(e).__name__}: {e}"
            if args.only=="five": raise
    if args.only in ("six","all"):
        try: out["six"]=make_six_algo()
        except Exception as e:
            out["six_error"]=f"{type(e).__name__}: {e}"
            if args.only=="six": raise
    if args.only in ("ppo_family","all"):
        try: out["ppo_family"]=make_ppo_family()
        except Exception as e:
            out["ppo_family_error"]=f"{type(e).__name__}: {e}"
            if args.only=="ppo_family": raise
    if args.only in ("ppo_f_diag","all"):
        try: out["ppo_f_diag"]=make_ppo_f_diag()
        except Exception as e:
            out["ppo_f_diag_error"]=f"{type(e).__name__}: {e}"
            if args.only=="ppo_f_diag": raise
    print(json.dumps({"ok":True,"results":out},ensure_ascii=False,default=str))

if __name__=="__main__": main()
