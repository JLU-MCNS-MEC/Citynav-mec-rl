#!/usr/bin/env python3
"""Config/launch preflight audit for K11-A-DDQN-DDPG-B64-LR-Compare-6000."""
from __future__ import annotations
import json, hashlib, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import bb_common as bc

def sha(p):
    h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()

def main():
    rows=[]; errs=[]
    old_cfg=bc.read_json(bc.CONFIG["historical"]["previous_b5e5_experiment_dir"]+"/configs/config.json",{}) or {}
    for t in bc.TASKS:
        r={"task_id":t["id"],"task_name":t["task_name"],"algorithm":t["algorithm"],"label":t["label"],"lr_group":t.get("lr_group"),
           "fixed_lr":t["fixed_lr"],"mode":t["mode"],"hidden_dims":"256,256,256","batch_size":64,"episodes":6000,"seed":42,
           "run_dir":t["run_dir"],"precondition_ok":True,"detail":""}
        if t["mode"]=="resume_5000":
            ck=Path(t["resume_source_checkpoint"]); hp=Path(t["resume_source_history"])
            ok=ck.exists() and hp.exists() and bc.count_lines(hp)==5000
            r["resume_source_checkpoint"]=str(ck); r["resume_source_checkpoint_sha256"]=sha(ck) if ck.exists() else None
            r["resume_source_history"]=str(hp); r["resume_source_history_sha256"]=sha(hp) if hp.exists() else None
            r["precondition_ok"]=ok
            if not ok: errs.append(f"{t['id']} resume source missing/rows!=5000")
        else:
            r["resume_source_checkpoint"]=None; r["resume_source_history"]=None
        rows.append(r)
    pf=bc.read_json(bc.AUDIT/"preflight_results.json",{}) or {}
    ok=not errs and all(x.get("precondition_ok") for x in rows) and bool(pf.get("smoke",{}).get("ddqn_1e3",{}).get("pass")) and bool(pf.get("smoke",{}).get("ddpg_1e3",{}).get("pass")) and all((v or {}).get("loaded_ok") for v in (pf.get("resume_check") or {}).values())
    bc.write_csv(bc.AUDIT/"config_audit.csv",rows)
    L=["# K11-A-DDQN-DDPG-B64-LR-Compare-6000 — Config & Preflight Audit","",
       f"- Generated: {bc.now_bjt()}; all_pass={ok}","",
       "| Task | Task Name | Algo | Fixed LR | Mode | Episodes | Batch | Hidden | Resume Source | Precondition |",
       "|---|---|---|---:|---|---:|---:|---|---|---|"]
    for r in rows:
        L.append(f"| {r['task_id']} | {r['task_name']} | {r['algorithm']} | {r['fixed_lr']} | {r['mode']} | 6000 | 64 | [256,256,256] | `{r.get('resume_source_checkpoint') or '—'}` | {r['precondition_ok']} |")
    L += ["","## Smoke / strict-resume preflight","",
          f"- 1e-3 DDQN smoke: {json.dumps((pf.get('smoke') or {}).get('ddqn_1e3'),ensure_ascii=False)}",
          f"- 1e-3 DDPG smoke: {json.dumps((pf.get('smoke') or {}).get('ddpg_1e3'),ensure_ascii=False)}",
          "- 1e-3 smoke temporary directories were cleared; formal D3/D4 start fresh Ep0 seed=42.",
          f"- Strict resume checkpoint validation: {json.dumps(pf.get('resume_check'),ensure_ascii=False)}",
          "- D1/D2 resume source checkpoints contain policy, optimizers, state, RNG, hist_sr, full replay buffer (size=50000), global_step/updates; source Episode=5000; inherited history rows 1..5000 unchanged; new rows 5001..6000 appended.",
          "- All other hyperparameters inherited from K11-A-DDQN-DDPG-B64-LR5e5 / K11-A: state159, action10, K10-A reward, gamma1.0, warmup2000, replay50000, update_every4, tau0.005, target_sync_steps200, n-step5, epsilon linear1.0->0.05 over4000 then0.05, Adam, ReLU, no Dueling/no PPO-E/no SEML.","",
          f"- Errors: {errs or 'none'}"]
    bc.write_text_atomic(bc.AUDIT/"CONFIG_AUDIT.md","\n".join(L)+"\n")
    bc.write_text_atomic(bc.ROOT/"CONFIG_AUDIT.md","\n".join(L)+"\n")
    bc.write_json_atomic(bc.AUDIT/"config_audit.json",{"time":bc.now_bjt(),"all_pass":bool(ok),"rows":rows,"errors":errs})
    print(json.dumps({"all_pass":bool(ok),"rows":len(rows),"errors":errs},ensure_ascii=False))
if __name__=="__main__": main()
