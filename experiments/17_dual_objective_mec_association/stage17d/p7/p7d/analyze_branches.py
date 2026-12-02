#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D=Path(__file__).resolve().parent/"branches"
rows=[json.loads(x) for x in (D/"branches.jsonl").read_text().splitlines() if x.strip()]
TYPES=["small","medium","ts","tm","large"]
by={}
for r in rows:
    by.setdefault(r["expert"],[]).append(r)
summary={}
for k in TYPES:
    rs=by.get(k,[])
    if not rs: continue
    summary[k]={"n":len(rs),
        "success_rate":float(np.mean([r["success"] for r in rs])),
        "success_changed_vs_ref":int(sum(r["success"]!=r["ref_success"] for r in rs)),
        "mean_delta_steps":float(np.mean([r["steps"]-r["ref_steps"] for r in rs])),
        "mean_delta_delay":float(np.mean([r["d_sum_ms"]-r["ref_d_sum_ms"] for r in rs])),
        "mean_pos_diff_5":float(np.mean([r["pos_diff_5"] for r in rs if r["pos_diff_5"] is not None])),
        "mean_pos_diff_10":float(np.mean([r["pos_diff_10"] for r in rs if r["pos_diff_10"] is not None]))}
(D/"expert_summary.json").write_text(json.dumps(summary,indent=2))
# plot
fig,axes=plt.subplots(1,3,figsize=(12,3.8))
x=np.arange(len(TYPES)); w=.6
axes[0].bar(x,[summary[k]["success_rate"]*100 for k in TYPES],color="#257de0")
axes[0].set_title("Final task success (%)",loc="left"); axes[0].set_ylim(0,80)
axes[1].bar(x,[summary[k]["mean_delta_steps"] for k in TYPES],color="#00b894")
axes[1].set_title("Δ steps vs reference",loc="left")
axes[2].bar(x,[summary[k]["mean_delta_delay"]/1000 for k in TYPES],color="#f47230")
axes[2].set_title("Δ cumulative delay vs reference (s)",loc="left")
for ax in axes:
    ax.set_xticks(x); ax.set_xticklabels(TYPES)
    ax.grid(axis="y",color="#e6e6e6"); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout(); fig.savefig(D/"expert_branch_effects.png",dpi=200)
print(json.dumps(summary,indent=2))
