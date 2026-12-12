#!/usr/bin/env python3
"""P9-I2 counterfactual analysis and figures."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
P9I = HERE.parent
RES = P9I / "i2_counterfactual/results/states"
OUT = P9I / "plots"
REPORT = P9I / "i2_counterfactual"
KEYS = ["small", "medium", "ts", "tm", "large"]
QUALITY_CFG = P9I.parents[1] / "configs/expert_pool_stage14r.json"
QUALITY = {k: v.get("dev_macro_f1", 0.0) for k, v in
           json.loads(QUALITY_CFG.read_text())["experts"].items()}


def load_states():
    out = []
    for p in sorted(RES.glob("state_*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except Exception:
            continue
    return out


def layer_branches(rec, layer):
    return [b for b in rec["branches"] if b["layer"] == layer]


def analyze(rec, layer):
    ref = rec["reference"]
    br = layer_branches(rec, layer)
    if not br:
        return None
    allb = br + [ref]          # reference outcome is one of the counterfactuals
    succ = {b["success"] for b in allb}
    steps = {b["steps_total"] for b in allb}
    best = min(allb, key=lambda b: (not b["success"], b["d_sum_total_ms"]))
    keep_lower = [b for b in br if ref["success"] and b["success"]
                  and b["d_sum_total_ms"] < ref["d_sum_total_ms"] - 1e-6]
    improve_both = [b for b in br if (not ref["success"]) and b["success"]
                    and b["d_sum_total_ms"] < ref["d_sum_total_ms"] - 1e-6]
    return {
        "ref_success": ref["success"], "ref_d": ref["d_sum_total_ms"],
        "ref_steps": ref["steps_total"],
        "n_branches": len(br),
        "success_changed": len(succ) > 1,
        "steps_changed": len(steps) > 1,
        "ref_fail_branch_success": (not ref["success"]) and any(
            b["success"] for b in br),
        "ref_success_branch_fail": ref["success"] and any(
            not b["success"] for b in br),
        "keep_success_lower_delay": bool(keep_lower),
        "improve_success_and_delay": bool(improve_both),
        "best": best, "branches": br,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    states = load_states()
    summary = {"n_states": len(states), "layers": {}}
    per_state = []
    for rec in states:
        s = {"state_id": rec["state_id"], "ref_policy": rec["state"]["ref_policy"],
             "map": rec["state"]["map"], "phase": rec["state"]["phase_bucket"],
             "n_actions": rec["state"]["n_actions"]}
        for layer in ("nav", "mec"):
            a = analyze(rec, layer)
            if a is None:
                continue
            s[layer] = {k: a[k] for k in (
                "ref_success", "ref_d", "ref_steps", "n_branches",
                "success_changed", "steps_changed", "ref_fail_branch_success",
                "ref_success_branch_fail", "keep_success_lower_delay",
                "improve_success_and_delay")}
            s[layer]["best_type"] = a["best"]["expert_type"]
            s[layer]["best_label"] = a["best"]["label"]
            s[layer]["best_d"] = a["best"]["d_sum_total_ms"]
            s[layer]["best_success"] = a["best"]["success"]
        per_state.append(s)

    for layer in ("nav", "mec"):
        rows = [s[layer] for s in per_state if layer in s]
        n = len(rows)
        ref_succ = [r for r in rows if r["ref_success"]]
        ref_fail = [r for r in rows if not r["ref_success"]]
        summary["layers"][layer] = {
            "n_states": n,
            "success_changed": sum(r["success_changed"] for r in rows),
            "success_changed_rate": sum(r["success_changed"] for r in rows) / max(n, 1),
            "steps_changed": sum(r["steps_changed"] for r in rows),
            "steps_changed_rate": sum(r["steps_changed"] for r in rows) / max(n, 1),
            "ref_fail_branch_success": sum(r["ref_fail_branch_success"] for r in rows),
            "ref_fail_total": len(ref_fail),
            "ref_fail_branch_success_rate": (sum(r["ref_fail_branch_success"]
                                                 for r in rows) / max(len(ref_fail), 1)),
            "ref_success_branch_fail": sum(r["ref_success_branch_fail"] for r in rows),
            "ref_success_total": len(ref_succ),
            "ref_success_branch_fail_rate": (sum(r["ref_success_branch_fail"]
                                                 for r in rows) / max(len(ref_succ), 1)),
            "keep_success_lower_delay": sum(r["keep_success_lower_delay"]
                                            for r in rows),
            "keep_success_lower_delay_rate": (sum(r["keep_success_lower_delay"]
                                                  for r in rows)
                                              / max(len(ref_succ), 1)),
            "improve_success_and_delay": sum(r["improve_success_and_delay"]
                                             for r in rows),
            "best_type": dict(Counter(r["best_type"] for r in rows)),
        }
        # per-expert-type effects (mec layer)
        if layer == "mec":
            agg = defaultdict(list)
            for rec in states:
                ref = rec["reference"]
                for b in layer_branches(rec, "mec"):
                    agg[b["expert_type"]].append({
                        "success": b["success"], "d": b["d_sum_total_ms"],
                        "dsucc": int(b["success"]) - int(ref["success"]),
                        "dd": b["d_sum_total_ms"] - ref["d_sum_total_ms"],
                        "steps": b["steps_total"] - ref["steps_total"]})
            summary["layers"][layer]["by_expert"] = {
                k: {"n": len(v),
                    "success_rate": float(np.mean([x["success"] for x in v])),
                    "delta_success_vs_ref": float(np.mean([x["dsucc"] for x in v])),
                    "delta_d_ms": float(np.mean([x["dd"] for x in v])),
                    "delta_steps": float(np.mean([x["steps"] for x in v]))}
                for k, v in agg.items()}
            # best type vs max-quality choice
            agree = 0
            tot = 0
            for rec in states:
                a = analyze(rec, "mec")
                if a is None:
                    continue
                types = [t for t in rec["state"]["expert_actions"]]
                if not types:
                    continue
                mq = max(types, key=lambda t: QUALITY.get(t, 0.0))
                tot += 1
                agree += int(a["best"]["expert_type"] == mq)
            summary["layers"][layer]["best_equals_max_quality"] = agree
            summary["layers"][layer]["best_equals_max_quality_rate"] = (
                agree / max(tot, 1))
        else:
            agg = defaultdict(list)
            for rec in states:
                ref = rec["reference"]
                for b in layer_branches(rec, "nav"):
                    agg[b["label"]].append({
                        "success": b["success"],
                        "dsucc": int(b["success"]) - int(ref["success"]),
                        "dd": b["d_sum_total_ms"] - ref["d_sum_total_ms"],
                        "steps": b["steps_total"] - ref["steps_total"]})
            summary["layers"][layer]["by_action"] = {
                k: {"n": len(v),
                    "success_rate": float(np.mean([x["success"] for x in v])),
                    "delta_success_vs_ref": float(np.mean([x["dsucc"] for x in v])),
                    "delta_d_ms": float(np.mean([x["dd"] for x in v])),
                    "delta_steps": float(np.mean([x["steps"] for x in v]))}
                for k, v in agg.items()}

    summary["per_state"] = per_state
    (REPORT / "i2_analysis.json").write_text(json.dumps(summary, indent=1) + "\n")

    # ---------------- figures ----------------
    lay = summary["layers"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150, sharey=True)
    labels = ["success\nchanged", "steps\nchanged", "ref fail→\nbranch success",
              "ref success→\nbranch fail", "keep success\n& lower delay",
              "improve success\n& delay"]
    for ax, layer, title in zip(axes, ("nav", "mec"),
                                ("Layer 1: navigation action",
                                 "Layer 2: full MEC association")):
        s = lay.get(layer)
        if not s:
            ax.set_visible(False); continue
        vals = [s["success_changed_rate"], s["steps_changed_rate"],
                s["ref_fail_branch_success_rate"],
                s["ref_success_branch_fail_rate"],
                s["keep_success_lower_delay_rate"],
                (s["improve_success_and_delay"] / max(s["n_states"], 1))]
        ax.bar(range(len(vals)), [100 * v for v in vals],
               color="#4C72B0" if layer == "nav" else "#C44E52", alpha=0.8)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel("% of divergent states"); ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vals):
            ax.text(i, 100 * v, f"{100*v:.0f}", ha="center", va="bottom",
                    fontsize=7)
    fig.suptitle("P9-I2: do expert-disagreement states change final outcomes?")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "i2_outcome_changes.png"); plt.close(fig)

    # best expert distribution (MEC layer)
    s = lay.get("mec")
    if s:
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
        cnt = Counter(s["best_type"])
        ax.bar(KEYS, [cnt.get(k, 0) for k in KEYS],
               color=["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"])
        ax.set_ylabel("States where expert is best")
        ax.set_title("P9-I2: best expert per divergent state (full MEC layer)\n"
                     f"best == Max-Quality choice: "
                     f"{100*s['best_equals_max_quality_rate']:.0f}%")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(OUT / "i2_best_expert.png"); plt.close(fig)

        # per-expert type effects
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=150)
        be = s["by_expert"]
        for ax, key, lab in zip(axes, ("success_rate", "delta_d_ms", "delta_steps"),
                                ("branch success rate", "Δ cumulative E2E vs ref (ms)",
                                 "Δ steps vs ref")):
            vals = [be[k][key] for k in KEYS if k in be]
            ax.bar([k for k in KEYS if k in be], vals,
                   color=["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"])
            ax.set_title(lab); ax.grid(axis="y", alpha=0.3)
            ax.axhline(0, color="k", lw=0.6)
        fig.suptitle("P9-I2: expert-type effects in the full MEC counterfactual")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(OUT / "i2_expert_effects.png"); plt.close(fig)

    # case trajectories: pick 3 states
    cases = []
    for rec in states:
        a = analyze(rec, "mec") or analyze(rec, "nav")
        if a is None:
            continue
        kinds = {"fail_to_success": False, "success_to_fail": False,
                 "no_change": False}
        ref_s = rec["reference"]["success"]
        for b in rec["branches"]:
            if ref_s and b["success"] and not kinds["no_change"]:
                kinds["no_change"] = True
            if (not ref_s) and b["success"] and not kinds["fail_to_success"]:
                kinds["fail_to_success"] = True
            if ref_s and (not b["success"]) and not kinds["success_to_fail"]:
                kinds["success_to_fail"] = True
        for k, ok in kinds.items():
            if ok and k not in [c[0] for c in cases]:
                cases.append((k, rec))
        if len(cases) >= 3:
            break
    if cases:
        fig, axes = plt.subplots(1, len(cases), figsize=(5 * len(cases), 4.5),
                                 dpi=150, squeeze=False)
        for ax, (kind, rec) in zip(axes[0], cases):
            ref = rec["reference"]
            ax.plot([p[0] for p in ref["positions"]],
                    [p[1] for p in ref["positions"]], "-", color="#333",
                    lw=1.6, label=f"reference ({'S' if ref['success'] else 'F'})")
            for b in rec["branches"]:
                if b["layer"] != "mec":
                    continue
                ok = (b["success"] != ref["success"])
                if kind == "no_change" and (not ok) and b["label"] != "reference":
                    ax.plot([p[0] for p in b["positions"]],
                            [p[1] for p in b["positions"]], "--", lw=1,
                            alpha=0.8, label=b["label"])
                    break
                if kind == "fail_to_success" and b["success"] and not ref["success"]:
                    ax.plot([p[0] for p in b["positions"]],
                            [p[1] for p in b["positions"]], "-", lw=1.4,
                            label=f"{b['label']} (S)")
                    break
                if kind == "success_to_fail" and ref["success"] and not b["success"]:
                    ax.plot([p[0] for p in b["positions"]],
                            [p[1] for p in b["positions"]], "-", lw=1.4,
                            label=f"{b['label']} (F)")
                    break
            ax.set_title(f"{kind}: task {rec['state']['task_index']} "
                         f"step {rec['state']['step']}", fontsize=9)
            ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
            ax.legend(fontsize=7); ax.grid(alpha=0.3); ax.set_aspect("equal")
        fig.suptitle("P9-I2 case trajectories (identical branch state, "
                     "different MEC/expert)")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(OUT / "i2_case_trajectories.png"); plt.close(fig)

    print(json.dumps({k: {kk: vv for kk, vv in v.items()
                          if not isinstance(vv, dict)}
                      for k, v in lay.items()}, indent=1))


if __name__ == "__main__":
    main()
