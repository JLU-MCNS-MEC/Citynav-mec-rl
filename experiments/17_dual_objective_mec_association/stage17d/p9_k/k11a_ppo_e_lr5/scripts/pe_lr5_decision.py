#!/usr/bin/env python3
"""Pre-registered LR5 closed-loop trigger decision for PPO-LR5-Decay / Fixed.

Compares against Original K11-A PPO first 6000 history on the same windows.
Implements conditions A-E on last500 (5501-6000) and last1000 (5001-6000),
and condition F (>=2 adjacent non-overlapping 500-ep windows in 1001-6000
each satisfying any A-E vs Original PPO same window). Outputs decision JSON,
CSV window comparison and markdown report(s)."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

ORIG_HIST = Path(pc.CONFIG["historical_reference"]["original_ppo_6000_history"])


def load_hist(path, max_ep=6000):
    rows = pc.read_history(path)
    out = {}
    for r in rows:
        ep = int(r.get("episode", 0) or 0)
        if 1 <= ep <= max_ep:
            out[ep] = r
    eps = sorted(out)
    if eps != list(range(1, max_ep + 1)):
        raise SystemExit(f"history not contiguous 1..{max_ep}: n={len(eps)} path={path}")
    return out


def metrics_window(h, a, b):
    sub = [h[e] for e in range(a, b + 1)]
    n = len(sub)
    succ = [r for r in sub if bool(r.get("success"))]
    rew = [float(r.get("episode_reward", r.get("actual_episode_reward", 0.0))) for r in sub]
    Ls = [float(r.get("avg_single_step_latency_ms")) for r in succ if r.get("avg_single_step_latency_ms") is not None]
    Cs = [float(r.get("cumulative_e2e_ms", r.get("cumulative_latency_ms", 0.0))) for r in succ]
    sr = len(succ) / n
    L = sum(Ls) / len(Ls) if Ls else None
    C = sum(Cs) / len(Cs) if Cs else None
    sle = sr * (1.0 - 0.9 * L / 400.0) if L is not None else None
    return {"n": n, "n_success": len(succ), "avg_reward": sum(rew) / n, "sr": sr, "sr_pct": 100.0 * sr,
            "success_latency_ms": L, "success_cum_ms": C, "sle_train": sle,
            "reward_std": statistics.stdev(rew) if n > 1 else 0.0}


def evaluate_conditions(o, n):
    d = {
        "reward_delta": n["avg_reward"] - o["avg_reward"],
        "sr_delta_pp": (n["sr"] - o["sr"]) * 100.0,
        "latency_delta_ms": (n["success_latency_ms"] - o["success_latency_ms"]) if (n["success_latency_ms"] is not None and o["success_latency_ms"] is not None) else None,
        "cum_delta_ms": (n["success_cum_ms"] - o["success_cum_ms"]) if (n["success_cum_ms"] is not None and o["success_cum_ms"] is not None) else None,
        "sle_train_delta": (n["sle_train"] - o["sle_train"]) if (n["sle_train"] is not None and o["sle_train"] is not None) else None,
    }
    A = (d["reward_delta"] >= 0.005 - 1e-12 and d["sr_delta_pp"] >= -2.0 - 1e-9 and d["latency_delta_ms"] is not None and d["latency_delta_ms"] <= 3.0 + 1e-9)
    B = (d["sr_delta_pp"] >= 2.0 - 1e-9 and d["reward_delta"] >= -0.010 - 1e-12 and d["latency_delta_ms"] is not None and d["latency_delta_ms"] <= 5.0 + 1e-9)
    C = (d["latency_delta_ms"] is not None and d["latency_delta_ms"] <= -5.0 + 1e-9 and d["sr_delta_pp"] >= -1.0 - 1e-9 and d["reward_delta"] >= -0.005 - 1e-12)
    D = (d["sle_train_delta"] is not None and d["sle_train_delta"] >= 0.005 - 1e-12 and d["reward_delta"] >= -0.010 - 1e-12 and d["sr_delta_pp"] >= -2.0 - 1e-9)
    E = (n["sr"] > o["sr"] and n["success_latency_ms"] is not None and o["success_latency_ms"] is not None and
         n["success_latency_ms"] < o["success_latency_ms"] and n["avg_reward"] >= o["avg_reward"])
    cond = {"A_reward": bool(A), "B_sr": bool(B), "C_latency": bool(C), "D_joint_sle_train": bool(D), "E_both_sync": bool(E)}
    return d, cond, any(cond.values())


def decision_for(task_key, orig, new):
    out = {"task_key": task_key, "name": pc.task_by_id(task_key)["name"], "windows": {}, "mid_windows": []}
    triggered = []
    any_trigger = False
    for wname, a, b in [("last500_5501_6000", 5501, 6000), ("last1000_5001_6000", 5001, 6000),
                        ("reference_last500_4501_5000", 4501, 5000)]:
        om = metrics_window(orig, a, b); nm = metrics_window(new, a, b)
        d, cond, ok = evaluate_conditions(om, nm)
        out["windows"][wname] = {"window": [a, b], "original": om, "new": nm, "delta": d, "conditions": cond, "satisfies_any": bool(ok)}
        if wname.startswith("last"):
            any_trigger = any_trigger or ok
            for k, v in cond.items():
                if v: triggered.append(f"{wname}:{k}")
    # condition F: 1001-6000 non-overlapping 500 windows
    wins = [(a, a + 499) for a in range(1001, 6001, 500)]
    qual = []
    for a, b in wins:
        om = metrics_window(orig, a, b); nm = metrics_window(new, a, b)
        d, cond, ok = evaluate_conditions(om, nm)
        rec = {"window": [a, b], "label": f"{a}-{b}", "original": om, "new": nm, "delta": d,
               "conditions": cond, "satisfies_any": bool(ok)}
        out["mid_windows"].append(rec)
        qual.append(bool(ok))
    adjacent_pairs = []
    for i in range(len(qual) - 1):
        if qual[i] and qual[i + 1]:
            adjacent_pairs.append([out["mid_windows"][i]["label"], out["mid_windows"][i + 1]["label"]])
    condF = len(adjacent_pairs) >= 1  # at least two adjacent windows => a pair of 2 adjacent
    if condF:
        triggered.append("F_mid_learning_potential:" + ";".join("+".join(p) for p in adjacent_pairs))
    out["condition_F"] = {"satisfied": bool(condF),
                          "rule": "at least two adjacent qualifying 500-ep windows in 1001-6000, each satisfying any A-E vs Original PPO same window",
                          "qualifying_windows": [out["mid_windows"][i]["label"] for i, q in enumerate(qual) if q],
                          "adjacent_qualifying_pairs": adjacent_pairs}
    out["qualifies"] = bool(any_trigger or condF)
    out["triggered_conditions"] = triggered
    out["triggered_last_windows"] = any_trigger
    out["triggered_condition_F"] = condF
    return out


def fmt(x, n=4, dash="—"):
    return f"{x:.{n}f}" if isinstance(x, (int, float)) else dash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["ppo_lr5_decay", "ppo_lr5_fixed"], required=True)
    args = ap.parse_args()
    tid = args.task
    t = pc.task_by_id(tid); rd = Path(t["run_dir"])
    if not ((rd / "DONE").exists() and pc.count_lines(rd / "history.jsonl") == 6000):
        raise SystemExit(f"{tid} training not complete 6000")
    orig = load_hist(ORIG_HIST, 6000)
    new = load_hist(rd / "history.jsonl", 6000)
    res = decision_for(tid, orig, new)
    res["generated_at"] = pc.now_bjt()
    res["original_history"] = str(ORIG_HIST)
    res["new_history"] = str(rd / "history.jsonl")
    res["rules"] = pc.CONFIG["evaluation"]["lr5_decision"]["conditions"]
    res["selection_bias_note"] = ("These pre-registered rules are a resource-saving filter for closed-loop evaluation, not a statistical superiority test; "
                                  "all training results including non-triggered groups are fully retained and reported.")
    out_p = pc.DATA / f"{tid}_lr5_decision.json"
    pc.write_json_atomic(out_p, res)
    rows = []
    for wkey, w in res["windows"].items():
        for side in ("original", "new"):
            m = w[side]
            rows.append({"task_key": tid, "window": wkey, "side": side, "start": w["window"][0], "end": w["window"][1],
                         **m})
    for w in res["mid_windows"]:
        for side in ("original", "new"):
            m = w[side]
            rows.append({"task_key": tid, "window": w["label"], "side": side, "start": w["window"][0], "end": w["window"][1], **m})
    pc.write_csv(pc.DATA / f"{tid}_lr5_decision_windows.csv", rows)
    name_md = "LR5_DECAY_EVALUATION_DECISION.md" if tid == "ppo_lr5_decay" else "LR5_FIXED_EVALUATION_DECISION.md"
    report_path = pc.ROOT / name_md
    L = [f"# {t['name']} — Closed-loop Evaluation Decision Report", "",
         f"- Generated (Beijing): {pc.now_bjt()}",
         f"- Task: `{t['task_name']}`; full 6000-episode training completed and integrity checked (continuous rows 1..6000).",
         f"- Original PPO reference: `{ORIG_HIST}` first 6000 (" +
         "Episode 4501–5000 Reward 0.671659/SR 55.80%/L 123.877 ms; Episode 5501–6000 Reward 0.672952/SR 52.60%/L 122.500 ms).",
         f"- **Decision: qualifies = {res['qualifies']}** → C1: **{'YES' if res['qualifies'] else 'NO'}**, Val-Seen: **{'YES' if res['qualifies'] else 'NO'}**.",
         f"- Triggered conditions: {res['triggered_conditions'] or 'none'}", "",
         "## Last-500 / Last-1000 window comparison (Original PPO vs new)", "",
         "| Window | Metric | Original | New | Delta | Relative |", "|---|---|---:|---:|---:|---:|"]
    for wkey in ("last500_5501_6000", "last1000_5001_6000", "reference_last500_4501_5000"):
        w = res["windows"][wkey]; o = w["original"]; n = w["new"]; d = w["delta"]
        vals = [("AvgReward", o["avg_reward"], n["avg_reward"], d["reward_delta"], (d["reward_delta"] / o["avg_reward"] * 100 if o["avg_reward"] else None), 4),
                ("SR (%)", o["sr_pct"], n["sr_pct"], d["sr_delta_pp"], (d["sr_delta_pp"] / o["sr_pct"] * 100 if o["sr_pct"] else None), 2),
                ("L_success (ms)", o["success_latency_ms"], n["success_latency_ms"], d["latency_delta_ms"], (d["latency_delta_ms"] / o["success_latency_ms"] * 100 if o["success_latency_ms"] else None), 2),
                ("C_success (ms)", o["success_cum_ms"], n["success_cum_ms"], d["cum_delta_ms"], (d["cum_delta_ms"] / o["success_cum_ms"] * 100 if o["success_cum_ms"] else None), 2),
                ("SLE_train (aux)", o["sle_train"], n["sle_train"], d["sle_train_delta"], (d["sle_train_delta"] / o["sle_train"] * 100 if o["sle_train"] else None), 4)]
        for lab, ov, nv, dv, rv, nd in vals:
            L.append(f"| {wkey} | {lab} | {fmt(ov, nd)} | {fmt(nv, nd)} | {fmt(dv, nd)} | {fmt(rv, 2)}% |")
        L.append(f"| {wkey} | Conditions A–E | — | — | — | " + ", ".join(f"{k}={w['conditions'][k]}" for k in ("A_reward", "B_sr", "C_latency", "D_joint_sle_train", "E_both_sync")) + " |")
    L += ["", "## Condition F mid-learning windows (1001–6000, non-overlapping 500-ep)", "",
          "| Window | New Reward | Orig Reward | ΔReward | ΔSR pp | ΔL ms | ΔSLE_train | A | B | C | D | E | Qualifies |",
          "|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|"]
    for w in res["mid_windows"]:
        o = w["original"]; n = w["new"]; d = w["delta"]; c = w["conditions"]
        L.append(f"| {w['label']} | {fmt(n['avg_reward'])} | {fmt(o['avg_reward'])} | {fmt(d['reward_delta'])} | {fmt(d['sr_delta_pp'],2)} | {fmt(d['latency_delta_ms'],2)} | {fmt(d['sle_train_delta'])} | {c['A_reward']} | {c['B_sr']} | {c['C_latency']} | {c['D_joint_sle_train']} | {c['E_both_sync']} | {w['satisfies_any']} |")
    L += ["", f"- Condition F: satisfied={res['condition_F']['satisfied']}; qualifying windows={res['condition_F']['qualifying_windows']}; adjacent pairs={res['condition_F']['adjacent_qualifying_pairs']}", "",
          "## Rules used (pre-registered)", "",
          "- A reward: ΔAvgReward ≥ +0.005, ΔSR ≥ -2.0 pp, ΔL_succ ≤ +3.0 ms.",
          "- B SR: ΔSR ≥ +2.0 pp, ΔAvgReward ≥ -0.010, ΔL_succ ≤ +5.0 ms.",
          "- C latency: ΔL_succ ≤ -5.0 ms, ΔSR ≥ -1.0 pp, ΔAvgReward ≥ -0.005.",
          "- D joint: ΔSLE_train ≥ +0.005 (auxiliary training proxy only), ΔAvgReward ≥ -0.010, ΔSR ≥ -2.0 pp.",
          "- E both-sync: SR > Original, L_succ < Original, AvgReward ≥ Original.",
          "- F mid-learning: at least two adjacent non-overlapping 500-ep windows in 1001–6000 each satisfy any A–E vs Original same window; no single isolated peak.",
          "", "## Final judgement & basis", "",
          ("满足触发条件，按规则进入 Dev-300 C1 筛选与 Val-Seen 完整闭环测试。" if res["qualifies"] else "未满足任何触发条件，按规则不进入 C1 / Val-Seen；完整保留训练日志、checkpoint 与分析结果，不作隐藏或删除。"),
          res["selection_bias_note"], ""]
    pc.write_text_atomic(report_path, "\n".join(L))
    res["report_path"] = str(report_path)
    pc.write_json_atomic(out_p, res)
    print(json.dumps({"task_key": tid, "qualifies": res["qualifies"], "triggered": res["triggered_conditions"],
                      "report": str(report_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
