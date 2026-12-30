#!/usr/bin/env python3
"""Per-route training exports and stage summaries for K12-Joint-B (basic stats only)."""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_export as je

ROUTE_A = ["sac", "ddqn", "dqn"]; ROUTE_B = ["ppo", "ddpg", "td3"]

def run_dir(aid): return Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"])
def exporting(aid):
    rows = je.load_rows(run_dir(aid))
    td = jc.TRAINING / aid; td.mkdir(parents=True, exist_ok=True)
    p = je.write_history_csv_gz(rows, td / "history.csv.gz")
    eps, curves = je.rolling_series(rows, windows=(100, 150, 200))
    out_rows = []
    for i, ep in enumerate(eps):
        rr = {"episode": ep}
        for W in (100, 150, 200):
            c = curves[W]
            for k in ("reward", "sr", "lat", "sle", "power", "bandwidth_hz", "power_sat95", "bandwidth_sat95", "joint_sat95"):
                rr[f"{k}_m{W}"] = c[k][i]
        out_rows.append(rr)
    if out_rows:
        jc.write_csv(td / "rolling_windows.csv", out_rows, fieldnames=list(out_rows[0].keys()))
        jc.write_csv(td / "rolling_windows.csv.gz", out_rows, fieldnames=list(out_rows[0].keys()), gzip_out=True)
    ec = run_dir(aid) / "effective_config.json"
    if ec.exists():
        shutil.copyfile(ec, jc.TRAINING / f"effective_config_{aid}.json")
    ro = run_dir(aid) / "resume_origin.json"
    if ro.exists(): shutil.copyfile(ro, jc.TRAINING / f"resume_origin_{aid}.json")
    return {"algorithm": aid, "rows": len(rows), "csv": str(p), "effective_config": ec.exists(), "resume_origin": ro.exists()}

def stage(route, ms):
    ms = int(ms)
    algos = ROUTE_A if route == "A" else ROUTE_B
    counts = {a: len(je.load_rows(run_dir(a))) for a in algos}
    if not all(counts[a] >= ms for a in algos):
        return {"ok": False, "reason": f"not all {route} algorithms >= {ms}", "counts": counts}
    stage_dir = jc.STAGES / f"Route{route}_ep{ms}"; stage_dir.mkdir(parents=True, exist_ok=True)
    metrics = []; exps = {}
    for aid in algos:
        exps[aid] = exporting(aid); rows = je.load_rows(run_dir(aid))
        m = je.summarize_window(rows, ms - 499, ms)
        metrics.append({"route": route, "algorithm_id": aid, "Algorithm": jc.ALGO_LABEL[aid],
                        "stage_episode": ms, "window": f"{ms-499}-{ms}", "n": m.get("n"),
                        "Reward_mean": m.get("reward_mean"), "Reward_std": m.get("reward_std"), "SR": m.get("sr"), "SR_pct": m.get("sr_pct"),
                        "L_success_ms": m.get("L_success_ms"), "SLE_train": m.get("training_sle"),
                        "MeanPower_W": m.get("mean_power_w"), "MeanBandwidth_MHz": m.get("mean_bandwidth_mhz"),
                        "PowerSat95": m.get("power_sat95"), "BandwidthSat95": m.get("bandwidth_sat95"), "JointSat95": m.get("joint_sat95"),
                        "MaxNodeShare": m.get("mean_max_node_share"), "ActionEntropy": m.get("mean_action_entropy"),
                        "last_learning_rate": rows[-1].get("learning_rate") if rows else None,
                        "last_lr_actor": rows[-1].get("lr_actor") if rows else None,
                        "last_lr_critic": rows[-1].get("lr_critic") if rows else None,
                        "last_lr_alpha": rows[-1].get("lr_alpha") if rows else None,
                        "last_epsilon": rows[-1].get("epsilon") if rows else None,
                        "last_sac_alpha": rows[-1].get("sac_alpha") if rows else None})
    jc.write_csv(stage_dir / "stage_metrics.csv", metrics, fieldnames=list(metrics[0].keys()))
    jc.write_csv(jc.DATA / f"Route{route}_ep{ms}_metrics.csv", metrics, fieldnames=list(metrics[0].keys()))
    def fm(x, d=4): return "—" if x is None else f"{float(x):.{d}f}"
    def pm(x): return "—" if x is None else f"{float(x)*100:.2f}%"
    L = [f"# K12-Joint-B Route {route} Stage Report — Episode {ms}", "", f"- Generated: {jc.now_bjt()} (Beijing)",
         f"- Route {'A (restored original hyperparameters, fresh Ep0->4000)' if route=='A' else 'B (full-state continuation Ep4000->6000)'}; all algorithms in this route completed at least {ms} episodes.",
         "- Metrics window Ep%d–%d (500 raw episodes); basic training/resource statistics only (no closed-loop tests, no full counterfactual/deterministic diagnostic)." % (ms-499, ms), "",
         "| Algorithm | n | Reward mean | Reward std | SR% | L_success(ms) | SLE_train | MeanP(W) | MeanBw(MHz) | PowerSat95 | BandwidthSat95 | JointSat95 | MaxNodeShare | ActionEntropy | last LR |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in metrics:
        L.append(f"| {m['Algorithm']} | {m['n']} | {fm(m['Reward_mean'])} | {fm(m['Reward_std'])} | {fm(m['SR_pct'],2)} | {fm(m['L_success_ms'],2)} | {fm(m['SLE_train'])} | {fm(m['MeanPower_W'])} | {fm(m['MeanBandwidth_MHz'],3)} | {pm(m['PowerSat95'])} | {pm(m['BandwidthSat95'])} | {pm(m['JointSat95'])} | {fm(m['MaxNodeShare'],3)} | {fm(m['ActionEntropy'],3)} | {m['last_learning_rate']} |")
    jc.write_text_atomic(stage_dir / "STAGE_REPORT.md", "\n".join(L) + "\n")
    jc.write_text_atomic(jc.REPORTS / f"Route{route}_EP{ms}_STAGE_REPORT.md", "\n".join(L) + "\n")
    jc.write_json_atomic(stage_dir / "STAGE_DONE.json", {"time": jc.now_bjt(), "route": route, "stage_episode": ms, "metrics": metrics, "exports": exps})
    return {"ok": True, "route": route, "stage_episode": ms, "stage_dir": str(stage_dir), "metrics": len(metrics)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--algorithm", default=""); ap.add_argument("--route", choices=["A", "B", ""], default=""); ap.add_argument("--episode", type=int, default=0); ap.add_argument("--final", action="store_true")
    args = ap.parse_args(); jc.ensure_dirs()
    if args.algorithm: print(json.dumps(exporting(args.algorithm), ensure_ascii=False))
    elif args.route and args.episode: print(json.dumps(stage(args.route, args.episode), ensure_ascii=False))
    elif args.final:
        out = {a: exporting(a) for a in jc.ALGO_IDS}; print(json.dumps({"ok": True, "exports": out}, ensure_ascii=False))
    return 0
if __name__ == "__main__":
    sys.exit(main())
