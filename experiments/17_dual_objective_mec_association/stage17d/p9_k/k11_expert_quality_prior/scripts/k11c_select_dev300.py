#!/usr/bin/env python3
"""K11-C: offline re-ranking of existing K10-A Dev-300 journals (45 checkpoints)
with fixed criteria C1-C4, deterministic tie rules, LCSR sensitivity, and
Val-Seen reuse/new classification. Does not retrain or modify K10-A data."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k11_common as kc
from k11_metrics import (compute_metrics, lcsr_curve, audit_journal, read_journal, sha256_file)

ROOT = kc.K11_ROOT
K10A = kc.K10A_DIR
DATA = ROOT / "data"
K11C_DATA = ROOT / "k11c_checkpoint_reselection/data"
DATA.mkdir(parents=True, exist_ok=True)
K11C_DATA.mkdir(parents=True, exist_ok=True)
ALGOS5 = ["dqn", "ddpg", "td3", "sac", "ppo"]
ALGO_ORDER = {a: i for i, a in enumerate(ALGOS5)}
EPS = [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]


def fnum(x):
    return float(x) if x is not None else float("inf")


def tie_global(e):
    # used as final tie-breaker after metric-specific keys
    return (int(e["episode"]), ALGO_ORDER[e["algo"]])


def select_C1(entries):
    return sorted(entries, key=lambda e: (-float(e["dev300_avg_reward"]), -float(e["dev300_sr"]),
                                          fnum(e["dev300_success_avg_single_step_latency_ms"]),
                                          -float(e["dev300_lcsr_120"] or 0.0), tie_global(e)))[0]


def select_C2(entries):
    return sorted(entries, key=lambda e: (-float(e["dev300_sr"]),
                                          fnum(e["dev300_success_avg_single_step_latency_ms"]),
                                          -float(e["dev300_avg_reward"]), -float(e["dev300_lcsr_120"] or 0.0),
                                          tie_global(e)))[0]


def select_C3(entries, tau=120):
    return sorted(entries, key=lambda e: (-float(e[f"dev300_lcsr_{tau}"]),
                                          -float(e["dev300_sr"]), -float(e["dev300_avg_reward"]),
                                          fnum(e["dev300_success_avg_single_step_latency_ms"]),
                                          tie_global(e)))[0]


def select_C4(entries, sr_thr=0.50):
    feas = [e for e in entries if float(e["dev300_sr"]) >= sr_thr - 1e-15]
    if not feas:
        return None, None
    best = sorted(feas, key=lambda e: (fnum(e["dev300_success_avg_single_step_latency_ms"]),
                                       -float(e["dev300_sr"]), -float(e["dev300_avg_reward"]),
                                       tie_global(e)))[0]
    return best, feas


def main():
    tasks, mpath, msha = kc.load_tasks("dev300")
    entries = []
    audits = {}
    curves_rows = []
    for algo in ALGOS5:
        for ep in EPS:
            jp = K10A / "dev300" / algo / f"ep{ep}" / "journal.jsonl"
            cp = K10A / "dev300" / algo / f"ep{ep}" / "complete.json"
            if not jp.exists():
                raise SystemExit(f"missing K10-A Dev-300 journal {jp}")
            rows = read_journal(jp)
            done = (K10A / "dev300" / algo / f"ep{ep}" / "DONE").exists()
            complete = json.loads(cp.read_text()) if cp.exists() else {}
            ck_sha = rows[0].get("checkpoint_sha256") if rows else None
            aud = audit_journal(rows, tasks, "dev300", expect_checkpoint_episode=ep,
                                expect_checkpoint_sha256=ck_sha)
            if len(rows) != 300 or not done:
                aud["audit_pass"] = False
                aud["errors"].append(f"incomplete: DONE={done} rows={len(rows)}")
            m = aud["metrics"]
            ck_path = Path(complete.get("checkpoint_path", "")) if complete.get("checkpoint_path") else None
            if ck_path is None or not Path(ck_path).exists():
                # locate documented K10-A checkpoint root
                kcfg = json.loads((K10A / "configs/k10a_dev300_val_seen_config.json").read_text())
                ck_path = Path(kcfg["checkpoint_root"]) / f"D_{algo}/stage_{ep}.pt"
            ck_sha_actual = sha256_file(ck_path) if ck_path.exists() else None
            e = {
                "algo": algo, "algorithm": algo, "episode": ep,
                "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha_actual,
                "dev300_audit_pass": aud["audit_pass"], "dev300_n": len(rows),
                "dev300_avg_reward": m["avg_reward"], "dev300_sr": m["sr"],
                "dev300_success_avg_single_step_latency_ms": m["success_avg_single_step_latency_ms"],
                "dev300_success_avg_cumulative_latency_ms": m["success_avg_cumulative_latency_ms"],
                "dev300_success_avg_cumulative_latency_s": m["success_avg_cumulative_latency_s"],
                "dev300_lcsr_100": m["lcsr_100"], "dev300_lcsr_120": m["lcsr_120"],
                "dev300_lcsr_150": m["lcsr_150"], "dev300_lcsr_200": m["lcsr_200"],
                "dev300_n_success": m["n_success"], "dev300_n_failure": m["n_failure"],
                "dev300_n_zero_service": m["n_zero_service"],
                "dev300_max_reward_error": aud["max_reward_error"],
                "dev300_max_history_error": max(aud["max_history_before_error"], aud["max_history_after_error"]),
            }
            if ck_sha and ck_sha_actual and ck_sha != ck_sha_actual:
                aud["audit_pass"] = False
                aud["errors"].append("checkpoint sha mismatch between journal and file")
                e["dev300_audit_pass"] = False
            entries.append(e)
            audits[f"{algo}:{ep}"] = {"path": str(jp), "sha256": sha256_file(jp),
                                      "audit_pass": aud["audit_pass"], "n_errors": aud["n_errors"],
                                      "errors": aud["errors"][:5],
                                      "max_reward_error": aud["max_reward_error"],
                                      "max_history_before_error": aud["max_history_before_error"],
                                      "max_history_after_error": aud["max_history_after_error"]}
            taus, vals = lcsr_curve(rows, 0, 400, 1)
            for t, v in zip(taus, vals):
                curves_rows.append({"split": "dev300", "source": "K10-A Dev-300", "strategy": algo,
                                    "algorithm": algo, "checkpoint_episode": ep, "tau_ms": t, "lcsr": v})
    if len(entries) != 45:
        raise SystemExit(f"expected 45 checkpoints, got {len(entries)}")
    if not all(e["dev300_audit_pass"] for e in entries):
        bad = [f"{e['algo']}:{e['episode']}" for e in entries if not e["dev300_audit_pass"]]
        raise SystemExit(f"Dev-300 audit failures: {bad}")

    # Selections
    c1 = select_C1(entries)
    c2 = select_C2(entries)
    c3 = select_C3(entries, 120)
    c4, feas4 = select_C4(entries, 0.50)
    c4_feasible = c4 is not None
    c4_fallback = None if c4_feasible else select_C2(entries)
    sel = {"C1": c1, "C2": c2, "C3": c3, "C4": c4}
    # sensitivity: best checkpoint under tau 100/150/200
    sens = {f"C3_tau{tau}": select_C3(entries, tau) for tau in (100, 150, 200)}
    # Mark selections
    for e in entries:
        e["selected_C1"] = (e is c1)
        e["selected_C2"] = (e is c2)
        e["selected_C3"] = (e is c3)
        e["selected_C4"] = (c4 is not None and e is c4)
        e["any_selected"] = any([e["selected_C1"], e["selected_C2"], e["selected_C3"], e["selected_C4"]])
    # unique selected checkpoints
    uniq = {}
    for crit, e in sel.items():
        if e is None:
            continue
        key = (e["algo"], int(e["episode"]))
        if key not in uniq:
            uniq[key] = {"algorithm": e["algo"], "algo": e["algo"], "episode": int(e["episode"]),
                         "checkpoint_path": e["checkpoint_path"], "checkpoint_sha256": e["checkpoint_sha256"],
                         "selected_by": [], "dev300_metrics": {kk: e[kk] for kk in e if kk.startswith("dev300_")}}
        uniq[key]["selected_by"].append(crit)
    # existing K10-A Val-Seen results (formal + supplement) for exact reuse check
    k10cfg = json.loads((K10A / "configs/k10a_dev300_val_seen_config.json").read_text())
    reuse_index = {}
    for algo in ALGOS5:
        mp = K10A / "val_seen" / algo / "metrics.json"
        if mp.exists():
            mm = json.loads(mp.read_text())
            ep = int(mm["checkpoint_episode"])
            reuse_index[(algo, ep)] = {
                "kind": "k10a_formal_val_seen", "metrics_path": str(mp),
                "journal_path": str(K10A / "val_seen" / algo / "journal.jsonl"),
                "checkpoint_episode": ep, "checkpoint_sha256": mm.get("checkpoint_sha256"),
                "n": mm.get("n"), "metrics": {k: mm.get(k) for k in
                    ("avg_reward", "sr", "success_avg_single_step_latency_ms",
                     "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s")},
                "complete_file": str(K10A / "val_seen" / algo / "complete.json"),
                "done": (K10A / "val_seen" / algo / "DONE").exists(),
            }
        sp = K10A / "val_seen_ep5000" / algo / "metrics.json"
        if sp.exists():
            mm = json.loads(sp.read_text())
            ep = int(mm["checkpoint_episode"])
            if (algo, ep) not in reuse_index:
                reuse_index[(algo, ep)] = {
                    "kind": "k10a_ep5000_supplement", "metrics_path": str(sp),
                    "journal_path": str(K10A / "val_seen_ep5000" / algo / "journal.jsonl"),
                    "checkpoint_episode": ep, "checkpoint_sha256": mm.get("checkpoint_sha256"),
                    "n": mm.get("n"), "metrics": {k: mm.get(k) for k in
                        ("avg_reward", "sr", "success_avg_single_step_latency_ms",
                         "success_avg_cumulative_latency_ms", "success_avg_cumulative_latency_s")},
                    "complete_file": None, "done": (K10A / "val_seen_ep5000" / algo / "DONE").exists(),
                }
    # Verify existing reuse journals are complete/auditable and match SHA (light audit)
    vs_tasks, vs_mpath, vs_msha = kc.load_tasks("val_seen")
    for key, info in list(uniq.items()):
        algo, ep = key
        if (algo, ep) in reuse_index:
            ri = reuse_index[(algo, ep)]
            jp = Path(ri["journal_path"])
            rows = read_journal(jp)
            aud = audit_journal(rows, vs_tasks, "val_seen", expect_checkpoint_episode=ep,
                                expect_checkpoint_sha256=ri["checkpoint_sha256"])
            reuse_ok = bool(ri["done"] and len(rows) == 2498 and aud["audit_pass"] and
                            ri.get("n") == 2498 and
                            (ri.get("checkpoint_sha256") is None or ri["checkpoint_sha256"] == info["checkpoint_sha256"]))
            info["val_seen"] = {
                "action": "REUSE_EXISTING_K10A" if reuse_ok else "NEW_CONTINUOUS_2498",
                "reuse_kind": ri["kind"] if reuse_ok else None,
                "reuse_source_journal": ri["journal_path"] if reuse_ok else None,
                "reuse_metrics": ri["metrics"] if reuse_ok else None,
                "reuse_journal_audit_pass": aud["audit_pass"],
                "reuse_checkpoint_sha_match": ri.get("checkpoint_sha256") == info["checkpoint_sha256"],
                "historical_reused": bool(reuse_ok),
                "new_run_required": not reuse_ok,
            }
        else:
            info["val_seen"] = {
                "action": "NEW_CONTINUOUS_2498", "reuse_kind": None,
                "historical_reused": False, "new_run_required": True,
                "reason": "no exact-protocol K10-A Val-Seen result for this (algorithm, episode)",
            }
    # summarize selection table
    sel_summary = []
    for crit in ["C1", "C2", "C3", "C4"]:
        e = sel[crit]
        if e is None:
            fallback = c4_fallback
            sel_summary.append({
                "criterion": crit, "criterion_name": "min_success_latency_subject_sr_ge_0.50",
                "feasible": False, "selected_algorithm": None, "selected_episode": None,
                "selected_checkpoint": None, "selected_by": [],
                "fallback_max_sr_algorithm": fallback["algo"], "fallback_max_sr_episode": fallback["episode"],
                "fallback_max_sr": fallback["dev300_sr"],
                "metrics": {k: fallback[k] for k in fallback if k.startswith("dev300_")},
            })
        else:
            sel_summary.append({
                "criterion": crit,
                "criterion_name": {"C1": "max_k10a_dev300_reward", "C2": "max_dev300_sr",
                                   "C3": "max_dev300_lcsr_120", "C4": "min_success_latency_sr_ge_0.50"}[
                    crit],
                "feasible": True, "selected_algorithm": e["algo"], "selected_episode": e["episode"],
                "selected_checkpoint": e["checkpoint_path"],
                "selected_by": uniq[(e["algo"], e["episode"])]["selected_by"],
                "metrics": {k: e[k] for k in e if k.startswith("dev300_")},
            })
    # write CSV all 45
    cols = ["algo", "algorithm", "episode", "checkpoint_path", "checkpoint_sha256", "dev300_n",
            "dev300_audit_pass", "dev300_avg_reward", "dev300_sr",
            "dev300_success_avg_single_step_latency_ms",
            "dev300_success_avg_cumulative_latency_ms", "dev300_success_avg_cumulative_latency_s",
            "dev300_lcsr_100", "dev300_lcsr_120", "dev300_lcsr_150", "dev300_lcsr_200",
            "dev300_n_success", "dev300_n_failure", "dev300_n_zero_service",
            "dev300_max_reward_error", "dev300_max_history_error",
            "selected_C1", "selected_C2", "selected_C3", "selected_C4", "any_selected"]
    out_csv = ROOT / "K11_CHECKPOINT_SELECTION.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(entries)
    # K11C-specific copy of all45 metrics
    with open(K11C_DATA / "k11c_k10a_dev300_all45_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(entries)
    # LCSR dev300 curves CSV
    with open(K11C_DATA / "k11c_lcsr_curves_dev300_k10a45.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "source", "strategy", "algorithm", "checkpoint_episode", "tau_ms", "lcsr"])
        w.writeheader(); w.writerows(curves_rows)
    result = {
        "experiment": "K11-C", "generated_at": kc.now_bjt(),
        "source": "existing K10-A Dev-300 results (45 checkpoints = 5 algos x 9 episodes x 300 tasks); no retraining",
        "dev300_manifest": str(kc.DEV300_MANIFEST), "dev300_manifest_sha256": msha,
        "tie_rule": "metric-specific deterministic keys then (higher SR, lower successful avg single-step latency ms, higher LCSR120, lower episode, fixed algo order dqn<ddpg<td3<sac<ppo)",
        "all_45_audit_pass": all(e["dev300_audit_pass"] for e in entries),
        "n_checkpoints": len(entries), "n_dev300_tasks_each": 300,
        "selections": sel_summary,
        "sensitivity_C3_by_tau": {kk: {"algorithm": v["algo"], "episode": v["episode"],
                                       "dev300_lcsr": v[f"dev300_lcsr_{kk.split('tau')[1]}"],
                                       "dev300_sr": v["dev300_sr"], "dev300_avg_reward": v["dev300_avg_reward"],
                                       "dev300_success_avg_single_step_latency_ms": v["dev300_success_avg_single_step_latency_ms"]}
                                  for kk, v in sens.items()},
        "unique_selected_checkpoints": list(uniq.values()),
        "n_unique_selected": len(uniq),
        "n_new_val_seen_runs_required": sum(1 for v in uniq.values() if v["val_seen"]["new_run_required"]),
        "n_reused_val_seen": sum(1 for v in uniq.values() if v["val_seen"]["historical_reused"]),
        "audits": audits,
        "curves_csv": str(K11C_DATA / "k11c_lcsr_curves_dev300_k10a45.csv"),
        "selection_csv": str(out_csv),
        "reuse_index": {f"{k[0]}:{k[1]}": v for k, v in reuse_index.items()},
    }
    (K11C_DATA / "k11c_dev300_reselection.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    # also write to K11 root data json
    (DATA / "k11c_dev300_reselection.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({"audit_pass": result["all_45_audit_pass"], "selections": [
        {"criterion": s["criterion"], "algo": s["selected_algorithm"], "episode": s["selected_episode"],
         "reward": s["metrics"].get("dev300_avg_reward"), "sr": s["metrics"].get("dev300_sr"),
         "lat": s["metrics"].get("dev300_success_avg_single_step_latency_ms"),
         "lcsr120": s["metrics"].get("dev300_lcsr_120")} for s in sel_summary],
        "unique": list(uniq.keys()),
        "new_needed": [(k, v["val_seen"]["action"]) for k, v in uniq.items()],
        "sensitivity": {k: (v["algorithm"], v["episode"]) for k, v in result["sensitivity_C3_by_tau"].items()},
    }, indent=1, default=str))


if __name__ == "__main__":
    main()
