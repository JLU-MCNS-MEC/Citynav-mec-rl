#!/usr/bin/env python3
"""Export K11-A PPO improvement training logs/curves/windows (and baseline reuse)."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic

RUN_DIRS = {v: ic.SERVER_ROOT / "runs" / v for v in ("A", "B", "C")}
BASE_HIST = Path("/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/history.jsonl")
BASE_UP = Path("/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/ppo_updates.jsonl")
LABEL = {"BASE": "Original PPO", "A": "K11-A-PPO-A", "B": "K11-A-PPO-B", "C": "K11-A-PPO-C"}
DIAG_COLS = [
    "same_expert_min_latency_hit_rate", "same_expert_latency_regret", "dominance_violation_rate",
    "instantaneous_dominance_violation_rate", "dominated_probability_mass", "valid_pair_count",
    "physical_ranking_loss", "weighted_physical_loss", "auxiliary_gradient_norm", "policy_gradient_norm",
    "prior_policy_entropy", "fused_policy_entropy", "residual_logit_mean", "residual_logit_std",
    "residual_logit_norm", "centered_residual_logit_norm", "prior_logit_range",
    "ppo_raga_action_agreement_rate", "ppo_raga_expert_agreement_rate", "prior_correction_rate",
    "correction_latency_diff_ms_mean", "correction_quality_diff_mean", "kl_fused_prior", "kl_prior_fused",
    "success_explained_variance", "latency_explained_variance", "combined_explained_variance",
    "critic_explained_variance", "success_value_loss", "latency_value_loss", "combined_value_loss",
    "success_advantage_mean", "success_advantage_std", "latency_advantage_mean", "latency_advantage_std",
    "combined_advantage_mean", "combined_advantage_std", "success_return_mae", "latency_return_mae",
    "combined_return_mae", "reward_decomposition_error", "gae_identity_error", "V_S_mean", "V_L_mean",
    "V_total_mean", "actor_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction", "gradient_norm",
]


def read_rows(path, max_ep=6000):
    rows = []
    if not Path(path).exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if int(r.get("episode", 0)) <= max_ep:
                rows.append(r)
    rows.sort(key=lambda r: int(r.get("episode", 0)))
    return rows


def fnum(x, default=None):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def window_metrics(rows, n_last=None):
    if not rows:
        return None
    sub = rows[-n_last:] if n_last else rows
    n = len(sub)
    S = [1.0 if r.get("success") else 0.0 for r in sub]
    R = np.asarray([fnum(r.get("actual_episode_reward"), 0.0) for r in sub], float)
    Lsucc = [fnum(r.get("avg_single_step_latency_ms")) for r, s in zip(sub, S) if s > 0.5]
    Lsucc = [x for x in Lsucc if x is not None]
    Csucc = [fnum(r.get("cumulative_e2e_ms")) for r, s in zip(sub, S) if s > 0.5]
    Csucc = [x for x in Csucc if x is not None]
    lcsr = sum(1.0 for r, s in zip(sub, S) if s > 0.5 and fnum(r.get("avg_single_step_latency_ms")) is not None and fnum(r.get("avg_single_step_latency_ms")) <= 120.0) / n
    swse = sum((float(r.get("actual_episode_reward", 0.0)) if s > 0.5 else 0.0) for r, s in zip(sub, S)) / n
    out = {
        "n": n, "n_success": int(sum(S)), "n_failure": int(n - sum(S)),
        "sr": float(sum(S) / n), "sr_pct": float(100.0 * sum(S) / n),
        "avg_reward": float(np.mean(R)), "reward_std": float(np.std(R)),
        "success_single_step_latency_ms": (float(np.mean(Lsucc)) if Lsucc else None),
        "success_cumulative_latency_ms": (float(np.mean(Csucc)) if Csucc else None),
        "sle_swse": float(swse), "sle_swse_x100": float(100.0 * swse), "lcsr_120": float(lcsr),
        "mean_decision_steps": float(np.mean([fnum(r.get("navigation_steps"), 0.0) for r in sub])),
        "mean_energy_j": float(np.mean([fnum(r.get("episode_energy_j", r.get("energy_j")), 0.0) for r in sub])),
        "last_episode": int(sub[-1].get("episode", 0)),
        "last_global_step": int(sub[-1].get("global_step", 0)),
        "last_update_count": int(sub[-1].get("updates", sub[-1].get("update_count", 0)) or 0),
    }
    for k in DIAG_COLS:
        vals = [fnum(r.get(k)) for r in sub]
        vals = [v for v in vals if v is not None]
        if vals:
            out[k + "_mean"] = float(np.mean(vals))
            out[k + "_last"] = float(vals[-1])
    return out


def rolling_curve(rows, window):
    out = []
    ep_map = {int(r["episode"]): r for r in rows}
    max_ep = max(ep_map) if ep_map else 0
    for e in range(1, max_ep + 1):
        w = [ep_map[i] for i in range(max(1, e - window + 1), e + 1) if i in ep_map]
        if not w:
            continue
        n = len(w)
        rew = [fnum(r.get("actual_episode_reward"), 0.0) for r in w]
        sr = [1.0 if r.get("success") else 0.0 for r in w]
        ls = [fnum(r.get("avg_single_step_latency_ms")) for r, s in zip(w, sr) if s > 0.5]
        ls = [x for x in ls if x is not None]
        cs = [fnum(r.get("cumulative_e2e_ms")) for r, s in zip(w, sr) if s > 0.5]
        cs = [x for x in cs if x is not None]
        rec = {"episode": e, "n_window": n,
               f"reward_m{window}": float(np.mean(rew)),
               f"reward_std_m{window}": float(np.std(rew)),
               f"sr_m{window}": float(np.mean(sr)),
               f"sr_pct_m{window}": float(100.0 * np.mean(sr)),
               f"success_single_step_latency_m{window}": (float(np.mean(ls)) if ls else None),
               f"success_cumulative_latency_m{window}": (float(np.mean(cs)) if cs else None)}
        for k in ("same_expert_min_latency_hit_rate", "same_expert_latency_regret", "dominance_violation_rate",
                  "physical_ranking_loss", "weighted_physical_loss", "auxiliary_gradient_norm", "policy_gradient_norm",
                  "prior_policy_entropy", "fused_policy_entropy", "residual_logit_norm", "centered_residual_logit_norm",
                  "ppo_raga_action_agreement_rate", "prior_correction_rate", "kl_fused_prior",
                  "success_explained_variance", "latency_explained_variance", "combined_explained_variance",
                  "critic_explained_variance", "success_value_loss", "latency_value_loss", "combined_value_loss",
                  "entropy", "critic_loss", "actor_loss", "approx_kl", "clip_fraction", "gradient_norm",
                  "V_S_mean", "V_L_mean", "V_total_mean"):
            vals = [fnum(r.get(k)) for r in w]
            vals = [x for x in vals if x is not None]
            if vals:
                rec[k + f"_m{window}"] = float(np.mean(vals))
        out.append(rec)
    return out


def export_group(v, rows, full):
    label = LABEL[v]
    hdir = RUN_DIRS[v]
    repo_dir = ic.ROOT / f"ppo_{v.lower()}"
    repo_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "variant": label, "variant_key": v, "source_history": str(hdir / "history.jsonl"),
        "n_episodes": len(rows), "first_episode": int(rows[0]["episode"]) if rows else None,
        "last_episode": int(rows[-1]["episode"]) if rows else None,
        "windows": {
            "first10": window_metrics(rows[:10]), "first50": window_metrics(rows[:50]),
            "first100": window_metrics(rows[:100]), "first500": window_metrics(rows[:500]),
            "last10": window_metrics(rows, 10), "last50": window_metrics(rows, 50),
            "last100": window_metrics(rows, 100), "last500": window_metrics(rows, 500),
            "last1000": window_metrics(rows, 1000), "all": window_metrics(rows),
        },
        "training_summary_server": json.loads((hdir / "training_summary.json").read_text()) if (hdir / "training_summary.json").exists() else None,
    }
    ic.write_json_atomic(repo_dir / ("training_summary.json" if full else "training_partial.json"), summary)
    if (hdir / "effective_config.json").exists():
        shutil.copy2(hdir / "effective_config.json", repo_dir / "effective_config.json")
    if (hdir / "training_state.json").exists():
        shutil.copy2(hdir / "training_state.json", repo_dir / "training_state.json")
    # checkpoint manifest
    ckrows = []
    if hdir.exists():
        for p in sorted(hdir.glob("stage_*.pt")):
            ckrows.append({"variant": label, "variant_key": v, "checkpoint": p.name,
                           "path": str(p), "bytes": p.stat().st_size, "sha256": ic.sha256_file(p),
                           "mtime": p.stat().st_mtime})
        for p in sorted((hdir / "checkpoints").glob("milestone_*.pt")) if (hdir / "checkpoints").exists() else []:
            ckrows.append({"variant": label, "variant_key": v, "checkpoint": "checkpoints/" + p.name,
                           "path": str(p), "bytes": p.stat().st_size, "sha256": ic.sha256_file(p),
                           "mtime": p.stat().st_mtime})
        lp = hdir / "last.pt"
        if lp.exists():
            ckrows.append({"variant": label, "variant_key": v, "checkpoint": "last.pt", "path": str(lp),
                           "bytes": lp.stat().st_size, "sha256": ic.sha256_file(lp), "mtime": lp.stat().st_mtime})
    if ckrows:
        ic.write_csv(repo_dir / "checkpoints_manifest.csv", ckrows)
    # compressed updates
    if full and v in ("A", "B", "C"):
        up = hdir / "ppo_updates.jsonl"
        if up.exists():
            with open(up, "rb") as fi, gzip.open(ic.ROOT / "data" / f"ppo_updates_{v.lower()}.jsonl.gz", "wb") as fo:
                fo.write(fi.read())
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["interim", "full"], default="full")
    args = ap.parse_args()
    rows_all = {"BASE": read_rows(BASE_HIST, 6000)}
    for v in ("A", "B", "C"):
        rows_all[v] = read_rows(RUN_DIRS[v] / "history.jsonl", 6000)
    if args.mode == "interim":
        m100_rows = []
        interim = {"generated_at": ic.now_bjt(), "groups": {}}
        for key in ("BASE", "A", "B", "C"):
            rows = rows_all[key]
            w = window_metrics(rows, 100)
            interim["groups"][key] = {"label": LABEL[key], "episodes": len(rows),
                                      "last_episode": (int(rows[-1]["episode"]) if rows else None),
                                      "m100": w, "last10": window_metrics(rows, 10)}
            for rec in rolling_curve(rows, 100):
                r2 = {"variant": LABEL[key], "variant_key": key, **rec}
                m100_rows.append(r2)
        ic.write_json_atomic(ic.ROOT / "data" / "training_interim_summary.json", interim)
        # column union
        fields = []
        for r in m100_rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        ic.write_csv(ic.ROOT / "data" / "training_interim_m100.csv", m100_rows, fieldnames=fields)
        # per group milestone export
        for v in ("A", "B", "C"):
            export_group(v, rows_all[v], full=False)
        # interim report
        L = ["# K11-A PPO 改进实验中期训练报告", "", f"- 生成时间：{ic.now_bjt()}",
             "- 数据来自服务器实时 history.jsonl；仅代表当前已完成 Episode，不是最终结果。", ""]
        for k in ("BASE", "A", "B", "C"):
            g = interim["groups"][k]; m = g["m100"] or {}
            L.append(f"- **{LABEL[k]}**: episodes={g['episodes']} (last={g['last_episode']}); M100 reward={m.get('avg_reward')}, SR={m.get('sr')}, L_succ={m.get('success_single_step_latency_ms')}, SLE={m.get('sle_swse')}, critic/aux diagnostics available={[x for x in ('physical_ranking_loss_mean','prior_raga_action_agreement_rate_mean','combined_explained_variance_mean') if x in m]}")
        try:
            ost = json.loads((ic.SERVER_ROOT / "ops" / "state.json").read_text())
            op_parts = []
            for k in ("A", "B", "C"):
                ts = (ost.get("train") or {}).get(k) or {}
                op_parts.append(f"{LABEL[k]}: status={ts.get('status')} ep={interim['groups'][k]['last_episode']} waiting_free_mib={ts.get('waiting_free_mib')} gpu={ts.get('gpu')}")
            L += ["", "调度器实际状态（服务器 ops/state.json，不伪造进度）：", ""] + [f"- {x}" for x in op_parts]
        except Exception:
            pass
        ic.write_text_atomic(ic.ROOT / "reports" / "INTERIM_TRAINING_REPORT.md", "\n".join(L) + "\n")
        print(json.dumps({"ok": True, "mode": "interim", "episodes": {k: len(rows_all[k]) for k in rows_all}}, ensure_ascii=False))
        return
    # full mode
    full = {"generated_at": ic.now_bjt(), "groups": {}, "baseline_reuse": {
        "history_path": str(BASE_HIST), "max_episode_used": 6000,
        "note": "historical K11-A PPO log reused only episodes <=6000"}}
    stats_rows = []
    m100_all = []; m10_all = []
    for key in ("BASE", "A", "B", "C"):
        rows = rows_all[key]
        wm = window_metrics(rows, None)
        full["groups"][key] = {"label": LABEL[key], "n_episodes": len(rows),
                               "last_episode": int(rows[-1]["episode"]) if rows else None,
                               "windows": {n: window_metrics(rows, n) for n in (10, 50, 100, 500, 1000)},
                               "first10": window_metrics(rows[:10]), "first50": window_metrics(rows[:50]),
                               "first100": window_metrics(rows[:100]), "first500": window_metrics(rows[:500]),
                               "all": wm}
        for wn, w in [("first10", full["groups"][key]["first10"]), ("first50", full["groups"][key]["first50"]),
                      ("first100", full["groups"][key]["first100"]), ("first500", full["groups"][key]["first500"]),
                      ("last10", full["groups"][key]["windows"][10]), ("last50", full["groups"][key]["windows"][50]),
                      ("last100", full["groups"][key]["windows"][100]), ("last500", full["groups"][key]["windows"][500]),
                      ("last1000", full["groups"][key]["windows"][1000]), ("all", wm)]:
            if w:
                stats_rows.append({"variant": LABEL[key], "variant_key": key, "window": wn, **w})
        for rec in rolling_curve(rows, 100):
            m100_all.append({"variant": LABEL[key], "variant_key": key, **rec})
        for rec in rolling_curve(rows, 10):
            m10_all.append({"variant": LABEL[key], "variant_key": key, **rec})
    ic.write_json_atomic(ic.ROOT / "data" / "training_full_summary.json", full)
    ic.write_csv(ic.ROOT / "data" / "training_full_stats.csv", stats_rows)
    fields = []
    for r in m100_all:
        for k in r:
            if k not in fields:
                fields.append(k)
    ic.write_csv(ic.ROOT / "data" / "training_m100_curves.csv", m100_all, fieldnames=fields)
    fields10 = []
    for r in m10_all:
        for k in r:
            if k not in fields10:
                fields10.append(k)
    ic.write_csv(ic.ROOT / "data" / "training_m10_curves.csv", m10_all, fieldnames=fields10)
    for v in ("A", "B", "C"):
        export_group(v, rows_all[v], full=True)
        rows_v = [r for r in m100_all if r["variant_key"] == v]
        if rows_v:
            ic.write_csv(ic.ROOT / f"ppo_{v.lower()}" / "history_m100.csv", rows_v, fieldnames=fields)
    print(json.dumps({"ok": True, "mode": "full", "episodes": {k: len(rows_all[k]) for k in rows_all}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
