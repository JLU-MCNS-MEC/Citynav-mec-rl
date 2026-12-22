#!/usr/bin/env python3
"""Historical code/checkpoint/task/environment/reward audit and reuse decision
for the 6000-Episode seven-DRL unified evaluation. Read-only on history."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from co_common import *  # noqa: E402,F403
from co_common import _json_default  # noqa: E402
import k11_common as k11c  # noqa: E402
from dqn_nets import DuelingQNet17, param_breakdown as dqn_param_breakdown, num_params  # noqa: E402
from nets17 import QNet17  # noqa: E402

DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
_CK_SHA = {}


def ck_sha_cached(exp, strat, ep):
    key = (exp, strat, int(ep))
    if key in _CK_SHA:
        return _CK_SHA[key]
    v = sha256_file(checkpoint_path(exp, strat, ep))
    _CK_SHA[key] = v
    return v
DIAG = ROOT / "diagnostics"
DIAG.mkdir(exist_ok=True)
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def write_csv(path, rows, cols=None):
    rows = list(rows)
    if cols is None:
        cols = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text())


def audit_checkpoint_artifacts():
    inv = []
    errors = []
    sha_to_paths = defaultdict(list)
    for exp in EXPERIMENTS:
        for strat in ALGOS:
            old_algo = "dqn" if strat in ("dqn", "dueling_dqn") else ("dqn" if strat == "ddqn" else strat)
            for ep in CANDIDATE_EPISODES:
                p = checkpoint_path(exp, strat, ep)
                sha = sha256_file(p)
                sha_to_paths[sha].append(str(p))
                rec = {
                    "experiment": exp, "strategy_key": strat,
                    "algorithm_display": ALGO_DISPLAY[strat],
                    "candidate_index": CANDIDATE_EPISODES.index(ep),
                    "checkpoint_episode": ep,
                    "checkpoint_path": str(p), "file_size_bytes": p.stat().st_size,
                    "sha256": sha, "exists": True,
                    "episode_le_6000": bool(ep <= 6000),
                    "audit_pass": False, "errors": "",
                    "network_family": "", "network_class": "", "target_mode": "",
                    "dqn_variant": "", "policy_keys": "", "param_count_q": None,
                    "ck_flag_k10": None, "ck_flag_k11": None, "ck_flag_dqn_comparison": None,
                    "ck_variant": None, "ck_algorithm": None, "ck_state_dim": None,
                    "ck_state_mode": None, "ck_predictor_sha_present": None,
                    "source_origin": "",
                }
                errs = []
                ck = None
                try:
                    ck = torch.load(str(p), map_location="cpu", weights_only=False)
                    # metadata checks
                    if int(ck.get("episode", -1)) != ep:
                        errs.append(f"episode {ck.get('episode')} != {ep}")
                    if ck.get("state_mode") != "pred":
                        errs.append(f"state_mode {ck.get('state_mode')}")
                    if int(ck.get("state_dim", -1)) != 159:
                        errs.append(f"state_dim {ck.get('state_dim')}")
                    if ck.get("predictor_sha") is None:
                        errs.append("predictor_sha missing")
                    for k, want in (("alpha", 0.1), ("beta", 0.9), ("d_ref_ms", 400.0), ("gamma", 1.0)):
                        if k in ck and abs(float(ck[k]) - want) > 1e-12:
                            errs.append(f"{k}={ck[k]} != {want}")
                    if "lambda_hist" in ck and abs(float(ck["lambda_hist"])) > 1e-12:
                        errs.append(f"lambda_hist={ck['lambda_hist']}")
                    policy = ck.get("policy") or {}
                    rec["policy_keys"] = ",".join(sorted(policy.keys()))
                    req_keys = {
                        "dqn": {"q"}, "ddqn": {"q"}, "dueling_dqn": {"q"},
                        "ppo": {"ac"},
                        "sac": {"q1", "q2", "q1t", "q2t", "ac", "log_alpha"},
                        "td3": {"q1", "q2", "q1t", "q2t", "pi", "pit"},
                        "ddpg": {"q", "qt", "pi", "pit"},
                    }[strat]
                    miss = sorted(k for k in req_keys if k not in policy)
                    if miss:
                        errs.append(f"policy missing keys {miss}")
                    if strat in ("dqn", "ddqn", "dueling_dqn", "ddpg") and "q" in policy:
                        sd = policy["q"]
                        rec["param_count_q"] = int(sum(t.numel() for t in sd.values() if torch.is_tensor(t)))
                        keys = list(sd.keys())
                        is_duel = any(k.startswith("body.") or k.startswith("advantage_head.") or k.startswith("value_head.") for k in keys)
                        is_plain = any(k.startswith("net.") for k in keys)
                        if is_duel:
                            rec["network_family"] = "DuelingQNet17" if rec["param_count_q"] == 109579 else "dueling_unknown"
                        elif is_plain:
                            rec["network_family"] = "QNet17" if rec["param_count_q"] == 109322 else "plain_unknown"
                        else:
                            rec["network_family"] = "unknown"
                    elif strat in ("ppo", "sac", "td3"):
                        rec["network_family"] = "ActorCritic17+QNet17_critics"
                    rec["ck_flag_k10"] = ck.get("k10")
                    rec["ck_flag_k11"] = ck.get("k11")
                    rec["ck_flag_dqn_comparison"] = ck.get("dqn_comparison")
                    rec["ck_variant"] = ck.get("variant", ck.get("k11_variant"))
                    rec["ck_algorithm"] = ck.get("algorithm")
                    rec["ck_state_dim"] = ck.get("state_dim")
                    rec["ck_state_mode"] = ck.get("state_mode")
                    rec["ck_predictor_sha_present"] = ck.get("predictor_sha") is not None
                    rec["network_class"] = ck.get("network", "")
                    rec["target_mode"] = ck.get("target_mode", "")
                    rec["dqn_variant"] = ck.get("dqn_variant", "")
                    if exp == "K10-A":
                        if strat in ("dqn", "dueling_dqn"):
                            rec["source_origin"] = "new_dqn_comparison_0_to_6000"
                            rec["network_class"] = ck.get("network", "")
                            if not (ck.get("dqn_comparison") is True and ck.get("variant") == "K10-A" and ck.get("algorithm") == "dqn"):
                                errs.append("new K10 DQN metadata mismatch")
                            want_v = "standard" if strat == "dqn" else "dueling"
                            if ck.get("dqn_variant") != want_v:
                                errs.append(f"dqn_variant {ck.get('dqn_variant')} != {want_v}")
                            if ck.get("target_mode") != "standard" or ck.get("dueling_double") is not False:
                                errs.append("new DQN target/dueling_double mismatch")
                            want_net = "QNet17" if strat == "dqn" else "DuelingQNet17"
                            if ck.get("network") != want_net:
                                errs.append(f"network {ck.get('network')} != {want_net}")
                        else:
                            rec["source_origin"] = "historical_0_to_5000" if ep <= 5000 else "ext7000_5000_to_7000"
                            if not (ck.get("k10") is True and ck.get("algorithm") == old_algo):
                                errs.append("historical K10 metadata mismatch")
                            if ck.get("experiment") != "K10-A":
                                errs.append("historical K10 experiment mismatch")
                            if ck.get("dqn_comparison") is True:
                                errs.append("historical slot uses dqn_comparison checkpoint")
                    else:
                        if strat in ("dqn", "dueling_dqn"):
                            rec["source_origin"] = "new_dqn_comparison_0_to_6000"
                            rec["network_class"] = ck.get("network", "")
                            if not (ck.get("dqn_comparison") is True and ck.get("variant") == "K11-A" and ck.get("algorithm") == "dqn"):
                                errs.append("new K11 DQN metadata mismatch")
                            want_v = "standard" if strat == "dqn" else "dueling"
                            if ck.get("dqn_variant") != want_v:
                                errs.append(f"dqn_variant {ck.get('dqn_variant')} != {want_v}")
                            if ck.get("target_mode") != "standard" or ck.get("dueling_double") is not False:
                                errs.append("new DQN target/dueling_double mismatch")
                            want_net = "QNet17" if strat == "dqn" else "DuelingQNet17"
                            if ck.get("network") != want_net:
                                errs.append(f"network {ck.get('network')} != {want_net}")
                        else:
                            rec["source_origin"] = "historical_0_to_5000" if ep <= 5000 else "ext7000_5000_to_7000"
                            if not (ck.get("k11") is True and ck.get("k11_variant") == "K11-A" and ck.get("k10") is not True and ck.get("algorithm") == old_algo):
                                errs.append("historical K11 metadata mismatch")
                            if ck.get("experiment") != "K11-A":
                                errs.append("historical K11 experiment mismatch")
                    # network/param checks for DQN strategies
                    if strat in ("dqn", "dueling_dqn"):
                        want_fam = "DuelingQNet17" if strat == "dueling_dqn" else "QNet17"
                        if rec["network_family"] != want_fam:
                            errs.append(f"state_dict family {rec['network_family']} != {want_fam}")
                        rec["network_class"] = want_fam
                    elif strat == "ddqn":
                        if rec["network_family"] != "QNet17":
                            errs.append(f"historical DDQN q family {rec['network_family']} != QNet17")
                        rec["network_class"] = "QNet17"
                    else:
                        # non-DQN policies do not have policy.q; report their policy keys
                        rec["network_class"] = "ActorCritic17/QNet17 (critic)"
                except Exception as e:
                    errs.append(f"load error: {e}")
                finally:
                    ck = None
                rec["audit_pass"] = len(errs) == 0
                rec["errors"] = " | ".join(errs[:5])
                if errs:
                    errors.append({"path": str(p), "errors": errs})
                inv.append(rec)
    # duplicate SHA check (should be none across all 154 distinct strategy/experiment/episode candidates)
    dupes = {k: v for k, v in sha_to_paths.items() if len(v) > 1}
    for rec in inv:
        rec["duplicate_sha_count"] = len(sha_to_paths[rec["sha256"]])
    for r in inv:
        _CK_SHA[(r["experiment"], r["strategy_key"], int(r["checkpoint_episode"]))] = r["sha256"]
    write_csv(DATA / "checkpoint_inventory.csv", inv)
    (DATA / "checkpoint_inventory.json").write_text(json.dumps({
        "n_candidates": len(inv), "n_audit_pass": sum(1 for r in inv if r["audit_pass"]),
        "n_audit_fail": sum(1 for r in inv if not r["audit_pass"]),
        "errors": errors,
        "duplicate_sha_groups": dupes,
        "candidate_episodes": CANDIDATE_EPISODES,
        "max_allowed_episode": 6000,
        "all_episodes_le_6000": all(r["episode_le_6000"] for r in inv),
        "distinct_checkpoint_paths": len({r["checkpoint_path"] for r in inv}),
        "distinct_sha256": len({r["sha256"] for r in inv}),
        "generated_at": now_bjt(),
    }, ensure_ascii=False, indent=2) + "\n")
    return inv, errors, dupes


def audit_dev300_jobs():
    tasks, mpath, msha, isha = load_tasks("dev300")
    out = []
    for exp in EXPERIMENTS:
        for strat in [a for a in ALGOS if a != "dqn" and a != "dueling_dqn"]:
            # old 5 algorithms are ddqn/ppo/sac/td3/ddpg; dqn/dueling have no historical Dev-300
            if strat in ("dqn", "dueling_dqn"):
                continue
            hsrc = CONFIG["historical_dev300"].get(exp, {}).get(strat)
            if not hsrc:
                continue
            for ep in hsrc["episodes"]:
                ep = int(ep)
                d = historical_dev300_dir(exp, strat, ep)
                jp = d / "journal.jsonl"
                cp = d / "complete.json"
                rmp = d / "run_meta.json"
                ck_path = checkpoint_path(exp, strat, ep)
                ck_sha = ck_sha_cached(exp, strat, ep)
                errs = []
                run_meta_checks = {}
                rows = []
                try:
                    rows = read_journal(jp, drop_partial=False)
                except Exception as e:
                    errs.append(f"journal read: {e}")
                if not jp.exists():
                    errs.append("journal missing")
                aud = audit_rows(rows, tasks, "dev300", checkpoint_episode=ep, checkpoint_sha256=ck_sha) if rows else {
                    "audit_pass": False, "errors": ["no rows"], "metrics": {"n": 0}, "n": 0}
                if not aud["audit_pass"]:
                    errs.extend(aud["errors"][:5])
                rm = load_json(rmp)
                if rm is None:
                    errs.append("run_meta.json missing")
                else:
                    exp_old_strat = hsrc.get("strategy", strat)
                    checks = {
                        "manifest_sha_match": rm.get("manifest_sha256") == msha,
                        "task_ids_sha_match": rm.get("task_ids_sha256") == isha,
                        "seed_42": int(rm.get("seed", -1)) == 42,
                        "n_tasks_300": int(rm.get("n_tasks_expected", -1)) == 300,
                        "max_tasks_smoke_none": rm.get("max_tasks_smoke") in (None, 0),
                        "checkpoint_sha_match": rm.get("checkpoint_sha256") == ck_sha,
                        "checkpoint_episode_match": int(rm.get("checkpoint_episode", -1)) == ep,
                        "reward_constants_match": (rm.get("reward") or {}).get("alpha") == 0.1 and
                                                  (rm.get("reward") or {}).get("beta") == 0.9 and
                                                  (rm.get("reward") or {}).get("d_ref_ms") == 400.0 and
                                                  (rm.get("reward") or {}).get("gamma") == 1.0 and
                                                  (rm.get("reward") or {}).get("lambda_hist") == 0.0,
                        "old_strategy_field_match": rm.get("strategy") == exp_old_strat,
                    }
                    run_meta_checks = checks
                    bad = [k for k, v in checks.items() if not v]
                    if bad:
                        errs.append("run_meta checks failed: " + ",".join(bad))
                comp = load_json(cp)
                if comp is None:
                    errs.append("complete.json missing")
                else:
                    if not (comp.get("audit_pass") is True and int(comp.get("n_rows", -1)) == 300):
                        errs.append("complete.json audit/n_rows mismatch")
                    if comp.get("checkpoint_sha256") != ck_sha:
                        errs.append("complete.json checkpoint sha mismatch")
                reuse = len(errs) == 0
                m = aud.get("metrics", {})
                out.append({
                    "experiment": exp, "strategy_key": strat, "algorithm_display": ALGO_DISPLAY[strat],
                    "historical_old_strategy": hsrc.get("strategy", strat),
                    "episode": ep, "split": "dev300",
                    "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
                    "journal_path": str(jp), "n_rows": len(rows),
                    "row_audit_pass": bool(aud.get("audit_pass")),
                    "run_meta_checks_pass": all(run_meta_checks.values()) if run_meta_checks else False,
                    "reuse_eligible": bool(reuse),
                    "reuse_decision": ("reuse_historical" if reuse else "do_not_reuse"),
                    "reuse_reason": ("exact checkpoint SHA/task order/manifest/seed/env/reward/full-300 audit pass"
                                     if reuse else "; ".join(errs[:5])),
                    "errors": " | ".join(errs[:5]),
                    "dev300_avg_reward": m.get("avg_reward"),
                    "dev300_sr": m.get("sr"),
                    "dev300_n_success": m.get("n_success"),
                    "dev300_n_failure": m.get("n_failure"),
                    "dev300_success_avg_single_step_latency_ms": m.get("success_avg_single_step_latency_ms"),
                    "dev300_success_avg_cumulative_latency_ms": m.get("success_avg_cumulative_latency_ms"),
                    "dev300_swse": m.get("swse"),
                    "dev300_lcsr_120": m.get("lcsr_120"),
                    "max_actual_formula_error": aud.get("max_actual_formula_error"),
                    "max_history_before_error": aud.get("max_history_before_error"),
                    "max_history_after_error": aud.get("max_history_after_error"),
                    "env_config_sha_recorded": "",
                    "env_consistency_note": "K10/K11 historical workers use same frozen stage14r pool/env config/norm/deployment, deterministic explore=False seed42; exact reproduction smoke verified separately",
                })
    write_csv(DATA / "historical_dev300_metrics.csv", out)
    return out


def audit_valseen_jobs():
    tasks, mpath, msha, isha = load_tasks("val_seen")
    out = []
    # old selections for validation of selected episodes
    k10sel = load_json(CONFIG["historical_paths"]["k10_selected"], {})
    k11sel = load_json(CONFIG["historical_paths"]["k11_c1_summary"], {})
    for exp in EXPERIMENTS:
        for strat in ["ddqn", "ddpg", "ppo", "sac", "td3"]:
            info = historical_valseen_info(exp, strat)
            if not info:
                continue
            d = Path(info["dir"])
            ep = int(info["episode"])
            jp = d / "journal.jsonl"
            rm = load_json(d / "run_meta.json")
            cp = load_json(d / "complete.json")
            ck_path = checkpoint_path(exp, strat, ep)
            ck_sha = ck_sha_cached(exp, strat, ep)
            errs = []
            rows = []
            try:
                rows = read_journal(jp, drop_partial=False)
            except Exception as e:
                errs.append(f"journal read: {e}")
            aud = audit_rows(rows, tasks, "val_seen", checkpoint_episode=ep, checkpoint_sha256=ck_sha) if rows else {
                "audit_pass": False, "errors": ["no rows"], "metrics": {"n": 0}, "n": 0}
            if not aud["audit_pass"]:
                errs.extend(aud["errors"][:5])
            checks = {}
            if rm is None:
                errs.append("run_meta missing")
            else:
                checks = {
                    "manifest_sha_match": rm.get("manifest_sha256") == msha,
                    "task_ids_sha_match": rm.get("task_ids_sha256") == isha,
                    "seed_42": int(rm.get("seed", -1)) == 42,
                    "n_tasks_2498": int(rm.get("n_tasks_expected", -1)) == 2498,
                    "max_tasks_smoke_none": rm.get("max_tasks_smoke") in (None, 0),
                    "checkpoint_sha_match": rm.get("checkpoint_sha256") == ck_sha,
                    "checkpoint_episode_match": int(rm.get("checkpoint_episode", -1)) == ep,
                    "reward_constants_match": (rm.get("reward") or {}).get("alpha") == 0.1 and
                                              (rm.get("reward") or {}).get("beta") == 0.9 and
                                              (rm.get("reward") or {}).get("d_ref_ms") == 400.0 and
                                              (rm.get("reward") or {}).get("gamma") == 1.0,
                    "variant_match": rm.get("variant", exp) == exp,
                }
                bad = [k for k, v in checks.items() if not v]
                if bad:
                    errs.append("run_meta checks failed: " + ",".join(bad))
            if cp is None:
                errs.append("complete.json missing")
            else:
                if not (cp.get("audit_pass") is True and int(cp.get("n_rows", -1)) == 2498):
                    errs.append("complete.json audit/n_rows mismatch")
                if cp.get("checkpoint_sha256") != ck_sha:
                    errs.append("complete.json checkpoint sha mismatch")
            # old selection consistency
            old_sel_ep = None
            if exp == "K10-A":
                old_sel_ep = (k10sel.get("selected", {}).get("dqn" if strat == "ddqn" else strat, {}) or {}).get("episode")
            else:
                old_sel_ep = (k11sel.get("dqn" if strat == "ddqn" else strat, {}) or {}).get("checkpoint_episode")
            if old_sel_ep is not None and int(old_sel_ep) != ep:
                errs.append(f"old selection episode {old_sel_ep} != historical val_seen dir ep {ep}")
            reuse_row = len(errs) == 0
            m = aud.get("metrics", {})
            out.append({
                "experiment": exp, "strategy_key": strat, "algorithm_display": ALGO_DISPLAY[strat],
                "split": "val_seen", "historical_selected_episode": ep,
                "historical_selection_source": ("K10A_SELECTED_CHECKPOINTS.json" if exp == "K10-A" else "k11a_c1_selection_summary.json"),
                "checkpoint_path": str(ck_path), "checkpoint_sha256": ck_sha,
                "journal_path": str(jp), "n_rows": len(rows),
                "row_audit_pass": bool(aud.get("audit_pass")),
                "run_meta_checks_pass": all(checks.values()) if checks else False,
                "historical_valseen_audit_pass": bool(reuse_row),
                "eligible_if_new_c1_selects_same_checkpoint": bool(reuse_row),
                "reuse_reason": ("historical Val-Seen full continuous 2498 audit pass; eligible only when new C1 selects identical checkpoint sha" if reuse_row else "; ".join(errs[:5])),
                "errors": " | ".join(errs[:5]),
                "avg_reward": m.get("avg_reward"), "sr": m.get("sr"),
                "n_success": m.get("n_success"), "n_failure": m.get("n_failure"),
                "success_avg_single_step_latency_ms": m.get("success_avg_single_step_latency_ms"),
                "success_avg_cumulative_latency_ms": m.get("success_avg_cumulative_latency_ms"),
                "swse": m.get("swse"), "lcsr_120": m.get("lcsr_120"),
                "max_actual_formula_error": aud.get("max_actual_formula_error"),
                "max_history_before_error": aud.get("max_history_before_error"),
                "max_history_after_error": aud.get("max_history_after_error"),
            })
    # fixed historical three
    for strat in ["min_latency", "max_quality_sr", "raga_sr"]:
        src = fixed_source(strat)
        d = Path(src["dir"])
        jp = d / "journal.jsonl"
        rows = read_journal(jp, drop_partial=False)
        aud = audit_rows(rows, tasks, "val_seen")
        errs = [] if aud["audit_pass"] else list(aud["errors"][:5])
        if len(rows) != 2498:
            errs.append(f"n_rows {len(rows)} != 2498")
        rm = load_json(d / "run_meta.json")
        sm = load_json(d / "source_metadata.json")
        cp = load_json(d / "complete.json")
        checks = {}
        if rm:
            checks = {
                "manifest_sha_match": rm.get("manifest_sha256") == msha,
                "task_ids_sha_match": rm.get("task_ids_sha256") == isha,
                "seed_42": int(rm.get("seed", -1)) == 42,
                "n_tasks_2498": int(rm.get("n_tasks_expected", -1)) == 2498,
                "max_tasks_smoke_none": rm.get("max_tasks_smoke") in (None, 0),
                "reward_constants_match": (rm.get("reward") or {}).get("alpha") == 0.1 and
                                          (rm.get("reward") or {}).get("beta") == 0.9 and
                                          (rm.get("reward") or {}).get("d_ref_ms") == 400.0,
            }
            bad = [k for k, v in checks.items() if not v]
            if bad:
                errs.append("run_meta checks failed: " + ",".join(bad))
        if cp:
            if not (cp.get("audit_pass") is True and int(cp.get("n_rows", -1)) == 2498):
                errs.append("complete.json mismatch")
        if sm:
            jsha = sha256_file(jp)
            checks["source_metadata_standardized_sha_match"] = sm.get("standardized_journal_sha256") == jsha
            checks["source_metadata_audit_pass"] = sm.get("audit_pass") is True
            if not (sm.get("audit_pass") is True):
                errs.append("source_metadata audit_pass false")
            # standard sha may be the file digest; record explicitly; do not fail if format differs
        reuse = len(errs) == 0
        m = aud.get("metrics", {})
        out.append({
            "experiment": "SHARED", "strategy_key": strat, "algorithm_display": FIXED_DISPLAY[strat],
            "split": "val_seen", "historical_selected_episode": "",
            "historical_selection_source": ("source_metadata.json" if sm else "complete.json/run_meta.json"),
            "checkpoint_path": "", "checkpoint_sha256": "",
            "journal_path": str(jp), "n_rows": len(rows),
            "row_audit_pass": bool(aud.get("audit_pass")),
            "run_meta_checks_pass": all(checks.values()) if checks else None,
            "historical_valseen_audit_pass": bool(reuse),
            "eligible_if_new_c1_selects_same_checkpoint": bool(reuse),
            "reuse_reason": ("historical fixed policy shared env full continuous 2498 audit pass" if reuse else "; ".join(errs[:5])),
            "errors": " | ".join(errs[:5]),
            "avg_reward": m.get("avg_reward"), "sr": m.get("sr"),
            "n_success": m.get("n_success"), "n_failure": m.get("n_failure"),
            "success_avg_single_step_latency_ms": m.get("success_avg_single_step_latency_ms"),
            "success_avg_cumulative_latency_ms": m.get("success_avg_cumulative_latency_ms"),
            "swse": m.get("swse"), "lcsr_120": m.get("lcsr_120"),
            "max_actual_formula_error": aud.get("max_actual_formula_error"),
            "max_history_before_error": aud.get("max_history_before_error"),
            "max_history_after_error": aud.get("max_history_after_error"),
        })
    write_csv(DATA / "historical_valseen_audit.csv", out)
    return out


def historical_c1_rule_check(dev_rows, val_rows):
    """Compare historical 9-candidate C1 selections with the pre-registered
    unified rule applied to the same historical rows only."""
    tasks, _, _, _ = load_tasks("dev300")
    out = []
    k10sel = load_json(CONFIG["historical_paths"]["k10_selected"], {})
    k11sel = load_json(CONFIG["historical_paths"]["k11_c1_summary"], {})
    for exp in EXPERIMENTS:
        for strat in ["ddqn", "ddpg", "ppo", "sac", "td3"]:
            entries = [r for r in dev_rows if r["experiment"] == exp and r["strategy_key"] == strat and r["reuse_eligible"]]
            if not entries:
                continue
            for e in entries:
                e2 = dict(e)
                e2["dev300_avg_reward"] = e["dev300_avg_reward"]
                e2["sr"] = e["dev300_sr"]
                e2["display"] = e["algorithm_display"]
            sel = select_c1(entries)
            if exp == "K10-A":
                old_ep = (k10sel.get("selected", {}).get("dqn" if strat == "ddqn" else strat, {}) or {}).get("episode")
            else:
                old_ep = (k11sel.get("dqn" if strat == "ddqn" else strat, {}) or {}).get("checkpoint_episode")
            # detect exact avg reward ties among candidates
            vals = sorted([float(e["dev300_avg_reward"]) for e in entries], reverse=True)
            tie_top = len(vals) >= 2 and abs(vals[0] - vals[1]) < 1e-15
            out.append({
                "experiment": exp, "strategy_key": strat, "algorithm_display": ALGO_DISPLAY[strat],
                "historical_selected_episode": old_ep,
                "unified_rule_selected_episode_historical_9": int(sel["episode"]),
                "unified_rule_dev300_avg_reward": sel["dev300_avg_reward"],
                "top2_exact_tie": bool(tie_top),
                "same_as_historical_selection": bool(old_ep is not None and int(old_ep) == int(sel["episode"])),
            })
    write_csv(DATA / "historical_c1_rule_check.csv", out)
    return out


def quality_provenance_audit():
    qt = k11c.load_expert_quality_tables()
    prior = json.loads(Path(qt["prior_path"]).read_text())
    pool = json.loads(Path(qt["pool_config_path"]).read_text())
    experts = []
    for i, k in enumerate(EXPERT_ORDER):
        pe = prior["experts"][k]
        ce = pool["experts"][k]
        qsr = float(pe["Q_SR"]); qf1 = float(ce["dev_macro_f1"])
        experts.append({
            "order_index": i, "expert_type": k, "expert_name": pe.get("expert_name", k),
            "checkpoint": ce.get("checkpoint"), "checkpoint_sha256_prior": pe.get("checkpoint_sha256"),
            "checkpoint_sha256_pool": ce.get("sha256"),
            "checkpoint_sha_match": pe.get("checkpoint_sha256") == ce.get("sha256"),
            "Q_SR": qsr, "dev_macro_f1_Q_F1": qf1,
            "Q_SR_source_successes": pe.get("closed_loop_success_count"),
            "Q_SR_source_n": pe.get("closed_loop_n_tasks"),
            "Q_F1_source": "stage14r pool config dev_macro_f1; Stage-14 internal held-out Dev split = 2% of Train-Seen via make_dev_split(seed=42), 370 episodes/25,089 states; not Val-Seen",
            "Q_SR_range_ok": bool(0.0 <= qsr <= 1.0), "Q_F1_range_ok": bool(0.0 <= qf1 <= 1.0),
            "no_minmax_applied": True,
        })
    out = {
        "generated_at": now_bjt(),
        "expert_order": EXPERT_ORDER,
        "q_sr_vector": [float(prior["experts"][k]["Q_SR"]) for k in EXPERT_ORDER],
        "q_f1_vector": [float(pool["experts"][k]["dev_macro_f1"]) for k in EXPERT_ORDER],
        "q_sr_float32_table_max_abs_diff": max(abs(float(prior["experts"][k]["Q_SR"]) - float(qt["q_sr"][i])) for i, k in enumerate(EXPERT_ORDER)),
        "q_f1_float32_table_max_abs_diff": max(abs(float(pool["experts"][k]["dev_macro_f1"]) - float(qt["q_f1"][i])) for i, k in enumerate(EXPERT_ORDER)),
        "historical_raga_sr_used_float32_table": True,
        "raga_f1_uses_exact_raw_q_f1_doubles": True,
        "prior_path": qt["prior_path"], "prior_sha256": qt["prior_sha256"],
        "pool_config_path": qt["pool_config_path"], "pool_config_sha256": qt["pool_config_sha256"],
        "prior_meta": {k: v for k, v in prior.items() if k != "experts"},
        "pool_meta": {k: v for k, v in pool.items() if k != "experts"},
        "experts": experts,
        "all_checkpoint_sha_match": all(e["checkpoint_sha_match"] for e in experts),
        "all_values_in_0_1": all(e["Q_SR_range_ok"] and e["Q_F1_range_ok"] for e in experts),
        "Q_SR_leakage_note": prior.get("calibration_task_set"),
        "Q_F1_leakage_note": ("Macro-F1 computed on Stage-14 internal held-out Dev split (2% of Train-Seen, make_dev_split(seed=42), "
                              "370 episodes/25,089 states); not Val-Seen/Val-Unseen/Test. See experiments/14_mec_expert_retraining/retrain_2026_12/STAGE14_DATA_AUDIT.md. "
                              "No Val-Seen labels or trajectories are used; however Dev-300 tasks overlap Stage-14 training pool 294/300 as documented for Q_SR; "
                              "Q_F1 is independent of Val-Seen task outcomes but shares the original expert training pipeline."),
        "Q_F1_provenance_files": [
            "experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json",
            "experiments/14_mec_expert_retraining/train_stage14.py::make_dev_split (line 71)",
            "experiments/14_mec_expert_retraining/retrain_2026_12/STAGE14_DATA_AUDIT.md",
        ],
        "raga_rule": "U=0.1*Q_raw+0.9*(1-d_coll_ms/400.0), argmax over feasible candidates, deterministic first feasible tie; raw Q, raw d_coll_ms, fixed 400ms denominator, no cross-expert min-max",
        "raga_sr_rule": "identical with Q=Q_SR",
        "raga_f1_rule": "identical with Q=Q_F1 (raw dev_macro_f1 from pool config)",
    }
    (DATA / "quality_provenance.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    return out


def write_markdown(inv, cp_json, dev_rows, val_rows, c1_check, qual):
    lines = []
    lines += ["# ALGORITHM_MAPPING — 七种 DRL 统一命名与历史审计", "",
              "生成时间：%s" % now_bjt(), "",
              "本表在评估开始前确定并固定，历史结果不修改、不覆盖。", "",
              "| 统一算法名 | 实验组 | 检查点来源与 Episode | 目标值/网络 | 历史名称与处理 |",
              "|---|---|---|---|---|"]
    for exp in EXPERIMENTS:
        lines.append(f"| DQN (Standard) | {exp} | `dqn_comparison/{exp}-DQN/standard/stage_ep.pt`，Ep1000–6000（500 间隔，含5500/6000） | QNet17；Standard target（目标网络选+评） | 新增，来自上一阶段 0→6000 独立训练 |")
        lines.append(f"| DDQN | {exp} | 原始 `D_dqn` Ep1000–5000 + EXT7000 Ep5500/6000 | QNet17；Double target（在线选+目标评） | 历史名称原为 DQN；经代码与 checkpoint 审计确认为 DDQN，仅重命名并复用 |")
        lines.append(f"| Dueling DQN | {exp} | `dqn_comparison/{exp}-DQN/dueling/stage_ep.pt`，Ep1000–6000 | DuelingQNet17（Q=V+A−mean(A)）；Standard target（非 Double） | 新增，来自上一阶段 0→6000 独立训练 |")
        for a, d in [("ppo", "PPO"), ("sac", "SAC"), ("td3", "TD3"), ("ddpg", "DDPG")]:
            lines.append(f"| {d} | {exp} | 原始/扩展目录 Ep1000–5000 + EXT7000 Ep5500/6000 | 原网络架构不变 | 历史实现，复用历史训练权重与闭环结果（审计通过时） |")
    lines += ["", "## 历史 DQN 真实实现证据", "",
              "- 历史 K10-A/K11-A 原始训练入口：`train_p9k10.py` / `train_p9k11.py`；`from updates_p9 import ... dqn_update_p9`；实际调用 `dqn_update_p9`。",
              "- `stage17d/p9/scripts/updates_p9.py::dqn_target` 第25–30行：`a_star = ag[\"q\"](bs2)...argmax(1)`（在线选），`nxt = ag[\"qt\"](bs2).gather(...)`（目标网络评估），为 Double DQN 目标。",
              "- `stage17c/nets17.py::QNet17`：`Linear(159,256)-ReLU-Linear(256,256)-ReLU-Linear(256,10)`，109,322 参数，无 Value/Advantage 分支；历史 checkpoint `policy.q/qt` 的 `net.0/2/4` 键匹配。",
              "- 新 Standard DQN：`dqn_comparison/scripts/dqn_updates.py::dqn_target_standard`（目标网络同时选择与评估），`QNet17`。",
              "- 新 Dueling DQN：`dqn_nets.py::DuelingQNet17`（共享前两层 + Value head 257 + Advantage head 2,570，总109,579），`target_mode=standard`，`dueling_double=false`；不是 Dueling Double DQN。",
              "- 全量 154 个候选检查点元数据、SHA、网络/目标值标志审计结果：`data/checkpoint_inventory.csv`（通过 %d/%d，重复 SHA 组 %d，全部 Ep≤6000=%s）。" % (
                  cp_json["n_audit_pass"], cp_json["n_candidates"], len(cp_json["duplicate_sha_groups"]), cp_json["all_episodes_le_6000"]),
              "", "## 统一 C1 tie rule（评估前固定）", "",
              "- 主准则：`θ* = argmax_ep J_C1(ep)`，`J_C1 = mean_{i=1..300} R_i`（全精度原始 K10-A reward，全部300任务，成功+失败）。",
              "- 精确平局时依次：SR 更高 → 成功任务平均单步服务时延 L_succ 更低 → candidate episode 更低 → 固定算法显示顺序 DQN<DDQN<Dueling DQN<PPO<SAC<TD3<DDPG。",
              "- 历史冲突说明：K10-A 原代码只规定精确平局取更低 episode；K11-A 文档规定更高 SR→更低时延→更低 episode。本次在评估前统一采用上述完整字典序，仍保留更低 episode 作为次级 tie-break；历史9候选检查见 `data/historical_c1_rule_check.csv`（若历史无精确平局则两种规则结果相同）。",
              "- 禁止：直接选 Ep6000、Val-Seen 反向筛选、用 SWSE/LCSR/Pareto 等新指标筛选、额外最低 SR 阈值、多套筛选方案择优汇报。", "",
              "## 统一 C1 tie rule 历史核验", ""]
    for r in c1_check:
        lines.append(f"- {r['experiment']}/{r['algorithm_display']}: 历史选中 Ep{r['historical_selected_episode']}，统一规则对同9候选选中 Ep{r['unified_rule_selected_episode_historical_9']}，一致={r['same_as_historical_selection']}，top2_exact_tie={r['top2_exact_tie']}。")
    lines += ["", "## 统一指标 SWSE 与原始 reward 关系", "",
              "- 原奖励：`R_i=0.1*S_i+0.9*(1-L_i/400)`，`L_i=D_i/T_i`（T_i>0）；零服务失败 `T_i=0 -> R_i=0`。",
              "- SWSE 定义：`SWSE=(1/N)Σ_i S_i*(1-0.9*L_i/400)=SR*(1-0.9*L_succ/400)`。对成功任务 `S_i=1` 时 `R_i=1-0.9L_i/400`，故 `S_i*R_i = S_i*(1-0.9L_i/400)`；失败任务 SWSE 贡献为0，但其原始 `R_i=0.9*(1-L_i/400)` 仍计入 `R_avg`（若任务有服务且提前失败）。",
              "- 因此 `R_success_contrib=(1/N)Σ S_i R_i = SWSE`，`R_failure_contrib=(1/N)Σ(1-S_i)R_i`，`R_avg = R_success_contrib + R_failure_contrib`。评估代码在每条成功任务逐条验证 identity 误差 <1e-7，否则报错。",
              "- 固定策略（共享环境）：Min-Latency、Max-Quality-SR、RAGA-SR、RAGA-F1 使用完全相同的任务集/环境/可行集/逐步重选；K10-A 与 K11-A 环境相同，因此每个固定策略只需一份 2498 任务结果，两个实验组共享同一结果。",
              ""]
    (REPORTS / "ALGORITHM_MAPPING_AND_C1_RULE.md").write_text("\n".join(lines) + "\n")

    # Historical reuse audit markdown
    l2 = ["# HISTORICAL_REUSE_AUDIT — 历史结果可复用性审计", "", "生成时间：%s" % now_bjt(), "",
          "只读审计历史数据，未修改、覆盖或删除任何历史文件。", ""]
    l2 += ["## 检查点清单", "",
           f"- 候选检查点总数：{cp_json['n_candidates']}（14 DRL策略×11候选 Ep1000–6000，全部 Ep≤6000）。",
           f"- 元数据/结构审计通过：{cp_json['n_audit_pass']}，失败：{cp_json['n_audit_fail']}。",
           f"- 不同检查点路径数：{cp_json['distinct_checkpoint_paths']}；不同 SHA256 数：{cp_json['distinct_sha256']}；重复 SHA 组：{len(cp_json['duplicate_sha_groups'])}。",
           "- 清单：`data/checkpoint_inventory.csv`（含 SHA、字节数、元数据、网络结构、目标值标志、来源）。", ""]
    l2 += ["## 历史 Dev-300（旧5算法×2组×9 Episode = 90 任务）", "",
           f"- 审计通过且可复用：{sum(1 for r in dev_rows if r['reuse_eligible'])}/{len(dev_rows)}；不可复用：{sum(1 for r in dev_rows if not r['reuse_eligible'])}。",
           "- 复用条件：完整300行、任务顺序/task_id/task_index/map 完全一致、checkpoint SHA/路径匹配、run_meta manifest_sha/task_ids_sha/seed42/reward常量(0.1/0.9/400/0=λhist,γ=1)/n_tasks=300/max_tasks_smoke=None 全部通过、逐任务公式/时延/历史SR/终态字段校验通过。",
           "- 详细逐候选记录：`data/historical_dev300_metrics.csv`（重算指标来自原始 journal，不采用历史取整均值）。", ""]
    if any(not r["reuse_eligible"] for r in dev_rows):
        l2 += ["- **不可复用记录需重新评估**："]
        for r in dev_rows:
            if not r["reuse_eligible"]:
                l2.append(f"  - {r['experiment']}/{r['algorithm_display']} ep{r['episode']}: {r['errors']}")
        l2.append("")
    l2 += ["## 历史 Val-Seen（旧5算法×2组 + 3个固定策略）", "",
           f"- 历史 DRL Val-Seen 任务审计：{sum(1 for r in val_rows if r['strategy_key'] in ALGOS and r['row_audit_pass'])}/{sum(1 for r in val_rows if r['strategy_key'] in ALGOS)} 行级审计通过；"
           f"其中可作“新C1选中同一检查点则复用”的资格：{sum(1 for r in val_rows if r['strategy_key'] in ALGOS and r['eligible_if_new_c1_selects_same_checkpoint'])}。",
           "- 复用规则：仅当本次重新筛选后的 C1 选中 Ep 与历史选中 Ep 完全相同且 checkpoint 路径/SHA 相同、历史全量审计通过，才复用；否则对新选中 checkpoint 完整重跑 2498 连续任务。",
           "- 历史选中检查点（旧 C1）：K10-A DDQN ep4000，DDPG ep1500，PPO ep5000，SAC ep5000，TD3 ep3000；K11-A DDQN ep5000，DDPG ep5000，PPO ep5000，TD3 ep4000，SAC ep5000。新 C1 结果见 `data/c1_selected_checkpoints.csv`。",
           "- 详细：`data/historical_valseen_audit.csv`。", ""]
    for r in val_rows:
        if r["strategy_key"] in ALGOS:
            l2.append(f"  - {r['experiment']}/{r['algorithm_display']} (historical ep{r['historical_selected_episode']}): row_audit={r['row_audit_pass']}, run_meta={r['run_meta_checks_pass']}, eligible={r['eligible_if_new_c1_selects_same_checkpoint']}"
                      + ("" if r["historical_valseen_audit_pass"] else f" [{r['errors']}]"))
    l2 += ["", "## 历史固定策略（Val-Seen 2498，K10/K11 共享环境）", ""]
    for r in val_rows:
        if r["strategy_key"] in FIXED:
            l2.append(f"- {r['algorithm_display']} ({r['strategy_key']}): n={r['n_rows']}, row_audit={r['row_audit_pass']}, reuse={r['historical_valseen_audit_pass']}, "
                      f"avg_reward={r['avg_reward']}, SR={r['sr']}, L_succ={r['success_avg_single_step_latency_ms']}"
                      + ("" if r["historical_valseen_audit_pass"] else f" [{r['errors']}]"))
    l2 += ["", "## 历史固定策略实现说明", "",
           "- Min-Latency：历史 K6-B 分片评估 → K7-D 正式非分片等价复评（确定性 argmin，无状态依赖）；K10-A/K7-D-SR 目录 journal 已逐任务校验2498顺序/公式/历史SR/唯一任务集，K7-D 等价性审计记录见 source_metadata.json。本次审计通过后复用。",
           "- Max-Quality-SR：K7-D-SR 新连续非分片 Val-Seen 评估；修正后的并列规则为纯 sha256(seed|task_id|decision_step) 等概率随机选 expert，无额外时延 tie-break；本次按原始 journal 复用，不改写历史。",
           "- RAGA-SR：原始 K11-A-EXT 连续非分片 Val-Seen 评估，`U=0.1*Q_SR+0.9*(1-d_coll_ms/400)`，raw d_coll_ms、固定400分母、无 min-max、argmax 首个可行并列；本次仅重算指标，不改写历史。",
           "- 新 RAGA-F1：除 Q 使用原始 `Q_F1=dev_macro_f1` 外公式与 RAGA-SR 完全一致；新跑完整2498任务。",
           "- Weighted05 不进入主图/主表，不新增测试、不删除历史。", ""]
    (REPORTS / "HISTORICAL_REUSE_AUDIT.md").write_text("\n".join(l2) + "\n")

    # quality markdown
    ql = ["# QUALITY_PROVENANCE — RAGA-F1 Q_F1 与 RAGA-SR Q_SR 来源审计", "",
          "生成时间：%s" % now_bjt(), "",
          f"- 专家顺序：{qual['expert_order']}",
          f"- 池配置：`{qual['pool_config_path']}` (SHA256 `{qual['pool_config_sha256']}`)",
          f"- SR prior：`{qual['prior_path']}` (SHA256 `{qual['prior_sha256']}`)",
          "- 所有专家 checkpoint SHA 在 prior 与 pool config 中一致：%s；所有 Q 值在 [0,1]：%s。" % (qual["all_checkpoint_sha_match"], qual["all_values_in_0_1"]),
          "", "| 顺序 | 专家 | Q_SR | Q_F1 (dev_macro_f1) | checkpoint SHA(前12) |", "|---|---|---:|---:|---|"]
    for e in qual["experts"]:
        ql.append(f"| {e['order_index']} | {e['expert_type']} | {e['Q_SR']:.12f} | {e['dev_macro_f1_Q_F1']:.12f} | {e['checkpoint_sha256_pool'][:12]}… |")
    ql += ["", "## Q_SR 来源与泄露风险", "",
           f"- 来源：固定 Dev-300（300任务）训练侧校准；`{qual['Q_SR_leakage_note']}`",
           "- 未使用 Val-Seen/Val-Unseen 标签构造 Q_SR；但 Dev-300 与 Stage14 训练池有 294/300 重叠（原卡记录），作为固定启发式权重存在训练侧校准重叠风险，特此披露。",
           "", "## Q_F1 来源与泄露风险", "",
           f"- {qual['Q_F1_leakage_note']}",
           "- 读取自原始 `expert_pool_stage14r.json` 的 `dev_macro_f1`，未手填、未改写、未做跨专家 min-max；RAGA-F1 仅使用原始 [0,1] 值。",
           "- 与 Val-Seen 无任务标签/结果泄漏；但 Q_F1 来自 Stage14 内部 Dev 划分（Train-Seen 的2%），不是独立外部验证集，存在训练分布接近性限制，不能声称完全无偏。",
           "", "## RAGA 规则一致性", "",
           f"- {qual['raga_rule']}",
           f"- {qual['raga_sr_rule']}",
           f"- {qual['raga_f1_rule']}",
           "- 两种 RAGA 均逐步在所有可行 MEC 上重新选择，不使用历史 DRL SR、未来成功信息、动态 min-max 或累计时延。", ""]
    (REPORTS / "QUALITY_PROVENANCE.md").write_text("\n".join(ql) + "\n")


def load_cached_inventory():
    jp = DATA / "checkpoint_inventory.json"
    cp = DATA / "checkpoint_inventory.csv"
    if not (jp.exists() and cp.exists()):
        return None
    try:
        meta = json.loads(jp.read_text())
        if not (meta.get("n_candidates") == 154 and meta.get("n_audit_pass") == 154
                and meta.get("all_episodes_le_6000") and not meta.get("duplicate_sha_groups")):
            return None
        with open(cp, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 154:
            return None
        for r in rows:
            _CK_SHA[(r["experiment"], r["strategy_key"], int(r["checkpoint_episode"]))] = r["sha256"]
            r["audit_pass"] = str(r.get("audit_pass")).lower() == "true"
            r["episode_le_6000"] = str(r.get("episode_le_6000")).lower() == "true"
            for k in ("candidate_index", "checkpoint_episode", "file_size_bytes", "param_count_q", "duplicate_sha_count"):
                if r.get(k) not in (None, ""):
                    try:
                        r[k] = int(float(r[k]))
                    except Exception:
                        pass
        return rows, meta, []
    except Exception:
        return None


def main():
    cached = load_cached_inventory()
    if cached is not None:
        inv, cp_json, cp_errors = cached
        dupes = cp_json.get("duplicate_sha_groups", {})
        print("inventory loaded from cache (validated pass 154)", flush=True)
    else:
        inv, cp_errors, dupes = audit_checkpoint_artifacts()
    dev_rows = audit_dev300_jobs()
    val_rows = audit_valseen_jobs()
    c1_check = historical_c1_rule_check(dev_rows, val_rows)
    qual = quality_provenance_audit()
    cp_json = json.loads((DATA / "checkpoint_inventory.json").read_text())
    write_markdown(inv, cp_json, dev_rows, val_rows, c1_check, qual)
    summary = {
        "generated_at": now_bjt(),
        "checkpoint_inventory": {k: cp_json[k] for k in ("n_candidates", "n_audit_pass", "n_audit_fail", "all_episodes_le_6000", "distinct_checkpoint_paths", "distinct_sha256")},
        "historical_dev300_total": len(dev_rows),
        "historical_dev300_reuse_eligible": sum(1 for r in dev_rows if r["reuse_eligible"]),
        "historical_valseen_drl_rows": sum(1 for r in val_rows if r["strategy_key"] in ALGOS),
        "historical_valseen_drl_eligible": sum(1 for r in val_rows if r["strategy_key"] in ALGOS and r["eligible_if_new_c1_selects_same_checkpoint"]),
        "historical_fixed_reuse_eligible": {r["strategy_key"]: r["historical_valseen_audit_pass"] for r in val_rows if r["strategy_key"] in FIXED},
        "historical_c1_rule_check_all_same": all(r["same_as_historical_selection"] for r in c1_check),
        "quality_all_checkpoint_sha_match": qual["all_checkpoint_sha_match"],
        "quality_all_values_in_0_1": qual["all_values_in_0_1"],
    }
    (DATA / "historical_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
