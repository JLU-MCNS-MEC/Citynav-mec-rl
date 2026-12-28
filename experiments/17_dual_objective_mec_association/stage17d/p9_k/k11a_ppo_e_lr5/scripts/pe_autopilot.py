#!/usr/bin/env python3
"""Independent autopilot for K11-A-PPO-E-LR5.

Stage2: per-task completion export + convergence plot/report + LR5 decision; push.
Stage3: per-algorithm completed C1/Val-Seen export + metrics + closed-loop plots; push.
Stage4: final export/analysis/plots/report/finalize; selective push with shared
coordination lock; record commits; stop ONLY this experiment's own ops/watchdog/cron.
Never touches Baseline-Final, DDQN/DDPG-B64-LR5e5, other users or history.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

STATE_P = pc.OPS / "autopilot_state.json"
HB_P = pc.OPS / "autopilot_heartbeat.json"
LOG_P = pc.LOGS / "autopilot.log"
CRON_TAG = "# K11-A-PPO-E-LR5-report"


def log(msg):
    line = f"{pc.now_bjt()} {msg}"
    try:
        with open(LOG_P, "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)


def load_state():
    return pc.read_json(STATE_P, {}) or {}


def save_state(st):
    st["updated_at"] = pc.now_bjt()
    pc.write_json_atomic(STATE_P, st)
    pc.write_json_atomic(HB_P, {"time": pc.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                "status": st.get("status"), "heartbeat": True})


def run_cmd(args, name, timeout=2400):
    lp = pc.LOGS / f"{name}.log"; t0 = time.time()
    log(f"RUN {name}: {' '.join(str(x) for x in args)}")
    try:
        r = subprocess.run([pc.PY, "-I"] + [str(x) for x in args], cwd=str(pc.ROOT), capture_output=True, text=True, timeout=timeout)
        out = (r.stdout or "") + ("\n[stderr]\n" + r.stderr if r.stderr else "")
        with open(lp, "a", encoding="utf-8") as f:
            f.write(f"\n==== {pc.now_bjt()} rc={r.returncode} elapsed={time.time()-t0:.1f}s ====\n" + out[-20000:])
        log(f"END {name} rc={r.returncode} elapsed={time.time()-t0:.1f}s")
        return r.returncode, out
    except subprocess.TimeoutExpired:
        log(f"TIMEOUT {name} after {timeout}s"); return 124, "timeout"
    except Exception as e:
        log(f"ERROR {name}: {type(e).__name__}: {e}"); return 1, str(e)


def push_stage(stage, message, keys, timeout=2400):
    args = [pc.ROOT / "scripts/pe_git_push.py", "--stage", stage, "--message", message]
    for k in keys: args += ["--key", k]
    rc, out = run_cmd(args, f"git_push_{stage}", timeout=timeout)
    ps = pc.read_json(pc.OPS / "push_status.json", {}) or {}
    st = (ps.get("stages") or {}).get(str(stage)) or {}
    if rc == 0 and st.get("commit") and st.get("remote_verified"):
        log(f"PUSH OK stage={stage} commit={st.get('commit')} files={st.get('files_count')} remote_verified={st.get('remote_verified')} tree_match={st.get('tree_match')}")
        return True, st.get("commit"), st
    log(f"PUSH FAIL stage={stage} rc={rc} status={st.get('commit') if st else None}/{st.get('remote_verified') if st else None} tail={out[-400:]}")
    return False, None, st


def stage_present(ps, key):
    st = (ps.get("stages") or {}).get(str(key)) or {}
    return bool(st.get("remote_verified") and st.get("commit"))


def remove_own_cron():
    removed = []
    try:
        r = subprocess.run(["crontab", "-l"], capture_output=True, text=True, timeout=30)
        if r.returncode != 0: return {"ok": False, "error": (r.stderr or r.stdout)[-300:]}
        keep = []
        for ln in r.stdout.splitlines():
            if CRON_TAG in ln: removed.append(ln)
            else: keep.append(ln)
        if removed:
            new = "\n".join(keep) + ("\n" if keep else "")
            tmp = Path(f"/tmp/pe_crontab_{os.getpid()}.txt"); tmp.write_text(new, encoding="utf-8")
            r2 = subprocess.run(["crontab", str(tmp)], capture_output=True, text=True, timeout=30)
            try: tmp.unlink()
            except Exception: pass
            if r2.returncode != 0: return {"ok": False, "removed": len(removed), "error": (r2.stderr or r2.stdout)[-300:]}
        return {"ok": True, "removed_count": len(removed), "removed_lines": removed}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def stop_own_services(st):
    log("STOPPING own ops/watchdog/cron/autopilot only; prior experiments untouched")
    pc.write_text_atomic(pc.OPS / "STOP_OPS", f"stop after completion {pc.now_bjt()}\n")
    pc.write_text_atomic(pc.OPS / "STOP_WATCHDOG", f"stop after completion {pc.now_bjt()}\n")
    cr = remove_own_cron()
    log(f"CRON cleanup: {json.dumps(cr, ensure_ascii=False)[:500]}")
    t0 = time.time()
    while time.time() - t0 < 150:
        procs = [p for p in pc.own_processes(("pe_ops.py", "pe_watchdog.py")) if "pe_autopilot.py" not in p["cmd"]]
        if not procs: break
        time.sleep(3)
    alive = [p for p in pc.own_processes(("pe_ops.py", "pe_watchdog.py")) if "pe_autopilot.py" not in p["cmd"]]
    for p in alive:
        cmd = p["cmd"]
        if str(pc.ROOT) not in cmd: continue
        try:
            os.kill(int(p["pid"]), 15); log(f"SIGTERM own pid={p['pid']} {cmd[:120]}")
        except Exception as e: log(f"SIGTERM own failed {p.get('pid')}: {e}")
    time.sleep(3)
    alive2 = [p["cmd"][:160] for p in pc.own_processes(("pe_ops.py", "pe_watchdog.py")) if "pe_autopilot.py" not in p["cmd"]]
    info = {"time": pc.now_bjt(), "cron": cr, "own_ops_watchdog_alive_after_stop": alive2,
            "stop_flags": [str(pc.OPS / "STOP_OPS"), str(pc.OPS / "STOP_WATCHDOG"), str(pc.OPS / "STOP_AUTOPILOT")],
            "baseline_and_bb_untouched": True}
    pc.write_json_atomic(pc.OPS / "stop_status.json", info)
    try:
        pc.append_text(pc.LOGS / "RECOVERY_LOG.md",
                       f"- {pc.now_bjt()} COMPLETED {pc.EXP}: final report/manifest/plots/CSV pushed; own ops/watchdog/autopilot/cron stopped; cron_removed={cr.get('removed_count')}; prior experiments untouched.\n")
    except Exception: pass
    pc.write_text_atomic(pc.OPS / "STOP_AUTOPILOT", f"completed {pc.now_bjt()}\n")
    return info


def task_ready(tid):
    t = pc.task_by_id(tid); rd = Path(t["run_dir"])
    return (rd / "DONE").exists() and pc.count_lines(rd / "history.jsonl") == 6000


def do_stage2(tid, st, ps):
    key = f"2_{tid}"
    if stage_present(ps, key): return True
    if not task_ready(tid): return False
    t = pc.task_by_id(tid)
    rc, out = run_cmd([pc.ROOT / "scripts/pe_export_audit.py", "--task", tid], f"stage2_export_{tid}", timeout=1200)
    if rc != 0:
        log(f"STAGE2 export audit failed {tid} rc={rc} tail={out[-400:]}"); return False
    if tid != "ppo_e":
        dec_p = pc.DATA / f"{tid}_lr5_decision.json"
        dec = pc.read_json(dec_p, {}) or {}
        if not dec:
            # wait ops decision if in progress; if not, run ourselves
            ops_state = pc.read_json(pc.OPS / "state.json", {}) or {}
            ld = (ops_state.get("lr5_decisions") or {}).get(tid) or {}
            if not ld.get("running"):
                rc2, out2 = run_cmd([pc.ROOT / "scripts/pe_lr5_decision.py", "--task", tid], f"stage2_decision_{tid}", timeout=300)
                if rc2 != 0:
                    log(f"STAGE2 decision failed {tid} rc={rc2}"); return False
            else:
                return False
    rc, out = run_cmd([pc.ROOT / "scripts/pe_stage2_report.py", "--task", tid], f"stage2_report_{tid}", timeout=600)
    if rc != 0:
        log(f"STAGE2 report failed {tid} rc={rc} tail={out[-300:]}"); return False
    keys = [f"{t['local_dir']}/history.jsonl.gz", f"{t['local_dir']}/effective_config.json",
            f"{t['local_dir']}/run_meta.json", f"{t['local_dir']}/training_summary.json",
            f"{t['local_dir']}/training_state.json", f"{t['local_dir']}/fresh_origin.json",
            f"{t['local_dir']}/final_buffer_audit.json", f"{t['local_dir']}/training_command.txt",
            f"{t['local_dir']}/checkpoint_manifest.csv", f"{t['local_dir']}/training_audit.json",
            f"{t['local_dir']}/lr_audit.csv", f"{t['local_dir']}/training_export_audit.json",
            f"reports/STAGE2_{tid}_REPORT.md", f"plots/stage2_{tid}_convergence.png",
            f"plots/stage2_{tid}_convergence.pdf", f"plots/source/stage2_{tid}_convergence_source.csv",
            f"data/stage2_{tid}_windows.csv", f"stages/stage2_{tid}.json",
            "scripts/pe_stage2_report.py", "scripts/pe_export_audit.py", "scripts/pe_lr5_decision.py"]
    if tid != "ppo_e":
        keys += ["data/" + f"{tid}_lr5_decision.json", "data/" + f"{tid}_lr5_decision_windows.csv"]
        rep_md = "LR5_DECAY_EVALUATION_DECISION.md" if tid == "ppo_lr5_decay" else "LR5_FIXED_EVALUATION_DECISION.md"
        keys.append(rep_md)
    ok, commit, info = push_stage(key, f"K11-A-PPO-E-LR5 Stage2 {t['name']}: completed 6000-ep training export, convergence plot, stats" +
                                  (" and LR5 closed-loop trigger decision" if tid != "ppo_e" else ""), keys)
    if ok:
        st.setdefault("stage2", {})[tid] = {"commit": commit, "time": pc.now_bjt()}
        save_state(st)
    return ok


def executed_tids(state):
    out = ["ppo_e"]
    for tid in ("ppo_lr5_decay", "ppo_lr5_fixed"):
        if state.get("lr5_decisions", {}).get(tid, {}).get("qualifies") is True:
            out.append(tid)
    return out


def do_stage3(tid, st, ps):
    key = f"3_{tid}"
    if stage_present(ps, key): return True
    state = pc.read_json(pc.OPS / "state.json", {}) or {}
    vj = (state.get("eval_jobs") or {}).get(f"val_seen:{tid}") or {}
    if vj.get("status") != "done": return False
    if not (state.get("c1") or {}).get(tid, {}).get("done"): return False
    rc, out = run_cmd([pc.ROOT / "scripts/pe_closed_loop_analysis.py"], f"stage3_cl_analysis_{tid}", timeout=1800)
    if rc != 0:
        log(f"STAGE3 closed-loop analysis failed rc={rc} tail={out[-400:]}"); return False
    rc, out = run_cmd([pc.ROOT / "scripts/pe_valseen_plots.py"], f"stage3_valseen_plots_{tid}", timeout=600)
    if rc != 0:
        log(f"STAGE3 valseen plots failed rc={rc}"); return False
    keys = [f"dev300/{tid}_dev300_all_candidates.csv", f"dev300/{tid}_dev300_selected_checkpoint.csv",
            f"dev300/{tid}_selected_checkpoint.json", f"dev300/{tid}_dev300_c1_audit.json",
            f"dev300/DEV300_C1_SELECTION_REPORT_{tid}.md",
            f"val_seen/{tid}/journal.jsonl.gz", f"val_seen/{tid}/task_rows.csv.gz",
            f"val_seen/{tid}/complete.json", f"val_seen/{tid}/selected_checkpoint.json",
            "data/val_seen_all_metrics.csv", "data/val_seen_action_distribution.csv",
            "data/val_seen_failure_statistics.csv", "data/val_seen_pareto_front.csv",
            "data/bootstrap_val_seen_paired.csv", "data/val_seen_task_rows_all.csv.gz",
            "data/val_seen_completeness_audit.csv", "data/historical_val_seen_reuse_audit.csv",
            "CLOSED_LOOP_METRICS_AUDIT.md", "plots/fig6_val_seen_closed_loop_bars.png",
            "plots/fig6_val_seen_closed_loop_bars.pdf", "plots/fig7_val_seen_sr_latency_pareto.png",
            "plots/fig7_val_seen_sr_latency_pareto.pdf", "plots/source/fig6_source.csv",
            "plots/source/fig7_source.csv", "plots/plot_manifest.json",
            "scripts/pe_closed_loop_analysis.py", "scripts/pe_valseen_plots.py"]
    for extra in ("data/val_seen_ppo_e_same_expert_analysis.json", "data/val_seen_ppo_e_same_expert_analysis.csv"):
        if (pc.ROOT / extra).exists(): keys.append(extra)
    if tid != "ppo_e":
        keys += ["data/closed_loop_analysis_summary.json", f"data/{tid}_lr5_decision.json", f"data/{tid}_lr5_decision_windows.csv"]
        rep_md = "LR5_DECAY_EVALUATION_DECISION.md" if tid == "ppo_lr5_decay" else "LR5_FIXED_EVALUATION_DECISION.md"
        keys.append(rep_md)
    ok, commit, info = push_stage(key, f"K11-A-PPO-E-LR5 Stage3 {pc.task_by_id(tid)['name']}: C1 selection, Val-Seen 2498 per-task results, metrics, PPO-E behavior diagnostics, comparison figures", keys)
    if ok:
        st.setdefault("stage3", {})[tid] = {"commit": commit, "time": pc.now_bjt()}
        save_state(st)
    return ok


def all_final_ready(state):
    for tid in pc.TASK_ID_ORDER:
        if state.get("tasks", {}).get(tid, {}).get("status") != "done": return False
    for tid in ("ppo_lr5_decay", "ppo_lr5_fixed"):
        if not state.get("lr5_decisions", {}).get(tid, {}).get("done"): return False
    for tid in executed_tids(state):
        if not (state.get("c1") or {}).get(tid, {}).get("done"): return False
        if (state.get("eval_jobs") or {}).get(f"val_seen:{tid}", {}).get("status") != "done": return False
        for ep in pc.CAND_EPISODES:
            if (state.get("eval_jobs") or {}).get(f"dev300:{tid}:ep{ep}", {}).get("status") != "done": return False
    return True


def main():
    pc.ensure_dirs()
    st = load_state()
    if st.get("final_running"):
        log("RESET stale final_running flag from previous autopilot process; will rerun Stage4 pipeline if not completed")
        st["final_running"] = False
    st.setdefault("started_at", pc.now_bjt()); st["pid"] = os.getpid(); st["status"] = "running"
    log(f"PE AUTOPILOT START pid={os.getpid()} experiment={pc.EXP}")
    save_state(st)
    while True:
        try:
            if (pc.OPS / "STOP_AUTOPILOT").exists() and st.get("status") == "completed":
                log("STOP_AUTOPILOT flag detected; exiting"); break
            state = pc.read_json(pc.OPS / "state.json", {}) or {}
            ps = pc.read_json(pc.OPS / "push_status.json", {}) or {}
            # Stage2 per completed training
            for tid in pc.TASK_ID_ORDER:
                if not stage_present(ps, f"2_{tid}") and task_ready(tid):
                    do_stage2(tid, st, ps)
                    ps = pc.read_json(pc.OPS / "push_status.json", {}) or {}
            # Stage3 per completed val_seen
            for tid in executed_tids(state):
                vj = (state.get("eval_jobs") or {}).get(f"val_seen:{tid}") or {}
                if vj.get("status") == "done" and not stage_present(ps, f"3_{tid}"):
                    do_stage3(tid, st, ps)
                    ps = pc.read_json(pc.OPS / "push_status.json", {}) or {}
            # Final stage4
            stage4_done = stage_present(ps, "4_final")
            if stage4_done and st.get("status") == "completed":
                info = stop_own_services(st)
                st["stop_status"] = info; st["finished_at"] = pc.now_bjt(); st["status"] = "completed"
                save_state(st); break
            if all_final_ready(state) and not st.get("final_running"):
                st["final_running"] = True; st["status"] = "final_pipeline"; save_state(st)
                log("ALL FINAL READY; starting Stage4 final pipeline")
                for script, nm, to in [(pc.ROOT / "scripts/pe_export_audit.py", "final_export_audit", 2400),
                                       (pc.ROOT / "scripts/pe_lr5_decision.py", "final_decision_decay", 300),
                                       (pc.ROOT / "scripts/pe_lr5_decision.py", "final_decision_fixed", 300)]:
                    pass
                # ensure both decisions re-generated/up-to-date
                for tid in ("ppo_lr5_decay", "ppo_lr5_fixed"):
                    rc, out = run_cmd([pc.ROOT / "scripts/pe_lr5_decision.py", "--task", tid], f"final_decision_{tid}", timeout=300)
                    if rc != 0:
                        st["final_running"] = False; st["status"] = "final_decision_retry"; save_state(st); time.sleep(30); continue
                for args, nm, to in [([pc.ROOT / "scripts/pe_export_audit.py"], "final_export_audit", 2400),
                                     ([pc.ROOT / "scripts/pe_analysis.py"], "final_analysis", 1800),
                                     ([pc.ROOT / "scripts/pe_closed_loop_analysis.py"], "final_closed_loop_analysis", 1800),
                                     ([pc.ROOT / "scripts/pe_plots.py"], "final_plots", 1200),
                                     ([pc.ROOT / "scripts/pe_report.py"], "final_report", 1200),
                                     ([pc.ROOT / "scripts/pe_finalize.py", "--prepare"], "finalize_prepare", 1200)]:
                    rc, out = run_cmd(args, nm, timeout=to)
                    if rc != 0:
                        log(f"FINAL step {nm} failed rc={rc}: {out[-800:]}")
                        st["final_running"] = False; st["status"] = f"final_{nm}_retry"; save_state(st); time.sleep(30); break
                else:
                    keys4 = ["README.md", "configs/config.json", "CONFIG_CONSISTENCY_AUDIT.md", "config_consistency_audit.csv",
                             "LR5_DECAY_EVALUATION_DECISION.md", "LR5_FIXED_EVALUATION_DECISION.md",
                             "CLOSED_LOOP_METRICS_AUDIT.md", "checkpoint_manifest.csv",
                             "K11A_PPO_E_LR5_FINAL_REPORT.md", "K11A_PPO_E_LR5_COMPLETION_MANIFEST.json",
                             "ACCEPTANCE_CHECKLIST.md", "reports", "scripts", "tests", "audit", "data",
                             "dev300", "val_seen", "plots", "closed_loop", "ppo_e", "ppo_lr5_decay",
                             "ppo_lr5_fixed", "stages", "final_status", "RECOVERY_LOG.md", "monitor/latest.md"]
                    ok, c4, info = push_stage("4", "K11-A-PPO-E-LR5 Stage4 final: three trainings, LR5 decisions, C1/Val-Seen closed loop, analysis, figures 1-7, report, manifest, acceptance", keys4, timeout=2400)
                    if not ok:
                        st["final_running"] = False; st["status"] = "stage4_push_retry"; save_state(st); time.sleep(30); continue
                    st["stage4_commit"] = c4; save_state(st)
                    rc, out = run_cmd([pc.ROOT / "scripts/pe_finalize.py", "--record-results-commit", c4], "finalize_record_results", timeout=600)
                    if rc != 0:
                        st["final_running"] = False; st["status"] = "record_results_retry"; save_state(st); time.sleep(20); continue
                    keys4m = ["K11A_PPO_E_LR5_COMPLETION_MANIFEST.json", "ACCEPTANCE_CHECKLIST.md",
                              "reports/acceptance_checklist.json", "final_status"]
                    ok, c4b, info = push_stage("4_manifest", "K11-A-PPO-E-LR5 Stage4: record verified Stage4 results commit in manifest/acceptance checklist", keys4m, timeout=900)
                    if not ok:
                        st["final_running"] = False; st["status"] = "stage4_manifest_push_retry"; save_state(st); time.sleep(30); continue
                    rc, out = run_cmd([pc.ROOT / "scripts/pe_finalize.py", "--record-final-commit", c4b], "finalize_record_final", timeout=600)
                    if rc != 0:
                        st["final_running"] = False; st["status"] = "record_final_retry"; save_state(st); time.sleep(20); continue
                    keys4f = ["K11A_PPO_E_LR5_COMPLETION_MANIFEST.json", "ACCEPTANCE_CHECKLIST.md",
                              "reports/acceptance_checklist.json", "final_status"]
                    ok, c4c, info = push_stage("4_final", "K11-A-PPO-E-LR5 Stage4 final: completion manifest & acceptance checklist final status", keys4f, timeout=900)
                    if not ok:
                        st["final_running"] = False; st["status"] = "stage4_final_push_retry"; save_state(st); time.sleep(30); continue
                    ps_fin = pc.read_json(pc.OPS / "push_status.json", {}) or {}
                    stg = ps_fin.get("stages") or {}
                    pc.write_json_atomic(pc.FINAL / "final_remote_verified.json", {
                        "time": pc.now_bjt(), "experiment": pc.EXP,
                        "stage1": stg.get("1"), "stage2": {k: v for k, v in stg.items() if str(k).startswith("2")},
                        "stage3": {k: v for k, v in stg.items() if str(k).startswith("3")},
                        "stage4": stg.get("4"), "stage4_manifest": stg.get("4_manifest"), "stage4_final": stg.get("4_final"),
                        "all_remote_verified": all((stg.get(k) or {}).get("remote_verified") for k in ["1", "4", "4_manifest", "4_final"]),
                        "final_commit": c4c})
                    st["stage4_manifest_commit"] = c4b; st["stage4_final_commit"] = c4c; st["status"] = "completed"
                    save_state(st)
                    log(f"STAGE4 ALL PUSHED: 4={c4} 4_manifest={c4b} 4_final={c4c}")
                    info = stop_own_services(st)
                    st["stop_status"] = info; st["finished_at"] = pc.now_bjt(); st["status"] = "completed"; save_state(st)
                    log("PE AUTOPILOT COMPLETED AND EXITING"); break
            save_state(st)
        except Exception as e:
            log(f"AUTOPILOT LOOP EXCEPTION {type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}")
            st["last_error"] = f"{pc.now_bjt()} {type(e).__name__}: {e}"; save_state(st)
        time.sleep(30)


if __name__ == "__main__":
    main()
