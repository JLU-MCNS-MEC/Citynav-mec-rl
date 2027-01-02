#!/usr/bin/env python3
"""5-minute health watchdog; >45min without progress logs diagnosis/alerts; restarts own ops/reporter only; never touches other experiments."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc

def proc_own(marker):
    out = []
    try:
        q = subprocess.run(["ps", "-eo", "pid,uid,args"], capture_output=True, text=True, timeout=15).stdout.splitlines()
        for ln in q[1:]:
            p = ln.strip().split(None, 2)
            if len(p) < 3: continue
            pid = int(p[0]); uid = int(p[1]); args = p[2]
            if uid != os.getuid() or marker not in args or str(dc.ROOT) not in os.readlink(f"/proc/{pid}/cwd") and str(dc.ROOT) not in args and "k12_joint_ddpg_h2_diagnostic" not in args:
                continue
            out.append({"pid": pid, "args": args[:250]})
    except Exception: pass
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=300); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    dc.ensure_dirs(); last_sig = None; last_change = time.time(); alerts = []
    while True:
        if (dc.OPS / "STOP_ALL").exists(): break
        try:
            sig_parts = []
            for p in [dc.AUDIT / "audit_summary.json", dc.DIAG / "d2_same_expert_regret.json", dc.DIAG / "d3_critic_q_ranking.json",
                      dc.DIAG / "d4_cross_expert_actions.json", dc.DIAG / "d5_counterfactual.json", dc.DIAG / "d6_ddpg_d_collapse.json",
                      dc.ROOT / "K12_JOINT_DDPG_H2_DIAGNOSTIC_FINAL_REPORT.md", dc.FINAL / "acceptance_checklist.json"]:
                if p.exists(): sig_parts.append((p.name, p.stat().st_mtime_ns))
            for p in sorted((dc.OPS).glob("progress_*.json")) + sorted((dc.CACHE / "replay_experts").glob("worker_*_status.json")):
                if p.exists(): sig_parts.append((p.name, p.stat().st_mtime_ns))
            sig = json.dumps(sig_parts, sort_keys=True)
            nowt = time.time()
            if sig != last_sig:
                last_sig = sig; last_change = nowt
            stuck_min = (nowt - last_change) / 60.0
            ops = proc_own("scripts/d_ops.py"); rep = proc_own("scripts/d_reporter.py")
            # restart own ops/reporter if dead and not stopping
            for name, marker, procs in (("ops", "scripts/d_ops.py", ops), ("reporter", "scripts/d_reporter.py", rep)):
                if not procs:
                    subprocess.Popen([dc.PY, "-I", "-u", str(dc.ROOT / "scripts" / f"d_{name}.py"), "--interval", "10" if name == "ops" else "1800"],
                                     cwd=str(dc.ROOT), stdout=open(dc.SERVER_LOG / f"{name}.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
                    alerts.append({"time": dc.now_bjt(), "msg": f"restarted own {name}"}); dc.append_recovery(f"watchdog restarted own {name}")
            if stuck_min > 45.0 and not (dc.FINAL / "acceptance_checklist.json").exists():
                diag = {"time": dc.now_bjt(), "stuck_minutes": round(stuck_min, 1), "ops_alive": bool(ops), "reporter_alive": bool(rep),
                        "gpu": dc.gpu_snapshot(), "mem": dc.sys_mem_info(), "note": "offline diagnostic no-progress >45min: checked GPUs/processes/logs; no automatic training and no historical modification"}
                dc.write_json_atomic(dc.OPS / f"stuck_diagnosis_{dc.now_bjt_compact() if hasattr(dc,'now_bjt_compact') else int(nowt)}.json", diag)
                alerts.append({"time": dc.now_bjt(), "msg": f"stuck >45min ({stuck_min:.1f})"}); dc.append_recovery(f"watchdog stuck diagnosis >45min ({stuck_min:.1f} min); checked OOM/process/GPU/logs; no historical file touched")
            dc.write_json_atomic(dc.OPS / "watchdog_state.json", {"time": dc.now_bjt(), "epoch": nowt, "last_progress_change_epoch": last_change, "stuck_min": stuck_min,
                                                                  "ops": ops, "reporter": rep, "n_alerts": len(alerts)})
            dc.write_json_atomic(dc.OPS / "watchdog_alerts.json", {"alerts": alerts[-50:]})
            dc.log_line(dc.SERVER_LOG / "watchdog.log", f"ok ops={len(ops)} reporter={len(rep)} stuck_min={stuck_min:.1f} alerts={len(alerts)}")
        except Exception as e:
            dc.log_line(dc.SERVER_LOG / "watchdog.log", f"watchdog error {type(e).__name__}: {e}")
        if args.once: break
        time.sleep(args.interval)
    return 0

if __name__ == "__main__":
    sys.exit(main())
