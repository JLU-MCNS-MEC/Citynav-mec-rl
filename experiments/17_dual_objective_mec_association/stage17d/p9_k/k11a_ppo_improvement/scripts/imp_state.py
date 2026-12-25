#!/usr/bin/env python3
"""Status, ETA and 30-minute progress report generation for K11-A PPO improvement."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import imp_common as ic

RUN_ROOT = ic.SERVER_ROOT
TRAIN_DIRS = {v: RUN_ROOT / "runs" / v for v in ("A", "B", "C")}
DEV_DIRS = {v: RUN_ROOT / "dev300" / v for v in ("A", "B", "C")}
VAL_DIRS = {v: RUN_ROOT / "val_seen" / v for v in ("A", "B", "C")}
OPS_DIR = RUN_ROOT / "ops"
LOG_DIR = ic.SERVER_LOG
REPORTS = ic.ROOT / "reports"
SLOG = LOG_DIR / "reports"
for d in (RUN_ROOT, OPS_DIR, LOG_DIR, SLOG, REPORTS):
    d.mkdir(parents=True, exist_ok=True)
REPORT_STATE = SLOG / "last_report.json"
OP_HEARTBEAT = OPS_DIR / "ops_heartbeat.json"
WATCHDOG_STATE = OPS_DIR / "watchdog_state.json"


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def tail_lines(path, n=100, chunk=1024 * 1024):
    p = Path(path)
    if not p.exists():
        return []
    size = p.stat().st_size
    with open(p, "rb") as f:
        f.seek(max(0, size - min(size, chunk * max(1, n // 20))))
        data = f.read()
    lines = data.decode("utf-8", "replace").splitlines()
    return lines[-n:]


def gpu_snapshot():
    out = {"time": ic.now_bjt(), "gpus": [], "compute_apps": [], "error": None}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        uuid_map = {}
        for ln in q.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 8:
                g = {"index": int(parts[0]), "name": parts[1], "uuid": parts[2],
                     "util_pct": float(parts[3]), "mem_used_mib": float(parts[4]),
                     "mem_total_mib": float(parts[5]), "mem_free_mib": float(parts[6]),
                     "temp_c": float(parts[7])}
                out["gpus"].append(g); uuid_map[parts[2]] = g["index"]
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        for ln in a.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 4:
                out["compute_apps"].append({"gpu_index": uuid_map.get(parts[0]), "pid": int(float(parts[1])),
                                            "process_name": parts[2], "used_memory_mib": float(parts[3])})
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def ancestor_pids():
    anc = set()
    try:
        pid = os.getpid()
        while pid and pid > 1:
            anc.add(pid)
            txt = Path(f"/proc/{pid}/stat").read_text()
            after = txt.rsplit(")", 1)[1].split()
            pid = int(after[1])
    except Exception:
        pass
    return anc


def own_proc_scan(markers=("imp_train.py", "imp_dev300_screen.py", "imp_eval_worker.py", "imp_ops.py",
                           "imp_watchdog.py", "imp_analysis.py", "imp_plot.py", "imp_report.py", "imp_finalize.py")):
    """Own-uid processes whose cmdline matches this experiment's scripts."""
    anc = ancestor_pids()
    out = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        if int(p.name) in anc:
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
            if not raw:
                continue
            if raw.lstrip().startswith("/bin/bash") or "shell-snapshots" in raw:
                continue
            if any(m in raw for m in markers) and "k11a_ppo_improvement" in raw:
                out.append({"pid": int(p.name), "cmd": raw.strip()[:500]})
            elif any(m in raw for m in ("imp_train.py", "imp_dev300_screen.py", "imp_eval_worker.py", "imp_ops.py", "imp_watchdog.py")):
                # scripts may be launched with relative paths from cwd; confirm cwd
                try:
                    cwd = os.readlink(f"/proc/{p.name}/cwd")
                    if "k11a_ppo_improvement" in cwd or "k11a_ppo_improvement" in raw:
                        out.append({"pid": int(p.name), "cmd": raw.strip()[:500]})
                except Exception:
                    pass
        except Exception:
            continue
    return out


def pid_alive(pid, marker=None):
    if not pid:
        return False
    try:
        p = Path(f"/proc/{int(pid)}")
        if not p.exists():
            return False
        raw = (p / "cmdline").read_bytes().decode("utf-8", "replace").replace("\x00", " ")
        if marker and marker not in raw:
            return False
        if os.stat(p).st_uid != os.getuid():
            return False
        return True
    except Exception:
        return False


def history_tail_metrics(hdir: Path, window=100):
    lines = tail_lines(hdir / "history.jsonl", n=window, chunk=1024 * 1024 * 2)
    rows = []
    for ln in lines:
        try:
            rows.append(json.loads(ln))
        except Exception:
            pass
    if not rows:
        return None
    rows = rows[-window:]
    n = len(rows)
    rew = [float(r.get("actual_episode_reward", 0.0)) for r in rows]
    sr = [1.0 if r.get("success") else 0.0 for r in rows]
    ls = [float(r["avg_single_step_latency_ms"]) for r in rows if r.get("success") and r.get("avg_single_step_latency_ms") is not None]
    last = rows[-1]
    return {
        "n": n, "episode": int(last.get("episode", 0)),
        "reward_mean": float(sum(rew) / n), "sr_mean": float(sum(sr) / n),
        "success_latency_mean_ms": (float(sum(ls) / len(ls)) if ls else None),
        "last_episode": int(last.get("episode", 0)),
        "last_reward": float(last.get("actual_episode_reward", 0.0)),
        "last_success": bool(last.get("success")),
        "last_success_latency_ms": (float(last["avg_single_step_latency_ms"]) if last.get("success") and last.get("avg_single_step_latency_ms") is not None else None),
        "last_actor_loss": last.get("actor_loss"), "last_critic_loss": last.get("critic_loss"),
        "last_entropy": last.get("entropy"), "last_approx_kl": last.get("approx_kl"),
        "last_clip_fraction": last.get("clip_fraction"),
        "last_physical_ranking_loss": last.get("physical_ranking_loss"),
        "last_weighted_physical_loss": last.get("weighted_physical_loss"),
        "last_same_expert_hit": last.get("same_expert_min_latency_hit_rate"),
        "last_same_expert_regret": last.get("same_expert_latency_regret"),
        "last_dominance_violation": last.get("dominance_violation_rate"),
        "last_prior_agreement": last.get("ppo_raga_action_agreement_rate"),
        "last_prior_correction": last.get("prior_correction_rate"),
        "last_residual_norm": last.get("residual_logit_norm"),
        "last_success_ev": last.get("success_explained_variance"),
        "last_latency_ev": last.get("latency_explained_variance"),
        "last_combined_ev": last.get("combined_explained_variance", last.get("critic_explained_variance")),
        "last_success_vloss": last.get("success_value_loss"), "last_latency_vloss": last.get("latency_value_loss"),
        "last_combined_vloss": last.get("combined_value_loss"),
        "last_update_index": last.get("updates"),
    }


def training_group_state(v: str):
    hdir = TRAIN_DIRS[v]
    out = {"variant": ic.VARIANT_MAP[v], "variant_key": v, "dir": str(hdir),
           "status": "pending", "done": (hdir / "DONE").exists()}
    prog = read_json(hdir / "progress.json", None)
    tm = history_tail_metrics(hdir, 100)
    tm10 = history_tail_metrics(hdir, 10)
    if prog:
        out.update({"status": "running" if not out["done"] else "done",
                    "episode": prog.get("episode"), "total": prog.get("total_episodes", ic.EPISODES),
                    "global_step": prog.get("global_step"), "updates": prog.get("updates"),
                    "elapsed_sec": prog.get("elapsed_sec"),
                    "episodes_per_min": prog.get("episodes_per_min"),
                    "eta_sec": prog.get("eta_sec"), "updated_at": prog.get("updated_at")})
    if tm:
        out["m100"] = tm
    if tm10:
        out["m10"] = tm10
    if out["done"]:
        summ = read_json(hdir / "training_summary.json", {}) or {}
        out["status"] = "done"
        out["episode"] = summ.get("final_episode", ic.EPISODES)
        out["total"] = ic.EPISODES
        out["updates"] = summ.get("n_updates", out.get("updates"))
        out["training_summary"] = summ
    else:
        # process check via pidfile/state
        pid = None
        st = read_json(OPS_DIR / "state.json", {}) or {}
        tr = st.get("train", {}).get(v, {})
        if tr.get("pid") and pid_alive(tr["pid"], "imp_train.py"):
            pid = tr["pid"]
        if pid is None:
            for o in own_proc_scan():
                if "imp_train.py" in o["cmd"] and (f" --variant {v} " in o["cmd"] or f"--variant {ic.VARIANT_MAP[v]}" in o["cmd"]) and str(hdir) in o["cmd"]:
                    pid = o["pid"]; break
        out["pid"] = pid
        if pid is not None:
            out["status"] = "running"
        elif tm:
            out["status"] = "exited_or_waiting"
        # reflect explicit ops waiting/error states (e.g., group A waiting for safe GPU0 memory)
        ost = read_json(OPS_DIR / "state.json", {}) or {}
        ot = (ost.get("train") or {}).get(v) or {}
        if ot.get("status") in ("waiting_gpu_memory", "code_error", "blocked_error", "numeric_failure") and pid is None:
            out["status"] = ot.get("status")
            out["waiting_free_mib"] = ot.get("waiting_free_mib")
            out["last_error"] = ot.get("last_error")
    return out


def dev_group_state(v: str):
    droot = DEV_DIRS[v]
    out = {"variant": ic.VARIANT_MAP[v], "variant_key": v, "root": str(droot), "done": (droot / "SCREEN_DONE").exists()}
    sp = read_json(droot / "screen_progress.json", {}) or {}
    episodes = ic.CONFIG["evaluation"]["checkpoint_episodes"]
    statuses = sp.get("status", {})
    n_done = sum(1 for e in episodes if statuses.get(str(e), {}).get("status") == "done")
    out["candidates_done"] = n_done
    out["candidates_total"] = len(episodes)
    out["candidate_status"] = statuses
    # C1 selected
    sel = read_json(ic.ROOT / "dev300" / f"{ic.VARIANT_MAP[v]}_selected_checkpoint.json", None)
    if sel:
        out["selected_checkpoint"] = sel
    # best among complete
    best = None
    for e in episodes:
        comp = read_json(droot / f"ep{e}" / "complete.json", None)
        if not comp or not comp.get("metrics"):
            continue
        met = comp["metrics"]
        cand = {"episode": e, "avg_reward": met.get("avg_reward"), "sr": met.get("sr"),
                "l_succ": met.get("success_avg_single_step_latency_ms"),
                "swse": met.get("swse"), "lcsr_120": met.get("lcsr_120")}
        if best is None or cand["avg_reward"] > best["avg_reward"]:
            best = cand
    if best:
        out["best_so_far"] = best
    running = next((st for st in statuses.values() if st.get("status") == "running"), None)
    if running:
        out["running"] = running
        out["eta_sec"] = running.get("eta_sec")
    elif out["done"]:
        out["eta_sec"] = 0
    out["pid"] = None
    st = read_json(OPS_DIR / "state.json", {}) or {}
    dp = st.get("screen", {}).get(v, {})
    if dp.get("pid") and pid_alive(dp["pid"], "imp_dev300_screen.py"):
        out["pid"] = dp["pid"]
    return out


def val_group_state(v: str):
    vdir = VAL_DIRS[v]
    out = {"variant": ic.VARIANT_MAP[v], "variant_key": v, "dir": str(vdir), "done": (vdir / "DONE").exists()}
    st = read_json(vdir / "state.json", {}) or {}
    comp = read_json(vdir / "complete.json", None)
    sel = read_json(ic.ROOT / "dev300" / f"{ic.VARIANT_MAP[v]}_selected_checkpoint.json", None)
    out["selected_checkpoint"] = sel
    if st:
        out["completed"] = st.get("completed_tasks", 0)
        out["total"] = ic.CONFIG["evaluation"]["val_seen_n"]
        out["eta_sec"] = st.get("eta_sec")
        out["rate_per_min"] = st.get("rate_per_min")
    elif out["done"]:
        out["completed"] = ic.CONFIG["evaluation"]["val_seen_n"]
        out["total"] = ic.CONFIG["evaluation"]["val_seen_n"]
    if comp:
        out["metrics"] = comp.get("metrics")
        out["extra_diag"] = comp.get("extra_diag")
        out["done"] = bool(comp.get("audit_pass"))
    if not out.get("completed"):
        out.setdefault("total", ic.CONFIG["evaluation"]["val_seen_n"])
        out.setdefault("completed", 0)
    out["pid"] = None
    ops_st = read_json(OPS_DIR / "state.json", {}) or {}
    vp = ops_st.get("val", {}).get(v, {})
    if vp.get("pid") and pid_alive(vp["pid"], "imp_eval_worker.py"):
        out["pid"] = vp["pid"]
    return out


def partial_val_metrics(v: str):
    jp = VAL_DIRS[v] / "journal.jsonl"
    if not jp.exists():
        return None
    rows = []
    try:
        with open(jp, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        rows.append(json.loads(ln))
                    except Exception:
                        pass
    except Exception:
        return None
    if not rows:
        return None
    try:
        met = ic.compute_metrics(rows)
        return {"n_partial": len(rows), "avg_reward": met.get("avg_reward"), "sr": met.get("sr"),
                "success_latency_ms": met.get("success_avg_single_step_latency_ms"),
                "success_cumulative_ms": met.get("success_avg_cumulative_latency_ms"),
                "sle_swse": met.get("swse"), "lcsr_120": met.get("lcsr_120")}
    except Exception:
        return None


def build_status(trigger="manual", report_text=False):
    gpu = gpu_snapshot()
    own = own_proc_scan()
    state_st = read_json(OPS_DIR / "state.json", {}) or {}
    groups = {}
    for v in ("A", "B", "C"):
        groups[v] = {"train": training_group_state(v), "dev300": dev_group_state(v),
                     "val_seen": val_group_state(v)}
    # overall stage
    n_train_done = sum(1 for v in groups if groups[v]["train"]["done"])
    n_dev_done = sum(1 for v in groups if groups[v]["dev300"]["done"])
    n_val_done = sum(1 for v in groups if groups[v]["val_seen"]["done"])
    if n_val_done == 3:
        stage = "all_val_seen_done_analysis_pending"
    elif n_train_done == 3 and (OPS_DIR / "ALL_TRAINING_DONE.json").exists():
        stage = "training_complete_closed_loop_skipped"
    elif n_train_done == 3 and n_dev_done == 3:
        stage = "val_seen_running_or_done"
    elif n_train_done >= 1:
        stage = "training_and_dev300_transition"
    else:
        stage = "training"
    start = read_json(OPS_DIR / "start.json", {}) or {}
    start_epoch = float(start.get("started_epoch", time.time()))
    elapsed = time.time() - start_epoch
    status = {
        "schema": "k11a_ppo_improvement_status_v1", "generated_at": ic.now_bjt(),
        "generated_epoch": time.time(), "trigger": trigger,
        "started_at": start.get("started_at"), "elapsed_sec": elapsed, "elapsed_h": elapsed / 3600.0,
        "stage": stage, "progress_pct": round(100.0 * (n_train_done + n_dev_done + n_val_done) / 9.0, 1),
        "n_train_done": n_train_done, "n_dev_done": n_dev_done, "n_val_done": n_val_done,
        "groups": groups, "gpu": gpu, "own_processes": own,
        "watchdog": read_json(WATCHDOG_STATE, {}) or {},
        "ops": read_json(OP_HEARTBEAT, {}) or {},
        "git_push": read_json(OPS_DIR / "push_status.json", {}) or {},
        "eta": {
            "train_eta_sec": {v: groups[v]["train"].get("eta_sec") for v in ("A", "B", "C")},
            "dev_eta_sec": {v: groups[v]["dev300"].get("eta_sec") for v in ("A", "B", "C")},
            "val_eta_sec": {v: groups[v]["val_seen"].get("eta_sec") for v in ("A", "B", "C")},
        },
    }
    ic.write_json_atomic(OPS_DIR / "status_runtime.json", status)
    ic.write_json_atomic(ic.ROOT / "progress.json", status)
    lines = [
        "# K11-A-PPO-Improvement STATUS", "",
        f"- 生成时间：{ic.now_bjt()}",
        f"- 累计运行：{elapsed/3600.0:.2f} h；当前阶段：{stage}；阶段计数：train {n_train_done}/3, dev300 {n_dev_done}/3, val_seen {n_val_done}/3",
        "",
    ]
    for v in ("A", "B", "C"):
        tr = groups[v]["train"]; dv = groups[v]["dev300"]; vl = groups[v]["val_seen"]
        m = tr.get("m100") or {}
        lines += [
            f"## {ic.VARIANT_MAP[v]}",
            f"- train: status={tr['status']} ep={tr.get('episode')}/{tr.get('total')} pid={tr.get('pid')} "
            f"M100 reward={m.get('reward_mean')} SR={m.get('sr_mean')} L_succ={m.get('success_latency_mean_ms')} ETA={tr.get('eta_sec')}",
            f"- dev300: {dv['candidates_done']}/{dv['candidates_total']} candidates done, best={dv.get('best_so_far')}, selected={dv.get('selected_checkpoint')}",
            f"- val_seen: {vl.get('completed')}/{vl.get('total')} done={vl['done']} pid={vl.get('pid')} metrics={vl.get('metrics')}",
        ]
    lines += ["", "## GPU", ""]
    for g in gpu["gpus"]:
        lines.append(f"- GPU{g['index']} {g['name']}: util={g['util_pct']}% mem={g['mem_used_mib']:.0f}/{g['mem_total_mib']:.0f}MiB free={g['mem_free_mib']:.0f}MiB temp={g['temp_c']}C")
    lines += ["", "## Own experiment processes", ""]
    for o in own:
        lines.append(f"- pid={o['pid']} cmd=`{o['cmd'][:200]}`")
    if not own:
        lines.append("- none")
    ic.write_text_atomic(ic.ROOT / "STATUS.md", "\n".join(lines) + "\n")
    if report_text:
        rep = build_report(status)
        ts = time.strftime("%Y%m%d_%H%M%S")
        ic.write_text_atomic(REPORTS / "PROGRESS_LATEST.md", rep)
        ic.write_text_atomic(REPORTS / f"PROGRESS_REPORT_{ts}.md", rep)
        ic.write_text_atomic(SLOG / "PROGRESS_LATEST.md", rep)
        ic.write_text_atomic(SLOG / f"PROGRESS_REPORT_{ts}.md", rep)
        ic.write_json_atomic(REPORT_STATE, {"time": ic.now_bjt(), "epoch": time.time(), "trigger": trigger})
    return status


def build_report(status=None):
    if status is None:
        status = build_status(trigger="report")
    g = status["groups"]; gpu = status["gpu"]
    lines = [
        "# K11-A PPO 改进实验自动进展报告", "",
        f"【当前时间】{ic.now_bjt()}",
        f"【累计运行时间】{status['elapsed_h']:.2f} h（{status['elapsed_sec']/60.0:.1f} min）",
        f"【当前实验阶段】{status['stage']}；阶段完成计数 train {status['n_train_done']}/3, dev300 {status['n_dev_done']}/3, val_seen {status['n_val_done']}/3",
        "- 用户最新指令（2026-12-25）：仅需完成训练，不开展 Dev-300 C1 / Val-Seen 闭环验证；ops/autopilot 已按 training-only 模式跳过闭环评测。", "",
        "【训练进度】",
    ]
    for v in ("A", "B", "C"):
        tr = g[v]["train"]; m = tr.get("m100") or {}
        extra = ""
        if v == "A":
            extra = f" Physical ranking loss={m.get('last_physical_ranking_loss')}; Same-expert regret={m.get('last_same_expert_regret')}"
        elif v == "B":
            extra = f" Prior agreement rate={m.get('last_prior_agreement')}; Residual norm={m.get('last_residual_norm')}"
        else:
            extra = f" Success Critic loss={m.get('last_success_vloss')}; Latency Critic loss={m.get('last_latency_vloss')}; Combined EV={m.get('last_combined_ev')}"
        ep = tr.get("episode")
        total = tr.get("total", ic.EPISODES)
        lines.append(f"- {ic.VARIANT_MAP[v]}: {ep if ep is not None else '-'} / {total} Episode; status={tr['status']}; "
                     f"Reward M100={m.get('reward_mean')}; SR M100={m.get('sr_mean')}; Successful Step Latency M100={m.get('success_latency_mean_ms')};{extra}; "
                     f"预计训练完成 ETA={tr.get('eta_sec')} s")
    lines += ["", "【Dev-300 C1 筛选】"]
    for v in ("A", "B", "C"):
        dv = g[v]["dev300"]
        lines.append(f"- {ic.VARIANT_MAP[v]}: 已完成候选 {dv['candidates_done']}/{dv['candidates_total']}；最佳当前 checkpoint={dv.get('best_so_far')}；选中={dv.get('selected_checkpoint')}；ETA={dv.get('eta_sec')} s")
    lines += ["", "【Val-Seen 测试】"]
    for v in ("A", "B", "C"):
        vl = g[v]["val_seen"]
        pm = partial_val_metrics(v) if not vl.get("metrics") and vl.get("completed") else None
        met = vl.get("metrics") or pm or {}
        lines.append(f"- {ic.VARIANT_MAP[v]}: {vl.get('completed', 0)}/{vl.get('total', 2498)} 任务；done={vl['done']}；"
                     f"average reward={met.get('avg_reward')}; SR={met.get('sr')}; successful single-step latency={met.get('success_latency_ms', met.get('success_avg_single_step_latency_ms'))}; SLE={met.get('sle_swse', met.get('swse'))}; ETA={vl.get('eta_sec')} s")
    lines += ["", "【GPU 使用情况】"]
    for gg in gpu["gpus"]:
        ours = [a for a in gpu["compute_apps"] if a["gpu_index"] == gg["index"] and a["pid"] in {o["pid"] for o in status["own_processes"]}]
        others = [a for a in gpu["compute_apps"] if a["gpu_index"] == gg["index"] and a["pid"] not in {o["pid"] for o in status["own_processes"]}]
        lines.append(f"- GPU{gg['index']}: util={gg['util_pct']}% mem={gg['mem_used_mib']:.0f}/{gg['mem_total_mib']:.0f}MiB free={gg['mem_free_mib']:.0f}MiB temp={gg['temp_c']}C; ours={[(a['pid'], round(a['used_memory_mib'])) for a in ours]}; others={[(a['pid'], a['process_name'], round(a['used_memory_mib'])) for a in others[:4]]}")
    lines += ["", "【预计完成时间】"]
    for v in ("A", "B", "C"):
        lines.append(f"- {ic.VARIANT_MAP[v]}: 训练 ETA={g[v]['train'].get('eta_sec')} s；Dev-300 ETA={g[v]['dev300'].get('eta_sec')} s；Val-Seen ETA={g[v]['val_seen'].get('eta_sec')} s")
    lines += [
        f"- 全部实验及 GitHub 推送最终 ETA：将在三组训练/Dev-300/Val-Seen 完成后按实际吞吐动态更新（当前阶段={status['stage']}）",
        "", "【异常与修复记录】",
        f"- watchdog: {json.dumps(status.get('watchdog', {}), ensure_ascii=False)[:1200]}",
        f"- ops: {json.dumps(status.get('ops', {}), ensure_ascii=False)[:800]}",
        "", "【GitHub 步态】",
        f"- {json.dumps(status.get('git_push', {}), ensure_ascii=False)[:800]}",
        "", "说明：以上均为真实进程/日志/GPU 扫描值；未完成阶段不伪造结果。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--report", action="store_true"); ap.add_argument("--trigger", default="manual")
    args = ap.parse_args()
    st = build_status(trigger=args.trigger, report_text=args.report)
    print(json.dumps({"ok": True, "stage": st["stage"], "progress_pct": st["progress_pct"],
                      "n_train_done": st["n_train_done"], "n_dev_done": st["n_dev_done"], "n_val_done": st["n_val_done"]}, ensure_ascii=False))
