#!/usr/bin/env python3
"""Progress/ETA reporter for K10-A Dev-300 / Val-Seen (Chinese prose, no tables)."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from k10a_common import *  # noqa: E402,F403

LOGD = SERVER_LOG_DIR
STATE_P = NEW / "logs/orchestrator_state.json"
HIST_P = NEW / "logs/progress_history.jsonl"
REPORT_P = REPORTS_DIR / "K10A_DEV300_VAL_SEEN_PROGRESS.md"
PROGRESS_JSON = NEW / "logs/progress.json"
START_P = NEW / "logs/run_start.json"
PUB_STATUS = LOGD / "git_push_status.json"
REQUESTED = LOGD / "finalize_requested.json"
FINAL_MARK = LOGD / "FINAL_K10A_PUBLISHED"
ALGO_ORDER = ["dqn", "ppo", "ddpg", "sac", "td3"]
FIXED_ORDER = ["min_latency", "max_quality_sr", "weighted05_sr"]


def bjt_now():
    return datetime.now(timezone(timedelta(hours=8)))


def bjt_str(dt=None):
    return (dt or bjt_now()).strftime("%Y-%m-%d %H:%M:%S")


def run_cmd(cmd, timeout=15):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        return subprocess.CompletedProcess(cmd, 99, "", str(e))


def journal_count(path):
    p = Path(path)
    if not p.exists():
        return 0
    try:
        return sum(1 for ln in open(p, "rb") if ln.strip())
    except Exception:
        return 0


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default if default is not None else {}


def tail_nonempty(path, n=200):
    try:
        lines = [x for x in Path(path).read_text(errors="replace").splitlines() if x.strip()]
        return lines[-n:]
    except Exception:
        return []


def get_start_time():
    if START_P.exists():
        d = load_json(START_P, {})
        if d.get("started_at_ts"):
            return float(d["started_at_ts"]), d.get("started_at_bjt")
    # fallback first orchestrator log timestamp or now
    lines = tail_nonempty(NEW / "logs/orchestrator.log", 1)
    st = time.time()
    try:
        with open(NEW / "logs/orchestrator.log") as f:
            first = f.readline().strip()
        if first.startswith("["):
            ds = first[1:first.index("]")]
            dt = datetime.strptime(ds, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=8)))
            st = dt.timestamp()
    except Exception:
        pass
    return st, datetime.fromtimestamp(st, timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def query_gpus():
    r = run_cmd(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu",
                 "--format=csv,noheader,nounits"])
    out = {}
    for ln in (r.stdout or "").splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) >= 7:
            try:
                i = int(parts[0])
                out[i] = {"index": i, "name": parts[1], "used_mib": float(parts[2]), "total_mib": float(parts[3]),
                          "free_mib": float(parts[4]), "util_pct": float(parts[5]), "temp_c": float(parts[6])}
            except Exception:
                pass
    return out


def ps_workers():
    r = run_cmd(["ps", "-u", str(os.getuid()), "-o", "pid=,args="])
    out = []
    for ln in (r.stdout or "").splitlines():
        if "eval_worker.py" not in ln:
            continue
        try:
            pid = int(ln.strip().split(None, 1)[0]); args = ln.strip().split(None, 1)[1]
        except Exception:
            continue
        def get(flag):
            m = re.search(rf"{re.escape(flag)}\s+(\S+)", args)
            return m.group(1) if m else None
        jid = get("--job-id"); outarg = get("--out"); dev = get("--device") or ""
        try:
            gpu = int(dev.split(":")[1]) if ":" in dev else None
        except Exception:
            gpu = None
        if jid and outarg and str(outarg).startswith(str(NEW)):
            out.append({"pid": pid, "job_id": jid, "out": outarg, "gpu": gpu,
                        "strategy": get("--strategy"), "split": get("--split"),
                        "episode": get("--episode")})
    return out


def compute_status():
    now = time.time()
    now_dt = bjt_now()
    start_ts, start_bjt = get_start_time()
    elapsed = max(now - start_ts, 0)
    sel = load_json(MANIFESTS_DIR / "K10A_SELECTED_CHECKPOINTS.json", {}).get("selected", {})
    reuse = load_json(DATA_DIR / "k10a_fixed_policy_reuse_audit.json", {})
    state = load_json(STATE_P, {})
    jobs = state.get("jobs", {}) if isinstance(state, dict) else {}
    workers = ps_workers()
    gpus = query_gpus()
    algo_status = {}
    total_completed = 0
    total_expected = 13500 + 12490
    dev_completed = 0
    val_completed = 0
    dev_remaining = 0
    val_remaining = 0
    for algo in ALGOS:
        ck_done = []
        ck_metrics = {}
        for ep in CANDIDATE_EPISODES:
            d = DEV300_DIR / algo / f"ep{ep:04d}"
            cj = d / "complete.json"
            jc = journal_count(d / "journal.jsonl")
            if cj.exists():
                try:
                    cd = json.loads(cj.read_text())
                    if cd.get("audit_pass") and int(cd.get("n_rows", 0)) == 300:
                        ck_done.append(ep)
                        ck_metrics[ep] = cd.get("metrics", {})
                except Exception:
                    pass
                cnt = 300
            else:
                cnt = min(jc, 300)
            # count completed formal task records capped at 300 only if complete; otherwise partial counted for throughput/progress
            dev_completed += cnt
            dev_remaining += max(300 - cnt, 0)
        best_ep = None; best_r = None
        if ck_done:
            best_ep = max(ck_done, key=lambda e: (float(ck_metrics[e].get("avg_reward", -1e18)), -int(e)))
            # tie lower ep: iterate sorted ascending strict >
            best_ep = None; best_r = None
            for ep in sorted(ck_done):
                r = float(ck_metrics[ep]["avg_reward"])
                if best_r is None or r > best_r:
                    best_r = r; best_ep = ep
        # running dev300 job for this algo
        running_ep = None; running_cur = 0; running_pid = None; running_gpu = None
        for w in workers:
            if w["job_id"].startswith(f"dev300:{algo}:"):
                running_ep = int(w["episode"]) if w.get("episode") else None
                running_pid = w["pid"]; running_gpu = w["gpu"]
                running_cur = min(journal_count(Path(w["out"]) / "journal.jsonl"), 300)
        if running_ep is None:
            # check state running job maybe worker not yet in ps? infer from jobs
            for jid, j in jobs.items():
                if jid.startswith(f"dev300:{algo}:") and j.get("status") == "running":
                    running_ep = j.get("episode"); running_pid = j.get("pid"); running_gpu = j.get("gpu")
                    running_cur = min(journal_count(Path(j["out"]) / "journal.jsonl"), 300)
        # selected best from manifest if present
        selected_ep = sel.get(algo, {}).get("episode")
        selected_reward = sel.get(algo, {}).get("dev300_metrics", {}).get("dev300_avg_reward")
        # val_seen
        vj = VAL_SEEN_DIR / algo / "journal.jsonl"
        vcnt = min(journal_count(vj), 2498)
        val_completed += vcnt
        val_remaining += max(2498 - vcnt, 0)
        val_done = (VAL_SEEN_DIR / algo / "complete.json").exists() and vcnt == 2498
        vmetrics = load_json(VAL_SEEN_DIR / algo / "metrics.json", {}) if val_done else {}
        cr = float(ck_metrics[running_ep]["avg_reward"]) if (running_ep is not None and running_ep in ck_metrics) else None
        algo_status[algo] = {
            "display": ALGO_DISPLAY[algo],
            "dev300_completed": len(ck_done),
            "dev300_expected": 9,
            "running_episode": running_ep,
            "running_completed": running_cur,
            "running_expected": 300,
            "running_pid": running_pid,
            "running_gpu": running_gpu,
            "best_episode": selected_ep if selected_ep is not None else best_ep,
            "best_reward": selected_reward if selected_reward is not None else best_r,
            "selected": algo in sel,
            "selected_episode": selected_ep,
            "val_seen_completed": vcnt,
            "val_seen_expected": 2498,
            "val_seen_done": val_done,
            "val_seen_metrics": vmetrics,
        }
    # fixed
    fixed_status = {}
    for k in FIXED_ORDER:
        disp = FIXED_DISPLAY[k]
        reused = bool(reuse.get("policies", {}).get(k, {}).get("reused"))
        vj = VAL_SEEN_DIR / k / "journal.jsonl"
        vcnt = journal_count(vj)
        m = load_json(VAL_SEEN_DIR / k / "metrics.json", {})
        fixed_status[k] = {"display": disp, "reused": reused, "n": vcnt,
                           "done": vcnt == 2498 and bool(m), "avg_reward": m.get("avg_reward"),
                           "sr": m.get("sr")}
        if reused and vcnt == 2498:
            val_completed += 2498; val_remaining += 0
        else:
            val_remaining += max(2498 - vcnt, 0); val_completed += vcnt
    # User follow-up supplemental Val-Seen Episode-5000 controls.
    supp_algos = [a for a in ALGOS if a in sel and int(sel.get(a, {}).get("episode", 0)) != 5000]
    supp_expected = len(supp_algos) * 2498
    supp_completed = 0
    supp_status = {}
    for algo in supp_algos:
        d = NEW / "val_seen_ep5000" / algo
        cnt = min(journal_count(d / "journal.jsonl"), 2498)
        complete = (d / "complete.json").exists() and cnt == 2498
        m = load_json(d / "metrics.json", {}) if complete else {}
        supp_status[algo] = {"display": ALGO_DISPLAY[algo], "n": cnt, "expected": 2498,
                             "done": complete, "metrics": m,
                             "dev300_selected_episode": sel.get(algo, {}).get("episode"),
                             "supplement_checkpoint_episode": 5000}
        supp_completed += cnt
    supp_remaining = max(supp_expected - supp_completed, 0)
    total_completed = dev_completed + val_completed + supp_completed
    total_remaining = dev_remaining + val_remaining + supp_remaining
    # Overall stage.
    final_pub = FINAL_MARK.exists()
    if final_pub:
        stage = "已完成（最终报告与远端验证已发布）"
    elif REQUESTED.exists() or (NEW / "logs/orchestrator.log").exists() and ("ALL FORMAL JOBS DONE" in "\n".join(tail_nonempty(NEW / "logs/orchestrator.log", 50))):
        stage = "最终独立复核、报告生成与GitHub发布阶段"
    elif dev_remaining == 0 and (val_remaining > 0 or supp_remaining > 0):
        stage = ("Val-Seen 正式闭环测试阶段（含用户追加 Episode 5000 补充对照）" if supp_expected > 0 else "Val-Seen 正式闭环测试阶段")
    elif any(algo_status[a]["val_seen_completed"] > 0 for a in ALGOS):
        stage = "Dev-300 筛选与 Val-Seen 并行阶段"
    else:
        stage = "Dev-300 checkpoint 筛选阶段"
    # Throughput estimate from history.
    hist = []
    try:
        if HIST_P.exists():
            for ln in HIST_P.read_text().splitlines()[-500:]:
                try:
                    hist.append(json.loads(ln))
                except Exception:
                    pass
    except Exception:
        pass
    rate_per_min = None
    # Use recent delta ~10-30min if enough.
    if hist:
        now_rec = {"ts": now, "completed": total_completed, "dev_completed": dev_completed, "val_completed": val_completed}
        # find oldest record within last 45 min but at least 3 min old
        candidates = [h for h in hist if now - float(h.get("ts", now)) >= 180]
        if candidates:
            old = min(candidates, key=lambda h: abs((now - float(h["ts"])) - 1200))
            dt = now - float(old["ts"])
            if dt >= 120:
                rate_per_min = max((total_completed - int(old["completed"])) / dt * 60.0, 0.0)
    elapsed_min = elapsed / 60.0
    if (rate_per_min is None or rate_per_min <= 0.1) and elapsed_min >= 3 and total_completed > 0:
        rate_per_min = total_completed / elapsed_min
    if rate_per_min is None or rate_per_min <= 0.1:
        # initial estimate from measured smoke: ~16 tasks/min/worker, 3 workers
        rate_per_min = 45.0
        rate_source = "初始估计（单卡实测约16任务/分钟×3卡）"
    else:
        rate_source = "按已观测吞吐动态估计"
    def eta_of(rem):
        if rem <= 0:
            return "0分钟（已完成）"
        if rate_per_min <= 1e-6:
            return "无法估计"
        mins = rem / rate_per_min
        return f"约 {mins:.0f} 分钟（约 {mins/60:.2f} 小时）"
    # Stage ETAs: approximate by remaining formal tasks at current total throughput.
    eta_dev = eta_of(dev_remaining)
    eta_val = eta_of(val_remaining + supp_remaining)
    eta_all = eta_of(total_remaining)
    if final_pub:
        eta_dev = eta_val = eta_all = "0分钟（已完成）"
    # GPU assignment info
    gpu_lines = {}
    for g in sorted(gpus):
        info = gpus[g]
        own = [w for w in workers if w["gpu"] == g]
        if own:
            who = "; ".join(f"{w['job_id']}（PID {w['pid']}）" for w in own)
        else:
            who = "本实验当前无评测进程"
        gpu_lines[g] = {
            **info, "workers": own, "who": who,
        }
    # Anomalies recent from recovery log tail 2 and failed jobs
    rec_lines_all = tail_nonempty(REPORTS_DIR / "K10A_DEV300_VAL_SEEN_RECOVERY_LOG.md", 20)
    rec_lines = [x for x in rec_lines_all if x.strip().startswith("- ") and "16:25（北京时间）" not in x
                 and any(w in x for w in ("Watchdog", "TERM", "OOM", "CUDA", "失败", "异常", "重试", "恢复", "修正"))]
    failed_now = [jid for jid, j in jobs.items() if j.get("status") == "pending" and int(j.get("attempts", 0)) > 0 and j.get("last_error")]
    recent_anom = []
    if failed_now:
        recent_anom.append("等待按完整任务边界自动续评：" + "；".join(f"{x}（{jobs[x].get('last_error')}）" for x in failed_now[:4]))
    if rec_lines:
        recent_anom.append("最近恢复记录：" + "；".join(x[2:][:240] for x in rec_lines[-2:]))
    if not recent_anom:
        recent_anom = ["无异常"]
    # GitHub sync state
    push = load_json(PUB_STATUS, {})
    pubd = load_json(NEW / "logs/publish_daemon_status.json", {})
    gh = f"最近推送成功={push.get('last_success')}，时间={push.get('last_success_time')}，commit={str(push.get('last_success_commit') or '')[:12]}，远端={str(push.get('remote_commit') or '')[:12]}，错误={push.get('last_error')}；发布守护进程状态={pubd.get('state')}（请求 {pubd.get('request')}）"
    result = {
        "time_bjt": bjt_str(now_dt), "elapsed_sec": elapsed, "elapsed_text": f"{int(elapsed//3600)}小时{int((elapsed%3600)//60)}分{int(elapsed%60)}秒",
        "start_bjt": start_bjt, "stage": stage, "rate_per_min": rate_per_min, "rate_source": rate_source,
        "dev_completed": dev_completed, "dev_expected": 13500, "val_completed": val_completed, "val_expected": 19984,
        "supplement_completed": supp_completed, "supplement_expected": supp_expected,
        "supplement_status": supp_status,
        "total_completed": total_completed, "total_expected": 40978, "total_remaining": total_remaining,
        "eta_dev300": eta_dev, "eta_val_seen": eta_val, "eta_overall": eta_all,
        "algorithms": algo_status, "fixed_policies": fixed_status, "gpus": gpu_lines,
        "anomalies": recent_anom, "github": gh, "selected": sel,
        "final_published": final_pub,
    }
    # Append snapshot history (avoid duplicates under 20s).
    try:
        last = hist[-1] if hist else None
        if last is None or now - float(last.get("ts", 0)) >= 30:
            with open(HIST_P, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": now, "time": result["time_bjt"], "completed": total_completed,
                                    "dev_completed": dev_completed, "val_completed": val_completed,
                                    "rate_per_min": rate_per_min}, ensure_ascii=False) + "\n")
    except Exception:
        pass
    write_json_atomic(PROGRESS_JSON, result)
    # Write Markdown prose report (no tables).
    L = []
    L.append("# K10-A Dev-300 及 Val-Seen 闭环测试进展")
    L.append("")
    L.append(f"北京时间：{result['time_bjt']}")
    L.append(f"开始时间：{start_bjt}；已运行时间：{result['elapsed_text']}")
    L.append(f"当前整体阶段：{stage}")
    L.append(f"整体进度：Dev-300 已完成 {dev_completed}/13500 条策略-任务记录（45 个候选 checkpoint × 300）；Val-Seen 正式八策略已完成 {val_completed}/19984 条（5 DRL×2498 + 3 固定策略×2498，其中固定策略 7494 条为已验证历史结果复用并完成 K10-A 重算）；用户追加补充 Val-Seen Episode 5000 对照已完成 {supp_completed}/{supp_expected} 条；合计 {total_completed}/40978 条。当前吞吐约 {rate_per_min:.2f} 条任务/分钟（{rate_source}）。")
    L.append("")
    for algo in ALGOS:
        s = algo_status[algo]
        cur_ep = s["running_episode"]
        if cur_ep is not None:
            cur_txt = f"当前正在评测 Episode {cur_ep}，当前 checkpoint 已完成 {s['running_completed']}/300 条任务"
        else:
            cur_txt = "当前无运行中的 Dev-300 候选（等待调度或该算法已全部完成）"
        best_txt = (f"当前最佳 Episode {s['best_episode']}，当前最佳 K10-A 平均奖励 {s['best_reward']:.9f}"
                    if s["best_episode"] is not None else "当前最佳 Episode 尚未产生")
        if s["selected"]:
            vt = f"Val-Seen 已完成 {s['val_seen_completed']}/2498" + ("（已完成）" if s["val_seen_done"] else "")
            sel_txt = f"已锁定 Dev-300 选中 Episode {s['selected_episode']}"
        else:
            vt = f"Val-Seen 已完成 {s['val_seen_completed']}/2498（尚未解锁，等待 9/9 候选筛选完成）"
            sel_txt = "尚未锁定最佳 checkpoint"
        L.append(f"{s['display']}：Dev-300 已完成 {s['dev300_completed']}/9 个 checkpoint；{cur_txt}；{best_txt}；{sel_txt}；{vt}。")
    L.append("")
    fix_parts = []
    for k in FIXED_ORDER:
        fs = fixed_status[k]
        if fs["reused"] and fs["done"]:
            fix_parts.append(f"{fs['display']}：已复用历史有效 Val-Seen 逐任务结果并完成 K10-A 奖励重算（2498/2498，平均奖励 {fs['avg_reward']:.6f}，SR {fs['sr']*100:.2f}%）")
        elif fs["reused"]:
            fix_parts.append(f"{fs['display']}：复用审计通过，正在/等待离线重算（{fs['n']}/2498）")
        else:
            fix_parts.append(f"{fs['display']}：历史复用条件未满足，正在重新测评（{fs['n']}/2498）")
    L.append("三种固定策略：" + "；".join(fix_parts) + "。")
    L.append("")
    if supp_status:
        sp_parts = []
        for algo in supp_algos:
            ss = supp_status[algo]
            if ss["done"] and ss.get("metrics"):
                mm = ss["metrics"]
                sp_parts.append(f"{ss['display']} Dev-300选中Episode {ss['dev300_selected_episode']}，补充Episode 5000 Val-Seen已完成 2498/2498（平均奖励 {mm.get('avg_reward', 0):.6f}，SR {mm.get('sr', 0)*100:.2f}%，成功单步 {mm.get('success_avg_single_step_latency_ms', 0):.2f} ms，成功累积 {mm.get('success_avg_cumulative_latency_s', 0):.3f} s）")
            else:
                sp_parts.append(f"{ss['display']} 补充Episode 5000 Val-Seen已完成 {ss['n']}/2498")
        L.append("用户追加补充 Val-Seen Episode 5000 对照测试（仅对Dev-300选中Episode非5000的算法，独立目录不改变正式结果）：" + "；".join(sp_parts) + "。")
        L.append("")
    else:
        L.append("用户追加补充 Val-Seen Episode 5000 对照测试：当前无需补充或无选中清单。")
        L.append("")
    for g in sorted(gpu_lines):
        gi = gpu_lines[g]
        L.append(f"GPU{g}：当前 {gi['who']}；显存占用 {gi['used_mib']:.0f}/{gi['total_mib']:.0f} MiB；GPU利用率 {gi['util_pct']:.0f}%；温度 {gi['temp_c']:.0f}℃。")
    L.append("")
    L.append("当前异常及处理情况：" + "；".join(result["anomalies"]) + "。")
    L.append(f"Dev-300 阶段预计完成时间：{eta_dev}。")
    L.append(f"全部 Val-Seen 预计完成时间：{eta_val}。")
    L.append(f"整体预计完成时间：{eta_all}（按当前吞吐动态估计，后续每 30 分钟按实际速度校准）。")
    L.append(f"GitHub 同步状态：{gh}。")
    L.append("")
    REPORT_P.write_text("\n".join(L), encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()
    if not args.loop:
        r = compute_status()
        print("\n".join(REPORT_P.read_text().splitlines()))
        return 0
    pidf = NEW / "logs/progress.pid"
    pidf.write_text(str(os.getpid()))
    while True:
        try:
            compute_status()
        except Exception as e:
            try:
                with open(NEW / "logs/progress_error.log", "a") as f:
                    f.write(f"{bjt_str()} {type(e).__name__}: {e}\n")
            except Exception:
                pass
        if (LOGD / "STOP_SERVICES").exists():
            break
        time.sleep(max(args.interval, 5))
    try:
        pidf.unlink()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
