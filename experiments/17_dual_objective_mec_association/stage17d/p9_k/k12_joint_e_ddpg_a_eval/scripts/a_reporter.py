#!/usr/bin/env python3
"""K12-Joint-E-DDPG-A-Eval 30-minute progress reporter (required template).

Writes reports/PROGRESS_LATEST.md, appends reports/PROGRESS_LOG.md, reports/reporter_heartbeat.json.
Reads only own experiment state/journals plus read-only GPU snapshot; never touches other experiments.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import a_common as dc
ROOT = dc.ROOT
STATE_PATH = dc.OPS / "ops_state.json"; LOG_PATH = dc.SERVER_LOG / "reporter.log"
INTERVAL = float(dc.CONFIG.get("reporting", {}).get("interval_sec", 1800))


def log(msg):
    line = f"{dc.now_bjt()} {msg}"
    try:
        Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)


def fmt(v, nd=4, dash="—"):
    try: return dash if v is None else f"{float(v):.{nd}f}"
    except Exception: return dash


def f2(v): return fmt(v, 2)
def f4(v): return fmt(v, 4)
def f6(v): return fmt(v, 6)
def pct2(v): return "—" if v is None else f"{float(v)*100:.2f}%"


def live_metrics(rd):
    jp = Path(rd) / "journal.jsonl"
    comp = dc.read_json(Path(rd) / "complete.json", {}) or {}
    if comp.get("metrics"): return comp["metrics"], int(comp.get("n_rows", 0) or 0), True
    rows = dc.read_journal(jp, drop_partial=True) if jp.exists() else []
    if not rows: return None, 0, False
    try: m = dc.compute_metrics(rows)
    except Exception: return None, len(rows), False
    return m, len(rows), False


def reporter_text():
    st = dc.read_json(STATE_PATH, {}) or {}
    wd = dc.read_json(dc.OPS / "watchdog_alerts.json", {}) or {}
    wstate = dc.read_json(dc.OPS / "watchdog_state.json", {}) or {}
    push = dc.read_json(dc.ROOT / "logs" / "git_push_status.json", {}) or {}
    push_ops = dc.read_json(dc.OPS / "push_status.json", {}) or {}
    if not push: push = push_ops
    jobs = st.get("jobs", {}) or {}
    gpus = {int(x["index"]): x for x in dc.get_gpu_snapshot()}
    now = dc.now_bjt()
    # current stage
    stage_raw = st.get("stage", "not_started")
    stage_map = {"dev300": "Dev-300 C1 checkpoint筛选（正在评测/等待GPU）", "selecting_c1": "Dev-300 完成，正在执行 C1 选择",
                 "val_seen": "Val-Seen 完整闭环测试（单进程 2498 任务）", "val_analysis": "Val-Seen 完成，正在分析聚合",
                 "pipeline_done": "全部计算与分析完成，等待Stage推送/图表/最终报告；见独立服务状态"}
    stage_txt = stage_map.get(stage_raw, str(stage_raw))
    # dev progress
    dev_jobs = {int(j["episode"]): j for j in jobs.values() if j.get("kind") == "dev300"}
    dev_done_tasks = 0; dev_total_tasks = 1800; dev_rates = []
    dev_lines = []
    all_dev_done = True
    for ep in dc.EPS:
        j = dev_jobs.get(ep)
        if not j:
            dev_lines.append(f"- Ep{ep}：0/300（未创建）"); all_dev_done = False; continue
        rd = Path(j["run_dir"]); m, n, closed = live_metrics(rd)
        if (rd / "DONE").exists() and n == 300: n = 300
        n = min(int(n or 0), 300)
        dev_done_tasks += n
        status = j.get("status")
        if status == "completed" and (rd / "DONE").exists(): pass
        else: all_dev_done = False
        rate = (j.get("progress") or {}).get("journal_tasks_per_min") or (j.get("progress") or {}).get("tasks_per_min")
        if status == "running" and rate: dev_rates.append(float(rate))
        eta_txt = "已完成" if status == "completed" else (f"速率 {float(rate):.2f} tasks/min" if status == "running" and rate else ("等待GPU" if status in ("pending", "retry") else status))
        gpu_txt = f" GPU{j.get('gpu')}" if status == "running" and j.get("gpu") is not None else ""
        dev_lines.append(f"- Ep{ep}：{n}/300（{status}{gpu_txt}；{eta_txt}）")
    total_rate = sum(dev_rates) if dev_rates else None
    dev_remaining = max(dev_total_tasks - dev_done_tasks, 0)
    if all_dev_done: dev_eta = "已完成"
    elif total_rate and total_rate > 0: dev_eta = f"{dev_remaining/float(total_rate):.1f} 分钟（按当前并行总速率 {total_rate:.2f} tasks/min）"
    else: dev_eta = "等待GPU资源/暂无可测算速度（每约5分钟检查一次空闲显存，满足条件自动启动）"
    # C1 results (never lock before all 6 done)
    c1_lines = []
    c1_rows = []
    c1_sel = dc.read_json(dc.DEV / "c1_selected_checkpoint.json", {}) or {}
    try:
        import csv
        p = dc.DEV / "c1_ranking_ddpg_a.csv"
        if p.exists():
            with open(p, newline="", encoding="utf-8") as f: c1_rows = list(csv.DictReader(f))
    except Exception: c1_rows = []
    c1_by_ep = {int(float(r["episode"])): r for r in c1_rows if r.get("episode")}
    for ep in dc.EPS:
        r = c1_by_ep.get(ep)
        if r:
            sel_mark = " ★C1入选" if str(r.get("selected", "")).lower() in ("true", "1") and all_dev_done else ""
            c1_lines.append(f"- Ep{ep}：Reward {fmt(r.get('avg_reward'),6)}，SR {fmt(r.get('sr_pct'),2)}%，Latency {fmt(r.get('success_avg_single_step_latency_ms'),2)} ms，SLE {fmt(r.get('sle'),4)}{sel_mark}")
            continue
        j = dev_jobs.get(ep)
        if j:
            rd = Path(j["run_dir"]); m, n, closed = live_metrics(rd)
            if m and n >= 300 and (rd / "DONE").exists():
                c1_lines.append(f"- Ep{ep}：Reward {fmt(m.get('avg_reward'),6)}，SR {fmt(m.get('sr_pct'),2)}%，Latency {fmt(m.get('success_avg_single_step_latency_ms'),2)} ms，SLE {fmt(m.get('sle'),4)}")
            elif m and n > 0:
                c1_lines.append(f"- Ep{ep}：评测中 {n}/300（暂定值，不作为C1锁定）：Reward {fmt(m.get('avg_reward'),4)}，SR {fmt(m.get('sr_pct'),2)}%，Latency {fmt(m.get('success_avg_single_step_latency_ms'),2)} ms，SLE {fmt(m.get('sle'),4)}")
            else:
                c1_lines.append(f"- Ep{ep}：尚无结果（{j.get('status','pending')}）")
    if not all_dev_done:
        c1_lock = "- 状态：六个候选点尚未全部完成，按规则暂不锁定最终 checkpoint。"
    else:
        sel_ep = c1_sel.get("selected_episode") or (c1_sel.get("by_algorithm", {}) or {}).get("ddpg_a", {}).get("selected_episode")
        sm = c1_sel.get("selected_metrics") or (c1_sel.get("by_algorithm", {}) or {}).get("ddpg_a", {}).get("selected_metrics", {})
        c1_lock = f"- C1 最终选中：Ep{sel_ep}（Reward {fmt(sm.get('dev300_c1_score', sm.get('avg_reward')),8)}，SR {fmt(sm.get('sr_pct'),2)}%，Latency {fmt(sm.get('success_avg_single_step_latency_ms'),2)} ms，SLE {fmt(sm.get('sle'),6)}；规则=最大Dev-300平均奖励，平局SR高→时延低→Ep小；未使用Val-Seen/SLE）"
    # Val progress
    val_jobs = {int(j["episode"]): j for j in jobs.values() if j.get("kind") == "val_seen"}
    val_lines = []; val_done_tasks = 0; val_rate = None; val_eta = "尚未启动（等待C1完成后自动启动）"; val_metrics_txt = "—"
    val_ep = st.get("selected_episode") or c1_sel.get("selected_episode") or (c1_sel.get("by_algorithm", {}) or {}).get("ddpg_a", {}).get("selected_episode")
    if val_ep is not None and int(val_ep) in val_jobs:
        j = val_jobs[int(val_ep)]; rd = Path(j["run_dir"]); m, n, closed = live_metrics(rd); n = min(int(n or 0), 2498)
        val_done_tasks = n; status = j.get("status")
        rate = (j.get("progress") or {}).get("journal_tasks_per_min") or (j.get("progress") or {}).get("tasks_per_min")
        if status == "running" and rate: val_rate = float(rate)
        if (rd / "DONE").exists() and n == 2498 or status == "completed" and m:
            val_eta = "已完成"
            if m: val_metrics_txt = f"Reward {fmt(m.get('avg_reward'),6)}，SR {fmt(m.get('sr_pct'),4)}%，单步时延 {fmt(m.get('success_avg_single_step_latency_ms'),4)} ms，累积时延 {fmt(m.get('success_avg_cumulative_latency_ms'),4)} ms，SLE {fmt(m.get('sle'),6)}"
        else:
            val_eta = f"{max(2498-n,0)/val_rate:.1f} 分钟（速率 {val_rate:.2f} tasks/min）" if val_rate else ("等待GPU资源/启动中" if status in ("pending", "retry") else status)
            if m and n > 0:
                val_metrics_txt = f"暂定（{n}/2498）：Reward {fmt(m.get('avg_reward'),4)}，SR {fmt(m.get('sr_pct'),2)}%，单步时延 {fmt(m.get('success_avg_single_step_latency_ms'),2)} ms，SLE {fmt(m.get('sle'),4)}（未完成前不是正式结果）"
        val_lines.append(f"- 选中checkpoint：Ep{int(val_ep)}；任务进度：{n}/2498（{status}）")
        val_lines.append(f"- 当前速度：{f2(val_rate)+' tasks/min' if val_rate else '暂无（未运行/启动中）'}")
        val_lines.append(f"- 当前统计结果：{val_metrics_txt}")
        val_lines.append(f"- 预计 Val-Seen 完成时间：{val_eta}")
    else:
        val_lines += ["- 当前完成任务数/2498：0/2498（尚未启动）", "- 当前测试速度：暂无", "- 当前阶段统计结果：暂无", f"- 预计Val-Seen完成时间：{val_eta}"]
    completed_total = dev_done_tasks + val_done_tasks
    percent = completed_total / 4298.0 * 100.0
    # GPU
    own_gpu = {}
    for j in jobs.values():
        if j.get("status") == "running" and j.get("gpu") is not None: own_gpu[int(j["gpu"])] = j
    glines = []
    for gi in (0, 1, 2):
        g = gpus.get(gi, {})
        util = g.get("utilization_pct"); used = g.get("memory_used_mib"); total = g.get("memory_total_mib"); free = g.get("memory_free_mib")
        if gi in own_gpu:
            j = own_gpu[gi]; task = f"{j.get('job_id')} [本实验]"
        else:
            task = "其他任务（非本实验）" if ((used or 0) > 800 or (util or 0) > 0) else "空闲（无本实验任务）"
        glines.append(f"GPU{gi}：")
        glines.append(f"当前任务：{task}")
        glines.append(f"- 利用率：{fmt(util,0)}%")
        glines.append(f"- 显存使用/总显存：{fmt(used,0)}/{fmt(total,0)} MiB（剩余 {fmt(free,0)} MiB）")
    # alerts / recovery
    alerts = []
    _sel_ok = bool(st.get("selected_episode") or (dc.DEV / "c1_selected_checkpoint.json").exists())
    for a in (st.get("alerts") or [])[-3:]:
        msg_a = str(a.get("msg", a))
        if _sel_ok and "C1 selection failed" in msg_a: continue
        if st.get("analysis_done") and "Val-Seen analysis failed" in msg_a: continue
        alerts.append(msg_a)
    for a in ([wd.get("alerts")] if isinstance(wd.get("alerts"), list) else []): pass
    wda = wd.get("alerts") if isinstance(wd, dict) else None
    if isinstance(wda, list) and wda: alerts.extend([str(x) for x in wda[-3:]])
    elif wda: alerts.append(str(wda))
    try:
        rec_events = [ln.strip() for ln in (ROOT / "RECOVERY_LOG.md").read_text(encoding="utf-8").splitlines() if ln.startswith("## ")]
        n_rec = len(rec_events)
    except Exception: n_rec = 0
    alert_txt = "无" if not alerts else "；".join(alerts)[-700:]
    push_obj = {"last_stage": push.get("last_stage"), "last_commit": push.get("last_commit"), "remote_verified": push.get("remote_verified"), "time": push.get("time")}
    # next plan and overall ETA
    if st.get("pipeline_done"):
        next_plan = "进入Stage推送（Stage1/Stage2/Stage3）、七算法对比、关联/资源分析、图表、最终报告、最终验收与清理"
        overall_eta = "计算阶段已完成；剩余分析/推送/报告约数十分钟"
    elif stage_raw == "dev300":
        next_plan = "继续Dev-300 C1六个checkpoint评测（完成一个自动启动下一个，空闲显存满足安全阈值即启动）"
        overall_eta = "Dev-300 ETA：" + dev_eta + "；随后Val-Seen单进程2498任务及分析（待实测速度动态更新）"
    elif stage_raw in ("selecting_c1", "val_seen", "val_analysis"):
        next_plan = "Val-Seen完成后自动聚合、七算法对比、图表、报告与分阶段GitHub推送"
        overall_eta = "Val-Seen ETA：" + val_eta + "；之后分析与推送约数十分钟"
    else:
        next_plan = "等待调度器状态更新"
        overall_eta = "动态更新"
    L = ["【K12-Joint-E-DDPG-A-Eval进度汇报】", "", f"时间：{now}（北京时间）", "",
         "一、当前阶段", "", f"- 当前北京时间：{now}",
         f"- 当前执行阶段：{stage_txt}",
         f"- 总体完成进度：{completed_total}/4298（{percent:.2f}%；Dev-300 {dev_done_tasks}/1800 + Val-Seen {val_done_tasks}/2498）", "",
         "二、GPU资源", ""]
    for i in range(3):
        L.extend(glines[i * 4:(i + 1) * 4]); L.append("")
    L += ["三、Dev-300进度", ""] + dev_lines + [f"- 合计完成数量/1800：{dev_done_tasks}/1800（{dev_done_tasks/1800*100:.2f}%）",
          f"- 当前测试速度：{'、'.join(f'active {len(dev_rates)} workers 合计 {total_rate:.2f} tasks/min' for _ in [0]) if total_rate else '暂无（等待GPU/未运行）'}",
          f"- 预计Dev-300完成时间：{dev_eta}", "",
          "四、C1筛选结果", ""] + c1_lines + [c1_lock, "",
          "五、Val-Seen进度", ""] + val_lines + ["",
          "六、整体状态", "",
          f"- 当前异常情况：{alert_txt}",
          f"- 自动检查及修正情况：RECOVERY_LOG事件条目={n_rec}；watchdog最近心跳={wstate.get('last_heartbeat_time', '—')}；ops心跳stage={st.get('stage')}",
          f"- GitHub阶段性推送状态：{json.dumps(push_obj, ensure_ascii=False)}",
          f"- 下一阶段计划：{next_plan}",
          f"- 预计全部完成时间：{overall_eta}", ""]
    return "\n".join(L)


def write_report():
    txt = reporter_text()
    dc.write_text_atomic(dc.REPORTS / "PROGRESS_LATEST.md", txt)
    with open(dc.REPORTS / "PROGRESS_LOG.md", "a", encoding="utf-8") as f:
        f.write(txt + "\n" + "=" * 80 + "\n")
    dc.write_json_atomic(dc.REPORTS / "reporter_heartbeat.json", {"timestamp": time.time(), "time": dc.now_bjt(), "pid": os.getpid()})
    return txt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=INTERVAL); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    dc.ensure_dirs()
    if args.once:
        print(write_report()); return 0
    log(f"a_reporter started pid={os.getpid()} interval={args.interval}s")
    while True:
        if (dc.OPS / "STOP_OPS").exists():
            log("STOP_OPS found; exiting"); break
        try:
            write_report(); log("report written 30-min schedule")
        except Exception as e:
            log(f"reporter error: {type(e).__name__}: {e}")
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
