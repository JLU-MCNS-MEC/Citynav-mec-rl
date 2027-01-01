#!/usr/bin/env python3
"""K12-Joint-DDPG-Hyperparam 30-minute progress reporter (required template)."""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import h_common as hc
ROOT = hc.ROOT
STATE_PATH = hc.OPS / "ops_state.json"; LOG_PATH = hc.SERVER_LOG / "reporter.log"
INTERVAL = float(hc.CONFIG.get("reporting", {}).get("interval_sec", 1800))


def log(msg):
    line = f"{hc.now_bjt()} {msg}"
    try:
        Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)


def fmt(v, n=4, dash="暂无"):
    try: return dash if v is None else f"{float(v):.{n}f}"
    except Exception: return dash


def metrics_window(rows):
    if not rows: return {}
    rew = [float(r.get("actual_episode_reward", r.get("episode_reward", 0.0))) for r in rows]
    succ = [1.0 if r.get("success") else 0.0 for r in rows]
    lats = []
    for r in rows:
        if r.get("success"):
            v = r.get("success_single_step_latency_ms")
            if v is None: v = r.get("avg_single_step_latency_ms")
            if v is not None and math.isfinite(float(v)): lats.append(float(v))
    pw = [float(r["mean_power_w"]) for r in rows if isinstance(r.get("mean_power_w"), (int, float)) and math.isfinite(float(r["mean_power_w"]))]
    bw = [float(r["mean_bandwidth_hz"]) / 1e6 for r in rows if isinstance(r.get("mean_bandwidth_hz"), (int, float)) and math.isfinite(float(r["mean_bandwidth_hz"]))]
    return {"n": len(rows), "reward": sum(rew) / len(rew), "sr": sum(succ) / len(succ),
            "latency_ms": (sum(lats) / len(lats) if lats else None),
            "power_w": (sum(pw) / len(pw) if pw else None), "bandwidth_mhz": (sum(bw) / len(bw) if bw else None)}


def group_block(g, st, gpus):
    j = (st.get("jobs") or {}).get(f"train_{g}", {}) or {}
    hp = hc.history_path(g)
    rows = hc.tail_jsonl(hp, n=520, max_bytes=12_000_000) if hp.exists() else []
    n_hist = hc.count_lines(hp) if hp.exists() else 0
    ep = int(rows[-1].get("episode", 0)) if rows else 0
    last = rows[-1] if rows else {}
    r100 = metrics_window(rows[-100:]); r500 = metrics_window(rows[-500:])
    rate = last.get("throughput_ep_per_min")
    if rate is None and rows and last.get("cumulative_elapsed_sec"):
        try: rate = float(last.get("cumulative_elapsed_sec") and (ep * 60.0 / float(last["cumulative_elapsed_sec"])))
        except Exception: rate = None
    status = j.get("status", "pending")
    if status == "completed" or ep >= 6000: eta = "已完成"
    elif rate and float(rate) > 0 and status == "running": eta = f"{(6000 - ep) / float(rate):.1f} 分钟（约 {(6000 - ep) / float(rate) / 60.0:.2f} 小时，按最近吞吐 {float(rate):.2f} ep/min）"
    elif status in ("pending", "retry"): eta = "等待GPU资源（每约5分钟检查空闲显存；满足安全阈值自动启动/恢复）"
    else: eta = "暂无足够数据准确估计（训练启动/加载中）"
    gpu = j.get("gpu") if status == "running" else None
    return j, ep, rows, r100, r500, rate, eta, gpu, n_hist


def build_report():
    st = hc.read_json(STATE_PATH, {}) or {}
    wd = hc.read_json(hc.OPS / "watchdog_alerts.json", {}) or {}
    ws = hc.read_json(hc.OPS / "watchdog_state.json", {}) or {}
    push = hc.read_json(hc.ROOT / "logs/git_push_status.json", {}) or hc.read_json(hc.OPS / "push_status.json", {}) or {}
    gpus = {int(x["index"]): x for x in hc.get_gpu_snapshot()}
    now = hc.now_bjt(); jobs = st.get("jobs") or {}
    stage = st.get("stage", "initializing")
    stage_txt = {"training": "H1/H2/H3 训练阶段（2×2超参数对照；仅训练，不进行Dev-300/Val-Seen）", "pipeline_done": "H1/H2/H3 全部6000轮训练已完成；后续Stage2统一分析/绘图/报告/推送"}.get(stage, str(stage))
    # GPU sections
    own_gpu = {}
    for j in jobs.values():
        if j.get("status") == "running" and j.get("gpu") is not None: own_gpu[int(j["gpu"])] = j
    L = ["【K12-Joint-DDPG-Hyperparam进展】", "", "一、当前时间及实验阶段。", "",
         f"- 当前北京时间：{now}", f"- 当前实验阶段：{stage_txt}", "", "二、GPU资源：", ""]
    for gi in (0, 1, 2):
        x = gpus.get(gi, {})
        if gi in own_gpu:
            j = own_gpu[gi]; task = f"{j.get('group','').upper()} {j.get('label')} 训练 [本实验] (pid {j.get('pid')})"
        else:
            used = x.get("memory_used_mib") or 0; util = x.get("utilization_pct") or 0
            task = "其他任务（非本实验）" if (used > 800 or util > 0) else "空闲（无本实验任务）"
        L += [f"GPU{gi}：", f"- 当前任务：{task}", f"- GPU利用率：{fmt(x.get('utilization_pct'), 0)}%",
              f"- 显存使用量/总量：{fmt(x.get('memory_used_mib'), 0)}/{fmt(x.get('memory_total_mib'), 0)} MiB（剩余 {fmt(x.get('memory_free_mib'), 0)} MiB）", ""]
    total_ep = 0; rates = []
    blocks = {}
    for g in hc.GROUPS:
        j, ep, rows, r100, r500, rate, eta, gpu, n_hist = group_block(g, st, gpus)
        blocks[g] = (j, ep, rows, r100, r500, rate, eta, gpu, n_hist)
        total_ep += min(ep, 6000)
        if j.get("status") == "running" and rate: rates.append(float(rate))
    roman = {"h1": ("三、H1 Batch128 LR5e-5：", "H1 Batch128 LR5e-5"), "h2": ("四、H2 Batch64 LR1e-4：", "H2 Batch64 LR1e-4"), "h3": ("五、H3 Batch128 LR1e-4：", "H3 Batch128 LR1e-4")}
    for g in hc.GROUPS:
        title, name = roman[g]; j, ep, rows, r100, r500, rate, eta, gpu, n_hist = blocks[g]
        status = j.get("status", "pending")
        def val(d, k, n=4, suffix=""):
            v = d.get(k) if d else None
            return (fmt(v, n) + suffix) if v is not None else "暂无足够数据"
        L += [title, ""]
        L.append(f"- 当前Episode/6000：{ep}/6000（状态：{status}{'，GPU'+str(gpu) if gpu is not None else ''}；历史记录 {n_hist} 条）")
        L.append(f"- 训练速度：{fmt(rate, 2) + ' ep/min' if rate else '暂无（未运行/加载中/等待GPU）'}")
        L.append(f"- 最近100轮奖励：{val(r100, 'reward', 4)}" + (f"（n={r100.get('n')}）" if r100 else ""))
        L.append(f"- 最近500轮奖励：{val(r500, 'reward', 4)}" + (f"（n={r500.get('n')}）" if r500 else ""))
        L.append(f"- SR（最近500轮/可用记录）：{val(r500, 'sr', 4) if r500.get('sr') is not None else '暂无足够数据'}" + (f"（{r500.get('sr')*100:.2f}%）" if r500.get('sr') is not None else ""))
        L.append(f"- 成功单步时延：{val(r500, 'latency_ms', 2, ' ms')}")
        L.append(f"- 平均功率及带宽：{val(r500, 'power_w', 4, ' W')}；{val(r500, 'bandwidth_mhz', 3, ' MHz')}")
        L.append(f"- 预计完成时间：{eta}"); L.append("")
    percent = total_ep / 18000.0 * 100.0
    if st.get("pipeline_done"): overall_eta = "训练已全部完成；后续统一分析/9图/最终报告/推送/验收约数十分钟"
    elif rates:
        remaining = 18000 - total_ep
        overall_eta = f"{remaining / sum(rates):.1f} 分钟（约 {remaining / sum(rates) / 60.0:.2f} 小时，按当前运行组总吞吐 {sum(rates):.2f} ep/min 动态估计；等待GPU的组启动后会更新）"
    else: overall_eta = "等待GPU资源启动/暂无足够速度数据，无法准确估计"
    alerts = []
    try:
        from datetime import datetime as _dt
        now_dt = _dt.strptime(hc.now_bjt(), "%Y-%m-%d %H:%M:%S")
        for a in (st.get("alerts") or [])[-10:]:
            try:
                at = _dt.strptime(str(a.get("time", "")), "%Y-%m-%d %H:%M:%S")
                if (now_dt - at).total_seconds() <= 900: alerts.append(str(a.get("msg", a)))
            except Exception: alerts.append(str(a.get("msg", a)))
    except Exception:
        alerts = [str(a.get("msg", a)) for a in (st.get("alerts") or [])[-3:]]
    alerts = alerts[-3:]
    wda = wd.get("alerts") if isinstance(wd, dict) else None
    _wd_recent = False
    try:
        from datetime import datetime as _dt
        _wd_recent = (_dt.strptime(hc.now_bjt(), "%Y-%m-%d %H:%M:%S") - _dt.strptime(str(wd.get("time", "")), "%Y-%m-%d %H:%M:%S")).total_seconds() <= 600
    except Exception: _wd_recent = False
    if _wd_recent and isinstance(wda, list) and wda: alerts.extend([str(x) for x in wda[-3:]])
    elif _wd_recent and wda: alerts.append(str(wda))
    alert_txt = "无" if not alerts else "；".join(alerts)[-900:]
    try:
        nrec = len([l for l in (ROOT / "RECOVERY_LOG.md").read_text(encoding="utf-8").splitlines() if l.startswith("## ")])
    except Exception: nrec = 0
    push_obj = {"last_stage": push.get("last_stage"), "last_commit": push.get("last_commit"), "remote_verified": push.get("remote_verified"), "time": push.get("time")}
    if st.get("pipeline_done"): next_plan = "全部训练完成：执行Stage2四组统一统计/交互分析/9图/最终报告/推送与最终验收"
    else:
        pend = [g for g in hc.GROUPS if jobs.get(f"train_{g}", {}).get("status") != "completed"]
        next_plan = f"继续监控/恢复训练 {pend}；每组完成6000轮后立即独立导出并推送Stage1；全部完成后执行Stage2统一分析与Stage3验收"
    L += ["六、整体进度：", "", f"- 当前完成Episode/18000：{total_ep}/18000",
          f"- 整体完成百分比：{percent:.2f}%",
          f"- 当前异常情况：{alert_txt}",
          f"- 自动恢复情况：RECOVERY_LOG事件条目={nrec}；watchdog最近心跳={ws.get('last_heartbeat_time', '—')}；ops心跳stage={st.get('stage')}",
          f"- GitHub推送情况：{json.dumps(push_obj, ensure_ascii=False)}",
          f"- 下一阶段计划：{next_plan}",
          f"- 预计全部完成时间：{overall_eta}", ""]
    return "\n".join(L)


def write_report():
    txt = build_report()
    hc.write_text_atomic(hc.REPORTS / "PROGRESS_LATEST.md", txt)
    with open(hc.REPORTS / "PROGRESS_LOG.md", "a", encoding="utf-8") as f: f.write(txt + "\n" + "=" * 80 + "\n")
    hc.write_json_atomic(hc.REPORTS / "reporter_heartbeat.json", {"timestamp": time.time(), "time": hc.now_bjt(), "pid": os.getpid()})
    return txt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=INTERVAL); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    hc.ensure_dirs()
    if args.once:
        print(write_report()); return 0
    log(f"h_reporter started pid={os.getpid()} interval={args.interval}s")
    while True:
        if (hc.OPS / "STOP_OPS").exists(): log("STOP_OPS found; exiting"); break
        try:
            write_report(); log("30-min progress report written")
        except Exception as e: log(f"reporter error: {type(e).__name__}: {e}")
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
