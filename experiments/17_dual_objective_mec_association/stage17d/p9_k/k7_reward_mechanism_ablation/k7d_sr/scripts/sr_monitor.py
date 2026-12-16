#!/usr/bin/env python3
"""K7-D-SR persistent monitor: 30-minute concise reports, progress, GPU, ETA, GitHub."""
from __future__ import annotations
import json, os, re, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
SR = HERE.parent; K7ROOT = SR.parent; K7D = K7ROOT / "k7d"
LOGD = Path("/data/citynav_mec/logs/p9_k7d_sr"); EVALD = Path("/data/citynav_mec/logs/p9_k7d_eval")
STATE_P = LOGD / "monitor_state.json"
EXP_ROOT = Path("/data/citynav_mec/runs/p9_k/k7d_sr/expert_eval/dev300")
NEW_ROOT = Path("/data/citynav_mec/runs/p9_k/k7d_sr/eval")
K7D_RUN = Path("/data/citynav_mec/runs/p9_k/k7d_eval")
REP = SR / "reports"
EXPERTS = ["small", "medium", "ts", "tm", "large"]
NEW_RUNS = [("val_seen", "Max-Quality-SR", "fixed_max_quality_sr", 2498),
            ("val_seen", "Weighted05-SR", "fixed_weighted05_sr", 2498),
            ("val_unseen", "Max-Quality-SR", "fixed_max_quality_sr", 2826),
            ("val_unseen", "Weighted05-SR", "fixed_weighted05_sr", 2826)]
TEN_EXPECTED = 40944  # not used; custom totals
REPO = "/home/zhangty/workspaces/Citynav-mec-rl"


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def rj(p, d=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return d


def jrows(p):
    p = Path(p)
    if not p.exists(): return []
    out = []
    for ln in p.read_text(errors="ignore").splitlines():
        if ln.strip():
            try: out.append(json.loads(ln))
            except Exception: pass
    return out


def gpu_stats():
    info = []
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) == 4:
                info.append({"gpu": int(p[0]), "used": int(p[1]), "free": int(p[2]), "util": int(p[3])})
    except Exception:
        pass
    return info


def nvidia_procs():
    out = []
    try:
        uuid_idx = {}
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) == 2: uuid_idx[p[1]] = int(p[0])
        o2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
        for ln in o2.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 3:
                try: out.append({"pid": int(p[0]), "gpu": uuid_idx.get(p[1], -1), "mem": int(p[2].split()[0])})
                except Exception: pass
    except Exception:
        pass
    return out


def ps_procs():
    out = {"exp": {}, "ev": {}, "k7d": {}}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return out
    for ln in ps.splitlines():
        try: pid = int(ln.split()[0])
        except Exception: continue
        if "expert_only_eval.py" in ln and "--expert " in ln:
            try:
                e = ln.split("--expert ")[1].split()[0]; g = int(ln.split("--device cuda:")[1].split()[0])
                out["exp"][e] = {"pid": pid, "gpu": g}
            except Exception: pass
        elif "k7d_sr_eval.py" in ln and "--method " in ln:
            try:
                m = ln.split("--method ")[1].split()[0]; sp = ln.split("--split ")[1].split()[0]
                pol = ln.split("--policy ")[1].split()[0]; g = int(ln.split("--device cuda:")[1].split()[0])
                out["ev"][f"{sp}|{m}|{pol}"] = {"pid": pid, "gpu": g}
            except Exception: pass
        elif "k7d_eval.py" in ln and "--method " in ln:
            try:
                m = ln.split("--method ")[1].split()[0]; sp = ln.split("--split ")[1].split()[0]
                g = int(ln.split("--device cuda:")[1].split()[0])
                out["k7d"][f"{sp}|{m}"] = {"pid": pid, "gpu": g}
            except Exception: pass
    return out


def recent_rate(rows, now, key="timestamp", window=120):
    ts = [float(r.get(key, 0.0)) for r in rows if r.get(key)]
    ts = [x for x in ts if now - x <= window * 1.5 and x > 0]
    if len(ts) >= 2 and ts[-1] > ts[0]:
        return len(ts) / max(ts[-1] - ts[0], 1e-9) * 60.0
    return 0.0


def compose(state):
    now = time.time()
    ps = ps_procs(); gpus = gpu_stats(); nv = nvidia_procs()
    ourpids = {v["pid"] for v in ps["exp"].values()} | {v["pid"] for v in ps["ev"].values()} | {v["pid"] for v in ps["k7d"].values()}
    # expert summaries
    exp_done = []; exp_pending = []; exp_prog = []
    for e in EXPERTS:
        s = rj(EXP_ROOT / e / "summary.json")
        rows = jrows(EXP_ROOT / e / "journal.jsonl")
        comp = (EXP_ROOT / e / "summary.json").exists() and (EXP_ROOT / e / "complete.json").exists()
        if comp:
            exp_done.append(e)
        else:
            exp_pending.append(e)
        if rows:
            succ = sum(1 for r in rows if r.get("success")); e2e = sum(float(r.get("final_dist_m") or 0) for r in rows) / len(rows)
            rate = recent_rate(rows, now)
            eta = (300 - len(rows)) / rate if rate > 0 else None
            exp_prog.append((e, len(rows), succ / len(rows), e2e, rate, eta))
    prior_ok = (REP / "K7D_EXPERT_SR_PRIOR.json").exists()
    # new eval progress
    ev_prog = []; ev_done = 0; ev_total_tasks = sum(x[3] for x in NEW_RUNS); ev_done_tasks = 0
    for sp, label, method, expn in NEW_RUNS:
        rows = jrows(NEW_ROOT / sp / method / "journal.jsonl")
        n = len(rows); ev_done_tasks += n
        comp = (NEW_ROOT / sp / method / "complete.json").exists()
        if comp: ev_done += 1
        if n:
            succ = sum(1 for r in rows if r.get("success"))
            d = sum(float(r.get("d_sum_ms") or 0) for r in rows) / n
            rew = sum(float(r.get("reward_online") if r.get("reward_online") is not None else 0.3*(1 if r.get("success") else 0)+0.7*(1-float(r.get("d_sum_ms") or 0)/80000.0)) for r in rows) / n
            rate = recent_rate(rows, now)
            eta = (expn - n) / rate if rate > 0 and not comp else None
            ev_prog.append((sp, label, n, expn, succ / n, d, rew, rate, eta, comp))
    # K7-D phase check
    k7d_done = (Path("/data/citynav_mec/logs/p9_k7d/FINAL_PUBLISHED")).exists()
    final_done = (Path("/data/citynav_mec/logs/p9_k7d_sr/FINAL_SR_PUBLISHED")).exists()
    if final_done: phase = "全部K7-D-SR实验完成（最终报告与远程验证已完成）"
    elif prior_ok and ev_done > 0: phase = "Phase 5 新增Max-Quality-SR / Weighted05-SR正式闭环评测"
    elif all(e in exp_done for e in EXPERTS) and prior_ok: phase = "Phase 2/3/4 代码/单元测试与SR先验冻结，准备新增策略闭环评测"
    elif exp_done or exp_prog: phase = "Phase 1 五专家独立闭环导航评测（3卡并行）"
    else: phase = "Phase 0 历史配置核查/任务重叠审计/实验计划完成，等待GPU资源"
    lines = [f"【K7-D-SR自动进展汇报｜{nowstr()}】", f"当前阶段：{phase}", "",
             "已完成专家评测：" + ("、".join(exp_done) if exp_done else "无") + "。",
             "尚未完成专家评测：" + ("、".join(exp_pending) if exp_pending else "无（五专家全部完成）") + "。",
             f"SR质量先验冻结：{prior_ok}；新增策略正式闭环完成：{ev_done}/4组，任务进度 {ev_done_tasks}/{ev_total_tasks}（{ev_done_tasks/ev_total_tasks*100:.1f}%）。", ""]
    if exp_prog:
        lines.append("专家独立闭环评测进度：")
        for e, n, sr, e2e, rate, eta in exp_prog:
            lines.append(f"- {e}：{n}/300（{n/3:.1f}%），当前SR {sr*100:.1f}%，平均最终误差 {e2e:.1f} m，速率约{rate:.1f}任务/分，ETA {('约%.0f分钟'%eta) if eta else '—'}。")
        lines.append("")
    if ev_prog:
        lines.append("新增策略闭环评测进度（当前journal累计SR/平均累积E2E/平均奖励）：")
        for sp, label, n, expn, sr, d, rew, rate, eta, comp in ev_prog:
            lines.append(f"- {sp} {label}：{n}/{expn}（{n/expn*100:.1f}%），SR {sr*100:.2f}%，平均E2E {d:.0f} ms，平均Reward {rew:.4f}，速率约{rate:.1f}任务/分，ETA {('约%.0f分钟'%eta) if eta else ('已完成' if comp else '—')}。")
        lines.append("")
    else:
        lines.append("新增策略闭环评测进度：尚未开始（等待专家SR先验冻结）。")
        lines.append("")
    # running processes
    runp = []
    for e, v in ps["exp"].items():
        runp.append(f"expert_only_eval {e}(GPU{v['gpu']},pid={v['pid']})")
    for jid, v in ps["ev"].items():
        runp.append(f"k7d_sr_eval {jid}(GPU{v['gpu']},pid={v['pid']})")
    lines.append("正在运行进程：" + ("；".join(runp) if runp else "无") + "。")
    # GPU lines
    for g in (0, 1, 2):
        gs = next((x for x in gpus if x["gpu"] == g), {})
        tasks = [f"专家{e}" for e, v in ps["exp"].items() if v["gpu"] == g] + \
                [jid for jid, v in ps["ev"].items() if v["gpu"] == g] + \
                [f"K7D并行:{jid}" for jid, v in ps["k7d"].items() if v["gpu"] == g]
        foreign = [p for p in nv if p["pid"] not in ourpids and p["gpu"] == g and p["mem"] > 500]
        extra = f"；其他用户/系统进程约{sum(p['mem'] for p in foreign)}MiB（未触碰）" if foreign else "；无其他用户GPU任务"
        lines.append(f"GPU {g}：{'、'.join(tasks) if tasks else '空闲'}；显存已用{gs.get('used','?')}MiB/可用{gs.get('free','?')}MiB，利用率{gs.get('util','?')}%{extra}。")
    # ETA
    rates = [x[4] for x in exp_prog if x[4] > 0] + [x[7] for x in ev_prog if x[7] > 0]
    avg_rate = sum(rates) / len(rates) if rates else 30.0
    rem = (300 * len(exp_pending) - sum(x[1] for x in exp_prog if x[0] in exp_pending)) + (ev_total_tasks - ev_done_tasks)
    workers = max(1, len(ps["exp"]) + len(ps["ev"]))
    planned_workers = 3 if len(exp_pending) > 0 and ev_done == 0 else min(4, max(1, 6 - len(ps["exp"])))
    eta_total = rem / max(avg_rate * max(workers, planned_workers), 1e-9) if rem > 0 else 0
    lines += ["", f"总体剩余任务ETA：按当前/近期实测速率与并行度估算约{eta_total:.0f}分钟（动态估算；专家完成后自动冻结先验并启动新增策略评测）。"]
    gi = rj(Path("/data/citynav_mec/logs/p9_k7d_sr/git_push_status.json"), {}) or {}
    try:
        head = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception: head = "?"
    lines.append(f"GitHub：本地HEAD {head}；最近成功推送 {gi.get('last_success_commit') or '无记录'}（{gi.get('last_success_time') or '尚无'}）；最近错误 {gi.get('last_error') or '无'}。")
    lines.append("运行状态：正常（无异常记录）。" if not state.get("recent_anomalies") else "运行状态：" + "；".join(state["recent_anomalies"][-3:]) + "。")
    return "\n".join(lines) + "\n"


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    st = rj(STATE_P, {}) or {}
    st.setdefault("last_report_time", 0)
    while True:
        try:
            t = time.time()
            if t - st.get("last_report_time", 0) >= 1800 or not (LOGD / "latest_report.md").exists():
                txt = compose(st)
                (LOGD / "latest_report.md").write_text(txt)
                rdir = LOGD / "reports"; rdir.mkdir(exist_ok=True)
                (rdir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md").write_text(txt)
                with open(LOGD / "reports_history.md", "a") as f:
                    f.write(txt + "\n---\n")
                st["last_report_time"] = t; st["last_report_success"] = nowstr()
            st["heartbeat"] = t; st["heartbeat_iso"] = nowstr()
            tmp = STATE_P.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1)); tmp.replace(STATE_P)
        except Exception as e:
            with open(LOGD / "monitor_errors.log", "a") as f:
                f.write(f"[{nowstr()}] error {e}\n")
        time.sleep(60)


if __name__ == "__main__":
    main()
