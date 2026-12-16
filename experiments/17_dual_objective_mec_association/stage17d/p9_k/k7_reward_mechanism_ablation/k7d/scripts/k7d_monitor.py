#!/usr/bin/env python3
"""K7-D persistent monitor: 30-min concise reports, 500-episode trend triggers, ETA."""
from __future__ import annotations
import json, os, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K7D = HERE.parent
LOGD = Path("/data/citynav_mec/logs/p9_k7d")
EVAL_LOGD = Path("/data/citynav_mec/logs/p9_k7d_eval")
STATE_P = LOGD / "monitor_state.json"
TRAIN = Path("/data/citynav_mec/runs/p9_k/k7d")
EVALR = Path("/data/citynav_mec/runs/p9_k/k7d_eval")
TRAIN_ANALYSIS = HERE / "k7d_training_analysis.py"
ALGOS = ["DQN", "SAC", "TD3", "DDPG", "PPO"]
MILESTONES = [500 * i for i in range(1, 11)]
sys.path.insert(0, str(HERE))


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def read_json(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default


def train_history(alg):
    p = TRAIN / f"D_{alg.lower()}" / "history.jsonl"
    if not p.exists(): return []
    rows = []
    for ln in p.read_text().splitlines():
        if ln.strip():
            try: rows.append(json.loads(ln))
            except Exception: pass
    return rows


def m100_last(vals, w=100):
    if not vals: return None
    return sum(vals[-w:]) / len(vals[-w:])


def journal_lines(path):
    p = Path(path)
    if not p.exists(): return 0
    n = 0
    try:
        with p.open("rb") as f:
            for _ in f: n += 1
    except Exception: pass
    return n


def ps_procs():
    out = {"train": {}, "eval": {}, "maxq": {}}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return out
    for ln in ps.splitlines():
        try: pid = int(ln.split()[0])
        except Exception: continue
        if "train_p9k7d.py" in ln and "--out " in ln:
            try:
                od = ln.split("--out ")[1].split()[0]
                gpu = int(ln.split("--device cuda:")[1].split()[0])
                out["train"][od] = {"pid": pid, "gpu": gpu}
            except Exception: pass
        elif "k7d_eval.py" in ln and "--method " in ln:
            try:
                method = ln.split("--method ")[1].split()[0]
                split = ln.split("--split ")[1].split()[0]
                gpu = int(ln.split("--device cuda:")[1].split()[0])
                key = (split, method)
                if method.startswith("fixed_"):
                    out["maxq"][key] = {"pid": pid, "gpu": gpu}
                else:
                    out["eval"][key] = {"pid": pid, "gpu": gpu}
            except Exception: pass
    return out


def gpu_stats():
    info = {}
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) == 4:
                info[int(p[0])] = {"used": int(p[1]), "free": int(p[2]), "util": int(p[3])}
    except Exception: pass
    return info


def nvidia_procs():
    out = []
    uuid_idx = {}
    try:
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
    except Exception: pass
    return out


def eval_progress():
    st = read_json(EVAL_LOGD / "eval_state.json", {}) or {}
    jobs = st.get("jobs", {})
    out = []
    for jid, j in jobs.items():
        exp = 300 if j["split"] == "dev300" else (2498 if j["split"] == "val_seen" else 2826)
        jp = EVALR / j["split"] / j["method"] / "journal.jsonl"
        out.append({"id": jid, **j, "expected": exp, "n": journal_lines(jp)})
    return out, st.get("stages", {})


def job_rate(n, started, now, log_path):
    if started and now - started > 60 and n > 0:
        return max(n / (now - started) * 60.0, 1.0)
    try:
        for ln in reversed(Path(log_path).read_text(errors="ignore").splitlines()[-30:]):
            m = re.search(r"\d+/\d+\s+([0-9.]+)/min", ln)
            if m: return float(m.group(1))
    except Exception: pass
    return 30.0


def git_info():
    repo = "/home/zhangty/workspaces/Citynav-mec-rl"
    out = {"head": "?"}
    try:
        out["head"] = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception: pass
    st = read_json(LOGD / "git_push_status.json", {})
    out["push"] = st
    return out


def compose_report(state):
    ps = ps_procs(); gpus = gpu_stats(); nv = nvidia_procs(); now = time.time()
    samples = state.get("samples", [])
    ourpids_train = {v["pid"] for v in ps["train"].values()}
    ourpids_eval = {v["pid"] for v in ps["eval"].values()} | {v["pid"] for v in ps["maxq"].values()}
    ourpids = ourpids_train | ourpids_eval
    # phase
    docs_ok = all((K7D / "reports" / f).exists() for f in (
        "K7D_HISTORICAL_TRAINING_AUDIT.md", "K7D_REWARD_BUFFER_FIX_REPORT.md",
        "K7D_UNIT_TEST_REPORT.md", "K7D_REWARD_SPEC.md", "K7D_EXPERIMENT_PLAN.md",
        "K7D_FIXED_POLICY_CODE_AUDIT.md", "K7D_MAX_QUALITY_CORRECTION.md"))
    counts = {a: len(train_history(a)) for a in ALGOS}
    train_done = {a: (TRAIN / f"D_{a.lower()}/DONE").exists() for a in ALGOS}
    all_train = all(train_done.values())
    maxq_done = {sp: (EVALR / sp / "fixed_max_quality_pure/complete.json").exists()
                 for sp in ("val_seen", "val_unseen")}
    jobs, stages = eval_progress()
    dev_jobs = [j for j in jobs if j["split"] == "dev300"]
    val_jobs = [j for j in jobs if j["split"] != "dev300"]
    dev_done = sum(1 for j in dev_jobs if j.get("done"))
    val_done = sum(1 for j in val_jobs if j.get("done"))
    final_done = (K7D / "reports/P9_K7D_FINAL_REPORT.md").exists()
    if final_done: phase = "全部实验完成（最终报告已生成）"
    elif val_jobs and val_done == len(val_jobs) and len(val_jobs) >= 10: phase = "Val-Seen/Val-Unseen评测完成，最终汇总/报告生成"
    elif val_jobs: phase = "K7-D Val-Seen/Val-Unseen正式闭环评测（Dev-300选择完成）"
    elif maxq_done.get("val_seen") and maxq_done.get("val_unseen") and dev_done < len(dev_jobs): phase = "K7-D训练完成，Dev-300 checkpoint评测/筛选"
    elif all_train: phase = "K7-D五算法训练完成，Max-Quality-Pure/Dev-300评测"
    elif any(c > 0 for c in counts.values()): phase = "K7-D五算法并行训练 + Max-Quality-Pure闭环评测（Phase 2/3/4并行）"
    else: phase = "Phase 0/1/3 代码审计与配置"
    lines = [f"【K7-D自动进展汇报｜{nowstr()}】", f"当前阶段：{phase}", ""]
    # completed
    completed = []
    if docs_ok: completed += ["Phase0历史审计/缓冲区修复/单元测试", "K7-D奖励规范/配置矩阵/计划", "固定策略审计与Max-Quality修正文档"]
    for a in ALGOS:
        if train_done[a]: completed.append(f"K7-D-{a} 5000 Episode训练")
    for sp in ("val_seen", "val_unseen"):
        if maxq_done[sp]: completed.append(f"Max-Quality-Pure {sp} 闭环")
    for j in jobs:
        if j.get("done"):
            completed.append(f"{j['split']} {j['method']}（{j['expected']}条）")
    lines.append("已完成任务：" + ("；".join(completed) if completed else "Phase 0/1 文档已生成，等待训练/评测里程碑") + "。")
    # in progress & pending
    inprog = []
    for od, info in ps["train"].items():
        key = Path(od).name.split("_", 1)[1].upper()
        inprog.append(f"K7-D-{key}训练(GPU{info['gpu']},pid={info['pid']})")
    for (sp, method), info in ps["eval"].items():
        inprog.append(f"DRL评测 {sp}/{method}(GPU{info['gpu']},pid={info['pid']})")
    for (sp, method), info in ps["maxq"].items():
        inprog.append(f"Max-Quality-Pure {sp}(GPU{info['gpu']},pid={info['pid']})")
    lines.append("正在进行：" + ("；".join(inprog) if inprog else "无") + "。")
    pending = [f"Dev-300候选评测 {dev_done}/{len(dev_jobs)}完成"]
    if len(val_jobs) < 10: pending.append(f"Val作业（已入队{len(val_jobs)}，完成{val_done}）")
    else: pending.append(f"Val作业 {val_done}/{len(val_jobs)}完成")
    if not all_train: pending.append("K7-D训练未完算法：" + ",".join(a for a in ALGOS if not train_done[a]))
    if not final_done: pending.append("最终报告/消融综合/Manifest/最终推送")
    lines.append("尚未完成/待启动：" + "；".join(pending) + "。")
    lines.append("")
    # training details
    q_train = read_json(LOGD / "queue_state.json", {}) or {}
    lines.append("K7-D训练（Episode/5000，最近100局Reward/SR/E2E，ETA）：")
    now_stamps = {}
    for a in ALGOS:
        rows = train_history(a); n = len(rows)
        key = f"train_count:{a}"
        old = None
        for s in samples:
            if s["t"] <= now - 1500 and key in s and s["t"] >= (q_train.get(f"D_{a.lower()}", {}).get("started") or 0):
                old = s
        if old and n > old[key]:
            rate = (n - old[key]) / max(now - old["t"], 1) * 60.0
        else:
            st = q_train.get(f"D_{a.lower()}", {}).get("started")
            rate = (n / max(now - st, 1) * 60.0) if st and now - st > 60 else 0.0
        if rate <= 0:
            st = q_train.get(f"D_{a.lower()}", {}).get("started")
            rate = (n / max(now - st, 1) * 60.0) if st and now - st > 60 else 0.0
        eta = (5000 - n) / rate if rate > 0 else float("inf")
        eta_s = "已完成" if (n >= 5000 or train_done[a]) else (f"{eta:.0f}分钟" if eta < 1e7 else "未知")
        if n > 0:
            rw = m100_last([float(r["reward"]) for r in rows])
            sr = m100_last([1.0 if r["success"] else 0.0 for r in rows])
            e2e = m100_last([float(r["d_sum_ms"]) for r in rows])
            reg = m100_last([float(r.get("latency_regret_mean") or 0.0) for r in rows])
            lines.append(f"- {a}：ep{n}/5000（{n/5000*100:.1f}%），MA100 Reward {rw:.4f}、SR {sr*100:.1f}%、"
                         f"累积E2E {e2e:.0f}ms、Regret {reg:.1f}ms，速率约{rate:.1f}ep/min，ETA {eta_s}。")
        else:
            lines.append(f"- {a}：ep0/5000，尚无记录，ETA {eta_s}。")
    lines.append("")
    # eval details
    lines.append("闭环评测进度：")
    for j in jobs:
        if j.get("done"): continue
        lr = EVALR / j["split"] / j["method"] / "journal.jsonl"
        eta = (j["expected"] - j["n"]) / max(job_rate(j["n"], j.get("started"), now,
              EVAL_LOGD / f"eval_{j['split']}_{j['method']}.log"), 1e-9)
        if j.get("pid"):
            lines.append(f"- 运行中 {j['split']} {j['method']}：{j['n']}/{j['expected']}（GPU{j.get('gpu')}，ETA约{eta:.0f}分钟）")
    lines.append(f"- Dev-300候选：{dev_done}/{len(dev_jobs)}完成；Val作业：入队{len(val_jobs)}，完成{val_done}。")
    maxq_n_total = 0
    for sp in ("val_seen", "val_unseen"):
        jp = EVALR / sp / "fixed_max_quality_pure/journal.jsonl"
        n = journal_lines(jp)
        maxq_n_total += n
        comp = maxq_done[sp]
        lines.append(f"- Max-Quality-Pure {sp}：{n}/{'2498' if sp=='val_seen' else '2826'}条"
                     + ("（已完成）" if comp else ""))
    closed_done = sum(j["n"] for j in jobs) + maxq_n_total
    closed_total_planned = 30 * 300 + 5 * 2498 + 5 * 2826 + 2498 + 2826  # new runs; reused fixed logs excluded
    lines.append(f"- 闭环评测总任务进度（新执行）：{closed_done}/{closed_total_planned}条（Dev-300候选9000 + Val正式26620 + Max-Quality-Pure 5324；复用旧固定日志不计入新执行）。")
    # GPU
    lines.append("")
    for g in (0, 1, 2):
        gs = gpus.get(g, {})
        tasks = []
        for od, info in ps["train"].items():
            if info["gpu"] == g: tasks.append("K7-D-" + Path(od).name.split("_", 1)[1].upper())
        for (sp, method), info in ps["eval"].items():
            if info["gpu"] == g: tasks.append(f"{sp}/{method}")
        for (sp, method), info in ps["maxq"].items():
            if info["gpu"] == g: tasks.append(f"MaxQ-Pure/{sp}")
        foreign = [p for p in nv if p["pid"] not in ourpids and p["gpu"] == g and p["mem"] > 500]
        extra = f"；其他用户/系统进程约{sum(p['mem'] for p in foreign)}MiB（未触碰）" if foreign else ""
        lines.append(f"GPU {g}：{'、'.join(tasks) if tasks else '空闲'}；显存已用{gs.get('used','?')}MiB/可用{gs.get('free','?')}MiB，利用率{gs.get('util','?')}%{extra}。")
    # ETA overall rough
    train_etas = []
    for a in ALGOS:
        if train_done[a] or not ps["train"]: continue
        st = q_train.get(f"D_{a.lower()}", {}).get("started")
        n = counts[a]
        if st and n > 0:
            rate = n / max(now - st, 1) * 60.0
            if rate > 0: train_etas.append((5000 - n) / rate)
    t_train = max(train_etas) if train_etas else 0.0
    rem_tasks = sum(max(0, j["expected"] - j["n"]) for j in jobs if not j.get("done"))
    if not maxq_done.get("val_seen"):
        rem_tasks += max(0, 2498 - journal_lines(EVALR / "val_seen/fixed_max_quality_pure/journal.jsonl"))
    if not maxq_done.get("val_unseen"):
        rem_tasks += 2826
    planned_val = 0
    if len(val_jobs) < 10:
        planned_val = 10 * 2600
        rem_tasks += planned_val
    workers = max(1, len(ps["eval"]) + len(ps["maxq"]))
    done_rate = 0.0
    # estimate per worker rate from running eval/maxq
    rates = []
    for (sp, method), info in list(ps["eval"].items()):
        n = journal_lines(EVALR / sp / method / "journal.jsonl")
        rates.append(job_rate(n, None, now, EVAL_LOGD / f"eval_{sp}_{method}.log"))
    for (sp, method), info in ps["maxq"].items():
        n = journal_lines(EVALR / sp / method / "journal.jsonl")
        rates.append(job_rate(n, None, now, LOGD / f"k7d_eval_{method}_{sp}.log"))
    rate_w = (sum(rates) / len(rates)) if rates else 35.0
    max_workers = 6 if (all_train or ps["train"]) else max(workers, 1)
    work_during = rate_w * workers * t_train
    if rem_tasks <= work_during:
        t_total = rem_tasks / max(rate_w * workers, 1e-9) if rem_tasks > 0 else 0.0
    else:
        t_total = t_train + (rem_tasks - work_during) / max(rate_w * max_workers, 1e-9)
    done_at = datetime.fromtimestamp(now + t_total * 60).strftime("%m-%d %H:%M")
    lines.append("")
    lines.append(f"各任务/阶段ETA：训练剩余最长约{t_train:.0f}分钟；全部剩余任务总体预计完成时间 {done_at}（按当前实测速率动态估算，当前{workers}个评测worker，训练完成后最多6个并行）。")
    gi = git_info(); st = gi.get("push", {})
    lines.append(f"GitHub：本地HEAD {gi.get('head')}；最近成功推送 {st.get('last_success_commit') or '无记录'}（{st.get('last_success_time') or '尚无'}）；"
                 f"最近错误 {st.get('last_error') or '无'}。")
    lines.append("运行状态：正常（无异常记录）。" if not state.get("recent_anomalies") else "运行状态：" + "；".join(state["recent_anomalies"][-3:]))
    return "\n".join(lines) + "\n"


def milestone_report(alg, ep):
    rows = train_history(alg)
    if len(rows) < ep: return None
    n = len(rows)
    def seg(lo, hi):
        r = rows[lo:hi]
        if not r: return None
        return {"n": len(r), "actual": sum(float(x["reward"]) for x in r)/len(r),
                "sr": sum(1.0 for x in r if x["success"])/len(r),
                "e2e": sum(float(x["d_sum_ms"]) for x in r)/len(r),
                "regret": sum(float(x.get("latency_regret_mean") or 0) for x in r)/len(r)}
    cur = seg(max(0, n-500), n); prev = seg(max(0, n-1000), max(0, n-500)); first = seg(0, min(500, n))
    lines = [f"# K7-D-{alg} 训练趋势（ep{ep}里程碑，当前{n}）", "",
             "| 窗口 | Actual Reward | SR | 累积E2E ms | Regret ms |", "|---|---:|---:|---:|---:|"]
    for nm, s in (("首500", first), ("前500", prev), ("最近500", cur)):
        if s: lines.append(f"| {nm} | {s['actual']:.4f} | {s['sr']*100:.1f}% | {s['e2e']:.0f} | {s['regret']:.1f} |")
    if cur and prev:
        lines += ["", f"相比前500：Reward {cur['actual']-prev['actual']:+.4f}，SR {(cur['sr']-prev['sr'])*100:+.1f}pp，"
                  f"E2E {cur['e2e']-prev['e2e']:+.0f}ms。"]
    if cur and first:
        lines.append(f"相比首500：Reward {cur['actual']-first['actual']:+.4f}，SR {(cur['sr']-first['sr'])*100:+.1f}pp，"
                     f"E2E {cur['e2e']-first['e2e']:+.0f}ms。")
    return "\n".join(lines) + "\n"


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    st = read_json(STATE_P, {}) or {}
    st.setdefault("last_report_time", 0)
    st.setdefault("samples", [])
    st.setdefault("milestones_done", {})
    while True:
        t = time.time()
        try:
            sample = {"t": t}
            for a in ALGOS:
                sample[f"train_count:{a}"] = len(train_history(a))
            st["samples"].append(sample)
            st["samples"] = [s for s in st["samples"] if t - s["t"] <= 4 * 3600]
            # 500 episode milestones
            for a in ALGOS:
                n = sample[f"train_count:{a}"]
                for ep in MILESTONES:
                    key = f"{a}:{ep}"
                    if n >= ep and not st["milestones_done"].get(key):
                        subprocess.run(["/home/zhangty/envs/citynav-mec/bin/python", "-I", str(TRAIN_ANALYSIS), "--quiet"], timeout=600)
                        mdir = K7D / "reports/milestones"; mdir.mkdir(parents=True, exist_ok=True)
                        rep = milestone_report(a, ep)
                        if rep: (mdir / f"K7D_{a}_EP{ep}.md").write_text(rep)
                        st["milestones_done"][key] = nowstr()
                        with open(LOGD / "milestone.log", "a") as f:
                            f.write(f"[{nowstr()}] milestone {a} ep{ep} reached (n={n})\n")
            if t - st.get("last_report_time", 0) >= 1800 or not (LOGD / "latest_report.md").exists():
                txt = compose_report(st)
                (LOGD / "latest_report.md").write_text(txt)
                rdir = LOGD / "reports"; rdir.mkdir(exist_ok=True)
                (rdir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md").write_text(txt)
                with open(LOGD / "reports_history.md", "a") as f:
                    f.write(txt + "\n---\n")
                st["last_report_time"] = t
                st["last_report_success"] = nowstr()
            st["heartbeat"] = t
            st["heartbeat_iso"] = nowstr()
            tmp = STATE_P.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1)); tmp.replace(STATE_P)
        except Exception as e:
            with open(LOGD / "monitor_errors.log", "a") as f:
                f.write(f"[{nowstr()}] error {e}\n")
        time.sleep(60)


if __name__ == "__main__":
    main()
