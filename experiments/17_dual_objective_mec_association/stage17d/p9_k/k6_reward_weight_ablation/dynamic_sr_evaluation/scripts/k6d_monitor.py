#!/usr/bin/env python3
"""Persistent monitor: 30-min concise reports + 500-episode trend triggers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K6ROOT = HERE.parents[1]
LOGD = Path("/data/citynav_mec/logs/p9_k6d")
STATE_P = LOGD / "monitor_state.json"
RUNS = Path("/data/citynav_mec/runs/p9_k")
TRAIN_ANALYSIS = K6ROOT / "k6d_five_algorithm_training/scripts/k6d_training_analysis.py"
EVAL_LOG = Path("/data/citynav_mec/logs/p9_k6dyn")
INITIAL_MILESTONES = [500 * i for i in range(1, 11)]
sys.path.insert(0, str(HERE))
import k6dyn_analysis as A  # noqa: E402

TRAIN_RUNS = {
    "SAC": ("K6-D-SAC", RUNS / "k6d_ext/D_sac"),
    "TD3": ("K6-D-TD3", RUNS / "k6d_ext/D_td3"),
    "DDPG": ("K6-D-DDPG", RUNS / "k6d_ext/D_ddpg"),
    "PPO": ("K6-D-PPO", RUNS / "k6d_ext/D_ppo"),
    "DQN": ("K6-D-DQN", RUNS / "k6_ext/D_dqn"),
}
TRAIN_ORDER = ["SAC", "TD3", "DDPG", "PPO"]


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def train_history(run_dir):
    p = Path(run_dir) / "history.jsonl"
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text().splitlines():
        if not ln.strip():
            continue
        try:
            rows.append(json.loads(ln))
        except Exception:
            pass
    return rows


def m100_last(vals, w=100):
    if not vals:
        return None
    return sum(vals[-w:]) / len(vals[-w:])


def train_metrics(rows, key, w=100):
    if not rows:
        return None
    if key == "reward":
        v = [float(r["reward"]) for r in rows]
    elif key == "sr":
        v = [1.0 if r["success"] else 0.0 for r in rows]
    elif key == "e2e":
        v = [float(r["d_sum_ms"]) for r in rows]
    elif key == "regret":
        v = [float(r.get("latency_regret_mean") or 0.0) for r in rows]
    else:
        v = []
    return m100_last(v, w)


def ps_info():
    out = {"train": {}, "eval": {}, "foreign_gpu_mem": None}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                            text=True, timeout=20).stdout
    except Exception:
        return out
    for line in ps.splitlines():
        if "train_p9k6.py" not in line or "--out " not in line:
            if "k6dyn_eval.py" not in line:
                continue
        try:
            pid = int(line.split()[0])
            gpu = int(line.split("--device cuda:")[1].split()[0])
        except Exception:
            continue
        if "train_p9k6.py" in line:
            try:
                out_d = line.split("--out ")[1].split()[0]
            except Exception:
                continue
            out["train"][out_d] = {"pid": pid, "gpu": gpu}
        else:
            try:
                method = line.split("--method ")[1].split()[0]
                split = line.split("--split ")[1].split()[0]
                outroot = line.split("--out-root ")[1].split()[0]
                fam = Path(outroot).name
            except Exception:
                continue
            out["eval"][f"{fam}|{split}|{method}"] = {"pid": pid, "gpu": gpu,
                                                       "split": split, "method": method,
                                                       "family": fam}
    return out


def gpu_stats():
    info = {}
    try:
        o = subprocess.run(["nvidia-smi",
                            "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
        for ln in o.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) == 4:
                info[int(parts[0])] = {"used": int(parts[1]), "free": int(parts[2]),
                                       "util": int(parts[3])}
    except Exception:
        pass
    return info


def nvidia_procs():
    out = []
    uuid_to_idx = {}
    try:
        o0 = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid",
                             "--format=csv,noheader"], capture_output=True,
                            text=True, timeout=20).stdout
        for ln in o0.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) == 2:
                uuid_to_idx[parts[1]] = int(parts[0])
    except Exception:
        pass
    try:
        o = subprocess.run(["nvidia-smi",
                            "--query-compute-apps=pid,gpu_uuid,used_memory",
                            "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=20).stdout
        for ln in o.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 3:
                try:
                    out.append({"pid": int(parts[0]),
                                "gpu": uuid_to_idx.get(parts[1], -1),
                                "mem": int(parts[2].split()[0])})
                except Exception:
                    pass
    except Exception:
        pass
    return out


def eval_log_rate(fam, split, method):
    import re
    lp = EVAL_LOG / f"eval_{fam}_{split}_{method}.log"
    if not lp.exists():
        return None
    try:
        lines = lp.read_text(errors="ignore").splitlines()[-40:]
    except Exception:
        return None
    for ln in reversed(lines):
        m = re.search(r"\d+/\d+\s+([0-9.]+)/min", ln)
        if m:
            return float(m.group(1))
    return None


def eval_job_rate(j, n, now, samples):
    key = f"eval_count:{j['id']}"
    st = j.get("started") or 0.0
    # newest sample at least 20 min old that lies inside this job's run window
    eligible = [s for s in samples
                if s.get("t", 0) <= now - 1200 and s.get("t", 0) >= st
                and key in s]
    old_s = eligible[-1] if eligible else None
    rate = None
    if old_s is not None and n > old_s.get(key, 0):
        dt = max(now - old_s["t"], 1)
        if dt >= 120:
            rate = (n - old_s[key]) / dt * 60.0
    if rate is None or rate < 3.0:
        if st and now - st > 60:
            rate = n / max(now - st, 1) * 60.0
        else:
            lr = eval_log_rate(j["family"], j["split"], j["method"])
            if lr and lr >= 3.0:
                rate = lr
    if rate is None or rate <= 0:
        rate = 30.0
    return max(rate, 1.0)


def journal_lines(path):
    p = Path(path)
    if not p.exists():
        return 0
    n = 0
    try:
        with p.open("rb") as f:
            for _ in f:
                n += 1
    except Exception:
        pass
    return n


def eval_jobs_progress():
    q = read_json(EVAL_LOG / "queue_state.json", {}) or {}
    jobs = q.get("jobs", {})
    out = []
    for jid, j in jobs.items():
        expected = 300 if j["split"] == "dev300" else (2498 if j["split"] == "val_seen" else 2826)
        jp = Path("/data/citynav_mec/runs/p9_k/k6dyn_eval") / j["family"] / j["split"] / j["method"] / "journal.jsonl"
        n = journal_lines(jp)
        out.append({"id": jid, "family": j["family"], "split": j["split"],
                    "method": j["method"], "algorithm": j["algorithm"],
                    "episode": j["episode"], "expected": expected, "n": n,
                    "status": j.get("status"), "done": j.get("done", False),
                    "pid": j.get("pid"), "gpu": j.get("gpu"),
                    "priority": j.get("priority"), "started": j.get("started")})
    return out, q.get("stages", {})


def git_info():
    repo = "/home/zhangty/workspaces/Citynav-mec-rl"
    out = {"head": "?", "ahead": "?"}
    try:
        h = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=10).stdout.strip()
        out["head"] = h or "?"
        sb = subprocess.run(["git", "-C", repo, "status", "-sb"],
                            capture_output=True, text=True, timeout=10).stdout.splitlines()
        if sb:
            out["ahead"] = sb[0]
    except Exception:
        pass
    st = read_json(LOGD / "git_push_status.json", {})
    out.update({"last_push": st.get("last_success_time"),
                "last_push_commit": st.get("last_success_commit"),
                "last_push_ok": st.get("last_success", None),
                "last_push_error": st.get("last_error")})
    return out


def history_diag_status():
    rep = K6ROOT / "history_sr_diagnostics/reports"
    files = ["K6_HISTORY_SR_STATE_AUDIT.md", "K6_HISTORY_SR_SENSITIVITY_REPORT.md",
             "K6_HISTORY_SR_CLOSED_LOOP_DIAGNOSTIC.md"]
    done = [f for f in files if (rep / f).exists() and (rep / f).stat().st_size > 200]
    findings = ""
    fp = K6ROOT / "history_sr_diagnostics/reports/findings_summary.txt"
    if fp.exists():
        findings = fp.read_text().strip()[:500]
    return done, findings


def compose_report(state):
    ps = ps_info()
    gpus = gpu_stats()
    nv = nvidia_procs()
    now = time.time()
    # sample update (caller already appended current sample)
    samples = state.get("samples", [])
    def count_at(t_target, key, default):
        # find sample closest to t_target among samples with t<=t_target; fallback earliest/first
        prior = [s for s in samples if s["t"] <= t_target]
        if prior:
            return prior[-1].get(key, default)
        if samples:
            return samples[0].get(key, default)
        return default
    lines = [f"【K6-D训练及动态SR评测进展｜{nowstr()}】", ""]
    # GPU tasks
    train_by_gpu = {0: [], 1: [], 2: []}
    for out_d, info in ps["train"].items():
        for alg, (label, rdir) in TRAIN_RUNS.items():
            if str(rdir) == out_d:
                train_by_gpu.setdefault(info["gpu"], []).append(label)
    eval_by_gpu = {0: [], 1: [], 2: []}
    for jid, info in ps["eval"].items():
        eval_by_gpu.setdefault(info["gpu"], []).append(f"{info['method']}({info['split']})")
    for g in (0, 1, 2):
        gs = gpus.get(g, {})
        tasks = train_by_gpu.get(g, []) + eval_by_gpu.get(g, [])
        task_s = "、".join(tasks) if tasks else "本阶段任务空闲"
        ourpids = ([x["pid"] for x in ps["train"].values()] +
                   [x["pid"] for x in ps["eval"].values()])
        foreign = [p for p in nv if p["pid"] not in ourpids
                   and p.get("gpu") == g and p["mem"] > 500]
        extra = ""
        if foreign:
            extra = f"；同卡存在其他用户进程约{sum(x['mem'] for x in foreign)}MiB（未触碰）"
        lines.append(f"GPU {g}：{task_s}；显存已用{gs.get('used','?')}MiB/可用{gs.get('free','?')}MiB，利用率{gs.get('util','?')}%{extra}。")
    lines.append("")
    # Training
    lines.append("K6-D训练：")
    q_train = read_json(Path("/data/citynav_mec/logs/p9_k6d/queue_state.json"), {}) or {}
    all_train_done = False
    train_etas = []
    for alg in TRAIN_ORDER:
        label, rdir = TRAIN_RUNS[alg]
        rows = train_history(rdir)
        n = len(rows)
        if not rows:
            lines.append(f"- {label}：暂无 history 记录。"); continue
        key = f"train_count:{alg}"
        c30 = count_at(now - 1800, key, n)
        added = max(0, n - c30)
        rw = train_metrics(rows, "reward"); sr = train_metrics(rows, "sr")
        e2e = train_metrics(rows, "e2e"); reg = train_metrics(rows, "regret")
        rw_prev = m100_last([float(r["reward"]) for r in rows[:-100]], 100) if n > 100 else rw
        sr_prev = m100_last([1.0 if r["success"] else 0.0 for r in rows[:-100]], 100) if n > 100 else sr
        e2e_prev = m100_last([float(r["d_sum_ms"]) for r in rows[:-100]], 100) if n > 100 else e2e
        # rate over last30min or since start
        t0 = None
        j = q_train.get(f"D_{alg.lower()}")
        if j and j.get("started"):
            t0 = j["started"]
        # use samples window
        old_s = None
        for s in samples:
            if s["t"] <= now - 1500 and key in s:
                old_s = s
                break
        first_sample = (not old_s and samples and samples[0]["t"] == now)
        if old_s and old_s[key] < n:
            rate = (n - old_s[key]) / max(now - old_s["t"], 1) * 60.0
        elif t0:
            rate = n / max(now - t0, 1) * 60.0
        else:
            rate = 0.0
        if first_sample:
            added = int(round(min(n, rate * 30.0)))
        eta = (5000 - n) / rate if rate > 0 else float("inf")
        if n < 5000 and eta < 1e7:
            train_etas.append(eta)
        drw = rw - rw_prev if (rw is not None and rw_prev is not None) else 0
        dsr = (sr - sr_prev) * 100 if (sr is not None and sr_prev is not None) else 0
        de2e = (e2e - e2e_prev) if (e2e is not None and e2e_prev is not None) else 0
        eta_s = "已完成" if n >= 5000 else (f"{eta:.0f}分钟" if eta < 1e7 else "未知")
        lines.append(
            f"- {label}：ep{n}/5000（近30分钟+{added}），MA100 Reward {rw:.4f}（较前窗口{drw:+.4f}）、"
            f"SR {sr*100:.1f}%（{dsr:+.1f}pp）、累积E2E {e2e:.0f}ms（{de2e:+.0f}ms）、"
            f"Regret {reg:.1f}ms，速率约{rate:.1f} ep/min，ETA {eta_s}。")
    if all(len(train_history(TRAIN_RUNS[a][1])) >= 5000 for a in TRAIN_ORDER):
        all_train_done = True
    if all_train_done:
        lines.append("- K6-D 四个新增训练 Run 均已完成5000 Episodes；DQN沿用既有5000 Episodes结果。")
    lines.append("")
    # Evaluation
    jobs, stages = eval_jobs_progress()
    active = [j for j in jobs if j.get("pid") and not j.get("done")]
    lines.append("动态SR评测（非分片连续单进程）：")
    if active:
        for j in active:
            jp = Path("/data/citynav_mec/runs/p9_k/k6dyn_eval") / j["family"] / j["split"] / j["method"] / "journal.jsonl"
            key = f"eval_count:{j['id']}"
            n = j["n"]
            old_s = None
            for s in samples:
                if s["t"] <= now - 1200 and key in s:
                    old_s = s; break
            rate = eval_job_rate(j, n, now, samples)
            eta = (j["expected"] - n) / rate if rate > 0 else float("inf")
            etas = f"{eta:.0f}分钟" if eta < 1e7 else "计算中"
            lines.append(f"- 运行中 {j['family'].upper()} {j['split']} {j['method']}：{n}/{j['expected']}"
                         f"（GPU{j.get('gpu')}，约{rate:.1f}/min，ETA {etas}）。")
    else:
        lines.append("- 当前无运行中的评测进程（等待依赖/GPU）。")
    for fam in ("k6b", "k6d"):
        for split in ("dev300", "val_seen", "val_unseen"):
            js = [j for j in jobs if j["family"] == fam and j["split"] == split]
            if not js:
                continue
            nd = sum(1 for j in js if j.get("done"))
            lines.append(f"- {fam.upper()} {split}：完成 {nd}/{len(js)} 个完整Run；"
                         f"累计任务 {sum(j['n'] for j in js)}/{sum(j['expected'] for j in js)}。")
    if stages.get("k6b_selection_done"):
        lines.append("- K6-B 动态Dev-300 checkpoint选择已完成。")
    if stages.get("k6d_selection_done"):
        lines.append("- K6-D 动态Dev-300 checkpoint选择已完成。")
    lines.append("")
    # history diag
    done, findings = history_diag_status()
    if done:
        lines.append(f"历史SR诊断：已完成 {len(done)}/3 个报告" +
                     (f"；主要发现：{findings}" if findings else "。"))
    else:
        lines.append("历史SR诊断：待执行/进行中（将优先完成K6-B旧选中5个ckpt的动态Dev-300评测后执行）。")
    # ETA
    # remaining training
    t_train = max(train_etas) if train_etas else 0.0
    # eval remaining tasks
    rem_tasks = sum(max(0, j["expected"] - j["n"]) for j in jobs if not j.get("done"))
    # estimate per-worker rate from currently active
    rates = []
    for j in active:
        rates.append(eval_job_rate(j, j["n"], now, samples))
    rate_w = (sum(rates) / len(rates)) if rates else 30.0
    # include planned val jobs not yet enqueued (5*(2498+2826) per family)
    for fam in ("k6b", "k6d"):
        if not stages.get(f"{fam}_val_enqueued"):
            rem_tasks += 5 * (2498 + 2826)
    w_now = max(1, len(active))
    work_during_train = rate_w * w_now * t_train
    if rem_tasks <= work_during_train:
        t_total = rem_tasks / (rate_w * w_now) if rem_tasks > 0 else 0.0
    else:
        t_total = t_train + (rem_tasks - work_during_train) / (rate_w * 6.0)
    done_at = datetime.fromtimestamp(now + t_total * 60).strftime("%m-%d %H:%M")
    lines.append(f"整体判断：训练{'正常推进' if train_etas or all_train_done else '等待/检查'}；"
                 f"评测队列完成 {sum(1 for j in jobs if j.get('done'))}/{len(jobs)}，"
                 f"剩余约{rem_tasks}个任务；当前单worker约{rate_w:.1f}任务/min，训练结束后按6个并行worker估算。")
    lines.append(f"全部任务预计完成时间：{done_at}（动态估计）。")
    gi = git_info()
    lines.append(f"GitHub：本地HEAD {gi.get('head')}，{gi.get('ahead','')}；"
                 f"最近成功推送 {gi.get('last_push_commit') or '无记录'}（{gi.get('last_push') or '尚无'}）。")
    # anomaly state
    anomalies = state.get("recent_anomalies", [])
    if anomalies:
        lines.append("运行状态：存在异常记录：" + "；".join(anomalies[-3:]))
    else:
        lines.append("运行状态：正常。")
    return "\n".join(lines) + "\n"


def milestone_report(alg, ep):
    label, rdir = TRAIN_RUNS[alg]
    rows = train_history(rdir)
    if len(rows) < ep:
        return None
    n = len(rows)
    def seg(lo, hi):
        r = rows[lo:hi]
        if not r: return None
        return {
            "n": len(r),
            "actual": sum(float(x["reward"]) for x in r) / len(r),
            "sr": sum(1.0 for x in r if x["success"]) / len(r),
            "e2e": sum(float(x["d_sum_ms"]) for x in r) / len(r),
            "regret": sum(float(x.get("latency_regret_mean") or 0.0) for x in r) / len(r),
        }
    cur = seg(max(0, n - 500), n)
    prev = seg(max(0, n - 1000), max(0, n - 500))
    first = seg(0, min(500, n))
    lines = [f"# {label} 训练阶段趋势（ep{ep}里程碑，当前记录{n}）", "",
             "| 窗口 | Actual Reward | SR | 累积E2E ms | Regret ms |",
             "|---|---:|---:|---:|---:|"]
    for name, s in (("首500", first), ("前500", prev), ("最近500", cur)):
        if s:
            lines.append(f"| {name} | {s['actual']:.4f} | {s['sr']*100:.1f}% | "
                         f"{s['e2e']:.0f} | {s['regret']:.1f} |")
    if prev and cur:
        lines += ["",
                  f"相比前500：Reward {cur['actual']-prev['actual']:+.4f}，"
                  f"SR {(cur['sr']-prev['sr'])*100:+.1f}pp，"
                  f"E2E {cur['e2e']-prev['e2e']:+.0f}ms，"
                  f"Regret {cur['regret']-prev['regret']:+.1f}ms。"]
    if first and cur:
        lines.append(f"相比首500：Reward {cur['actual']-first['actual']:+.4f}，"
                     f"SR {(cur['sr']-first['sr'])*100:+.1f}pp，"
                     f"E2E {cur['e2e']-first['e2e']:+.0f}ms。")
    lines += ["", f"判断：Reward {'改善' if first and cur['actual']>first['actual'] else '未改善'}；"
              f"SR {'提高' if first and cur['sr']>first['sr'] else '未提高'}；"
              f"累积E2E {'下降' if first and cur['e2e']<first['e2e'] else '未下降'}。"]
    return "\n".join(lines) + "\n"


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    state = read_json(STATE_P, {}) or {}
    state.setdefault("last_report_time", 0)
    state.setdefault("samples", [])
    state.setdefault("milestones_done", {})
    state.setdefault("recent_anomalies", [])
    while True:
        t = time.time()
        try:
            sample = {"t": t}
            for alg, (_, rdir) in TRAIN_RUNS.items():
                sample[f"train_count:{alg}"] = len(train_history(rdir))
            jobs, _ = eval_jobs_progress()
            for j in jobs:
                sample[f"eval_count:{j['id']}"] = j["n"]
            state["samples"].append(sample)
            # keep 4h of samples
            state["samples"] = [s for s in state["samples"] if t - s["t"] <= 4 * 3600]
            # milestone detection
            for alg in TRAIN_ORDER:
                n = sample[f"train_count:{alg}"]
                for ep in INITIAL_MILESTONES:
                    key = f"{alg}:{ep}"
                    if n >= ep and not state["milestones_done"].get(key):
                        # regenerate full analysis
                        subprocess.run(["/home/zhangty/envs/citynav-mec/bin/python", "-I",
                                        str(TRAIN_ANALYSIS), "--quiet"], timeout=300)
                        mdir = K6ROOT / "k6d_five_algorithm_training/reports/milestones"
                        mdir.mkdir(parents=True, exist_ok=True)
                        rep = milestone_report(alg, ep)
                        if rep:
                            (mdir / f"K6D_{alg}_EP{ep}.md").write_text(rep)
                        state["milestones_done"][key] = nowstr()
                        with open(LOGD / "milestone.log", "a") as f:
                            f.write(f"[{nowstr()}] milestone {alg} ep{ep} reached (n={n})\n")
            # 30-min report
            if t - state.get("last_report_time", 0) >= 1800 or not Path(LOGD / "latest_report.md").exists():
                try:
                    txt = compose_report(state)
                    (LOGD / "latest_report.md").write_text(txt)
                    rdir = LOGD / "reports"
                    rdir.mkdir(exist_ok=True)
                    (rdir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md").write_text(txt)
                    with open(LOGD / "reports_history.md", "a") as f:
                        f.write(txt + "\n---\n")
                    state["last_report_time"] = t
                    state["last_report_success"] = nowstr()
                    state["recent_last_report_ok"] = True
                except Exception as e:
                    state["recent_last_report_ok"] = False
                    state["last_report_error"] = str(e)
                    with open(LOGD / "monitor_errors.log", "a") as f:
                        f.write(f"[{nowstr()}] report error {e}\n")
            state["heartbeat"] = t
            state["heartbeat_iso"] = nowstr()
            tmp = STATE_P.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=1))
            tmp.replace(STATE_P)
        except Exception as e:
            with open(LOGD / "monitor_errors.log", "a") as f:
                f.write(f"[{nowstr()}] loop error {e}\n")
        time.sleep(60)


if __name__ == "__main__":
    main()
