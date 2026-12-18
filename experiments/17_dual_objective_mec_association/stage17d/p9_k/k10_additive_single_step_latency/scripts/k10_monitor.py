#!/usr/bin/env python3
"""Persistent K10 monitor: six runs (K10-A/B x DQN/DDPG/SAC), writes latest_base6_report.md
(not latest_report.md, which is reserved for the 10-run cron progress report) and
monitor_state.json every 60 seconds. Exits on FINAL_K10_PUBLISHED."""
from __future__ import annotations
import json, subprocess, time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

LOGD = Path("/data/citynav_mec/logs/p9_k10"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k10")
ALGOS = [("dqn", "DQN"), ("ddpg", "DDPG"), ("sac", "SAC")]; CONFIGS = ["K10-A", "K10-B"]
FINAL = LOGD / "FINAL_K10_PUBLISHED"; LATEST = LOGD / "latest_base6_report.md"; MONSTATE = LOGD / "monitor_state.json"

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def f(v, d=4):
    if v is None: return "NA"
    try:
        if isinstance(v, float) and not np.isfinite(v): return "NA"
    except Exception: pass
    return f"{float(v):.{d}f}"

def tail_rows(cfg, algo, max_lines=160):
    p = RUNROOT / cfg / f"D_{algo}/history.jsonl"
    if not p.exists(): return []
    try:
        size = p.stat().st_size
        with open(p, "rb") as fh:
            fh.seek(max(0, size - (1 << 20))); data = fh.read()
        if size > (1 << 20) and b"\n" in data: data = data.split(b"\n", 1)[1]
        rows = []
        for ln in data.decode("utf-8", "replace").splitlines()[-max_lines:]:
            if ln.strip():
                try: rows.append(json.loads(ln))
                except Exception: pass
        return rows
    except Exception: return []
def line_count(p):
    try:
        with open(p, "rb") as fh: return sum(1 for _ in fh)
    except Exception: return 0

def m100(rows, n=100):
    if not rows: return None
    rs = rows[-n:]
    succ = [r for r in rs if r.get("success")]
    fail = [r for r in rs if not r.get("success")]
    rw = np.asarray([float(r.get("actual_episode_reward", r.get("reward", 0.0))) for r in rs], float)
    out = {"n": len(rs), "preliminary": len(rs) < n, "n_success": len(succ), "sr": len(succ) / len(rs),
           "reward": float(rw.mean()), "r_ref_A": float(np.mean([float(r.get("r_ref_A", 0.0)) for r in rs])),
           "r_ref_9A": float(np.mean([float(r.get("r_ref_9A", 0.0)) for r in rs])),
           "r_ref_9C": float(np.mean([float(r.get("r_ref_9C", 0.0)) for r in rs])),
           "success_single_step_ms": None, "success_single_step_pooled_ms": None,
           "all_task_single_step_ms": None, "success_D_ms": None, "failure_steps": None,
           "history_sr_clipped": float(np.mean([float(r.get("history_sr_clipped", 0.0)) for r in rs])),
           "denominator_ms": float(np.mean([float(r.get("latency_denominator_ms", 400.0)) for r in rs])),
           "zero_service_count": int(sum(1 for r in rs if int(r.get("valid_service_count", 0)) == 0))}
    if succ:
        Ls = np.asarray([float(r["avg_single_step_latency_ms"]) for r in succ if r.get("avg_single_step_latency_ms") is not None], float)
        Ds = np.asarray([float(r["cumulative_e2e_ms"]) for r in succ], float)
        Ts = np.asarray([max(int(r["valid_service_count"]), 1) for r in succ], float)
        out["success_single_step_ms"] = float(Ls.mean()) if len(Ls) == len(succ) else None
        out["success_single_step_pooled_ms"] = float(Ds.sum() / Ts.sum()) if Ts.sum() > 0 else None
        out["success_D_ms"] = float(Ds.mean())
    valid = [r for r in rs if int(r.get("valid_service_count", 0)) > 0 and r.get("avg_single_step_latency_ms") is not None]
    if valid:
        out["all_task_single_step_ms"] = float(np.mean([float(r["avg_single_step_latency_ms"]) for r in valid]))
    if fail: out["failure_steps"] = float(np.mean([float(r["navigation_steps"]) for r in fail]))
    return out

def gpu_info():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15).stdout
        gpus = {}; u2i = {}
        for ln in o.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]
            idx = int(p[0]); u2i[p[1]] = idx
            gpus[idx] = {"used": int(float(p[2])), "total": int(float(p[3])), "free": int(float(p[4])), "util": int(float(p[5])), "uuid": p[1]}
        o2 = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=15).stdout
        apps = []
        for ln in o2.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]
            if len(p) < 4: continue
            try: pid = int(p[1]); mem = int(float(p[3]))
            except Exception: pid = p[1]; mem = None
            apps.append({"gpu": u2i.get(p[0]), "pid": pid, "name": p[2], "used_mib": mem})
        return gpus, apps
    except Exception: return {}, []
def parse_json(p, default=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return default

def main():
    while True:
        try:
            qst = parse_json(LOGD / "queue_state.json", {}) or {}
            monprev = parse_json(MONSTATE, {}) or {}
            gpus, apps = gpu_info()
            own = {}
            try:
                ps = subprocess.run(["ps", "-eo", "pid,pcpu,pmem,etime,args"], capture_output=True, text=True, timeout=15).stdout
                for ln in ps.splitlines():
                    if "train_p9k10.py" not in ln or "python" not in ln: continue
                    parts = ln.strip().split(None, 4)
                    if len(parts) < 5: continue
                    pid, pcpu, pmem, etime, args = parts
                    cfg = None; algo = None
                    for c in CONFIGS:
                        if f"--config-name {c} " in args: cfg = c
                    for a, au in ALGOS:
                        if f"--algorithm {a} " in args: algo = au
                    if cfg and algo:
                        own[int(pid)] = {"run_id": f"{cfg}-{algo}", "config": cfg, "algo": algo,
                                         "pcpu": float(pcpu), "pmem": float(pmem), "etime": etime, "pid": int(pid)}
            except Exception: own = {}
            own_pids = set(own.keys())
            foreign = [x for x in apps if x.get("pid") not in own_pids]
            try: created = qst.get("created"); start_ts = datetime.strptime(created, "%Y-%m-%d %H:%M:%S").timestamp() if created else None
            except Exception: start_ts = None
            if start_ts is None:
                starts = [t.get("started") for t in (qst.get("train") or {}).values() if t.get("started")]
                start_ts = min(starts) if starts else None
            elapsed = (time.time() - start_ts) if start_ts else None
            lines = ["【K10-A / K10-B 实验进展】", "", f"北京时间：{nowstr()}",
                     f"已运行时间：{f(elapsed/60,1) if elapsed is not None else 'NA'} 分钟",
                     "当前阶段：" + ("全部完成并远端验证（FINAL_K10_PUBLISHED）。" if FINAL.exists() else "正式训练中（K10-A/K10-B × DQN/DDPG/SAC，各5000局；三卡双进程按算法配对；训练-only）"), "",
                     "| GPU | 实验 | 算法 | Episode | 完成率 | M100奖励 | M100 SR | 成功任务单步时延ms | GPU显存 | GPU利用率 | ETA |",
                     "|---|---|---|---:|---:|---:|---:|---:|---|---:|---|"]
            summary = {}; total_eps = 0; etas = []
            gmap = qst.get("gpu_map", {})
            for cfg in CONFIGS:
                for a, au in ALGOS:
                    rid = f"{cfg}-{au}"; rows = tail_rows(cfg, a)
                    hp = RUNROOT / cfg / f"D_{a}/history.jsonl"; n = line_count(hp) if hp.exists() else 0
                    total_eps += n; done = (RUNROOT / cfg / f"D_{a}/DONE").exists()
                    t = (qst.get("train") or {}).get(rid, {})
                    status = "done" if done else (t.get("status") or ("running" if n else "pending"))
                    m = m100(rows) if rows else None
                    secs = [float(r.get("episode_time_sec", 0.0)) for r in rows[-100:] if r.get("episode_time_sec")]
                    avg_sec = float(np.mean(secs)) if secs else None
                    eta_sec = None; eta_str = "—"
                    if not done and n > 0 and avg_sec and avg_sec > 0:
                        eta_sec = max(5000 - n, 0) * avg_sec; etas.append(eta_sec)
                        eta_str = (datetime.now() + timedelta(seconds=eta_sec)).strftime("%H:%M") + f"（约{eta_sec/60:.0f}分）"
                    elif done: eta_str = "已完成"
                    g = t.get("gpu"); g = int(g) if g is not None else None
                    if g is None:
                        # parse from own processes / gpu_map
                        oid = [k for k, v in own.items() if v["run_id"] == rid]
                        if oid:
                            for ap in apps:
                                if ap["pid"] == oid[0]: g = ap["gpu"]; break
                    mem_str = "NA"; util_str = "NA"
                    if g in gpus:
                        mem_str = f"{gpus[g]['used']}/{gpus[g]['total']} MiB"; util_str = f"{gpus[g]['util']}%"
                    lines.append(f"| GPU{g if g is not None else '?'} | {cfg} | {au} | {n}/5000 | {100.0*n/5000:.1f}% | {f(m['reward'] if m else None)} | "
                                 f"{(f'{m['sr']*100:.1f}%' if m else 'NA')} | {f(m['success_single_step_ms'] if m else None,1)} | {mem_str} | {util_str} | {eta_str} |")
                    summary[rid] = {"config": cfg, "algo": au, "n": n, "status": status, "m100": m,
                                    "avg_ep_sec": avg_sec, "eta_sec": eta_sec, "eta": eta_str, "gpu": g}
            lines += ["", "补充："]
            lines.append(f"- 整体进度与趋势：总 {total_eps}/30000（{100.0*total_eps/30000:.1f}%）。")
            for cfg in CONFIGS:
                vals = [summary[f"{cfg}-{au}"]["m100"]["reward"] for a, au in ALGOS if summary[f"{cfg}-{au}"]["m100"]]
                srs = [summary[f"{cfg}-{au}"]["m100"]["sr"] for a, au in ALGOS if summary[f"{cfg}-{au}"]["m100"]]
                Ls = [summary[f"{cfg}-{au}"]["m100"]["success_single_step_ms"] for a, au in ALGOS if summary[f"{cfg}-{au}"]["m100"] and summary[f"{cfg}-{au}"]["m100"]["success_single_step_ms"] is not None]
                if vals:
                    sep_r = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
                    lines.append(f"  - {cfg}：M100实际奖励范围 {min(vals):.4f}–{max(vals):.4f}（算法差 {sep_r:.4f}），SR {min(srs)*100:.1f}%–{max(srs)*100:.1f}%（≥50%算法数 {sum(1 for s in srs if s>=0.5)}/3），成功单步 {min(Ls) if Ls else None}–{max(Ls) if Ls else None} ms。")
            lines.append(f"- 异常/快速失败监控：各 run NUMERIC_FAILURE={sum(1 for cfg in CONFIGS for a, au in ALGOS if (RUNROOT/cfg/f'D_{a}/NUMERIC_FAILURE.json').exists())}；队列 blocked={qst.get('n_blocked',0)}；history 停滞检查=" +
                         ("无异常" if not any((RUNROOT/cfg/f"D_{a}/history.jsonl").exists() and not (RUNROOT/cfg/f"D_{a}/DONE").exists() and (time.time()-(RUNROOT/cfg/f"D_{a}/history.jsonl").stat().st_mtime)>1200 for cfg in CONFIGS for a, au in ALGOS) else "存在停滞"))
            if etas:
                tr = max(etas); fr = datetime.now() + timedelta(seconds=tr); fin = datetime.now() + timedelta(seconds=tr + 45 * 60)
                lines.append(f"- ETA：整体训练约 {tr/60:.0f} 分钟（约 {fr.strftime('%H:%M')} 完成）；全部实验含分析/绘图/报告/推送约 {fin.strftime('%H:%M')}（+45min 中值估计，按实测吞吐动态更新）。")
            else:
                lines.append("- ETA：样本积累中，开始写入后按近期吞吐动态更新。")
            for cfg in CONFIGS:
                for a, au in ALGOS:
                    s = summary[f"{cfg}-{au}"]
                    lines.append(f"  - {cfg}-{au}：{s['status']}，{s['n']}/5000，近期均 {f(s['avg_ep_sec'],2)}s/ep，ETA {s['eta']}。")
            lines += ["", "GPU / CPU / 内存 / 进程："]
            for g in sorted(gpus):
                d = gpus[g]
                own_names = [f"{v['run_id']}(pid={k},CPU={v['pcpu']:.0f}%)" for k, v in own.items() if any(x.get("pid") == k and x.get("gpu") == g for x in apps)]
                fa = [x for x in foreign if x.get("gpu") == g]
                lines.append(f"- GPU{g}: util={d['util']}% used={d['used']}/{d['total']} MiB free={d['free']} MiB | 本项目: {own_names or '无'} | 其他/系统: {[(x['pid'], x['name'], x['used_mib']) for x in fa]}")
            lines.append(f"- 本项目训练PID：{sorted(own.keys())}；MemAvailable={f(int(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0])/1024/1024,2)} GiB")
            lines += ["", "里程碑 / Checkpoint / 异常：" ]
            for cfg in CONFIGS:
                for a, au in ALGOS:
                    d = RUNROOT / cfg / f"D_{a}"
                    sts = sorted([p.name for p in d.glob("stage_stats_ep*.json")]) if d.exists() else []
                    pts = sorted([p.name for p in d.glob("stage_*.pt")]) if d.exists() else []
                    ms = sorted([p.name for p in (d / "checkpoints").glob("milestone_*.pt")]) if (d / "checkpoints").exists() else []
                    lines.append(f"- {cfg}-{au}: stage_stats={sts or '—'}; stage_ckpt={pts[-1] if pts else '—'}; milestones={ms or '—'}; last.pt={(d/'last.pt').exists()}; DONE={(d/'DONE').exists()}")
            lines.append(f"- 上次汇报: {monprev.get('last_report_iso','—')}；heartbeat: {monprev.get('heartbeat_iso','—')}")
            try:
                df = subprocess.run(["df", "-h", "/data"], capture_output=True, text=True, timeout=10).stdout.splitlines()[-1]
                lines.append("- 磁盘：" + " ".join(df.split()))
            except Exception: pass
            pst = parse_json(LOGD / "git_push_status.json", {}) or {}
            lines.append(f"- GitHub同步：last_success={pst.get('last_success')} commit={pst.get('last_success_commit','无')} time={pst.get('last_success_time','—')} err={pst.get('last_error')}")
            lines.append(f"heartbeat={time.time():.0f}")
            LATEST.write_text("\n".join(lines) + "\n")
            MONSTATE.write_text(json.dumps({"heartbeat": time.time(), "heartbeat_iso": nowstr(), "last_report_iso": nowstr(),
                                            "summary": summary, "gpu_map": gmap, "queue_updated": qst.get("updated"),
                                            "elapsed_sec": elapsed}, indent=1) + "\n")
        except Exception as e:
            try:
                with open(LOGD / "monitor_errors.log", "a") as fh: fh.write(f"[{nowstr()}] {type(e).__name__}: {e}\n")
            except Exception: pass
        if FINAL.exists(): time.sleep(2); return 0
        time.sleep(60)

if __name__ == "__main__":
    raise SystemExit(main())
