#!/usr/bin/env python3
"""Persistent K9-C monitor: writes latest_report.md / monitor_state.json every 60s."""
from __future__ import annotations
import json, subprocess, time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

LOGD = Path("/data/citynav_mec/logs/p9_k9c"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k9c")
ALGOS = [("dqn", "DQN"), ("ddpg", "DDPG"), ("sac", "SAC")]
FINAL = LOGD / "FINAL_K9C_PUBLISHED"
LATEST = LOGD / "latest_report.md"; MONSTATE = LOGD / "monitor_state.json"

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def f(v, d=4):
    if v is None: return "NA"
    try:
        if isinstance(v, float) and not np.isfinite(v): return "NA"
    except Exception: pass
    return f"{float(v):.{d}f}"

def tail_rows(algo, max_lines=160):
    p = RUNROOT / f"D_{algo}/history.jsonl"
    if not p.exists(): return []
    try:
        size = p.stat().st_size
        with open(p, "rb") as fh:
            chunk = 1 << 20; data = b""
            fh.seek(max(0, size - chunk))
            data = fh.read()
            if size > chunk:
                # drop possible partial first line
                if b"\n" in data: data = data.split(b"\n", 1)[1]
            lines = [ln for ln in data.decode("utf-8", "replace").splitlines() if ln.strip()]
            rows = []
            for ln in lines[-max_lines:]:
                try: rows.append(json.loads(ln))
                except Exception: pass
            return rows
    except Exception:
        return []

def m100(rows, n=100):
    if not rows: return None
    rs = rows[-n:]
    succ = [r for r in rs if r.get("success")]
    fail = [r for r in rs if not r.get("success")]
    rw = np.asarray([float(r.get("training_reward", r.get("reward", 0.0))) for r in rs], float)
    rc = np.asarray([float(r.get("k9c_reference_reward", 0.0)) for r in rs], float)
    ra = np.asarray([float(r.get("k9a_reference_reward", 0.0)) for r in rs], float)
    sr = len(succ) / len(rs)
    out = {"n": len(rs), "n_success": len(succ), "sr": sr,
           "reward": float(rw.mean()), "ref_c": float(rc.mean()), "ref_a": float(ra.mean()),
           "success_conditional_latency_reward": None, "success_single_step_ms": None,
           "success_cumulative_D_ms": None, "success_single_step_pooled_ms": None,
           "failure_steps": float(np.mean([float(r["steps"]) for r in fail])) if fail else None}
    if succ:
        cs = np.asarray([float(r["c_i"]) for r in succ], float)
        Ls = np.asarray([float(r["L_i_ms"]) for r in succ if r.get("L_i_ms") is not None], float)
        Ds = np.asarray([float(r["D_i_ms"]) for r in succ], float)
        Ts = np.asarray([max(int(r["T_i"]), 1) for r in succ], float)
        out["success_conditional_latency_reward"] = float(1.0 - cs.mean())
        out["success_single_step_ms"] = float(Ls.mean()) if len(Ls) == len(succ) else None
        out["success_cumulative_D_ms"] = float(Ds.mean())
        out["success_single_step_pooled_ms"] = float(Ds.sum() / Ts.sum()) if Ts.sum() > 0 else None
    return out

def gpu_info():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        gpus = {}
        uuid_to_idx = {}
        for ln in o.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]
            idx = int(p[0]); gpus[idx] = {"uuid": p[1], "used": int(float(p[2])), "total": int(float(p[3])),
                                         "free": int(float(p[4])), "util": int(float(p[5]))}
            uuid_to_idx[p[1]] = idx
        o2 = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        apps = []
        for ln in o2.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]
            if len(p) < 4: continue
            try: pid = int(p[1]); mem = int(float(p[3]))
            except Exception: pid = p[1]; mem = None
            apps.append({"gpu": uuid_to_idx.get(p[0]), "pid": pid, "name": p[2], "used_mib": mem})
        return gpus, apps
    except Exception:
        return {}, []

def parse_state():
    try: return json.loads((LOGD / "queue_state.json").read_text())
    except Exception: return {}
def parse_mon():
    try: return json.loads(MONSTATE.read_text())
    except Exception: return {}

def main():
    while True:
        try:
            qst = parse_state(); monprev = parse_mon(); gpus, apps = gpu_info()
            if (LOGD / "FINAL_K9C_PUBLISHED").exists():
                pass
            own = {}
            try:
                ps = subprocess.run(["ps", "-eo", "pid,pcpu,pmem,etime,args"], capture_output=True, text=True, timeout=15).stdout
                for ln in ps.splitlines():
                    if "train_p9k9c.py" not in ln or "python" not in ln: continue
                    parts = ln.strip().split(None, 4)
                    if len(parts) < 5: continue
                    pid, pcpu, pmem, etime, args = parts
                    if "--config-name K9-C" not in args: continue
                    for a, au in ALGOS:
                        if f"--algorithm {a} " in args:
                            own[int(pid)] = {"run_id": f"K9-C-{au}", "algo": a, "pcpu": float(pcpu), "pmem": float(pmem), "etime": etime, "pid": int(pid)}
            except Exception: own = {}
            own_pids = set(own.keys())
            foreign_apps = [x for x in apps if x.get("pid") not in own_pids]
            lines = [f"【K9-C 自动进展汇报｜{nowstr()}】", ""]
            lines.append("当前阶段：" + ("全部完成并已远程验证（FINAL_K9C_PUBLISHED）。" if FINAL.exists()
                                      else "K9-C 三算法训练中（DQN/DDPG/SAC，各5000局；单卡单进程；训练-only）。"))
            lines.append("一、训练进展（M100=最近100局；成功单步时延为每条成功任务 L_i=D_i/T_i 任务等权平均）")
            lines.append("| 算法 | 当前Episode | 完成比例 | M100实际奖励 | M100 SR | M100成功条件时延奖励 | M100成功单步时延ms | M100成功累积时延ms | 预计完成时间 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
            summary = {}; total_eps = 0; etas = []; now = time.time()
            try:
                created = qst.get("created"); train_start = datetime.strptime(created, "%Y-%m-%d %H:%M:%S").timestamp() if created else None
            except Exception: train_start = None
            if train_start is None:
                starts = [t.get("started") for t in (qst.get("train") or {}).values() if t.get("started")]
                train_start = min(starts) if starts else None
            elapsed_sec = (now - train_start) if train_start else None
            for a, au in ALGOS:
                rows = tail_rows(a); n = len(rows) if rows else 0
                # infer total rows from file line count if tail saturated
                hp = RUNROOT / f"D_{a}/history.jsonl"
                if hp.exists():
                    try:
                        with open(hp, "rb") as fh:
                            n_file = sum(1 for _ in fh)
                        n = n_file
                    except Exception: pass
                total_eps += n
                done = (RUNROOT / f"D_{a}/DONE").exists()
                t = (qst.get("train") or {}).get(f"K9-C-{au}", {})
                status = "done" if done else (t.get("status") or ("running" if rows else "pending"))
                m = m100(rows) if rows else None
                ep_secs = [float(r.get("episode_time_sec", 0.0)) for r in rows[-100:] if r.get("episode_time_sec")]
                avg_ep_sec = float(np.mean(ep_secs)) if ep_secs else None
                eta_sec = None; eta_str = "—"
                if not done and n > 0 and avg_ep_sec and avg_ep_sec > 0:
                    eta_sec = max(5000 - n, 0) * avg_ep_sec; etas.append(eta_sec)
                    eta_time = datetime.now() + timedelta(seconds=eta_sec)
                    eta_str = eta_time.strftime("%H:%M") + f"（约{eta_sec/60:.0f}分）"
                elif done: eta_str = "已完成"
                lines.append(f"| {au} | {n}/5000 | {100.0*n/5000:.1f}% | {f(m['reward'] if m else None)} | "
                             f"{(f'{m['sr']*100:.1f}%' if m else 'NA')} | {f(m['success_conditional_latency_reward'] if m else None)} | "
                             f"{f(m['success_single_step_ms'] if m else None,1)} | {f(m['success_cumulative_D_ms'] if m else None,1)} | {eta_str} |")
                summary[a] = {"n": n, "status": status, "m100": m, "avg_ep_sec": avg_ep_sec,
                              "eta_sec": eta_sec, "eta": eta_str,
                              "gpu": t.get("gpu")}
            lines.append("")
            lines.append(f"整体进度：{total_eps}/15000（{100.0*total_eps/15000:.1f}%）。")
            if etas:
                tr_eta = max(etas); tr_finish = datetime.now() + timedelta(seconds=tr_eta)
                analysis_eta = (datetime.now() + timedelta(seconds=tr_eta + 45*60)).strftime("%H:%M")
                lines.append(f"整体训练 ETA：约 {tr_eta/60:.0f} 分钟（最慢算法；预计训练完成 {tr_finish.strftime('%Y-%m-%d %H:%M')}）；之后分析/绘图/报告/推送约30–60分钟，最终交付预计约 {analysis_eta}（+45min 中值估计）。")
            else:
                lines.append("整体训练 ETA：计算中（尚无足够episode耗时样本）。")
            if elapsed_sec is not None:
                avg_all = [summary[a]["avg_ep_sec"] for a in summary if summary[a]["avg_ep_sec"]]
                lines.append(f"已运行：{elapsed_sec/60:.1f} 分钟（启动 {datetime.fromtimestamp(train_start).strftime('%Y-%m-%d %H:%M:%S')}）；近期平均每episode耗时：" +
                             "，".join(f"{a.upper()} {summary[a]['avg_ep_sec']:.2f}s" for a in summary if summary[a]["avg_ep_sec"]) + "。")
            lines.append("")
            lines.append("二、GPU / CPU / 内存 / 进程（只读 nvidia-smi 与 ps）")
            gmap = qst.get("gpu_map", {})
            for g in sorted(gpus):
                d = gpus[g]
                own_names = [f"{v['run_id']}(pid={k},CPU={v['pcpu']:.0f}%,RSS={v['pmem']:.1f}%)" for k, v in own.items()
                             if any(x.get("pid") == k and x.get("gpu") == g for x in apps) or (v["algo"] in gmap and gmap.get(v["algo"]) == g)]
                own_names = sorted(set(own_names))
                fa = [x for x in foreign_apps if x.get("gpu") == g]
                lines.append(f"- GPU{g} ({d['total']} MiB): util={d['util']}% used={d['used']} MiB free={d['free']} MiB | 本项目: {own_names if own_names else '无'} | 其他/系统: {[(x['pid'], x['name'], x['used_mib']) for x in fa]}")
            lines.append(f"- 本项目训练进程PID: {sorted(own.keys())}；queue状态: done={qst.get('n_done',0)} running={qst.get('n_running',0)} pending={qst.get('n_pending',0)} blocked={qst.get('n_blocked',0)}")
            try:
                load = open('/proc/loadavg').read().split()[:3]
                mem = {}
                for ln in open('/proc/meminfo'):
                    if ln.startswith(('MemTotal:','MemAvailable:')):
                        k, v = ln.split(':', 1); mem[k.strip()] = int(v.split()[0])
                lines.append(f"- CPU loadavg(1/5/15m)={load}；MemAvailable={mem.get('MemAvailable',0)/1024/1024:.2f} GiB / MemTotal={mem.get('MemTotal',0)/1024/1024:.2f} GiB")
            except Exception: pass
            lines.append("")
            lines.append("三、里程碑、Checkpoint与异常检查")
            msgs = []
            for a, au in ALGOS:
                d = RUNROOT / f"D_{a}"
                st = sorted([p.name for p in d.glob("stage_stats_ep*.json")]) if d.exists() else []
                pts = sorted([p.name for p in d.glob("stage_*.pt")]) if d.exists() else []
                msgs.append(f"{au}: stage_stats={st or '—'}; stage_ckpt={pts[-1] if pts else '—'}; last.pt={ (d/'last.pt').exists() }; DONE={(d/'DONE').exists()}")
            lines += ["- " + m for m in msgs]
            anomalies = []
            for a, au in ALGOS:
                d = RUNROOT / f"D_{a}"
                if (d / "NUMERIC_FAILURE.json").exists(): anomalies.append(f"{au}: NUMERIC_FAILURE")
                hp = d / "history.jsonl"
                if hp.exists() and not (d / "DONE").exists():
                    age = time.time() - hp.stat().st_mtime
                    if age > 1200: anomalies.append(f"{au}: history stale {age/60:.1f} min")
                t = (qst.get("train") or {}).get(f"K9-C-{au}", {})
                if t.get("status") == "blocked": anomalies.append(f"{au}: blocked {t.get('last_error')}")
                m = summary[a].get("m100")
                if m and m.get("n", 0) > 0 and any(not np.isfinite(float(x)) for x in [m.get("reward",0), m.get("sr",0)]):
                    anomalies.append(f"{au}: non-finite M100")
            lines.append("- 异常检查：" + ("；".join(anomalies) if anomalies else "无"))
            # monitor heartbeat freshness self
            if monprev.get("last_report_iso"):
                lines.append(f"- 上次汇报: {monprev.get('last_report_iso')}；watchdog_heartbeat: {monprev.get('heartbeat_iso')}")
            try:
                df = subprocess.run(["df", "-h", "/data"], capture_output=True, text=True, timeout=10).stdout.splitlines()[-1]
                lines.append("- 磁盘：" + " ".join(df.split()))
            except Exception: pass
            try:
                pst = json.loads((LOGD / "git_push_status.json").read_text())
            except Exception: pst = {}
            lines.append(f"- GitHub同步：last_success={pst.get('last_success')} commit={pst.get('last_success_commit','无')} time={pst.get('last_success_time','—')} err={pst.get('last_error')}")
            lines.append(f"heartbeat={time.time():.0f}")
            LATEST.write_text("\n".join(lines) + "\n")
            MONSTATE.write_text(json.dumps({"heartbeat": time.time(), "heartbeat_iso": nowstr(),
                                            "last_report_iso": nowstr(), "summary": summary,
                                            "gpu_map": gmap, "queue_updated": qst.get("updated"),
                                            "elapsed_sec": elapsed_sec}, indent=1) + "\n")
        except Exception as e:
            try:
                with open(LOGD / "monitor_errors.log", "a") as fh: fh.write(f"[{nowstr()}] {type(e).__name__}: {e}\n")
            except Exception: pass
        if FINAL.exists():
            time.sleep(2); return 0
        time.sleep(60)

if __name__ == "__main__":
    raise SystemExit(main())
