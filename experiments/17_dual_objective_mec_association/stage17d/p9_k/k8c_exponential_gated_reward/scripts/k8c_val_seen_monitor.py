#!/usr/bin/env python3
"""K8-C1 Val-Seen eval monitor: latest_report.md / monitor_state.json every 60s."""
from __future__ import annotations
import json, math, time
from datetime import datetime
from pathlib import Path
import numpy as np
LOGD = Path("/data/citynav_mec/logs/p9_k8c_val_seen"); LOGD.mkdir(parents=True, exist_ok=True)
ROOT = Path("/data/citynav_mec/runs/p9_k/k8c_val_seen/K8-C1")
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
MARKER = LOGD / "FINAL_K8C1_VAL_SEEN_PUBLISHED"
LATEST = LOGD / "latest_report.md"; MON = LOGD / "monitor_state.json"
def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def load_rows(a):
    p = ROOT / a / "journal.jsonl"; rows = []
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                try: rows.append(json.loads(ln))
                except Exception: pass
    return rows
def metric(rows):
    if not rows: return None
    succ = [r for r in rows if r.get("success")]; fail = [r for r in rows if not r.get("success")]
    n = len(rows); ns = len(succ); sr = ns / n
    D = np.asarray([float(r["d_sum_ms"]) for r in rows], float)
    out = {"n": n, "sr": sr, "reward": float(np.mean([float(r["reward_online"]) for r in rows])),
           "d_all": float(D.mean()), "success_D": float(np.mean([float(r["d_sum_ms"]) for r in succ])) if succ else None,
           "success_ss": (float(sum(float(r["d_sum_ms"]) for r in succ) / max(sum(int(r["service_count"]) for r in succ), 1)) if succ else None),
           "failure_steps": float(np.mean([int(r["steps"]) for r in fail])) if fail else None}
    out["ref_c1"] = float(np.mean([float(r["ref_c1"]) for r in rows]))
    out["ref_c2"] = float(np.mean([float(r["ref_c2"]) for r in rows]))
    out["ref_k8b"] = float(np.mean([float(r["ref_k8b"]) for r in rows]))
    return out
def main():
    while True:
        if MARKER.exists():
            print(f"[{nowstr()}] FINAL marker exists; monitor exiting", flush=True); return 0
        try:
            q = {}
            try: q = json.loads((LOGD / "queue_state.json").read_text())
            except Exception: pass
            tasks = q.get("train", {})
            lines = [f"【K8-C1 Val-Seen 五算法闭环测试进展｜{nowstr()}】", "",
                     "- 协议：K8-C1 (α=0.3, β=0.7, D_ref=10000ms)，冻结 5000 局末态策略，确定性动作，2498 个 val_seen 任务按原 manifest 顺序连续非分片评测；历史 SR 状态通道从空窗口开始按任务顺序更新；3 GPU、每卡最多 2 进程（GPU0 DQN+SAC, GPU1 TD3+DDPG, GPU2 PPO）。", "",
                     "| 算法 | 状态 | 已评/2498 | SR(截至当前) | 实际奖励均值 | Ref-C1 | Ref-C2 | Ref-K8B | 成功D ms | 成功单步ms | 失败步数 | GPU |",
                     "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            summary = {}
            for a in ALGOS:
                rows = load_rows(a); m = metric(rows); t = tasks.get(a, {})
                done = (ROOT / a / "complete.json").exists() and (ROOT / a / "DONE").exists()
                status = "done" if done else t.get("status", "pending")
                def F(v, d=4): return "NA" if v is None else f"{float(v):.{d}f}"
                def P(v): return "NA" if v is None else f"{float(v)*100:.1f}%"
                if m:
                    lines.append(f"| {a.upper()} | {status} | {len(rows)}/2498 | {P(m['sr'])} | {F(m['reward'])} | {F(m['ref_c1'])} | {F(m['ref_c2'])} | {F(m['ref_k8b'])} | {F(m['success_D'],1)} | {F(m['success_ss'],1)} | {F(m['failure_steps'],2)} | GPU{t.get('gpu','—')} |")
                else:
                    lines.append(f"| {a.upper()} | {status} | 0/2498 | NA | NA | NA | NA | NA | NA | NA | NA | GPU{t.get('gpu','—')} |")
                summary[a] = {"n": len(rows), "status": status, "gpu": t.get("gpu"), "metrics": m}
            lines += ["", f"队列：done={q.get('done_count',0)}/5，running={q.get('running_count',0)}，pending={q.get('pending_count',0)}，blocked={q.get('blocked_count',0)}；heartbeat={time.time():.0f}"]
            LATEST.write_text("\n".join(lines) + "\n")
            MON.write_text(json.dumps({"heartbeat": time.time(), "heartbeat_iso": nowstr(), "summary": summary,
                                       "done_count": q.get("done_count", 0)}, indent=1))
        except Exception as e:
            try:
                with open(LOGD / "monitor_errors.log", "a") as f: f.write(f"[{nowstr()}] {type(e).__name__}: {e}\n")
            except Exception: pass
        time.sleep(60)
if __name__ == "__main__":
    main()
