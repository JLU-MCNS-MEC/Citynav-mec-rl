#!/usr/bin/env python3
"""Target watcher for user-revised K12-Joint-A 4000-episode horizon.

Waits until each own trainer has completed the target episode and its last.pt checkpoint is
durably replaced, then sends SIGTERM only to that own trainer. The patched independent
scheduler then resumes from the durable Ep4000 checkpoint with --episodes 4000, which
strictly trims any >4000 tail, rewrites target effective_config, saves final checkpoints and
writes DONE without mixing episodes. Never touches other users/experiments and never kills
before the target checkpoint is durable.
"""
from __future__ import annotations
import fcntl, json, os, signal, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

TARGET = int(jc.TARGET_EPISODES)
OPS = jc.OPS; LOG = jc.SERVER_LOG
STATE = OPS / "stop4000_state.json"

def now(): return jc.now_bjt()
def log(m):
    with open(LOG / "stop4000.log", "a", encoding="utf-8") as f: f.write(f"{now()} {m}\n")
def save(st): jc.write_json_atomic(STATE, st)

def last_history_episode(hp):
    try:
        with open(hp, "rb") as f:
            f.seek(0, os.SEEK_END); sz = f.tell()
            if sz <= 0: return 0
            back = min(sz, 65536); f.seek(sz - back); data = f.read().decode("utf-8", "replace")
        lines = [x for x in data.splitlines() if x.strip()]
        for ln in reversed(lines):
            try: return int(json.loads(ln).get("episode", 0))
            except Exception: continue
    except Exception: pass
    return 0

def count_history(hp):
    try: return sum(1 for ln in open(hp, encoding="utf-8", errors="replace") if ln.strip())
    except Exception: return 0

def main():
    jc.ensure_dirs()
    lockf = open(OPS / "stop4000.lock", "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print("ANOTHER STOP4000"); return 3
    st = jc.read_json(STATE, {}) or {}
    triggered = st.get("triggered", {}) or {}
    baselines = st.get("baseline_last_pt_mtime", {}) or {}
    for aid in jc.ALGO_IDS:
        if aid not in baselines:
            lp = Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]["run_dir"]) / "last.pt"
            baselines[aid] = lp.stat().st_mtime if lp.exists() else 0.0
    st.update({"started": st.get("started") or now(), "target": TARGET, "pid": os.getpid(),
               "triggered": triggered, "baseline_last_pt_mtime": baselines})
    save(st); log(f"STOP4000_START pid={os.getpid()} target={TARGET}")
    import torch
    while True:
        if (OPS / "STOP_OPS").exists() or (OPS / "PIPELINE_DONE.json").exists():
            log("STOP/DONE marker detected; exiting"); break
        ops = jc.read_json(OPS / "ops_state.json", {}) or {}
        jobs = ops.get("jobs", {}) or {}
        done_all = True
        for aid in jc.ALGO_IDS:
            meta = jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]
            rd = Path(meta["run_dir"]); hp = rd / "history.jsonl"; lp = rd / "last.pt"; dp = rd / "DONE"
            ent = jobs.get(aid, {}) or {}
            done = dp.exists() and count_history(hp) >= TARGET
            if not done: done_all = False
            if done:
                continue
            if aid in triggered:
                continue
            ep_hist = last_history_episode(hp)
            if ep_hist < TARGET or not lp.exists():
                continue
            lpm = lp.stat().st_mtime
            if lpm <= float(baselines.get(aid, 0.0)) + 1e-6:
                continue
            # verify durable checkpoint episode == target
            try:
                ck = torch.load(lp, map_location="cpu", weights_only=False)
                ck_ep = int(ck.get("episode", -1))
                del ck
            except Exception as e:
                log(f"CK_LOAD_FAIL {aid}: {type(e).__name__}: {e}; retry")
                continue
            if ck_ep != TARGET:
                log(f"CK_EP_MISMATCH {aid}: last.pt episode={ck_ep} expected={TARGET} hist_ep={ep_hist}; not stopping")
                continue
            pid = ent.get("pid")
            if not pid or not jc.pid_alive(pid, marker="j_train.py"):
                # scheduler will handle; record nothing
                continue
            try:
                os.kill(int(pid), signal.SIGTERM)
                triggered[aid] = {"time": now(), "pid": int(pid), "hist_ep_at_stop": ep_hist,
                                  "checkpoint_episode": ck_ep, "last_pt_mtime": lpm,
                                  "note": "durable ep4000 checkpoint confirmed before SIGTERM; patched scheduler resumes --episodes 4000 to trim tail and write DONE"}
                log(f"STOP_SIGNAL {aid} pid={pid} hist_ep={ep_hist} ck_ep={ck_ep}")
                with open(ROOT / "RECOVERY_LOG.md", "a", encoding="utf-8") as f:
                    f.write(f"- {now()}: 按用户13:23指令将训练目标由6000调整为4000；{aid} 到达 Ep4000 且 last.pt(stage持久化) 已验证 episode=4000（历史当时末条 ep={ep_hist}），仅向本实验进程 pid={pid} 发送 SIGTERM；独立调度器随后以 --resume last.pt --episodes 4000 严格裁剪>4000尾并写DONE；不改超参/奖励/种子/任务顺序。\n")
            except Exception as e:
                log(f"STOP_SIGNAL_FAIL {aid} pid={pid}: {type(e).__name__}: {e}")
            st.update({"time": now(), "triggered": triggered, "baseline_last_pt_mtime": baselines,
                       "job_progress": {a: count_history(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) / "history.jsonl") for a in jc.ALGO_IDS}})
            save(st)
        st["time"] = now(); st["job_progress"] = {a: count_history(Path(jc.TASK_BY_ID[jc.CONFIG["algorithms"][a]["id"]]["run_dir"]) / "history.jsonl") for a in jc.ALGO_IDS}
        save(st)
        if done_all:
            log("ALL_SIX_DONE_AT_TARGET"); break
        time.sleep(0.2)
    return 0

if __name__ == "__main__":
    sys.exit(main())
