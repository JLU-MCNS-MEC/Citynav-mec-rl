#!/usr/bin/env python3
"""Dynamic 3-GPU orchestrator for K10-A Dev-300 (45 checkpoints x 300 tasks)
and Val-Seen (5 DRL selected checkpoints x 2498 tasks + 3 fixed policies).

- Every job is one independent continuous non-sharded eval_worker process.
- Initial priority: GPU0 DQN Dev-300, GPU1 PPO Dev-300, GPU2 DDPG Dev-300.
- After all 9 checkpoints of an algorithm pass audit, selects the unique best
  checkpoint by Dev-300 mean K10-A reward and enqueues its Val-Seen job.
- Memory-aware: one ~13.5 GB worker per GPU unless free memory allows safe 2nd.
- Resumes workers from complete task boundaries; never modifies training or
  other users' processes.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from k10a_common import *  # noqa: E402,F403

PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = SERVER_LOG_DIR
VAL_SEEN_EP5000_DIR = NEW / "val_seen_ep5000"
WORKER_LOGD = LOGD / "workers"
REQ_DIR = LOGD / "publish_requests"
LOCK = LOGD / "orchestrator.lock"
PIDF = LOGD / "orchestrator.pid"
STATE_P = NEW / "logs/orchestrator_state.json"
EVENTS_P = LOGD / "orchestrator_events.jsonl"
STOP = LOGD / "STOP_SERVICES"
FINAL_MARK = LOGD / "FINAL_K10A_PUBLISHED"
ORCH_LOG = NEW / "logs/orchestrator.log"
RECOVERY_LOG = REPORTS_DIR / "K10A_DEV300_VAL_SEEN_RECOVERY_LOG.md"
RECOVERY_LOCK = LOGD / "recovery_log.lock"
NEED_MIB = 15500          # measured single worker peak ~13.5 GB + safety
RESERVE_MIB = 14000
RESERVE_SEC = 70
MAX_PER_GPU = 2
MAX_TOTAL = 6
ALGO_ORDER = ["dqn", "ppo", "ddpg", "sac", "td3"]
FIXED_ORDER = ["min_latency", "max_quality_sr", "weighted05_sr"]


def now_bjt():
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def log(msg, event=None):
    line = f"[{now_bjt()}] {msg}"
    print(line, flush=True)
    try:
        with open(ORCH_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if event is not None:
            with open(EVENTS_P, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": now_bjt(), "msg": msg, **event}, ensure_ascii=False) + "\n")
    except Exception:
        pass


def append_recovery(text):
    lockf = open(RECOVERY_LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        p = RECOVERY_LOG
        if not p.exists():
            p.write_text("# K10-A Dev-300 / Val-Seen 异常与恢复日志\n\n", encoding="utf-8")
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"- {now_bjt()}：{text}\n")
    finally:
        fcntl.flock(lockf, fcntl.LOCK_UN)
        lockf.close()


def run_cmd(cmd, timeout=30):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        return subprocess.CompletedProcess(cmd, 99, "", str(e))


def query_gpus():
    r = run_cmd(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu",
                 "--format=csv,noheader,nounits"], timeout=15)
    out = {}
    for ln in (r.stdout or "").splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) >= 6:
            try:
                idx = int(parts[0])
                out[idx] = {"index": idx, "used_mib": float(parts[1]), "total_mib": float(parts[2]),
                            "free_mib": float(parts[3]), "util_pct": float(parts[4]), "temp_c": float(parts[5])}
            except Exception:
                pass
    return out


def ps_workers():
    r = run_cmd(["ps", "-u", str(os.getuid()), "-o", "pid=,args="], timeout=15)
    out = []
    for ln in (r.stdout or "").splitlines():
        ln = ln.strip()
        if "eval_worker.py" not in ln or "run_orchestrator" in ln:
            continue
        try:
            pid = int(ln.split(None, 1)[0])
            args = ln.split(None, 1)[1]
        except Exception:
            continue
        if " --job-id " not in args:
            continue
        def get(flag):
            m = re.search(rf"{re.escape(flag)}\s+(\S+)", args)
            return m.group(1) if m else None
        job_id = get("--job-id")
        outarg = get("--out")
        dev = get("--device") or ""
        try:
            gpu = int(dev.split(":")[1]) if ":" in dev else None
        except Exception:
            gpu = None
        if not job_id or not outarg:
            continue
        out_p = Path(outarg)
        if not (str(out_p).startswith(str(NEW))):
            continue
        out.append({"pid": pid, "job_id": job_id, "out": str(out_p), "gpu": gpu,
                    "split": get("--split"), "strategy": get("--strategy")})
    return out


def pid_alive(pid, job_id):
    try:
        os.kill(int(pid), 0)
    except Exception:
        return False
    try:
        args = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode(errors="replace").replace("\x00", " ")
        return "eval_worker.py" in args and f"--job-id {job_id}" in args
    except Exception:
        return False


def request_publish(name, message, paths, tag=None):
    REQ_DIR.mkdir(parents=True, exist_ok=True)
    sent = LOGD / "phase_requests"; sent.mkdir(exist_ok=True)
    marker = sent / f"{name}.sent"
    if marker.exists():
        return False
    req = {"name": name, "message": message, "paths": paths, "tag": tag or name, "created_at": now_bjt()}
    tmp = REQ_DIR / f".{name}.tmp"
    tmp.write_text(json.dumps(req, ensure_ascii=False, indent=1))
    os.replace(tmp, REQ_DIR / f"{int(time.time()*1000):013d}_{name}.json")
    marker.write_text(now_bjt() + "\n")
    log(f"publish requested {name} paths={len(paths)}")
    return True


def phase_requests():
    request_publish(
        "phase1_code_tests_manifest_dataset",
        "K10-A Dev-300/Val-Seen phase1: evaluation code, reward consistency tests (15/15 PASS), 45 checkpoint manifest, dataset audit and task manifests (no plots; K10-A original reward; non-sharded protocol)",
        [
            ".gitignore", "configs", "scripts", "tests",
            "manifests/K10A_DEV300_CHECKPOINT_MANIFEST.json",
            "manifests/K10A_DEV300_TASK_MANIFEST.json",
            "manifests/K10A_VAL_SEEN_TASK_MANIFEST.json",
            "data/k10a_dataset_audit.json",
            "data/k10a_reward_consistency_tests.json",
            "data/k10a_smoke_results.json",
            "reports/K10A_DEV300_DATASET_AUDIT.md",
            "reports/K10A_REWARD_CONSISTENCY_AUDIT.md",
        ], tag="phase1",
    )
    audit_p = DATA_DIR / "k10a_fixed_policy_reuse_audit.json"
    if audit_p.exists():
        d = json.loads(audit_p.read_text())
        if d.get("all_three_reused"):
            request_publish(
                "phase2_fixed_policy_reuse",
                "K10-A Dev-300/Val-Seen phase2: three fixed-policy historical Val-Seen reuse audit, frozen expert closed-loop SR quality audit, K10-A reward recomputation and standardized per-task data (no new inference for reused policies)",
                [
                    "reports/K10A_FIXED_POLICY_REUSE_AUDIT.md",
                    "reports/K10A_EXPERT_SR_QUALITY_AUDIT.md",
                    "data/k10a_fixed_policy_reuse_audit.json",
                    "data/K10A_FIXED_POLICY_VAL_SEEN_METRICS.json",
                    "val_seen/min_latency", "val_seen/max_quality_sr", "val_seen/weighted05_sr",
                ], tag="phase2",
            )


def checkpoint_info_map():
    cm = json.loads((MANIFESTS_DIR / "K10A_DEV300_CHECKPOINT_MANIFEST.json").read_text())
    return cm["entries"]


def make_specs(ck_map):
    specs = {}
    for algo in ALGOS:
        for ep in CANDIDATE_EPISODES:
            key = f"K10-A-{ALGO_DISPLAY[algo]}-ep{ep}"
            ce = ck_map[key]
            jid = f"dev300:{algo}:ep{ep}"
            if ep == 1000 and algo in ("dqn", "ppo", "ddpg"):
                prio = (-1, {"dqn": 0, "ppo": 1, "ddpg": 2}[algo], ep)
                pref = {"dqn": 0, "ppo": 1, "ddpg": 2}[algo]
            else:
                prio = (1, CANDIDATE_EPISODES.index(ep), ALGO_ORDER.index(algo))
                pref = None
            specs[jid] = {
                "job_id": jid, "kind": "dev300", "split": "dev300", "strategy": algo,
                "algorithm": algo, "strategy_name": ALGO_DISPLAY[algo], "episode": ep,
                "checkpoint": ce["path"], "checkpoint_sha256": ce["sha256"],
                "out": str(DEV300_DIR / algo / f"ep{ep:04d}"), "expected_rows": 300,
                "priority_order": prio,
                "preferred_gpu": pref,
            }
    # Supplement Val-Seen Episode-5000 closed-loop tests for algorithms whose
    # Dev-300 selected checkpoint is NOT Episode 5000 (user follow-up request).
    sel0 = read_sel()
    for algo, ssel in sel0.items():
        if int(ssel.get("episode", 0)) == 5000:
            continue
        key = f"K10-A-{ALGO_DISPLAY[algo]}-ep5000"
        ce = ck_map[key]
        jid = f"supp_ep5000:{algo}"
        specs[jid] = {
            "job_id": jid, "kind": "supp_ep5000", "split": "val_seen", "strategy": algo,
            "algorithm": algo, "strategy_name": ALGO_DISPLAY[algo], "episode": 5000,
            "checkpoint": ce["path"], "checkpoint_sha256": ce["sha256"],
            "out": str(VAL_SEEN_EP5000_DIR / algo), "expected_rows": 2498,
            "priority_order": (2, ALGO_ORDER.index(algo), 5000), "preferred_gpu": None,
        }
    # Fixed policies: if reuse audit says not reused, add full Val-Seen rerun jobs.
    rp = DATA_DIR / "k10a_fixed_policy_reuse_audit.json"
    if rp.exists():
        rd = json.loads(rp.read_text())
        for key in FIXED_ORDER:
            pol = rd.get("policies", {}).get(key, {})
            if not pol.get("reused"):
                jid = f"val_seen:{key}"
                specs[jid] = {
                    "job_id": jid, "kind": "val_seen", "split": "val_seen", "strategy": key,
                    "algorithm": "", "strategy_name": FIXED_DISPLAY[key], "episode": None,
                    "checkpoint": None, "checkpoint_sha256": None,
                    "out": str(VAL_SEEN_DIR / key), "expected_rows": 2498,
                    "priority_order": (1, 10 + FIXED_ORDER.index(key), 0), "preferred_gpu": None,
                }
    return specs


def read_sel():
    p = MANIFESTS_DIR / "K10A_SELECTED_CHECKPOINTS.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text()).get("selected", {})
    except Exception:
        return {}


def audit_job_complete(spec):
    out = Path(spec["out"])
    jp = out / "journal.jsonl"
    if not jp.exists():
        return False, {"reason": "no journal"}
    try:
        tasks, _mp, _ms, _isha = load_tasks(spec["split"])
        rows = read_journal(jp, drop_partial=True)
        if len(rows) != len(tasks):
            return False, {"reason": f"rows {len(rows)} != {len(tasks)}"}
        ep = spec.get("episode") if spec["kind"] == "dev300" or spec.get("algorithm") else None
        sha = spec.get("checkpoint_sha256")
        aud = audit_rows(rows, tasks, spec["split"], checkpoint_episode=spec.get("episode") if spec.get("algorithm") else None,
                         checkpoint_sha256=sha)
        if not aud["audit_pass"]:
            return False, {"reason": "audit failed", "errors": aud["errors"][:5]}
        if not (out / "DONE").exists():
            return False, {"reason": "DONE file missing"}
        return True, aud
    except Exception as e:
        return False, {"reason": f"{type(e).__name__}: {e}"}


def tail_has_oom(path):
    try:
        txt = Path(path).read_text(errors="replace")[-4000:].lower()
        return ("out of memory" in txt) or ("cuda error: out of memory" in txt)
    except Exception:
        return False


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    WORKER_LOGD.mkdir(parents=True, exist_ok=True)
    REQ_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR).mkdir(exist_ok=True)
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("orchestrator already running")
        return 3
    PIDF.write_text(str(os.getpid()))
    ck_map = checkpoint_info_map()
    specs = make_specs(ck_map)
    # Reconstruct existing state.
    jobs = {}
    if STATE_P.exists():
        try:
            old = json.loads(STATE_P.read_text())
            jobs = old.get("jobs", {})
        except Exception:
            jobs = {}
    # Ensure selected Val-Seen jobs exist in specs BEFORE adoption/reconciliation.
    for algo, sel in read_sel().items():
        jid = f"val_seen:{algo}"
        if jid not in specs:
            specs[jid] = {
                "job_id": jid, "kind": "val_seen", "split": "val_seen", "strategy": algo,
                "algorithm": algo, "strategy_name": ALGO_DISPLAY[algo], "episode": sel["episode"],
                "checkpoint": sel["checkpoint_path"], "checkpoint_sha256": sel["checkpoint_sha256"],
                "out": str(VAL_SEEN_DIR / algo), "expected_rows": 2498,
                "priority_order": (0, ALGO_ORDER.index(algo), 0), "preferred_gpu": None,
            }
    for jid, spec in specs.items():
        j = jobs.get(jid, {})
        if j.get("out") != spec["out"]:
            j = {"status": "pending", "attempts": 0}
        j.update({k: spec[k] for k in ("job_id", "kind", "split", "strategy", "strategy_name",
                                        "algorithm", "episode", "checkpoint", "checkpoint_sha256",
                                        "out", "expected_rows")})
        j.setdefault("status", "pending")
        j.setdefault("attempts", 0)
        j.setdefault("cooldown_until", 0)
        j.setdefault("pid", None)
        j.setdefault("gpu", None)
        jobs[jid] = j
    # Adopt surviving workers.
    workers = ps_workers()
    alive_map = {}
    for w in workers:
        jid = w["job_id"]
        if jid not in specs:
            continue
        if jid in alive_map:
            log(f"WARN duplicate worker PID for {jid}: {alive_map[jid]['pid']} and {w['pid']}", {"event": "duplicate_worker"})
            append_recovery(f"检测到重复进程 job={jid} pid={w['pid']}，保留已记录进程 {alive_map[jid]['pid']}；不中断健康进程。")
            continue
        alive_map[jid] = w
        j = jobs[jid]
        j.update({"status": "running", "pid": w["pid"], "gpu": w["gpu"],
                  "adopted_at": now_bjt(), "started_at": j.get("started_at") or now_bjt()})
    # Mark already-complete formal jobs.
    for jid, j in jobs.items():
        spec = specs[jid]
        if j["status"] == "done":
            continue
        if j.get("status") == "running" and pid_alive(j.get("pid"), jid):
            continue
        ok, aud = audit_job_complete(spec)
        if ok:
            j.update({"status": "done", "finished_at": j.get("finished_at") or now_bjt(),
                      "pid": None, "audit_pass": True, "metrics": aud["metrics"]})
            log(f"adopt already-complete job {jid}", {"event": "job_already_done"})
    # Ensure val_seen DRL jobs exist for already selected checkpoints.
    for algo, sel in read_sel().items():
        jid = f"val_seen:{algo}"
        if jid not in specs:
            specs[jid] = {
                "job_id": jid, "kind": "val_seen", "split": "val_seen", "strategy": algo,
                "algorithm": algo, "strategy_name": ALGO_DISPLAY[algo], "episode": sel["episode"],
                "checkpoint": sel["checkpoint_path"], "checkpoint_sha256": sel["checkpoint_sha256"],
                "out": str(VAL_SEEN_DIR / algo), "expected_rows": 2498,
                "priority_order": (0, ALGO_ORDER.index(algo), 0), "preferred_gpu": None,
            }
            if jid not in jobs:
                jobs[jid] = {**{k: specs[jid][k] for k in ("job_id", "kind", "split", "strategy", "strategy_name",
                                                              "algorithm", "episode", "checkpoint", "checkpoint_sha256",
                                                              "out", "expected_rows")},
                             "status": "pending", "attempts": 0, "cooldown_until": 0, "pid": None, "gpu": None}
    phase_requests()
    log("orchestrator started; jobs=%d" % len(jobs), {"event": "orc_start"})
    reservations = {}  # job_id -> (gpu, mib, expire)
    procs = {}         # job_id -> Popen for children started by this process
    finalize_launched = False
    last_state_write = 0
    while True:
        if STOP.exists():
            log("STOP_SERVICES present; orchestrator exiting after ensuring no own worker remains to adopt", {"event": "stop_marker"})
            # Do not kill running workers mid-task unless final marker says complete;
            # if final marker exists, workers should already be done.
            if FINAL_MARK.exists():
                break
        specs = make_specs(ck_map)
        # Add selected val_seen specs dynamically.
        selected = read_sel()
        for algo, sel in selected.items():
            jid = f"val_seen:{algo}"
            if jid not in specs:
                specs[jid] = {
                    "job_id": jid, "kind": "val_seen", "split": "val_seen", "strategy": algo,
                    "algorithm": algo, "strategy_name": ALGO_DISPLAY[algo], "episode": sel["episode"],
                    "checkpoint": sel["checkpoint_path"], "checkpoint_sha256": sel["checkpoint_sha256"],
                    "out": str(VAL_SEEN_DIR / algo), "expected_rows": 2498,
                    "priority_order": (0, ALGO_ORDER.index(algo), 0), "preferred_gpu": None,
                }
            if jid not in jobs:
                jobs[jid] = {**{k: specs[jid][k] for k in ("job_id", "kind", "split", "strategy", "strategy_name",
                                                              "algorithm", "episode", "checkpoint", "checkpoint_sha256",
                                                              "out", "expected_rows")},
                             "status": "pending", "attempts": 0, "cooldown_until": 0, "pid": None, "gpu": None}
                log(f"enqueued val_seen job for {algo} selected ep={sel['episode']}", {"event": "enqueue_val", "algo": algo, "episode": sel["episode"]})
            if int(sel.get("episode", 0)) != 5000:
                sjid = f"supp_ep5000:{algo}"
                if sjid not in specs:
                    key = f"K10-A-{ALGO_DISPLAY[algo]}-ep5000"
                    ce = ck_map[key]
                    specs[sjid] = {
                        "job_id": sjid, "kind": "supp_ep5000", "split": "val_seen", "strategy": algo,
                        "algorithm": algo, "strategy_name": ALGO_DISPLAY[algo], "episode": 5000,
                        "checkpoint": ce["path"], "checkpoint_sha256": ce["sha256"],
                        "out": str(VAL_SEEN_EP5000_DIR / algo), "expected_rows": 2498,
                        "priority_order": (2, ALGO_ORDER.index(algo), 5000), "preferred_gpu": None,
                    }
                if sjid not in jobs:
                    jobs[sjid] = {**{k: specs[sjid][k] for k in ("job_id", "kind", "split", "strategy", "strategy_name",
                                                                   "algorithm", "episode", "checkpoint", "checkpoint_sha256",
                                                                   "out", "expected_rows")},
                                  "status": "pending", "attempts": 0, "cooldown_until": 0, "pid": None, "gpu": None}
                    log(f"enqueued supplement Val-Seen ep5000 job for {algo}", {"event": "enqueue_supp", "algo": algo, "episode": 5000})
        # 1) Check running jobs.
        for jid, j in list(jobs.items()):
            if j.get("status") != "running":
                continue
            spec = specs.get(jid)
            if spec is None:
                continue
            pid = j.get("pid")
            alive = pid is not None and pid_alive(pid, jid)
            if alive:
                continue
            # Process gone. Reap if child.
            rc = None
            if jid in procs:
                try:
                    rc = procs[jid].poll()
                except Exception:
                    rc = None
                if rc is None:
                    # still alive according to Popen? check pid_alive; if not, communicate briefly
                    try:
                        rc = procs[jid].wait(timeout=2)
                    except Exception:
                        rc = None
                procs.pop(jid, None)
            log_path = WORKER_LOGD / (jid.replace(":", "_") + ".log")
            ok, aud = audit_job_complete(spec)
            if ok:
                j.update({"status": "done", "finished_at": now_bjt(), "pid": None,
                          "audit_pass": True, "metrics": aud["metrics"]})
                reservations.pop(jid, None)
                log(f"job DONE {jid} n={aud['metrics']['n']} avg_reward={aud['metrics']['avg_reward']:.6f} sr={aud['metrics']['sr']:.6f}",
                    {"event": "job_done", "job_id": jid})
                # Supplement Val-Seen Episode 5000 metrics + phase4 supplement publish.
                if spec.get("kind") == "supp_ep5000":
                    sel_now_metrics = read_sel()
                    write_json_atomic(Path(spec["out"]) / "metrics.json", {
                        "split": "val_seen", "supplement": True,
                        "supplement_for": "Dev-300 selected episode != 5000",
                        "dev300_selected_episode": sel_now_metrics.get(spec["algorithm"], {}).get("episode"),
                        "strategy": spec["strategy"], "strategy_name": spec["strategy_name"],
                        "algorithm": spec["algorithm"], "checkpoint_episode": spec["episode"],
                        "checkpoint_sha256": spec["checkpoint_sha256"], "n": aud["metrics"]["n"],
                        "audit_pass": True, **aud["metrics"],
                    })
                    request_publish(
                        f"phase4_supp_ep5000_{spec['algorithm']}",
                        f"K10-A Dev-300/Val-Seen phase4 supplement: {spec['strategy_name']} Val-Seen Episode-5000 checkpoint full 2498-task continuous non-sharded control (Dev-300 selected ep{sel_now_metrics.get(spec['algorithm'], {}).get('episode')} != 5000; formal selection unchanged; audit PASS)",
                        [f"val_seen_ep5000/{spec['algorithm']}"], tag=f"phase4_supp_{spec['algorithm']}",
                    )
                # Write per-policy metrics.json for val_seen DRL.
                if spec["kind"] == "val_seen" and spec.get("algorithm"):
                    write_json_atomic(Path(spec["out"]) / "metrics.json", {
                        "split": "val_seen", "strategy": spec["strategy"], "strategy_name": spec["strategy_name"],
                        "algorithm": spec["algorithm"], "checkpoint_episode": spec["episode"],
                        "checkpoint_sha256": spec["checkpoint_sha256"], "n": aud["metrics"]["n"],
                        "audit_pass": True, **aud["metrics"],
                    })
                    request_publish(
                        f"phase4_val_seen_{spec['algorithm']}",
                        f"K10-A Dev-300/Val-Seen phase4: {spec['strategy_name']} Val-Seen full 2498-task continuous non-sharded result for Dev-300 selected ep{spec['episode']} (K10-A reward audit PASS)",
                        [f"val_seen/{spec['algorithm']}"], tag=f"phase4_{spec['algorithm']}",
                    )
            else:
                # Check if another worker pid survived (race / adoption).
                w_now = [w for w in ps_workers() if w["job_id"] == jid]
                if w_now:
                    j.update({"pid": w_now[0]["pid"], "gpu": w_now[0]["gpu"], "status": "running"})
                    continue
                attempts = int(j.get("attempts", 0)) + 1
                oom = tail_has_oom(log_path)
                err = aud.get("reason", "process exited without DONE")
                j.update({"status": "pending", "pid": None, "attempts": attempts,
                          "cooldown_until": time.time() + min(60 * attempts, 300),
                          "last_error": ("CUDA_OOM: " if oom else "") + err,
                          "last_failed_at": now_bjt()})
                reservations.pop(jid, None)
                log(f"job FAILED {jid} rc={rc} attempt={attempts} oom={oom} reason={err}",
                    {"event": "job_failed", "job_id": jid, "attempt": attempts, "oom": oom, "reason": str(err)})
                append_recovery(f"评测任务 {jid} 进程退出未完成（rc={rc}，第 {attempts} 次尝试，CUDA OOM={oom}，原因：{err}）；保留 journal 并从最后完整任务边界自动恢复，不跳过任务、不改奖励与任务数量。")
        # 2) Trigger selection for algorithms whose 9 dev300 jobs all done.
        sel_now = read_sel()
        for algo in ALGOS:
            if algo in sel_now:
                continue
            jids = [f"dev300:{algo}:ep{ep}" for ep in CANDIDATE_EPISODES]
            if all(jobs.get(x, {}).get("status") == "done" and jobs.get(x, {}).get("audit_pass") for x in jids):
                log(f"all 9 Dev-300 checkpoints done for {algo}; running selection", {"event": "select_start", "algo": algo})
                r = run_cmd([PY, "-I", str(HERE / "select_checkpoints.py"), "--algorithm", algo], timeout=300)
                if r.returncode == 0:
                    sel_new = read_sel()
                    if algo in sel_new:
                        sel = sel_new[algo]
                        log(f"SELECTED {algo} ep={sel['episode']} dev300_avg_reward={sel['dev300_metrics']['dev300_avg_reward']:.12f} sha={sel['checkpoint_sha256'][:12]}",
                            {"event": "selected", "algo": algo, "episode": sel["episode"]})
                        append_recovery(f"{ALGO_DISPLAY[algo]} 9/9 候选 checkpoint 完成并通过审计，按唯一标准 Dev-300 K10-A 平均奖励最大值锁定 Episode {sel['episode']}（平均奖励 {sel['dev300_metrics']['dev300_avg_reward']:.12f}，SHA256 {sel['checkpoint_sha256']}），并自动加入 Val-Seen 队列。")
                        request_publish(
                            f"phase3_dev300_{algo}",
                            f"K10-A Dev-300 phase3: {ALGO_DISPLAY[algo]} 9/9 candidate checkpoints evaluated, selected ep{sel['episode']} by highest Dev-300 K10-A mean reward (audit PASS; non-sharded 300 tasks per checkpoint)",
                            ["dev300/" + algo, "data/K10A_DEV300_ALL_CHECKPOINT_METRICS.csv",
                             "reports/K10A_DEV300_CHECKPOINT_SELECTION.md", "manifests/K10A_SELECTED_CHECKPOINTS.json"],
                            tag=f"phase3_{algo}",
                        )
                    else:
                        log(f"selection returned rc0 but {algo} missing from selected manifest", {"event": "select_missing"})
                        append_recovery(f"{ALGO_DISPLAY[algo]} 选择脚本返回 0 但未写入选中清单，稍后重试。")
                else:
                    log(f"selection failed {algo} rc={r.returncode} err={r.stderr[-500:]}", {"event": "select_fail", "algo": algo})
                    append_recovery(f"{ALGO_DISPLAY[algo]} Dev-300 选择脚本失败 rc={r.returncode}：{(r.stderr or r.stdout)[-300:]}；保持已完成结果，自动重试。")
        # 3) Finalization trigger check.
        if not finalize_launched:
            all_dev = all(jobs.get(f"dev300:{a}:ep{ep}", {}).get("status") == "done"
                          for a in ALGOS for ep in CANDIDATE_EPISODES)
            sel_all = all(a in read_sel() for a in ALGOS)
            all_val = all(jobs.get(f"val_seen:{a}", {}).get("status") == "done" for a in ALGOS)
            sel_now_all = read_sel()
            supp_expected = [a for a in ALGOS if a in sel_now_all and int(sel_now_all[a].get("episode", 0)) != 5000]
            all_supp = all(jobs.get(f"supp_ep5000:{a}", {}).get("status") == "done" for a in supp_expected)
            fixed_ok = True
            rp = DATA_DIR / "k10a_fixed_policy_reuse_audit.json"
            if rp.exists():
                rd = json.loads(rp.read_text())
                for k in FIXED_ORDER:
                    if not rd.get("policies", {}).get(k, {}).get("reused"):
                        fixed_ok = fixed_ok and (jobs.get(f"val_seen:{k}", {}).get("status") == "done")
            else:
                fixed_ok = False
            if all_dev and sel_all and all_val and fixed_ok and all_supp:
                log("ALL FORMAL JOBS DONE; launching finalization pipeline", {"event": "finalize_start"})
                finalize_launched = True
                write_json_atomic(LOGD / "finalize_requested.json", {"time": now_bjt()})
                try:
                    r = subprocess.run([PY, "-I", str(HERE / "finalize.py")], cwd=str(NEW),
                                       capture_output=True, text=True, timeout=3600)
                    log(f"finalize rc={r.returncode} tail={(r.stdout or '')[-1000:]} {(r.stderr or '')[-1000:]}",
                        {"event": "finalize_end", "rc": r.returncode})
                    if r.returncode == 0 and FINAL_MARK.exists():
                        log("finalization and remote verification completed; exiting orchestrator", {"event": "finalize_verified"})
                        break
                    else:
                        append_recovery(f"finalize.py 返回 rc={r.returncode}，最终标记存在={FINAL_MARK.exists()}；保留全部数据并等待下一次自动修复/重试。")
                        finalize_launched = False
                        time.sleep(30)
                except Exception as e:
                    log(f"finalize exception {type(e).__name__}: {e}", {"event": "finalize_exception"})
                    append_recovery(f"finalize.py 调用异常 {type(e).__name__}: {e}；稍后重试。")
                    finalize_launched = False
                    time.sleep(30)
        # 4) Launch pending jobs.
        gpus = query_gpus()
        active_by_gpu = {0: 0, 1: 0, 2: 0}
        for jid, j in jobs.items():
            if j.get("status") == "running" and pid_alive(j.get("pid"), jid):
                g = j.get("gpu")
                if g in active_by_gpu:
                    active_by_gpu[g] += 1
        for jid, (g, mib, exp) in list(reservations.items()):
            if exp < time.time() or jobs.get(jid, {}).get("status") != "running":
                reservations.pop(jid, None)
        pending = []
        nowt = time.time()
        for jid, j in jobs.items():
            if jid not in specs:
                continue
            if j.get("status") == "pending" and nowt >= float(j.get("cooldown_until", 0)):
                pending.append((specs[jid]["priority_order"], jid))
        pending.sort(key=lambda x: (x[0], x[1]))
        total_active = sum(active_by_gpu.get(g, 0) for g in gpus)
        for _prio, jid in pending:
            if total_active >= MAX_TOTAL:
                break
            spec = specs[jid]
            j = jobs[jid]
            # Skip if another worker for same job alive (adopted race).
            if any(pid_alive(j.get("pid"), jid) for _ in [0]):
                continue
            # Determine GPU.
            cand = []
            forced = spec.get("preferred_gpu") if int(j.get("attempts", 0)) == 0 else None
            for g in sorted(gpus):
                info = gpus[g]
                if active_by_gpu.get(g, 0) >= MAX_PER_GPU:
                    continue
                res = sum(m for jj, (gg, m, ee) in reservations.items() if gg == g and ee >= nowt)
                if info["free_mib"] - res < NEED_MIB:
                    continue
                cand.append((g, active_by_gpu.get(g, 0), info["free_mib"] - res))
            chosen = None
            if cand:
                cand.sort(key=lambda x: (x[1], -x[2]))
                if forced is not None and any(c[0] == forced for c in cand):
                    chosen = forced
                else:
                    chosen = cand[0][0]
            if chosen is None:
                continue
            out_dir = Path(spec["out"]); out_dir.mkdir(parents=True, exist_ok=True)
            log_path = WORKER_LOGD / (jid.replace(":", "_") + ".log")
            cmd = [PY, "-I", str(HERE / "eval_worker.py"), "--split", spec["split"],
                   "--strategy", spec["strategy"], "--device", f"cuda:{chosen}",
                   "--out", spec["out"], "--job-id", jid]
            if spec.get("algorithm"):
                cmd += ["--episode", str(spec["episode"]), "--checkpoint", spec["checkpoint"],
                        "--checkpoint-sha256", spec["checkpoint_sha256"]]
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["S17C_THREADS"] = "4"
            logf = open(log_path, "ab")
            try:
                p = subprocess.Popen(cmd, cwd=str(NEW), stdout=logf, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, env=env, start_new_session=True)
            except Exception as e:
                log(f"launch failed {jid}: {e}", {"event": "launch_fail", "job_id": jid})
                logf.close()
                continue
            finally:
                try:
                    logf.close()
                except Exception:
                    pass
            procs[jid] = p
            j.update({"status": "running", "pid": p.pid, "gpu": chosen, "started_at": now_bjt(),
                      "attempts": int(j.get("attempts", 0)) + 1, "last_launch_cmd": " ".join(cmd)})
            active_by_gpu[chosen] = active_by_gpu.get(chosen, 0) + 1
            total_active += 1
            reservations[jid] = (chosen, RESERVE_MIB, nowt + RESERVE_SEC)
            log(f"LAUNCH {jid} gpu={chosen} pid={p.pid} attempt={j['attempts']} free={gpus[chosen]['free_mib']:.0f}MiB",
                {"event": "launch", "job_id": jid, "gpu": chosen, "pid": p.pid, "attempt": j["attempts"]})
        # Write state snapshot periodically.
        if time.time() - last_state_write > 3:
            counts = {}
            for j in jobs.values():
                counts[j.get("status")] = counts.get(j.get("status"), 0) + 1
            write_json_atomic(STATE_P, {
                "time": now_bjt(), "pid": os.getpid(), "counts": counts,
                "jobs": {jid: {k: v for k, v in j.items() if k not in ("metrics",)} for jid, j in jobs.items()},
                "selected": list(read_sel().keys()),
                "reservations": {jid: list(v) for jid, v in reservations.items()},
                "gpus": gpus,
            })
            last_state_write = time.time()
        time.sleep(2.5)
    # On normal exit write final state marker.
    try:
        write_json_atomic(STATE_P, {
            "time": now_bjt(), "pid": os.getpid(), "exited": True,
            "counts": {s: sum(1 for j in jobs.values() if j.get("status") == s) for s in set(j.get("status") for j in jobs.values())},
            "jobs": {jid: {k: v for k, v in j.items() if k != "metrics"} for jid, j in jobs.items()},
            "selected": list(read_sel().keys()),
        })
    except Exception:
        pass
    log("orchestrator exit", {"event": "orc_exit"})
    fcntl.flock(lockf, fcntl.LOCK_UN); lockf.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
