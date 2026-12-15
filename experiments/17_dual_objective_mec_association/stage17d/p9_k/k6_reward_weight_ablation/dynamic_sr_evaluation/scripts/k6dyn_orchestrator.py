#!/usr/bin/env python3
"""Persistent dynamic-SR evaluation orchestrator (non-sharded, 3-GPU dynamic).

Maintains job queue in /data/citynav_mec/logs/p9_k6dyn/
- K6-B Dev-300 dynamic (30 jobs)
- K6-D Dev-300 dynamic (30 jobs, gated by each training run DONE)
- after K6-B selection: K6-B Val-Seen/Val-Unseen (10 jobs)
- after K6-D selection: K6-D Val-Seen/Val-Unseen (10 jobs)
Runs jobs with resume, OOM cooldown, GPU free-memory gating, and triggers
checkpoint selection automatically. Writes ALL_DYN_EVAL_DONE when all complete.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
K6ROOT = HERE.parents[1]
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k6dyn_eval")
LOGD = Path("/data/citynav_mec/logs/p9_k6dyn")
STATE = LOGD / "queue_state.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EVAL = HERE / "k6dyn_eval.py"
SELECT = HERE / "select_dynamic_checkpoints.py"
sys.path.insert(0, str(HERE))
import k6dyn_analysis as A  # noqa: E402

EPS = [1000, 2000, 3000, 4000, 4500, 5000]
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
CKPT_ROOTS = {
    ("k6b", "dqn"): Path("/data/citynav_mec/runs/p9_k/k6/B_dqn"),
    ("k6b", "sac"): Path("/data/citynav_mec/runs/p9_k/k6/B_sac"),
    ("k6b", "td3"): Path("/data/citynav_mec/runs/p9_k/k6_ext/B_td3"),
    ("k6b", "ddpg"): Path("/data/citynav_mec/runs/p9_k/k6_ext/B_ddpg"),
    ("k6b", "ppo"): Path("/data/citynav_mec/runs/p9_k/k6_ext/B_ppo"),
    ("k6d", "dqn"): Path("/data/citynav_mec/runs/p9_k/k6_ext/D_dqn"),
    ("k6d", "sac"): Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_sac"),
    ("k6d", "td3"): Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_td3"),
    ("k6d", "ddpg"): Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_ddpg"),
    ("k6d", "ppo"): Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_ppo"),
}
DONE_DEP = {
    ("k6d", "dqn"): Path("/data/citynav_mec/runs/p9_k/k6_ext/D_dqn/DONE"),
    ("k6d", "sac"): Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_sac/DONE"),
    ("k6d", "td3"): Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_td3/DONE"),
    ("k6d", "ddpg"): Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_ddpg/DONE"),
    ("k6d", "ppo"): Path("/data/citynav_mec/runs/p9_k/k6d_ext/D_ppo/DONE"),
}
REWARD_CFG = {"k6b": (0.1, 0.9), "k6d": (0.3, 0.7)}
NEED = 12000
BUFFER = 2500
MAX_PER_GPU = 2


def log(msg):
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with open(LOGD / "orchestrator.log", "a") as f:
        f.write(line + "\n")


def now():
    return time.time()


def gpu_free():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        vals = [int(x.strip()) for x in out.strip().splitlines() if x.strip()]
        return {i: vals[i] for i in range(min(3, len(vals)))}
    except Exception:
        return {0: 0, 1: 0, 2: 0}


def new_job(fam, split, algo, ep, ckpt, priority, dep=None):
    method = A.method_name(fam, algo, ep)
    a, b = REWARD_CFG[fam]
    return {
        "id": f"{fam}|{split}|{method}", "family": fam, "split": split,
        "method": method, "algorithm": algo, "episode": ep,
        "checkpoint": str(ckpt), "reward_family": fam,
        "reward_a": a, "reward_b": b, "priority": priority,
        "dep_file": str(dep) if dep else None,
        "status": "pending", "pid": None, "gpu": None, "attempts": 0,
        "failures": 0, "cooldown_until": 0, "done": False,
    }


def make_initial_jobs():
    jobs = {}
    for algo in ALGOS:
        for ep in EPS:
            ck = CKPT_ROOTS[("k6b", algo)] / f"stage_{ep}.pt"
            j = new_job("k6b", "dev300", algo, ep, ck, 10)
            jobs[j["id"]] = j
    for algo in ALGOS:
        for ep in EPS:
            ck = CKPT_ROOTS[("k6d", algo)] / f"stage_{ep}.pt"
            j = new_job("k6d", "dev300", algo, ep, ck, 20, DONE_DEP[("k6d", algo)])
            jobs[j["id"]] = j
    return jobs


def foreign_mem_by_gpu():
    """Memory used on each GPU by processes that are not our K6 training/eval."""
    uuid_idx = {}
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid",
                            "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=20).stdout
        for ln in o.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) == 2:
                uuid_idx[parts[1]] = int(parts[0])
    except Exception:
        pass
    own = set()
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                            text=True, timeout=20).stdout
        for ln in ps.splitlines():
            if ("train_p9k6.py" in ln or "k6dyn_eval.py" in ln):
                try:
                    own.add(int(ln.split()[0]))
                except Exception:
                    pass
    except Exception:
        pass
    out = {0: 0, 1: 0, 2: 0}
    try:
        o = subprocess.run(["nvidia-smi",
                            "--query-compute-apps=pid,gpu_uuid,used_memory",
                            "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=20).stdout
        for ln in o.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 3:
                try:
                    pid = int(parts[0]); g = uuid_idx.get(parts[1], -1)
                    mem = int(parts[2].split()[0])
                    if g in out and pid not in own:
                        out[g] += mem
                except Exception:
                    pass
    except Exception:
        pass
    return out


def running_procs():
    out = {}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                            text=True, timeout=20).stdout
    except Exception:
        return out
    for line in ps.splitlines():
        if "k6dyn_eval.py" not in line or "--method " not in line:
            continue
        try:
            pid = int(line.split()[0])
            method = line.split("--method ")[1].split()[0]
            split = line.split("--split ")[1].split()[0]
            outroot = line.split("--out-root ")[1].split()[0]
            fam = Path(outroot).name
            gpu = int(line.split("--device cuda:")[1].split()[0])
        except Exception:
            continue
        out[(fam, split, method)] = (pid, gpu)
    return out


def save_state(state):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(STATE)
    (LOGD / "queue_status.json").write_text(json.dumps(state, indent=1))


def add_manifest_jobs(state, fam):
    man_p = LOGD / f"selected_{fam}_dynamic.json"
    if not man_p.exists():
        return False
    man = json.loads(man_p.read_text())
    added = []
    for split in ("val_seen", "val_unseen"):
        for algo in ALGOS:
            sel = man["selected"][algo]
            ep = int(sel["episode"])
            method = A.method_name(fam, algo, ep)
            jid = f"{fam}|{split}|{method}"
            if jid in state["jobs"]:
                continue
            priority = 30 if fam == "k6b" else 40
            j = new_job(fam, split, algo, ep, sel["checkpoint"], priority)
            state["jobs"][jid] = j
            added.append(jid)
    if added:
        log(f"added {len(added)} {fam} val jobs: {added[:2]} ...")
        state["stages"][f"{fam}_val_enqueued"] = True
    return True


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    if STATE.exists():
        try:
            state = json.loads(STATE.read_text())
        except Exception as e:
            log(f"state read error {e}; starting fresh")
            state = None
    else:
        state = None
    if state is None:
        state = {"jobs": make_initial_jobs(), "stages": {}, "created": now()}
        save_state(state)
        log("initialized queue with %d jobs" % len(state["jobs"]))
    # ensure all initial jobs exist
    for jid, j in make_initial_jobs().items():
        state["jobs"].setdefault(jid, j)
    OLD5 = {
        "k6b|dev300|k6b_dqn_ep4500", "k6b|dev300|k6b_sac_ep4500",
        "k6b|dev300|k6b_td3_ep1000", "k6b|dev300|k6b_ddpg_ep4500",
        "k6b|dev300|k6b_ppo_ep4500",
    }
    for jid in OLD5:
        if jid in state["jobs"]:
            state["jobs"][jid]["priority"] = 5
    while True:
        jobs = state["jobs"]
        for jid in OLD5:
            if jid in jobs:
                jobs[jid]["priority"] = 5
        rj = running_procs()
        # adopt / reconcile running jobs
        for jid, j in jobs.items():
            if j.get("done"):
                continue
            key = (j["family"], j["split"], j["method"])
            if key in rj:
                pid, gpu = rj[key]
                if j.get("pid") != pid:
                    j.update({"pid": pid, "gpu": gpu, "status": "running"})
                    if not j.get("started"):
                        j["started"] = now()
            elif j.get("pid"):
                oldpid = j["pid"]
                j["pid"] = None
                out_dir = RUNROOT / j["family"] / j["split"] / j["method"]
                comp = out_dir / "complete.json"
                ok = comp.exists() and (out_dir / "DONE").exists()
                if ok:
                    try:
                        ok = bool(json.loads(comp.read_text()).get("complete"))
                    except Exception:
                        ok = False
                if ok:
                    j["status"] = "done"; j["done"] = True; j["done_at"] = now()
                    log(f"DONE {jid} pid={oldpid}")
                else:
                    j["failures"] = j.get("failures", 0) + 1
                    logp = LOGD / f"eval_{j['family']}_{j['split']}_{j['method']}.log"
                    tail = ""
                    try:
                        tail = "\n".join(logp.read_text().splitlines()[-120:])
                    except Exception:
                        pass
                    oom = ("out of memory" in tail.lower()
                           or "cuda error: out of memory" in tail.lower())
                    cool = 600 if oom else 300
                    # bounded: if many failures mark blocked after 8
                    j["status"] = "blocked" if j.get("failures", 0) >= 8 else "pending"
                    j["cooldown_until"] = now() + cool
                    log(f"EXIT {jid} pid={oldpid} oom={oom} fails={j['failures']} retry_in={cool}s")
        # stage triggers: selection after dev300 family complete
        for fam in ("k6b", "k6d"):
            dev_jobs = [j for j in jobs.values()
                        if j["family"] == fam and j["split"] == "dev300"]
            if dev_jobs and all(j.get("done") for j in dev_jobs):
                if not state["stages"].get(f"{fam}_selection_done"):
                    log(f"all {fam} dev300 jobs done -> run selection")
                    r = subprocess.run([PY, "-I", str(SELECT), "--family", fam],
                                       capture_output=True, text=True)
                    (LOGD / f"selection_{fam}.log").write_text(
                        r.stdout + "\n---STDERR---\n" + r.stderr)
                    if r.returncode == 0 and (LOGD / f"selected_{fam}_dynamic.json").exists():
                        state["stages"][f"{fam}_selection_done"] = True
                        log(f"selection {fam} done")
                    else:
                        log(f"selection {fam} failed rc={r.returncode}: {r.stderr[-500:]}")
                        state["stages"][f"{fam}_selection_last_attempt"] = now()
                else:
                    if not state["stages"].get(f"{fam}_val_enqueued"):
                        add_manifest_jobs(state, fam)
        # launch eligible pending jobs by priority (unless paused for diagnostics)
        paused = (LOGD / "PAUSE_ORCH").exists()
        if paused:
            if not state.get("_pause_logged_at") or now() - state.get("_pause_logged_at", 0) > 600:
                log("PAUSE_ORCH present: not launching new eval jobs")
                state["_pause_logged_at"] = now()
            free = gpu_free()
            state["updated"] = now(); state["gpu_free"] = free
            state["n_jobs"] = len(jobs)
            state["n_done"] = sum(1 for j in jobs.values() if j.get("done"))
            save_state(state)
            time.sleep(30)
            continue
        free = gpu_free()
        foreign = foreign_mem_by_gpu()
        active_count = {g: 0 for g in range(3)}
        for pid, g in rj.values():
            if g in active_count:
                active_count[g] += 1
        pending_mib = {g: 0 for g in range(3)}
        pending = sorted(
            [j for j in jobs.values() if not j.get("done") and not j.get("pid")
             and j.get("status") != "blocked" and now() >= j.get("cooldown_until", 0)],
            key=lambda x: (x["priority"], x["id"]))
        for j in pending:
            if j.get("dep_file") and not Path(j["dep_file"]).exists():
                if j.get("status") != "waiting_dep":
                    j["status"] = "waiting_dep"
                continue
            if not Path(j["checkpoint"]).exists():
                j["status"] = "waiting_ckpt"
                continue
            order = sorted((0, 1, 2), key=lambda g: -(free.get(g, 0) - pending_mib[g]))
            placed = False
            for g in order:
                fg = foreign.get(g, 0) > 1000
                gmax = 1 if fg else MAX_PER_GPU
                if active_count[g] >= gmax:
                    continue
                avail = free.get(g, 0) - pending_mib[g]
                buffer = 8000 if fg else BUFFER
                if avail - NEED < buffer:
                    continue
                out_dir = RUNROOT / j["family"] / j["split"] / j["method"]
                out_dir.mkdir(parents=True, exist_ok=True)
                logp = LOGD / f"eval_{j['family']}_{j['split']}_{j['method']}.log"
                args = [PY, "-I", str(EVAL), "--split", j["split"],
                        "--method", j["method"], "--algorithm", j["algorithm"],
                        "--ckpt", j["checkpoint"], "--episode", str(j["episode"]),
                        "--reward-family", j["reward_family"],
                        "--reward-a", str(j["reward_a"]),
                        "--reward-b", str(j["reward_b"]),
                        "--device", f"cuda:{g}",
                        "--out-root", str(RUNROOT / j["family"])]
                env = dict(os.environ)
                env["S17C_THREADS"] = "6"
                env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                lf = open(logp, "a")
                p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env,
                                     start_new_session=True)
                j.update({"pid": p.pid, "gpu": g, "status": "running",
                          "started": now(), "attempts": j.get("attempts", 0) + 1})
                active_count[g] += 1
                pending_mib[g] += NEED
                placed = True
                log(f"start {j['id']} gpu={g} pid={p.pid} free={free.get(g)}")
                break
            if not placed and j.get("status") not in ("waiting_dep", "waiting_ckpt"):
                j["status"] = "waiting_gpu"
        # completion check
        all_done = all(j.get("done") for j in jobs.values())
        state["updated"] = now()
        state["gpu_free"] = free
        state["n_jobs"] = len(jobs)
        state["n_done"] = sum(1 for j in jobs.values() if j.get("done"))
        save_state(state)
        if all_done and state["stages"].get("k6b_val_enqueued") and state["stages"].get("k6d_val_enqueued"):
            (LOGD / "ALL_DYN_EVAL_DONE").write_text(json.dumps(
                {"finished_at": now(), "n_jobs": len(jobs),
                 "jobs": sorted(jobs)}, indent=1) + "\n")
            log("ALL_DYN_EVAL_DONE")
            return
        time.sleep(45)


if __name__ == "__main__":
    main()
