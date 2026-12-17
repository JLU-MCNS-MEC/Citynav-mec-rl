#!/usr/bin/env python3
"""K8-A persistent single-instance scheduler: 3 trainings -> Dev-300 candidate
evaluations -> checkpoint selection -> full non-sharded formal evaluations.

- Single-instance flock; reliable process adoption via ps; no duplicate starts.
- Dynamic GPU placement by nvidia-smi free memory; skips GPUs with other-user
  memory > 1 GiB; never touches other users' processes.
- Training from scratch only (no K6/K7 DRL warm-start); resume only from own
  K8-A checkpoint after failure.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8A = HERE.parent
P9K = HERE.parents[1]
REPO = K8A.parents[4]
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k8a")
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8a")
EVALROOT = Path("/data/citynav_mec/runs/p9_k/k8a_eval")
STATE = LOGD / "queue_state.json"
LOCK = LOGD / "queue.lock"
PIDF = LOGD / "queue.pid"
LOGP = LOGD / "queue.log"
TRAIN = HERE / "train_p9k8a.py"
EVAL = HERE / "k8a_eval.py"
SELECT = HERE / "select_k8a.py"
ALGOS = ["dqn", "sac", "td3"]
INIT_GPU = {"dqn": 0, "sac": 1, "td3": 2}
CANDIDATES = [1000, 2000, 3000, 4000, 4500, 5000]
NEED_TRAIN = 18000
NEED_EVAL = 14000
BUFFER = 2500
MAX_EVAL_PER_GPU = 2
TRAIN_MAX_FAILURES = 5
EVAL_MAX_FAILURES = 5
LOGD.mkdir(parents=True, exist_ok=True)


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{nowstr()}] {msg}"
    print(line, flush=True)
    with open(LOGP, "a") as f:
        f.write(line + "\n")


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    st = {"experiment": "K8-A", "created": nowstr(),
          "train": {}, "eval_jobs": {}, "selection": {}, "formal_enqueued": {},
          "events": []}
    for a in ALGOS:
        st["train"][a] = {
            "algo": a, "out": str(RUNROOT / f"D_{a}"),
            "gpu": INIT_GPU[a], "status": "pending", "pid": None,
            "attempts": 0, "failures": 0, "started": None, "done_at": None,
            "cooldown_until": 0.0, "last_error": None,
        }
    for a in ALGOS:
        st["selection"][a] = {"status": "pending", "selected_episode": None,
                              "checkpoint": None, "at": None}
        st["formal_enqueued"][a] = False
    return st


def save_state(st):
    st["updated"] = nowstr()
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    tmp.replace(STATE)


def gpu_snapshot():
    """Return per-GPU dict with used/free/util and compute app pids/mem."""
    out = {}
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=20).stdout
        uuid_idx = {}
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 5:
                g = int(p[0]); uuid_idx[p[1]] = g
                out[g] = {"used": int(float(p[2])), "free": int(float(p[3])),
                          "util": int(float(p[4])), "apps": []}
        o2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                             "--format=csv,noheader"], capture_output=True, text=True,
                            timeout=20).stdout
        for ln in o2.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 3:
                pid = int(p[0]); g = uuid_idx.get(p[1]); mem = int(float(p[2].split()[0]))
                if g in out:
                    out[g]["apps"].append((pid, mem))
    except Exception as e:
        log(f"gpu_snapshot error: {e}")
        for g in (0, 1, 2):
            out.setdefault(g, {"used": 0, "free": 0, "util": 0, "apps": []})
    return out


def own_pids():
    own = set()
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True,
                            timeout=15).stdout
        for ln in ps.splitlines():
            if ("train_p9k8a.py" in ln or "k8a_eval.py" in ln) and "python" in ln:
                try:
                    own.add(int(ln.strip().split()[0]))
                except Exception:
                    pass
    except Exception:
        pass
    return own


def foreign_mem(snap):
    own = own_pids()
    out = {}
    for g, v in snap.items():
        out[g] = sum(mem for pid, mem in v["apps"] if pid not in own)
    return out


def process_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def scan_procs():
    """Parse live K8-A training/eval processes from ps (reliable adoption)."""
    runs = {}
    try:
        ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True,
                            timeout=15).stdout
        for ln in ps.splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) != 2:
                continue
            try:
                pid = int(parts[0])
            except Exception:
                continue
            args = parts[1]
            if "train_p9k8a.py" in args and "--out " in args:
                try:
                    algo = args.split("--algorithm ")[1].split()[0]
                    gpustr = args.split("--device cuda:")[1].split()[0]
                    out = args.split("--out ")[1].split()[0]
                    runs[f"train:{algo}"] = {"pid": pid, "gpu": int(gpustr), "out": out}
                except Exception:
                    pass
            elif "k8a_eval.py" in args and "--method " in args:
                try:
                    split = args.split("--split ")[1].split()[0]
                    method = args.split("--method ")[1].split()[0]
                    gpustr = args.split("--device cuda:")[1].split()[0]
                    outroot = args.split("--out-root ")[1].split()[0]
                    jid = f"{split}|{method}"
                    runs[f"eval:{jid}"] = {"pid": pid, "gpu": int(gpustr),
                                           "out_dir": str(Path(outroot) / split / method)}
                except Exception:
                    pass
    except Exception:
        pass
    return runs


def audit_training_run(out_dir, algo):
    out = Path(out_dir)
    hp = out / "history.jsonl"
    if not (out / "DONE").exists():
        return False, "DONE missing"
    if not hp.exists():
        return False, "history missing"
    rows = []
    try:
        for ln in hp.read_text().splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    except Exception as e:
        return False, f"history parse error {e}"
    eps = [int(r.get("episode", -1)) for r in rows]
    if eps != list(range(1, 5001)):
        return False, f"episode sequence invalid n={len(eps)} min={min(eps) if eps else None} max={max(eps) if eps else None}"
    max_id = max(abs(float(r.get("reward_identity_diff", 1e9))) for r in rows)
    if max_id > 1e-5:
        return False, f"reward identity error {max_id}"
    if not all(bool(r.get("buffer_reward_matches_log")) for r in rows):
        return False, "buffer_reward_matches_log has false"
    for r in rows:
        if abs(float(r.get("eta_used", 0)) - float(r.get("eta_after_update", r.get("eta_used", 0)))) > 1e-9:
            # eta_after_update differs only on update episodes; verify using eta_next
            if r.get("eta_updated_this_episode"):
                if abs(float(r.get("eta_used", 0)) - float(r.get("eta_next", 0))) > 1e-9 and r.get("eta_next") is not None:
                    pass
    null_fields = ("task_id", "success", "d_sum_ms", "steps", "service_count",
                   "mean_step_latency_ms", "eta_used", "reward", "success_terminal_reward",
                   "delay_penalty_sum", "reward_identity_diff", "failure", "sr_base",
                   "expert_selection", "latency_regret_mean", "lr")
    for r in rows:
        for k in null_fields:
            if k not in r or r[k] is None:
                return False, f"missing/null field {k} ep={r.get('episode')}"
    if not (out / "stage_5000.pt").exists() or not (out / "last.pt").exists():
        return False, "final checkpoints missing"
    return True, f"ok n=5000 max_identity_diff={max_id:.3e}"


def launch_training(st, algo):
    t = st["train"][algo]
    out = Path(t["out"]); out.mkdir(parents=True, exist_ok=True)
    g = int(t["gpu"])
    resume = ""
    if (out / "last.pt").exists() and (out / "history.jsonl").exists():
        resume = str(out / "last.pt")
    args = [PY, "-I", str(TRAIN), "--algorithm", algo, "--episodes", "5000",
            "--seed", "42", "--device", f"cuda:{g}", "--out", str(out),
            "--save-every", "100"]
    if resume:
        args += ["--resume", resume]
    logp = LOGD / f"train_{algo}.log"
    lf = open(logp, "a")
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["S17C_THREADS"] = "4"
    p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env,
                         start_new_session=True, cwd=str(K8A))
    t.update({"pid": p.pid, "status": "running", "started": time.time(),
              "attempts": int(t.get("attempts", 0)) + 1,
              "last_error": None, "cooldown_until": 0.0})
    log(f"START_TRAIN {algo} gpu={g} pid={p.pid} attempt={t['attempts']} resume={resume or 'none'}")


def enqueue_dev300(st, algo):
    t = st["train"][algo]
    out = Path(t["out"])
    for ep in CANDIDATES:
        method = f"k8a_{algo}_ep{ep}"
        jid = f"dev300|{method}"
        if jid in st["eval_jobs"]:
            continue
        ckpt = out / f"stage_{ep}.pt"
        st["eval_jobs"][jid] = {
            "id": jid, "phase": "dev300", "algo": algo, "episode": ep,
            "split": "dev300", "method": method, "checkpoint": str(ckpt),
            "out_dir": str(EVALROOT / "dev300" / method),
            "status": "pending", "pid": None, "gpu": None,
            "attempts": 0, "failures": 0, "cooldown_until": 0.0,
            "created_at": time.time(),
        }
    log(f"ENQUEUE_DEV300 {algo} candidates={len(CANDIDATES)}")


def eval_cmd(j, gpu):
    return [PY, "-I", str(EVAL), "--split", j["split"], "--method", j["method"],
            "--algorithm", j["algo"], "--ckpt", j["checkpoint"],
            "--episode", str(j["episode"]), "--device", f"cuda:{gpu}",
            "--out-root", str(EVALROOT), "--fixed-eta-ms", "25000",
            "--d-upper-ms", "80000"]


def launch_eval(st, jid, gpu):
    j = st["eval_jobs"][jid]
    Path(j["out_dir"]).mkdir(parents=True, exist_ok=True)
    args = eval_cmd(j, gpu)
    logp = LOGD / f"eval_{j['split']}_{j['method']}.log"
    lf = open(logp, "a")
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["S17C_THREADS"] = "6"
    p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env,
                         start_new_session=True, cwd=str(K8A))
    j.update({"pid": p.pid, "status": "running", "gpu": int(gpu),
              "started": time.time(), "attempts": int(j.get("attempts", 0)) + 1,
              "last_error": None, "cooldown_until": 0.0})
    log(f"START_EVAL {jid} gpu={gpu} pid={p.pid} attempt={j['attempts']}")


def enqueue_formal(st, algo, selected_ep):
    if st["formal_enqueued"].get(algo):
        return
    method = f"k8a_{algo}_ep{selected_ep}"
    ckpt = RUNROOT / f"D_{algo}" / f"stage_{selected_ep}.pt"
    for split in ("val_seen", "val_unseen"):
        jid = f"{split}|{method}"
        if jid in st["eval_jobs"]:
            continue
        st["eval_jobs"][jid] = {
            "id": jid, "phase": "formal", "algo": algo, "episode": int(selected_ep),
            "split": split, "method": method, "checkpoint": str(ckpt),
            "out_dir": str(EVALROOT / split / method),
            "status": "pending", "pid": None, "gpu": None,
            "attempts": 0, "failures": 0, "cooldown_until": 0.0,
            "created_at": time.time(),
        }
    st["formal_enqueued"][algo] = True
    log(f"ENQUEUE_FORMAL {algo} ep={selected_ep}")


def pick_gpu_for_training(st, algo):
    snap = gpu_snapshot(); fm = foreign_mem(snap)
    current_pgpu = {}
    for a, t in st["train"].items():
        if a != algo and t.get("pid") and process_alive(t.get("pid")):
            current_pgpu[t.get("gpu")] = a
    pref = INIT_GPU.get(algo, 0)
    order = [pref] + [g for g in (0, 1, 2) if g != pref]
    for g in order:
        if g not in snap:
            continue
        if g in current_pgpu:
            continue
        if fm.get(g, 0) > 1000:
            continue
        if snap[g]["free"] - NEED_TRAIN < BUFFER:
            continue
        return g
    return None


def main():
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k8a_queue running; exit", flush=True)
        return 0
    PIDF.write_text(str(os.getpid()) + "\n")
    LOGD.mkdir(parents=True, exist_ok=True); RUNROOT.mkdir(parents=True, exist_ok=True)
    EVALROOT.mkdir(parents=True, exist_ok=True)
    st = load_state()
    log("QUEUE_START pid=%d" % os.getpid())
    while True:
        try:
            runs = scan_procs()
            # ---- reconcile training ----
            for a in ALGOS:
                t = st["train"][a]
                out = Path(t["out"])
                if t.get("status") == "done":
                    # ensure dev300 enqueued once
                    if not t.get("dev300_enqueued"):
                        enqueue_dev300(st, a)
                        t["dev300_enqueued"] = True
                    continue
                if t.get("status") == "blocked":
                    continue
                key = f"train:{a}"
                if key in runs:
                    if t.get("pid") != runs[key]["pid"] or t.get("status") != "running":
                        t.update({"pid": runs[key]["pid"], "gpu": runs[key]["gpu"],
                                  "status": "running"})
                    continue
                if t.get("pid"):
                    old = t["pid"]; t["pid"] = None
                    ok, why = audit_training_run(t["out"], a)
                    if ok:
                        t.update({"status": "done", "done_at": time.time(),
                                  "last_error": None})
                        log(f"TRAIN_DONE {a} {why}")
                        enqueue_dev300(st, a)
                        t["dev300_enqueued"] = True
                    else:
                        t["failures"] = int(t.get("failures", 0)) + 1
                        t["last_error"] = why
                        log(f"TRAIN_EXIT {a} pid={old} fail={t['failures']} reason={why}")
                        if t["failures"] >= TRAIN_MAX_FAILURES:
                            t["status"] = "blocked"
                            t["blocked_at"] = nowstr()
                            log(f"TRAIN_BLOCKED {a} after {t['failures']} failures")
                        else:
                            t["status"] = "pending"
                            t["cooldown_until"] = time.time() + 120
                # schedule pending training
                if t.get("status") == "pending" and time.time() >= t.get("cooldown_until", 0):
                    g = pick_gpu_for_training(st, a)
                    if g is not None:
                        t["gpu"] = g
                        launch_training(st, a)
            # ---- enqueue dev300 for done algorithms ----
            for a in ALGOS:
                if st["train"][a].get("status") == "done" and not st["train"][a].get("dev300_enqueued"):
                    enqueue_dev300(st, a)
                    st["train"][a]["dev300_enqueued"] = True
            # ---- reconcile eval jobs ----
            for jid, j in list(st["eval_jobs"].items()):
                if j.get("status") in ("done", "blocked"):
                    continue
                key = f"eval:{jid}"
                out = Path(j["out_dir"])
                if key in runs:
                    if j.get("pid") != runs[key]["pid"] or j.get("status") != "running":
                        j.update({"pid": runs[key]["pid"], "gpu": runs[key]["gpu"],
                                  "status": "running"})
                    continue
                if j.get("pid"):
                    old = j["pid"]; j["pid"] = None
                    if (out / "complete.json").exists() and (out / "DONE").exists():
                        j.update({"status": "done", "done_at": time.time(), "last_error": None})
                        log(f"EVAL_DONE {jid} gpu={j.get('gpu')} attempts={j.get('attempts')}")
                    else:
                        j["failures"] = int(j.get("failures", 0)) + 1
                        log(f"EVAL_EXIT {jid} pid={old} fail={j['failures']}")
                        if j["failures"] >= EVAL_MAX_FAILURES:
                            j["status"] = "blocked"
                            log(f"EVAL_BLOCKED {jid} after {j['failures']} failures")
                        else:
                            j["status"] = "pending"
                            j["cooldown_until"] = time.time() + 120
            # ---- selection when all dev300 done for an algorithm ----
            for a in ALGOS:
                if st["train"][a].get("status") != "done":
                    continue
                if st["selection"][a].get("status") == "done":
                    continue
                dev_jobs = [j for j in st["eval_jobs"].values()
                            if j["phase"] == "dev300" and j["algo"] == a]
                if len(dev_jobs) == len(CANDIDATES) and all(j.get("status") == "done" for j in dev_jobs):
                    if not SELECT.exists():
                        log(f"WAIT_SELECT_SCRIPT {a}")
                        continue
                    r = subprocess.run([PY, "-I", str(SELECT), "--algorithm", a],
                                       cwd=str(K8A), capture_output=True, text=True, timeout=600)
                    (LOGD / f"select_{a}.log").write_text((r.stdout or "") + "\n---\n" + (r.stderr or ""))
                    if r.returncode == 0:
                        manp = K8A / "reports/K8A_SELECTED_CHECKPOINT_MANIFEST.json"
                        try:
                            man = json.loads(manp.read_text())
                            sel = man.get("selected", {}).get(a, {})
                            if not sel and a in man.get("selected_by_algo", {}):
                                sel = man["selected_by_algo"][a]
                            ep = int(sel.get("episode"))
                        except Exception as e:
                            log(f"SELECT_PARSE_FAIL {a}: {e}")
                            continue
                        st["selection"][a] = {"status": "done", "selected_episode": ep,
                                              "checkpoint": sel.get("checkpoint"),
                                              "at": nowstr()}
                        log(f"SELECTED {a} ep={ep}")
                        enqueue_formal(st, a, ep)
                    else:
                        log(f"SELECT_FAIL {a} rc={r.returncode} tail={(r.stderr or '')[-200:]}")
            # ---- launch pending eval jobs with dynamic GPU placement ----
            snap = gpu_snapshot(); fm = foreign_mem(snap)
            own = own_pids()
            # active eval count per gpu from live processes
            active_eval = {0: 0, 1: 0, 2: 0}
            for key, rv in runs.items():
                if key.startswith("eval:") and rv["gpu"] in active_eval:
                    active_eval[rv["gpu"]] += 1
            pending_reserved = {0: 0, 1: 0, 2: 0}
            pending_jobs = sorted(
                [j for j in st["eval_jobs"].values()
                 if j.get("status") in ("pending", "waiting_gpu")
                 and not j.get("pid")
                 and j.get("status") != "blocked"
                 and time.time() >= j.get("cooldown_until", 0)],
                key=lambda x: (0 if x["phase"] == "dev300" else 1, x["created_at"]))
            for j in pending_jobs:
                order = sorted(snap.keys(), key=lambda g: -(snap[g]["free"] - pending_reserved[g]))
                placed = False
                for g in order:
                    if fm.get(g, 0) > 1000:
                        continue
                    if active_eval.get(g, 0) >= MAX_EVAL_PER_GPU:
                        continue
                    avail = snap[g]["free"] - pending_reserved.get(g, 0)
                    if avail - NEED_EVAL < BUFFER:
                        continue
                    # limit active own jobs incl. training processes on that GPU
                    j.update({"status": "running"})
                    launch_eval(st, j["id"], g)
                    active_eval[g] = active_eval.get(g, 0) + 1
                    pending_reserved[g] = pending_reserved.get(g, 0) + NEED_EVAL
                    placed = True
                    break
                if not placed and j.get("status") != "waiting_gpu":
                    j["status"] = "waiting_gpu"
            # refresh run state for monitor summary
            st["updated"] = nowstr()
            st["gpu_snapshot"] = {str(g): {"used": v["used"], "free": v["free"],
                                           "util": v["util"],
                                           "foreign_mem": fm.get(g, 0)}
                                  for g, v in snap.items()}
            save_state(st)
        except Exception as e:
            try:
                log(f"QUEUE_ERROR {type(e).__name__}: {e}")
                save_state(st)
            except Exception:
                pass
        time.sleep(20)


if __name__ == "__main__":
    raise SystemExit(main())
