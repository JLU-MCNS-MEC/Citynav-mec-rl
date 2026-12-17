#!/usr/bin/env python3
"""K8-B training-only single-instance scheduler: DQN/SAC/TD3 5000 eps on GPU0/1/2.
No evaluation jobs. Single-instance flock; adopts live process; restarts dead
non-DONE run only from its own K8-B last.pt on same GPU."""
from __future__ import annotations
import fcntl, json, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
K8B = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k8b"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8b")
TRAIN = HERE / "train_p9k8b.py"
STATE = LOGD / "queue_state.json"; LOCK = LOGD / "queue.lock"; PIDF = LOGD / "queue.pid"; LOGP = LOGD / "queue.log"
ALGOS = ["dqn", "sac", "td3"]
INIT_GPU = {"dqn": 0, "sac": 1, "td3": 2}
NEED_TRAIN = 18000; BUFFER = 2500; MAX_FAIL = 5

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(msg):
    line = f"[{nowstr()}] {msg}"
    print(line, flush=True)
    with open(LOGP, "a") as f: f.write(line + "\n")
def load_state():
    if STATE.exists():
        try: return json.loads(STATE.read_text())
        except Exception: pass
    st = {"experiment": "K8-B", "created": nowstr(), "train": {}}
    for a in ALGOS:
        st["train"][a] = {"algo": a, "out": str(RUNROOT / f"D_{a}"), "gpu": INIT_GPU[a],
                          "status": "pending", "pid": None, "attempts": 0, "failures": 0,
                          "cooldown_until": 0.0, "last_error": None}
    return st
def save_state(st):
    st["updated"] = nowstr(); tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1)); tmp.replace(STATE)
def gpu_snap():
    out = {}
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 4: out[int(p[0])] = {"used": int(p[1]), "free": int(p[2]), "util": int(p[3])}
    except Exception: pass
    return out
def ps_lines():
    try: return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout.splitlines()
    except Exception: return []
def find_train(a, ps=None):
    ps = ps if ps is not None else ps_lines(); out = []
    for ln in ps:
        if "train_p9k8b.py" in ln and f"--algorithm {a}" in ln and "python" in ln:
            try: out.append(int(ln.strip().split()[0]))
            except Exception: pass
    return out
def audit_done(out, a):
    if not (out / "DONE").exists(): return False, "no DONE"
    hp = out / "history.jsonl"
    if not hp.exists(): return False, "no history"
    rows = []
    try:
        for ln in hp.read_text().splitlines():
            if ln.strip(): rows.append(json.loads(ln))
    except Exception as e: return False, f"parse {e}"
    eps = [int(r["episode"]) for r in rows]
    if eps != list(range(1, 5001)): return False, f"episode seq invalid n={len(eps)}"
    max_id = max(abs(float(r.get("reward_identity_diff", 1e9))) for r in rows)
    if max_id > 1e-5: return False, f"identity error {max_id}"
    if not all(bool(r.get("buffer_reward_matches_log")) for r in rows): return False, "buffer mismatch"
    if not all(int(r.get("terminal_events", 0)) == 1 for r in rows): return False, "terminal events != 1"
    for r in rows:
        if abs(float(r.get("reward", 0))) > 1e-6 and not r.get("success"):
            return False, f"failure reward nonzero ep={r.get('episode')}"
    for fn in ("last.pt", "stage_5000.pt"):
        if not (out / fn).exists(): return False, f"missing {fn}"
    return True, f"ok n=5000 max_id={max_id:.3e}"
def launch(st, a):
    t = st["train"][a]; out = Path(t["out"]); out.mkdir(parents=True, exist_ok=True); g = int(t["gpu"])
    args = [PY, "-I", str(TRAIN), "--algorithm", a, "--episodes", "5000", "--seed", "42",
            "--device", f"cuda:{g}", "--out", str(out), "--save-every", "100"]
    if (out / "last.pt").exists() and (out / "history.jsonl").exists():
        args += ["--resume", str(out / "last.pt")]
    lf = open(LOGD / f"train_{a}.log", "a")
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "4"
    p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env, start_new_session=True, cwd=str(K8B))
    t.update({"pid": p.pid, "status": "running", "attempts": int(t.get("attempts", 0)) + 1,
              "last_error": None, "started": time.time()})
    log(f"START_TRAIN {a} gpu={g} pid={p.pid} attempt={t['attempts']} resume={'yes' if '--resume' in args else 'none'}")
def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k8b_queue running"); return 0
    PIDF.write_text(str(os.getpid()) + "\n")
    st = load_state(); log(f"K8B_QUEUE_START pid={os.getpid()}")
    while True:
        try:
            ps = ps_lines(); snap = gpu_snap()
            for a in ALGOS:
                t = st["train"][a]; out = Path(t["out"])
                live = find_train(a, ps)
                if t.get("status") == "done":
                    continue
                if live:
                    if t.get("pid") != live[0] or t.get("status") != "running":
                        t.update({"pid": live[0], "status": "running"})
                    continue
                if t.get("pid"):
                    old = t["pid"]; t["pid"] = None
                    ok, why = audit_done(out, a)
                    if ok:
                        t.update({"status": "done", "done_at": time.time(), "last_error": None})
                        log(f"TRAIN_DONE {a} {why}")
                    else:
                        t["failures"] = int(t.get("failures", 0)) + 1; t["last_error"] = why
                        log(f"TRAIN_EXIT {a} pid={old} fail={t['failures']} reason={why}")
                        if t["failures"] >= MAX_FAIL:
                            t["status"] = "blocked"; log(f"TRAIN_BLOCKED {a}")
                        else:
                            t["status"] = "pending"; t["cooldown_until"] = time.time() + 90
                if t.get("status") == "pending" and time.time() >= float(t.get("cooldown_until", 0)):
                    g = int(t["gpu"])
                    if g in snap and snap[g]["free"] - NEED_TRAIN >= BUFFER:
                        launch(st, a)
                    else:
                        if not t.get("wait_logged"):
                            log(f"WAIT_GPU {a} gpu={g} snap={snap.get(g)}"); t["wait_logged"] = True
            st["gpu_snapshot"] = {str(g): v for g, v in snap.items()}
            save_state(st)
        except Exception as e:
            try: log(f"QUEUE_ERROR {type(e).__name__}: {e}"); save_state(st)
            except Exception: pass
        time.sleep(20)

if __name__ == "__main__":
    raise SystemExit(main())
