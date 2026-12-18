#!/usr/bin/env python3
"""K8-C1 Val-Seen five-algorithm frozen-policy evaluation scheduler.
3 GPUs, at most 2 eval processes per GPU (5 independent non-sharded algorithms:
GPU0 DQN+SAC, GPU1 TD3+DDPG, GPU2 PPO); single-instance flock; adopts live
processes; resumes dead non-DONE run from own journal; never touches other users."""
from __future__ import annotations
import fcntl, json, os, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K8C = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k8c_val_seen"); LOGD.mkdir(parents=True, exist_ok=True)
OUTROOT = Path("/data/citynav_mec/runs/p9_k/k8c_val_seen/K8-C1")
EVAL = HERE / "k8c_eval.py"
STATE = LOGD / "queue_state.json"; LOCK = LOGD / "queue.lock"; LOGP = LOGD / "queue.log"
MARKER = LOGD / "FINAL_K8C1_VAL_SEEN_PUBLISHED"
ALGOS = ["dqn", "sac", "td3", "ddpg", "ppo"]
GPU_MAP = {"dqn": 0, "sac": 0, "td3": 1, "ddpg": 1, "ppo": 2}
MAX_FAIL = 5

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line = f"[{nowstr()}] {m}"
    print(line, flush=True)
    try:
        with open(LOGP, "a") as f: f.write(line + "\n")
    except Exception: pass

def load_state():
    if STATE.exists():
        try:
            st = json.loads(STATE.read_text())
            if st.get("algorithm_set") == ALGOS: return st
        except Exception: pass
    st = {"experiment": "K8-C1_val_seen", "created": nowstr(), "algorithm_set": ALGOS, "train": {}}
    for a in ALGOS:
        st["train"][a] = {"algorithm": a, "gpu": GPU_MAP[a], "out": str(OUTROOT / a),
                          "status": "pending", "pid": None, "attempts": 0, "failures": 0,
                          "cooldown_until": 0.0, "last_error": None}
    return st
def save_state(st):
    st["updated"] = nowstr(); st["heartbeat"] = time.time()
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1)); tmp.replace(STATE)

def ps_lines():
    try: return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout.splitlines()
    except Exception: return []

def find_eval(algo, ps=None):
    ps = ps if ps is not None else ps_lines(); out = []
    for ln in ps:
        if "k8c_eval.py" in ln and f"--algorithm {algo}" in ln and "python" in ln and "k8c_val_seen/K8-C1" in ln:
            try: out.append(int(ln.strip().split()[0]))
            except Exception: pass
    return out

def complete_ok(out):
    cp = out / "complete.json"; dp = out / "DONE"; jp = out / "journal.jsonl"
    if not (cp.exists() and dp.exists() and jp.exists()): return False, "missing complete/DONE/journal"
    try:
        c = json.loads(cp.read_text())
        n = sum(1 for ln in jp.read_text().splitlines() if ln.strip())
        if int(c.get("n_rows", 0)) != 2498 or n != 2498: return False, f"rows {n}/{c.get('n_rows')} != 2498"
        if not c.get("complete") or not c.get("params_unchanged"): return False, "complete/params_unchanged false"
        if float(c.get("online_offline_max_abs_diff", 9)) > 1e-5: return False, "identity diff"
        if float(c.get("failure_reward_max_abs", 9)) > 1e-12: return False, "failure reward nonzero"
        return True, f"ok n={n} max_id={c.get('max_online_offline_diff', c.get('online_offline_max_abs_diff'))}"
    except Exception as e:
        return False, f"parse {type(e).__name__}: {e}"

def launch(st, algo):
    t = st["train"][algo]; out = Path(t["out"]); out.mkdir(parents=True, exist_ok=True); g = int(t["gpu"])
    ckpt = Path(f"/data/citynav_mec/runs/p9_k/k8c/K8-C1/D_{algo}/last.pt")
    if not ckpt.exists(): raise RuntimeError(f"missing checkpoint {ckpt}")
    args = [PY, "-I", str(EVAL), "--algorithm", algo, "--config-name", "K8-C1",
            "--ckpt", str(ckpt), "--episode", "5000", "--split", "val_seen",
            "--device", f"cuda:{g}", "--out-root", str(OUTROOT)]
    lf = open(LOGD / f"eval_{algo}.log", "a")
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "4"
    p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env, start_new_session=True, cwd=str(K8C))
    t.update({"pid": p.pid, "status": "running", "attempts": int(t.get("attempts", 0)) + 1,
              "last_error": None, "started": time.time()})
    log(f"START_EVAL {algo} gpu={g} pid={p.pid} attempt={t['attempts']} resume={'journal' if (out/'journal.jsonl').exists() else 'fresh'}")

def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k8c_val_seen_queue running"); return 0
    st = load_state(); save_state(st)
    log(f"K8C_VALSEEN_QUEUE_START pid={os.getpid()} algos={ALGOS} gpu_map={GPU_MAP} (max2/GPU)")
    while True:
        if MARKER.exists():
            log("FINAL_K8C1_VAL_SEEN_PUBLISHED exists; queue exiting"); return 0
        try:
            ps = ps_lines()
            for a in ALGOS:
                t = st["train"][a]; out = Path(t["out"])
                live = find_eval(a, ps)
                if t.get("status") == "done":
                    continue
                if live:
                    if t.get("pid") != live[0] or t.get("status") != "running":
                        log(f"ADOPT_EVAL {a} pid={live[0]} gpu={t['gpu']}")
                    t.update({"pid": live[0], "status": "running"}); continue
                if t.get("pid") or t.get("status") == "running":
                    old = t.get("pid"); t["pid"] = None
                    ok, why = complete_ok(out)
                    if ok:
                        t.update({"status": "done", "done_at": time.time(), "last_error": None})
                        log(f"EVAL_DONE {a} {why}")
                    else:
                        t["failures"] = int(t.get("failures", 0)) + 1; t["last_error"] = why
                        log(f"EVAL_EXIT {a} pid={old} fail={t['failures']} reason={why}")
                        if t["failures"] >= MAX_FAIL:
                            t["status"] = "blocked"; log(f"EVAL_BLOCKED {a} reason={why}")
                        else:
                            t["status"] = "pending"; t["cooldown_until"] = time.time() + 60
                if t.get("status") == "pending" and time.time() >= float(t.get("cooldown_until", 0)):
                    try:
                        launch(st, a)
                    except Exception as e:
                        t["failures"] = int(t.get("failures", 0)) + 1; t["last_error"] = f"launch {type(e).__name__}: {e}"
                        t["status"] = "pending" if t["failures"] < MAX_FAIL else "blocked"
                        t["cooldown_until"] = time.time() + 60
                        log(f"LAUNCH_ERROR {a} {t['last_error']}")
            st["done_count"] = sum(1 for t in st["train"].values() if t.get("status") == "done")
            st["running_count"] = sum(1 for t in st["train"].values() if t.get("status") == "running")
            st["pending_count"] = sum(1 for t in st["train"].values() if t.get("status") == "pending")
            st["blocked_count"] = sum(1 for t in st["train"].values() if t.get("status") == "blocked")
            save_state(st)
        except Exception as e:
            try: log(f"QUEUE_ERROR {type(e).__name__}: {e}"); save_state(st)
            except Exception: pass
        time.sleep(15)

if __name__ == "__main__":
    raise SystemExit(main())
