#!/usr/bin/env python3
"""K8-C single-instance training scheduler for 10 runs:
  K8-C1 x (DQN,SAC,TD3,DDPG,PPO) and K8-C2 x (DQN,SAC,TD3,DDPG,PPO), 5000 eps each.
Constraints: 3 GPUs, max 2 training processes per GPU, global max 6 concurrent.
Dynamic actual GPU placement based on read-only nvidia-smi memory/free checks;
suggested placement used when safe. Adopts live processes; restarts a dead
non-DONE task only from its own matching config's last.pt. No evaluation jobs.
Never kills foreign processes or touches other users' files/GPUs."""
from __future__ import annotations
import fcntl, json, os, shutil, subprocess, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
K8C = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k8c"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k8c")
TRAIN = HERE / "train_p9k8c.py"
RUNS_CFG = K8C / "configs/k8c_runs.json"
STATE = LOGD / "queue_state.json"; LOCK = LOGD / "queue.lock"; PIDF = LOGD / "queue.pid"; LOGP = LOGD / "queue.log"
MAX_PER_GPU = 2; GLOBAL_MAX = 6
NEED_MIB = 15000; BUFFER_MIB = 1000; MAX_FAIL = 5
TRAIN_SIG = "train_p9k8c.py"
CONFIG_WEIGHTS = {"K8-C1": (0.3, 0.7), "K8-C2": (0.2, 0.8)}

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(msg):
    line = f"[{nowstr()}] {msg}"
    print(line, flush=True)
    try:
        with open(LOGP, "a") as f: f.write(line + "\n")
    except Exception: pass

def load_cfg():
    return json.loads(RUNS_CFG.read_text())

def task_key(cfg, algo): return f"{cfg}-{algo.upper()}"

def load_state():
    cfg = load_cfg()
    by_id = {r["run_id"]: r for r in cfg["runs"]}
    if STATE.exists():
        try:
            st = json.loads(STATE.read_text())
            if st.get("experiment") == "K8-C" and len(st.get("train", {})) == len(cfg["runs"]):
                return st
        except Exception:
            pass
    st = {"experiment": "K8-C", "created": nowstr(), "train": {}}
    for rid in cfg["queue_order"]:
        r = by_id[rid]
        st["train"][rid] = {
            "run_id": rid, "config_name": r["config_name"], "algo": r["algorithm"],
            "alpha": r["alpha"], "beta": r["beta"], "d_ref_ms": r["d_ref_ms"],
            "episodes": r["episodes"], "out": r["out_dir"], "preferred_gpu": int(r["suggested_gpu"]),
            "gpu": int(r["suggested_gpu"]), "status": "pending", "pid": None,
            "attempts": 0, "failures": 0, "cooldown_until": 0.0, "last_error": None,
        }
    st["queue_order"] = list(cfg["queue_order"])
    return st

def save_state(st):
    st["updated"] = nowstr(); st["heartbeat"] = time.time()
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1)); tmp.replace(STATE)

def gpu_snap():
    """Read-only nvidia-smi snapshot incl. foreign compute app memory."""
    out = {}
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        uuid_to_idx = {}
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 5:
                idx = int(p[0]); uuid_to_idx[p[1]] = idx
                out[idx] = {"used": int(float(p[2])), "free": int(float(p[3])),
                            "util": int(float(p[4])), "uuid": p[1], "foreign_mib": 0,
                            "foreign_pids": []}
        try:
            apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                   "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
            for ln in apps.strip().splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 4 and p[0] in uuid_to_idx:
                    g = uuid_to_idx[p[0]]
                    try: pid = int(p[1]); mem = int(float(p[3]))
                    except Exception: continue
                    out[g].setdefault("apps", []).append({"pid": pid, "name": p[2], "mib": mem})
        except Exception:
            pass
    except Exception:
        pass
    return out

def ps_lines():
    try:
        return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout.splitlines()
    except Exception:
        return []

def parse_train_procs(ps=None):
    """Find live train_p9k8c.py processes belonging to this experiment."""
    ps = ps if ps is not None else ps_lines()
    procs = []
    for ln in ps:
        if TRAIN_SIG not in ln or "python" not in ln:
            continue
        try:
            toks = ln.strip().split()
            pid = int(toks[0])
        except Exception:
            continue
        def argval(flag, default=None):
            if flag in toks:
                i = toks.index(flag)
                if i + 1 < len(toks): return toks[i + 1]
            return default
        cfg = argval("--config-name"); algo = argval("--algorithm")
        dev = argval("--device", "")
        g = None
        if "cuda:" in dev:
            try: g = int(dev.split("cuda:")[1].split(",")[0])
            except Exception: g = None
        out = argval("--out")
        if cfg and algo:
            procs.append({"pid": pid, "config_name": cfg, "algo": algo,
                          "run_id": task_key(cfg, algo), "gpu": g, "out": out,
                          "args": ln})
    return procs

def checkpoint_meta_ok(ck_path, t):
    """Light metadata check (without loading weights) to avoid cross-config resume."""
    try:
        import zipfile, pickle
        # torch.save zip format: inspect data.pkl via pickle? Safer to use torch.load CPU.
        import torch
        ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        if not ck.get("k8c"):
            return False, "not a K8-C checkpoint"
        if ck.get("config_name") != t["config_name"]:
            return False, f"config mismatch {ck.get('config_name')} vs {t['config_name']}"
        if ck.get("algorithm") != t["algo"]:
            return False, f"algo mismatch {ck.get('algorithm')} vs {t['algo']}"
        if abs(float(ck.get("alpha", -1)) - float(t["alpha"])) > 1e-12 or \
           abs(float(ck.get("beta", -1)) - float(t["beta"])) > 1e-12:
            return False, "alpha/beta mismatch"
        if abs(float(ck.get("d_ref_ms", -1)) - 10000.0) > 1e-9:
            return False, "d_ref mismatch"
        return True, f"ok ep={ck.get('episode')} config={ck.get('config_name')}"
    except Exception as e:
        return False, f"ckpt metadata error: {type(e).__name__}: {e}"

def audit_done(out, t):
    if not (out / "DONE").exists(): return False, "no DONE"
    hp = out / "history.jsonl"
    if not hp.exists(): return False, "no history"
    rows = []
    try:
        for ln in hp.read_text().splitlines():
            if ln.strip(): rows.append(json.loads(ln))
    except Exception as e:
        return False, f"parse {e}"
    eps = [int(r["episode"]) for r in rows]
    if eps != list(range(1, 5001)): return False, f"episode seq invalid n={len(eps)}"
    for r in rows:
        if r.get("config_name") != t["config_name"]: return False, f"config_name mismatch ep={r.get('episode')}"
        if abs(float(r.get("alpha", -1)) - float(t["alpha"])) > 1e-12 or abs(float(r.get("beta", -1)) - float(t["beta"])) > 1e-12:
            return False, f"weight mismatch ep={r.get('episode')}"
        if abs(float(r.get("d_ref_ms", -1)) - 10000.0) > 1e-9: return False, f"d_ref mismatch ep={r.get('episode')}"
        if abs(float(r.get("reward_identity_abs_err", 1e9))) > 1e-5: return False, f"identity error ep={r.get('episode')}"
        if not bool(r.get("buffer_reward_matches_log")): return False, f"buffer mismatch ep={r.get('episode')}"
        if int(r.get("terminal_events", 0)) != 1: return False, f"terminal events !=1 ep={r.get('episode')}"
        if int(r.get("terminal_compensation_nonzero_count", -1)) not in (0, 1): return False, f"terminal comp count bad ep={r.get('episode')}"
        if not r.get("success") and abs(float(r.get("reward", 0.0))) > 1e-6: return False, f"failure reward nonzero ep={r.get('episode')}"
        for k in ("reference_c1", "reference_c2", "reference_k8b", "sr_subreward",
                  "exponential_delay_subreward", "cumulative_step_latency_feedback",
                  "success_terminal_reward", "failure_terminal_compensation"):
            if k not in r: return False, f"missing field {k} ep={r.get('episode')}"
    for fn in ("last.pt", "stage_5000.pt", "final_buffer_audit.json", "training_summary.json"):
        if not (out / fn).exists(): return False, f"missing {fn}"
    try:
        fba = json.loads((out / "final_buffer_audit.json").read_text())
        if not fba.get("pass"): return False, "final buffer audit not pass"
    except Exception as e:
        return False, f"final_buffer_audit parse {e}"
    max_id = max(abs(float(r.get("reward_identity_abs_err", 0.0))) for r in rows)
    n_fail = sum(1 for r in rows if not r.get("success"))
    return True, f"ok n=5000 n_fail={n_fail} max_id={max_id:.3e}"

def prepare_launch_files(t):
    """Return (args_extra, note). Fresh training must start in empty out dir;
    resume only from this task's own matching-config last.pt."""
    out = Path(t["out"]); out.parent.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"; hp = out / "history.jsonl"
    if last.exists() and hp.exists():
        ok, why = checkpoint_meta_ok(last, t)
        if not ok:
            raise RuntimeError(f"resume checkpoint validation failed: {why}")
        return ["--resume", str(last)], f"resume own last.pt ({why})"
    if out.exists() and any(out.iterdir()):
        bak = out.parent / f"{out.name}_partial_bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        shutil.move(str(out), str(bak))
        log(f"BACKUP_PARTIAL {t['run_id']} moved non-resumable partial dir to {bak}")
    out.mkdir(parents=True, exist_ok=True)
    return [], "fresh"

def launch(st, t, gpu):
    out = Path(t["out"])
    extra, note = prepare_launch_files(t)
    args = [PY, "-I", str(TRAIN), "--algorithm", t["algo"], "--config-name", t["config_name"],
            "--alpha", str(t["alpha"]), "--beta", str(t["beta"]), "--d-ref-ms", "10000",
            "--episodes", str(t["episodes"]), "--seed", "42", "--device", f"cuda:{gpu}",
            "--out", str(out), "--save-every", "100"] + extra
    logp = LOGD / f"train_{t['run_id']}.log"
    lf = open(logp, "a")
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "4"
    p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env, start_new_session=True, cwd=str(K8C))
    t.update({"pid": p.pid, "gpu": int(gpu), "status": "running", "attempts": int(t.get("attempts", 0)) + 1,
              "last_error": None, "started": time.time(), "launch_note": note})
    log(f"START_TRAIN {t['run_id']} cfg={t['config_name']} algo={t['algo']} gpu={gpu} pid={p.pid} "
        f"attempt={t['attempts']} {note}")

def pick_gpu(t, snap, own_live, reserved):
    """Choose eligible GPU: own live<2, global<6, free memory with headroom.
    Prefer suggested preferred_gpu if safe, else eligible GPU with max free."""
    live_gpu = {}
    for p in own_live:
        g = p.get("gpu")
        if g is None:
            # infer from state mapping
            for rid, tt in own_live_state.items():
                if tt.get("pid") == p["pid"]: g = tt.get("gpu"); break
        if g is not None: live_gpu[int(g)] = live_gpu.get(int(g), 0) + 1
    for g in list(reserved.keys()):
        live_gpu[g] = live_gpu.get(g, 0) + reserved[g]
    def eligible(g):
        if g not in snap: return False
        if live_gpu.get(g, 0) >= MAX_PER_GPU: return False
        avail_free = int(snap[g]["free"]) - int(reserved.get(g, 0)) * NEED_MIB
        return avail_free >= NEED_MIB + BUFFER_MIB
    pref = int(t.get("preferred_gpu", 0))
    if eligible(pref): return pref
    cands = [g for g in sorted(snap.keys()) if eligible(g)]
    if not cands: return None
    return max(cands, key=lambda g: snap[g]["free"] - int(reserved.get(g, 0)) * NEED_MIB)

own_live_state = {}

def main():
    global own_live_state
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k8c_queue running"); return 0
    PIDF.write_text(str(os.getpid()) + "\n")
    st = load_state(); save_state(st)
    log(f"K8C_QUEUE_START pid={os.getpid()} tasks={len(st['train'])} max_per_gpu={MAX_PER_GPU} global_max={GLOBAL_MAX}")
    while True:
        if (LOGD / "FINAL_K8C_PUBLISHED").exists():
            log("FINAL_K8C_PUBLISHED exists; queue exiting")
            return 0
        try:
            ps = ps_lines(); procs = parse_train_procs(ps); snap = gpu_snap()
            procs_by_id = {}
            for p in procs:
                procs_by_id.setdefault(p["run_id"], []).append(p)
            own_live_state = {rid: t for rid, t in st["train"].items()}
            # 1) adopt live processes / handle exits
            for rid in st.get("queue_order", list(st["train"].keys())):
                t = st["train"][rid]; out = Path(t["out"])
                live = procs_by_id.get(rid, [])
                if t.get("status") == "done":
                    if live:
                        log(f"WARN done task still has live pid {rid} {live[0]['pid']}")
                    continue
                if live:
                    p = live[0]
                    g = p.get("gpu") if p.get("gpu") is not None else int(t.get("gpu", 0))
                    if t.get("pid") != p["pid"] or t.get("status") != "running":
                        log(f"ADOPT_TRAIN {rid} pid={p['pid']} gpu={g} prev_pid={t.get('pid')}")
                    t.update({"pid": p["pid"], "gpu": int(g), "status": "running"})
                    if len(live) > 1:
                        log(f"WARN duplicate live processes for {rid}: {[x['pid'] for x in live]}")
                    continue
                if t.get("pid") or t.get("status") == "running":
                    old = t.get("pid"); t["pid"] = None
                    ok, why = audit_done(out, t)
                    if ok:
                        t.update({"status": "done", "done_at": time.time(), "last_error": None})
                        log(f"TRAIN_DONE {rid} {why}")
                    else:
                        t["failures"] = int(t.get("failures", 0)) + 1
                        t["last_error"] = why
                        log(f"TRAIN_EXIT {rid} pid={old} fail={t['failures']} reason={why}")
                        if t["failures"] >= MAX_FAIL:
                            t["status"] = "blocked"; t["last_error"] = "MAX_FAIL: " + str(why)
                            log(f"TRAIN_BLOCKED {rid} reason={why}")
                        else:
                            t["status"] = "pending"; t["cooldown_until"] = time.time() + 60
            # 2) launch pending tasks respecting max2/GPU and global max6
            live_all = [p for rid, tt in st["train"].items() if tt.get("status") == "running"
                        for p in procs_by_id.get(rid, [])]
            # if state marked running but process not found, do not count; exits handled above
            live_all = [p for p in live_all]
            reserved = {}
            launched_this_round = 0
            for rid in st.get("queue_order", list(st["train"].keys())):
                t = st["train"][rid]
                if t.get("status") != "pending": continue
                if time.time() < float(t.get("cooldown_until", 0)): continue
                if len(live_all) + launched_this_round >= GLOBAL_MAX:
                    break
                g = pick_gpu(t, snap, live_all, reserved)
                if g is None:
                    if not t.get("wait_logged"):
                        log(f"WAIT_GPU {rid} preferred={t.get('preferred_gpu')} snap={ {k:v['free'] for k,v in snap.items()} } live={len(live_all)+launched_this_round}")
                        t["wait_logged"] = True
                    continue
                try:
                    launch(st, t, g)
                    reserved[g] = reserved.get(g, 0) + 1
                    launched_this_round += 1
                    t["wait_logged"] = False
                except Exception as e:
                    t["failures"] = int(t.get("failures", 0)) + 1
                    t["last_error"] = f"launch error: {type(e).__name__}: {e}"
                    t["status"] = "pending" if t["failures"] < MAX_FAIL else "blocked"
                    t["cooldown_until"] = time.time() + 120
                    log(f"LAUNCH_ERROR {rid} {t['last_error']}")
            st["gpu_snapshot"] = {str(g): {k: v for k, v in d.items() if k != "apps"} for g, d in snap.items()}
            st["live_procs"] = [{"run_id": p["run_id"], "pid": p["pid"], "gpu": p["gpu"]} for p in procs]
            st["n_done"] = sum(1 for t in st["train"].values() if t.get("status") == "done")
            st["n_running"] = sum(1 for t in st["train"].values() if t.get("status") == "running")
            st["n_pending"] = sum(1 for t in st["train"].values() if t.get("status") == "pending")
            save_state(st)
        except Exception as e:
            try:
                log(f"QUEUE_ERROR {type(e).__name__}: {e}"); save_state(st)
            except Exception: pass
        time.sleep(15)

if __name__ == "__main__":
    raise SystemExit(main())
