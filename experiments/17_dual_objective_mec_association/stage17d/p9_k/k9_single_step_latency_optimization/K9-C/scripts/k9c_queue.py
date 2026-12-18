#!/usr/bin/env python3
"""K9-C scheduler: three algorithms (DQN/DDPG/SAC), one process per GPU, all 5000 eps.
Single-instance flock; dynamic GPU selection by available free memory; adopts live
processes; restarts dead non-DONE task from its own K9-C last.pt only; strict audit.
Never touches other users' processes/files/GPU work."""
from __future__ import annotations
import fcntl, json, math, os, re, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent; K9C = HERE.parent; REPO = K9C.parents[5]
LOGD = Path("/data/citynav_mec/logs/p9_k9c"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k9c")
PY = "/home/zhangty/envs/citynav-mec/bin/python"
TRAIN = HERE / "train_p9k9c.py"
STATE = LOGD / "queue_state.json"; LOCK = LOGD / "queue.lock"; PIDF = LOGD / "queue.pid"; LOG = LOGD / "queue.log"
MAX_PER_GPU = 1; GLOBAL_MAX = 3; MIN_FREE_MIB = 15000; MAX_FAIL = 6
ALGOS = ["dqn", "ddpg", "sac"]
CONFIG_NAME = "K9-C"
TASKS = {f"K9-C-{a.upper()}": {"run_id": f"K9-C-{a.upper()}", "config_name": CONFIG_NAME,
                                "algo": a, "out": str(RUNROOT / f"D_{a}"), "preferred_gpu": i,
                                "episodes": 5000, "seed": 42}
         for i, a in enumerate(ALGOS)}
QUEUE_ORDER = ["K9-C-DQN", "K9-C-DDPG", "K9-C-SAC"]

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line = f"[{nowstr()}] {m}"
    try:
        with open(LOG, "a") as f: f.write(line + "\n")
    except Exception: pass
    print(line, flush=True)
def load_state():
    try: return json.loads(STATE.read_text())
    except Exception:
        st = {"experiment": "Stage 17D-P9-K9-C", "created": nowstr(), "queue_order": QUEUE_ORDER,
              "train": {k: {**v, "status": "pending", "pid": None, "attempts": 0, "failures": 0,
                            "last_error": None, "gpu": None, "started": None, "cooldown_until": 0.0,
                            "launch_note": None, "wait_logged": False} for k, v in TASKS.items()},
              "gpu_map": {}, "gpu_selection": {}}
        return st
def save_state(st):
    st["updated"] = nowstr(); st["heartbeat"] = time.time()
    tmp = STATE.with_name(STATE.name + ".tmp"); tmp.write_text(json.dumps(st, indent=1) + "\n"); os.replace(tmp, STATE)

def gpu_snap():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        snap = {}
        for ln in out.splitlines():
            if not ln.strip(): continue
            p = [x.strip() for x in ln.split(",")]
            snap[int(p[0])] = {"uuid": p[1], "used": int(float(p[2])), "total": int(float(p[3])),
                               "free": int(float(p[4])), "util": int(float(p[5]))}
        return snap
    except Exception:
        return {}

def select_gpu_map():
    snap = gpu_snap()
    elig = [(snap[g]["free"], g) for g in snap if snap[g]["free"] >= MIN_FREE_MIB]
    elig.sort(reverse=True)
    chosen = [g for _, g in elig[:3]]
    gmap = {a: chosen[i] for i, a in enumerate(ALGOS)} if len(chosen) >= 3 else {}
    return gmap, {"eligible_sorted_by_free": [{"gpu": g, "free_mib": f} for f, g in elig],
                  "chosen": chosen, "min_free_mib": MIN_FREE_MIB,
                  "policy": "one process per GPU; first available GPU (free desc) -> DQN, second -> DDPG, third -> SAC"}

def ps_lines():
    return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout
def parse_train_procs(ps):
    procs = []
    for ln in ps.splitlines():
        if "train_p9k9c.py" not in ln or "python" not in ln: continue
        parts = ln.strip().split(None, 1)
        if len(parts) < 2: continue
        try: pid = int(parts[0])
        except Exception: continue
        args = parts[1]
        if "--algorithm" not in args: continue
        m_a = re.search(r"--algorithm\s+(\S+)", args); m_c = re.search(r"--config-name\s+(\S+)", args)
        m_o = re.search(r"--out\s+(\S+)", args); m_g = re.search(r"--device\s+(?:cuda:)?(\d+)", args)
        if not (m_a and m_o): continue
        algo = m_a.group(1); cfg = m_c.group(1) if m_c else ""
        if cfg != CONFIG_NAME or algo not in ALGOS: continue
        out = os.path.realpath(m_o.group(1)); rid = f"K9-C-{algo.upper()}"
        expected = os.path.realpath(TASKS.get(rid, {}).get("out", ""))
        if out != expected: continue
        procs.append({"pid": pid, "run_id": rid, "algo": algo, "gpu": int(m_g.group(1)) if m_g else None, "out": out})
    return procs

def ckpt_meta_ok(path, t):
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if not (ck.get("k9") and ck.get("k9c")): return False, "not K9-C checkpoint"
        if ck.get("k9_config") != CONFIG_NAME or ck.get("config_name") != CONFIG_NAME: return False, "config mismatch"
        if ck.get("algorithm") != t["algo"]: return False, "algorithm mismatch"
        if abs(float(ck.get("d_ref_ms", -1)) - 400.0) > 1e-9: return False, "d_ref mismatch"
        if abs(float(ck.get("beta", -1)) - 1.0) > 1e-12: return False, "beta mismatch"
        return True, f"ok ep={ck.get('episode')} config={ck.get('k9_config')}"
    except Exception as e:
        return False, f"ckpt metadata error {type(e).__name__}: {e}"

REQ_FIELDS = ["episode", "task_id", "algorithm", "config_name", "success", "failure",
              "T_i", "effective_mec_service_count", "service_count", "nav_steps", "steps",
              "D_i_ms", "L_i_ms", "mean_step_latency_ms", "c_i",
              "reward", "reward_actual", "training_reward", "reward_identity_expected",
              "reward_identity_abs_err", "step_sum_identity_diff",
              "step_latency_feedback_sum", "success_terminal_reward", "failure_terminal_compensation",
              "terminal_compensation", "terminal_events",
              "k9c_reference_reward", "k9a_reference_reward", "r_ref_c", "r_ref_a",
              "success_conditional_latency_reward", "fixed_success_reward",
              "buffer_reward_matches_log", "buffer_reward_consistency",
              "no_feasible_mec_count", "no_feasible_initial", "no_feasible_after_action",
              "energy_j", "termination_reason", "lr", "epsilon", "sac_alpha", "episode_time_sec",
              "expert_selection", "model_selection", "beta", "d_ref_ms", "reward_mechanism"]

def audit_done(out, t):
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
    max_id = 0.0; max_step = 0.0; neg_succ = 0
    for r in rows:
        if r.get("config_name") != CONFIG_NAME or r.get("algorithm") != t["algo"]:
            return False, f"config/algo mismatch ep={r.get('episode')}"
        for k in REQ_FIELDS:
            if k not in r: return False, f"missing field {k} ep={r.get('episode')}"
        if abs(float(r.get("beta", -1)) - 1.0) > 1e-12 or abs(float(r.get("d_ref_ms", -1)) - 400.0) > 1e-9:
            return False, f"reward config mismatch ep={r.get('episode')}"
        s = bool(r.get("success")); T = int(r.get("T_i", -1)); si = int(r.get("effective_mec_service_count", -2)); sc = int(r.get("service_count", -3))
        D = float(r.get("D_i_ms", -1)); c = float(r.get("c_i", -1))
        if T != si or T != sc or (s and T <= 0): return False, f"T mismatch ep={r.get('episode')}"
        c_exp = (D / (T * 400.0)) if T > 0 else 0.0
        if abs(c - c_exp) > 1e-9: return False, f"c mismatch ep={r.get('episode')}"
        L = r.get("L_i_ms")
        if T > 0 and (L is None or abs(float(L) - D / T) > 1e-7): return False, f"L mismatch ep={r.get('episode')}"
        if T == 0 and L is not None: return False, f"L non-null T=0 ep={r.get('episode')}"
        exp = (1.0 - c_exp) if s else 0.0
        rw = float(r.get("training_reward", 0.0))
        if abs(rw - exp) > 1e-6: return False, f"reward formula mismatch ep={r.get('episode')}"
        if abs(float(r.get("reward_identity_abs_err", 1e9))) > 1e-5: return False, f"identity error ep={r.get('episode')}"
        if abs(float(r.get("step_sum_identity_diff", 1e9))) > 1e-7: return False, f"step sum error ep={r.get('episode')}"
        if abs(float(r.get("step_latency_feedback_sum", 1e9)) - (-c_exp)) > 1e-8: return False, f"step latency sum mismatch ep={r.get('episode')}"
        st_exp = 1.0 if s else 0.0; fc_exp = 0.0 if s else c_exp
        if abs(float(r.get("success_terminal_reward", 1e9)) - st_exp) > 1e-8: return False, f"success term mismatch ep={r.get('episode')}"
        if abs(float(r.get("failure_terminal_compensation", 1e9)) - fc_exp) > 1e-8: return False, f"failure comp mismatch ep={r.get('episode')}"
        if abs(float(r.get("terminal_compensation", 1e9)) - (st_exp + fc_exp)) > 1e-8: return False, f"terminal comp mismatch ep={r.get('episode')}"
        if int(r.get("terminal_events", 0)) != 1: return False, f"terminal events !=1 ep={r.get('episode')}"
        if abs(float(r.get("k9c_reference_reward", 1e9)) - exp) > 1e-9: return False, f"ref C mismatch ep={r.get('episode')}"
        if abs(float(r.get("k9a_reference_reward", 1e9)) - ((1.0 - 0.7 * c_exp) if s else 0.0)) > 1e-9: return False, f"ref A mismatch ep={r.get('episode')}"
        if abs(float(r.get("fixed_success_reward", 1)) - 0.0) > 1e-12: return False, f"fixed bonus not zero ep={r.get('episode')}"
        if s and r.get("success_conditional_latency_reward") is not None:
            if abs(float(r["success_conditional_latency_reward"]) - (1.0 - c_exp)) > 1e-9: return False, f"conditional reward mismatch ep={r.get('episode')}"
        if not s and r.get("success_conditional_latency_reward") is not None:
            return False, f"failure conditional reward non-null ep={r.get('episode')}"
        if not bool(r.get("buffer_reward_matches_log")): return False, f"buffer mismatch ep={r.get('episode')}"
        if not s and abs(rw) > 1e-10: return False, f"failure training reward nonzero ep={r.get('episode')}"
        if s and rw < 0: neg_succ += 1
        max_id = max(max_id, abs(float(r.get("reward_identity_abs_err", 0.0))))
        max_step = max(max_step, abs(float(r.get("step_sum_identity_diff", 0.0))))
    for fn in ("last.pt", "stage_5000.pt", "final_buffer_audit.json", "training_summary.json") + tuple(f"stage_stats_ep{k}.json" for k in (1000, 2000, 3000, 4000, 5000)):
        if not (out / fn).exists(): return False, f"missing {fn}"
    try:
        fba = json.loads((out / "final_buffer_audit.json").read_text())
        if not fba.get("pass"): return False, "final buffer audit not pass"
        summ = json.loads((out / "training_summary.json").read_text())
        if summ.get("config_name") != CONFIG_NAME or summ.get("algorithm") != t["algo"]:
            return False, "summary config mismatch"
        if abs(float(summ.get("beta", -1)) - 1.0) > 1e-12 or abs(float(summ.get("d_ref_ms", -1)) - 400.0) > 1e-9:
            return False, "summary reward config mismatch"
    except Exception as e: return False, f"audit json parse {e}"
    return True, f"ok n=5000 max_id={max_id:.3e} max_step={max_step:.3e} neg_success={neg_succ}"

def prepare_launch_files(t):
    out = Path(t["out"]); out.parent.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"; hp = out / "history.jsonl"
    if last.exists() and hp.exists():
        ok, why = ckpt_meta_ok(last, t)
        if not ok: raise RuntimeError(f"resume checkpoint validation failed: {why}")
        return ["--resume", str(last)], f"resume own last.pt ({why})"
    if out.exists() and any(out.iterdir()):
        bak = out.parent / f"{out.name}_partial_bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        shutil.move(str(out), str(bak)); log(f"BACKUP_PARTIAL {t['run_id']} moved to {bak}")
    out.mkdir(parents=True, exist_ok=True)
    return [], "fresh"

def launch(st, t, gpu):
    extra, note = prepare_launch_files(t)
    out = Path(t["out"])
    logp = LOGD / f"train_{t['run_id']}.log"
    cmd = [PY, "-I", str(TRAIN), "--algorithm", t["algo"], "--config-name", CONFIG_NAME,
           "--episodes", "5000", "--seed", "42", "--device", f"cuda:{gpu}", "--out", str(out),
           "--save-every", "100"] + extra
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "4"
    lf = open(logp, "a")
    lf.write(f"\n===== [{nowstr()}] LAUNCH {t['run_id']} gpu={gpu} cmd={' '.join(cmd)} =====\n"); lf.flush()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(HERE), env=env, start_new_session=True)
    lf.close()
    t.update({"pid": p.pid, "gpu": int(gpu), "status": "running", "started": time.time(),
              "attempts": int(t.get("attempts", 0)) + 1, "launch_note": note, "wait_logged": False})
    log(f"START_TRAIN {t['run_id']} cfg={CONFIG_NAME} algo={t['algo']} gpu={gpu} pid={p.pid} attempt={t['attempts']} {note}")

def pick_gpu(t, snap, live_all, reserved):
    used = {p.get("gpu") for p in live_all if p.get("gpu") is not None}
    used |= set(reserved.keys())
    cands = [g for g in snap if snap[g]["free"] >= MIN_FREE_MIB and g not in used]
    if not cands: return None
    pref = t.get("preferred_gpu")
    if pref in cands: return int(pref)
    return int(max(cands, key=lambda g: snap[g]["free"]))

def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k9c_queue running"); return 0
    PIDF.write_text(str(os.getpid()) + "\n")
    st = load_state()
    if not st.get("gpu_map"):
        gmap, sel = select_gpu_map()
        st["gpu_map"] = gmap; st["gpu_selection"] = sel
        for rid, t in st["train"].items():
            t["preferred_gpu"] = gmap.get(t["algo"])
    save_state(st)
    log(f"K9C_QUEUE_START pid={os.getpid()} tasks=3 gpu_map={st.get('gpu_map')} gpu_selection={st.get('gpu_selection')}")
    while True:
        if (LOGD / "FINAL_K9C_PUBLISHED").exists():
            log("FINAL_K9C_PUBLISHED exists; queue exiting"); return 0
        try:
            ps = ps_lines(); procs = parse_train_procs(ps); snap = gpu_snap()
            procs_by_id = {}
            for p in procs: procs_by_id.setdefault(p["run_id"], []).append(p)
            for rid in st.get("queue_order", QUEUE_ORDER):
                t = st["train"][rid]; out = Path(t["out"]); live = procs_by_id.get(rid, [])
                if t.get("status") == "done":
                    if live: log(f"WARN done task still live {rid} {live[0]['pid']}")
                    continue
                if live:
                    p = live[0]; g = p.get("gpu") if p.get("gpu") is not None else int(t.get("gpu", 0))
                    if t.get("pid") != p["pid"] or t.get("status") != "running":
                        log(f"ADOPT_TRAIN {rid} pid={p['pid']} gpu={g} prev_pid={t.get('pid')}")
                    t.update({"pid": p["pid"], "gpu": int(g), "status": "running"})
                    if len(live) > 1: log(f"WARN duplicate live processes {rid}: {[x['pid'] for x in live]}")
                    continue
                if t.get("pid") or t.get("status") == "running":
                    old = t.get("pid"); t["pid"] = None
                    ok, why = audit_done(out, t)
                    if ok:
                        t.update({"status": "done", "done_at": time.time(), "last_error": None})
                        log(f"TRAIN_DONE {rid} {why}")
                    else:
                        t["failures"] = int(t.get("failures", 0)) + 1; t["last_error"] = why
                        log(f"TRAIN_EXIT {rid} pid={old} fail={t['failures']} reason={why}")
                        if (out / "NUMERIC_FAILURE.json").exists():
                            log(f"NUMERIC_FAILURE seen for {rid}")
                        if t["failures"] >= MAX_FAIL:
                            t["status"] = "blocked"; log(f"TRAIN_BLOCKED {rid} reason={why}")
                        else:
                            t["status"] = "pending"; t["cooldown_until"] = time.time() + 60
            live_all = [p for rid, tt in st["train"].items() if tt.get("status") == "running" for p in procs_by_id.get(rid, [])]
            reserved = {}; launched = 0
            for rid in st.get("queue_order", QUEUE_ORDER):
                t = st["train"][rid]
                if t.get("status") != "pending": continue
                if time.time() < float(t.get("cooldown_until", 0)): continue
                if len(live_all) + launched >= GLOBAL_MAX: break
                g = pick_gpu(t, snap, live_all, reserved)
                if g is None:
                    if not t.get("wait_logged"):
                        log(f"WAIT_GPU {rid} preferred={t.get('preferred_gpu')} free={ {k:v['free'] for k,v in snap.items()} }")
                        t["wait_logged"] = True
                    continue
                try:
                    launch(st, t, g); reserved[g] = reserved.get(g, 0) + 1; launched += 1; t["wait_logged"] = False
                except Exception as e:
                    t["failures"] = int(t.get("failures", 0)) + 1
                    t["last_error"] = f"launch {type(e).__name__}: {e}"
                    t["status"] = "pending" if t["failures"] < MAX_FAIL else "blocked"
                    t["cooldown_until"] = time.time() + 120
                    log(f"LAUNCH_ERROR {rid} {t['last_error']}")
            st["gpu_snapshot"] = {str(g): {k: v for k, v in d.items()} for g, d in snap.items()}
            st["live_procs"] = [{"run_id": p["run_id"], "pid": p["pid"], "gpu": p["gpu"]} for p in procs]
            st["n_done"] = sum(1 for t in st["train"].values() if t.get("status") == "done")
            st["n_running"] = sum(1 for t in st["train"].values() if t.get("status") == "running")
            st["n_pending"] = sum(1 for t in st["train"].values() if t.get("status") == "pending")
            st["n_blocked"] = sum(1 for t in st["train"].values() if t.get("status") == "blocked")
            save_state(st)
        except Exception as e:
            try: log(f"QUEUE_ERROR {type(e).__name__}: {e}"); save_state(st)
            except Exception: pass
        time.sleep(15)

if __name__ == "__main__":
    raise SystemExit(main())
