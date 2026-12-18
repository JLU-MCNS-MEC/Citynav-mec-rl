#!/usr/bin/env python3
"""K9 training scheduler: 6 runs (K9-A/K9-B x DQN/DDPG/SAC), 5000 eps each.
3 GPUs dynamically selected (first available -> DQN pair; second -> DDPG pair;
third -> SAC pair), max 2 training processes per GPU, global max 6.
Single-instance flock; adopts live processes; restarts dead non-DONE task only
from its own matching config/algorithm last.pt. No evaluation jobs."""
from __future__ import annotations
import fcntl, json, os, shutil, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K9 = HERE.parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k9"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k9")
TRAIN = HERE / "train_p9k9.py"; CFG_PATH = K9 / "configs/k9_runs.json"
STATE = LOGD / "queue_state.json"; LOCK = LOGD / "queue.lock"; PIDF = LOGD / "queue.pid"; LOGP = LOGD / "queue.log"
MAX_PER_GPU = 2; GLOBAL_MAX = 6; NEED_MIB = 15000; BUFFER_MIB = 1000; MAX_FAIL = 5
PAIR_NEED_MIB = 29000; SINGLE_NEED_MIB = 15000
CONFIGS = ["K9-A", "K9-B"]; ALGOS = ["dqn", "ddpg", "sac"]
SIG = "train_p9k9.py"

def nowstr(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def log(m):
    line = f"[{nowstr()}] {m}"
    print(line, flush=True)
    try:
        with open(LOGP, "a") as f: f.write(line + "\n")
    except Exception: pass
def task_id(cfg, algo): return f"{cfg}-{algo.upper()}"
def load_cfg(): return json.loads(CFG_PATH.read_text())
def gpu_snap():
    out = {}
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
        uuid_to_idx = {}
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 6:
                idx = int(p[0]); uuid_to_idx[p[1]] = idx
                out[idx] = {"total": int(float(p[2])), "used": int(float(p[3])), "free": int(float(p[4])),
                            "util": int(float(p[5])), "uuid": p[1]}
        try:
            apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                   "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
            for ln in apps.strip().splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 4 and p[0] in uuid_to_idx:
                    g = uuid_to_idx[p[0]]
                    out[g].setdefault("apps", []).append({"pid": int(p[1]), "name": p[2], "mib": int(float(p[3]))})
        except Exception: pass
    except Exception: pass
    return out

def select_gpu_map(snap):
    """Map [dqn, ddpg, sac] pairs to actual available GPU IDs dynamically."""
    if not snap: return {a: 0 for a in ALGOS}, {}
    pair_gpus = sorted([g for g, v in snap.items() if v["free"] >= PAIR_NEED_MIB])
    single_gpus = sorted([g for g, v in snap.items() if SINGLE_NEED_MIB <= v["free"] < PAIR_NEED_MIB])
    chosen = (pair_gpus + single_gpus)[:3]
    while len(chosen) < 3:
        # fallback: add remaining GPU IDs by largest free memory even if below threshold
        remaining = [g for g in sorted(snap.keys()) if g not in chosen]
        if not remaining: break
        chosen.append(max(remaining, key=lambda g: snap[g]["free"]))
    gmap = {}
    for i, algo in enumerate(ALGOS):
        g = chosen[i] if i < len(chosen) else (chosen[-1] if chosen else 0)
        gmap[algo] = int(g)
    return gmap, {"pair_eligible": pair_gpus, "single_eligible": single_gpus, "chosen": chosen}

def load_state():
    cfg = load_cfg(); by_id = {r["run_id"]: r for r in cfg["runs"]}
    if STATE.exists():
        try:
            st = json.loads(STATE.read_text())
            if st.get("experiment") == "K9" and len(st.get("train", {})) == 6: return st
        except Exception: pass
    snap = gpu_snap(); gmap, sel_info = select_gpu_map(snap)
    st = {"experiment": "K9", "created": nowstr(), "gpu_map": gmap, "gpu_selection": sel_info, "train": {}}
    for rid in cfg["queue_order"]:
        r = by_id[rid]; algo = r["algorithm"]
        st["train"][rid] = {"run_id": rid, "config_name": r["config_name"], "algo": algo,
                            "out": r["out_dir"], "preferred_gpu": int(gmap[algo]), "gpu": int(gmap[algo]),
                            "status": "pending", "pid": None, "attempts": 0, "failures": 0,
                            "cooldown_until": 0.0, "last_error": None}
    st["queue_order"] = list(cfg["queue_order"])
    return st

def save_state(st):
    st["updated"] = nowstr(); st["heartbeat"] = time.time()
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1)); tmp.replace(STATE)

def ps_lines():
    try: return subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=15).stdout.splitlines()
    except Exception: return []

def parse_train_procs(ps=None):
    ps = ps if ps is not None else ps_lines(); procs = []
    for ln in ps:
        if SIG not in ln or "python" not in ln: continue
        try:
            toks = ln.strip().split(); pid = int(toks[0])
        except Exception: continue
        def argval(flag, default=None):
            if flag in toks:
                i = toks.index(flag)
                if i + 1 < len(toks): return toks[i + 1]
            return default
        cfg = argval("--config-name"); algo = argval("--algorithm"); dev = argval("--device", "")
        g = None
        if "cuda:" in dev:
            try: g = int(dev.split("cuda:")[1].split(",")[0])
            except Exception: g = None
        out = argval("--out")
        if cfg and algo: procs.append({"pid": pid, "config_name": cfg, "algo": algo, "run_id": task_id(cfg, algo), "gpu": g, "out": out})
    return procs

def ckpt_meta_ok(ck_path, t):
    try:
        import torch
        ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        if not ck.get("k9"): return False, "not a K9 checkpoint"
        if ck.get("k9_config") != t["config_name"]: return False, f"config mismatch {ck.get('k9_config')} vs {t['config_name']}"
        if ck.get("algorithm") != t["algo"]: return False, f"algo mismatch {ck.get('algorithm')} vs {t['algo']}"
        if abs(float(ck.get("d_ref_ms", -1)) - 400.0) > 1e-9: return False, "d_ref mismatch"
        if t["config_name"] == "K9-A" and (abs(float(ck.get("alpha", -1)) - 0.3) > 1e-12 or abs(float(ck.get("beta", -1)) - 0.7) > 1e-12):
            return False, "K9-A alpha/beta mismatch"
        if t["config_name"] == "K9-B" and ck.get("param_state") is None: return False, "K9-B missing param_state"
        return True, f"ok ep={ck.get('episode')} config={ck.get('k9_config')}"
    except Exception as e:
        return False, f"ckpt metadata error {type(e).__name__}: {e}"

REQ_FIELDS = ["episode", "task_id", "algorithm", "config_name", "success", "failure", "T_i",
              "effective_mec_service_count", "nav_steps", "steps", "D_i_ms", "L_i_ms", "c_i",
              "reward", "training_reward", "sr_subreward", "delay_subreward", "step_latency_feedback_sum",
              "success_terminal_reward", "failure_terminal_compensation", "terminal_events",
              "full_lagrangian_reward", "k9_reference_reward", "reward_identity_abs_err",
              "step_sum_identity_diff", "buffer_reward_matches_log", "no_feasible_mec_count",
              "termination_reason", "lr", "episode_time_sec", "expert_selection", "model_selection",
              "rho_used", "lambda_used", "sr_m100", "constraint_violation", "param_update_this_episode"]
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
    upd_n = 0; neg_succ = 0; max_id = 0.0; max_step = 0.0; last_rho = None; last_lam = None
    last_rho_after = None; last_lam_after = None
    for r in rows:
        if r.get("config_name") != t["config_name"] or r.get("algorithm") != t["algo"]:
            return False, f"config/algo mismatch ep={r.get('episode')}"
        for k in REQ_FIELDS:
            if k not in r: return False, f"missing field {k} ep={r.get('episode')}"
        if r.get("success") and int(r.get("T_i", 0)) <= 0: return False, f"success with T_i<=0 ep={r.get('episode')}"
        if abs(float(r.get("reward_identity_abs_err", 1e9))) > 1e-5: return False, f"identity error ep={r.get('episode')}"
        max_id = max(max_id, abs(float(r.get("reward_identity_abs_err", 0.0))))
        max_step = max(max_step, abs(float(r.get("step_sum_identity_diff", 0.0))))
        if abs(float(r.get("step_sum_identity_diff", 1e9))) > 1e-7: return False, f"step sum error ep={r.get('episode')}"
        if not bool(r.get("buffer_reward_matches_log")): return False, f"buffer mismatch ep={r.get('episode')}"
        if int(r.get("terminal_events", 0)) != 1: return False, f"terminal events !=1 ep={r.get('episode')}"
        if not r.get("success") and abs(float(r.get("training_reward", 0.0))) > 1e-9: return False, f"failure training reward nonzero ep={r.get('episode')}"
        if t["config_name"] == "K9-A":
            beta_ok = abs(float(r.get("beta", -1)) - 0.7) <= 1e-12
            if t["algo"] == "sac":
                # 'alpha' log key is overwritten by SAC entropy temperature in last-update stats;
                # accept reward alpha 0.3 or SAC alpha matching sac_alpha (reward identity verifies formula).
                a_val = r.get("alpha"); sa_val = r.get("sac_alpha")
                alpha_ok = abs(float(a_val if a_val is not None else -1) - 0.3) <= 1e-12 or (sa_val is not None and a_val is not None and abs(float(a_val) - float(sa_val)) <= 1e-12)
            else:
                alpha_ok = abs(float(r.get("alpha", -1)) - 0.3) <= 1e-12
            if not (alpha_ok and beta_ok): return False, f"K9-A weight mismatch ep={r.get('episode')}"
        else:
            rho = r.get("rho_used"); lam = r.get("lambda_used")
            if rho is None or lam is None: return False, f"K9-B missing rho/lambda ep={r.get('episode')}"
            import math as _m
            if not _m.isfinite(float(rho)) or not _m.isfinite(float(lam)) or float(lam) < 0: return False, f"K9-B bad rho/lambda ep={r.get('episode')}"
            last_rho = float(rho); last_lam = float(lam)
            last_rho_after = float(r.get("rho_after_update", rho))
            last_lam_after = float(r.get("lambda_after_update", lam))
            if r.get("param_update_this_episode"):
                upd_n += 1
                if int(r.get("episode")) % 100 != 0: return False, f"param update at non-100 ep={r.get('episode')}"
            if r.get("negative_success_training_reward"): neg_succ += 1
    if t["config_name"] == "K9-B":
        if upd_n != 50: return False, f"K9-B param updates {upd_n} != 50"
    for fn in ("last.pt", "stage_5000.pt", "final_buffer_audit.json", "training_summary.json") + tuple(f"stage_stats_ep{k}.json" for k in (1000, 2000, 3000, 4000, 5000)):
        if not (out / fn).exists(): return False, f"missing {fn}"
    try:
        fba = json.loads((out / "final_buffer_audit.json").read_text())
        if not fba.get("pass"): return False, "final buffer audit not pass"
        summ = json.loads((out / "training_summary.json").read_text())
        if t["config_name"] == "K9-B":
            exp_rho = last_rho_after if last_rho_after is not None else last_rho
            exp_lam = last_lam_after if last_lam_after is not None else last_lam
            if abs(float(summ.get("final_rho", -99)) - (exp_rho if exp_rho is not None else -1)) > 1e-6: return False, "final rho mismatch"
            if abs(float(summ.get("final_lambda", -99)) - (exp_lam if exp_lam is not None else -1)) > 1e-6: return False, "final lambda mismatch"
    except Exception as e: return False, f"audit json parse {e}"
    return True, f"ok n=5000 max_id={max_id:.3e} max_step={max_step:.3e}" + (f" K9-B neg_success={neg_succ}" if t["config_name"] == "K9-B" else "")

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
    out = Path(t["out"]); extra, note = prepare_launch_files(t)
    args = [PY, "-I", str(TRAIN), "--algorithm", t["algo"], "--config-name", t["config_name"],
            "--episodes", "5000", "--seed", "42", "--device", f"cuda:{gpu}", "--out", str(out), "--save-every", "100"] + extra
    lf = open(LOGD / f"train_{t['run_id']}.log", "a")
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "4"
    p = subprocess.Popen(args, stdout=lf, stderr=lf, env=env, start_new_session=True, cwd=str(K9))
    t.update({"pid": p.pid, "gpu": int(gpu), "status": "running", "attempts": int(t.get("attempts", 0)) + 1,
              "last_error": None, "started": time.time(), "launch_note": note})
    log(f"START_TRAIN {t['run_id']} cfg={t['config_name']} algo={t['algo']} gpu={gpu} pid={p.pid} attempt={t['attempts']} {note}")

def pick_gpu(t, snap, own_live, reserved):
    live_gpu = {}
    for p in own_live:
        g = p.get("gpu")
        if g is not None: live_gpu[int(g)] = live_gpu.get(int(g), 0) + 1
    for g, cnt in reserved.items(): live_gpu[g] = live_gpu.get(g, 0) + cnt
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

def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print("another k9_queue running"); return 0
    PIDF.write_text(str(os.getpid()) + "\n")
    st = load_state(); save_state(st)
    log(f"K9_QUEUE_START pid={os.getpid()} tasks=6 gpu_map={st.get('gpu_map')} max_per_gpu={MAX_PER_GPU} global_max={GLOBAL_MAX}")
    while True:
        if (LOGD / "FINAL_K9_PUBLISHED").exists():
            log("FINAL_K9_PUBLISHED exists; queue exiting"); return 0
        try:
            ps = ps_lines(); procs = parse_train_procs(ps); snap = gpu_snap()
            procs_by_id = {}
            for p in procs: procs_by_id.setdefault(p["run_id"], []).append(p)
            for rid in st.get("queue_order", list(st["train"].keys())):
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
                        t.update({"status": "done", "done_at": time.time(), "last_error": None}); log(f"TRAIN_DONE {rid} {why}")
                    else:
                        t["failures"] = int(t.get("failures", 0)) + 1; t["last_error"] = why
                        log(f"TRAIN_EXIT {rid} pid={old} fail={t['failures']} reason={why}")
                        if t["failures"] >= MAX_FAIL:
                            t["status"] = "blocked"; log(f"TRAIN_BLOCKED {rid} reason={why}")
                        else:
                            t["status"] = "pending"; t["cooldown_until"] = time.time() + 60
            live_all = [p for rid, tt in st["train"].items() if tt.get("status") == "running" for p in procs_by_id.get(rid, [])]
            reserved = {}; launched = 0
            for rid in st.get("queue_order", list(st["train"].keys())):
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
                    t["failures"] = int(t.get("failures", 0)) + 1; t["last_error"] = f"launch {type(e).__name__}: {e}"
                    t["status"] = "pending" if t["failures"] < MAX_FAIL else "blocked"; t["cooldown_until"] = time.time() + 120
                    log(f"LAUNCH_ERROR {rid} {t['last_error']}")
            st["gpu_snapshot"] = {str(g): {k: v for k, v in d.items() if k != "apps"} for g, d in snap.items()}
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
