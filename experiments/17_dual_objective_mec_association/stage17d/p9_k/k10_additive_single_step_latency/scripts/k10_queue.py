#!/usr/bin/env python3
"""K10 scheduler: 6 runs (K10-A/K10-B x DQN/DDPG/SAC), 5000 eps each.
Preferred GPUs: first available -> DQN pair, second -> DDPG pair, third -> SAC pair;
max 2 processes/GPU; global max 6. Dynamic GPU selection; adopts live processes;
restarts dead non-DONE task only from its own matching K10 checkpoint. Single-instance flock."""
from __future__ import annotations
import fcntl, json, math, os, shutil, subprocess, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent; K10 = HERE.parent; REPO = K10.parents[4]
PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = Path("/data/citynav_mec/logs/p9_k10"); LOGD.mkdir(parents=True, exist_ok=True)
RUNROOT = Path("/data/citynav_mec/runs/p9_k/k10")
TRAIN = HERE / "train_p9k10.py"; CFG_PATH = K10 / "configs/k10_runs.json"
STATE = LOGD / "queue_state.json"; LOCK = LOGD / "queue.lock"; PIDF = LOGD / "queue.pid"; LOGP = LOGD / "queue.log"
MAX_PER_GPU = 2; GLOBAL_MAX = 6; MAX_FAIL = 5; PAIR_NEED_MIB = 29000; SINGLE_NEED_MIB = 15000
CONFIGS = {"K10-A": {"alpha": 0.1, "beta": 0.9, "lambda_hist": 0.0}, "K10-B": {"alpha": 0.1, "beta": 0.9, "lambda_hist": 0.5}}
ALGOS = ["dqn", "ddpg", "sac"]; SIG = "train_p9k10.py"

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
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15).stdout
        uuid_to_idx = {}
        for ln in o.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 6:
                idx = int(p[0]); uuid_to_idx[p[1]] = idx
                out[idx] = {"total": int(float(p[2])), "used": int(float(p[3])), "free": int(float(p[4])), "util": int(float(p[5])), "uuid": p[1]}
        try:
            apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=15).stdout
            for ln in apps.strip().splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 4 and p[0] in uuid_to_idx:
                    out[uuid_to_idx[p[0]]].setdefault("apps", []).append({"pid": int(p[1]), "name": p[2], "mib": int(float(p[3]))})
        except Exception: pass
    except Exception: pass
    return out
def select_gpu_map(snap):
    if not snap: return {a: 0 for a in ALGOS}, {}
    pair = sorted([g for g, v in snap.items() if v["free"] >= PAIR_NEED_MIB])
    single = sorted([g for g, v in snap.items() if SINGLE_NEED_MIB <= v["free"] < PAIR_NEED_MIB])
    chosen = (pair + single)[:3]
    while len(chosen) < 3:
        rem = [g for g in sorted(snap.keys()) if g not in chosen]
        if not rem: break
        chosen.append(max(rem, key=lambda g: snap[g]["free"]))
    gmap = {algo: int(chosen[i]) for i, algo in enumerate(ALGOS) if i < len(chosen)}
    return gmap, {"pair_eligible": pair, "single_eligible": single, "chosen": chosen}
def load_state():
    cfg = load_cfg(); by_id = {r["run_id"]: r for r in cfg["runs"]}
    if STATE.exists():
        try:
            st = json.loads(STATE.read_text())
            if st.get("experiment") == "K10" and len(st.get("train", {})) == 6: return st
        except Exception: pass
    snap = gpu_snap(); gmap, sel = select_gpu_map(snap)
    st = {"experiment": "K10", "created": nowstr(), "gpu_map": gmap, "gpu_selection": sel, "train": {}}
    for rid in cfg["queue_order"]:
        r = by_id[rid]; algo = r["algorithm"]
        st["train"][rid] = {"run_id": rid, "config_name": r["config_name"], "algo": algo, "out": r["out_dir"],
                            "preferred_gpu": int(gmap.get(algo, 0)), "gpu": int(gmap.get(algo, 0)),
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
        try: toks = ln.strip().split(); pid = int(toks[0])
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
        if cfg and algo and cfg in CONFIGS and algo in ALGOS:
            procs.append({"pid": pid, "config_name": cfg, "algo": algo, "run_id": task_id(cfg, algo), "gpu": g, "out": out})
    return procs
def ckpt_meta_ok(ck_path, t):
    try:
        import torch
        ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        if not ck.get("k10"): return False, "not a K10 checkpoint"
        if ck.get("k10_config") != t["config_name"] or ck.get("config_name") != t["config_name"]:
            return False, f"config mismatch {ck.get('k10_config')} vs {t['config_name']}"
        if ck.get("algorithm") != t["algo"]: return False, f"algo mismatch {ck.get('algorithm')} vs {t['algo']}"
        c = CONFIGS[t["config_name"]]
        if abs(float(ck.get("d_ref_ms", -1)) - 400.0) > 1e-9: return False, "d_ref mismatch"
        if abs(float(ck.get("alpha", -1)) - c["alpha"]) > 1e-12 or abs(float(ck.get("beta", -1)) - c["beta"]) > 1e-12:
            return False, "alpha/beta mismatch"
        if abs(float(ck.get("lambda_hist", -1)) - c["lambda_hist"]) > 1e-12: return False, "lambda_hist mismatch"
        return True, f"ok ep={ck.get('episode')} config={ck.get('k10_config')}"
    except Exception as e:
        return False, f"ckpt metadata error {type(e).__name__}: {e}"

REQ_FIELDS = ["experiment", "algorithm", "seed", "episode", "task_id", "task_order", "success", "failure",
              "termination_reason", "navigation_steps", "completed_inference_count", "valid_service_count",
              "no_feasible_mec_count", "cumulative_e2e_ms", "avg_single_step_latency_ms",
              "communication_latency_ms", "inference_latency_ms", "actual_episode_reward", "sum_step_rewards",
              "formula_episode_reward", "reward_consistency_error", "success_reward_component",
              "latency_reward_component", "terminal_reward", "history_sr_raw", "history_sr_clipped",
              "history_sr_effective", "latency_denominator_ms", "alpha", "beta", "lambda_hist",
              "learning_rate", "exploration_rate", "replay_size", "update_count", "elapsed_time", "gpu",
              "expert_selection", "expert_selection_ratio", "r_ref_A", "r_ref_9A", "r_ref_9C",
              "step_latency_feedback_sum", "terminal_events", "buffer_reward_matches_log", "zero_service_task"]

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
    cfg = t["config_name"]; algo = t["algo"]; c = CONFIGS[cfg]
    max_id = 0.0; max_step = 0.0; nzero = 0
    for r in rows:
        if r.get("config_name") != cfg or r.get("algorithm") != algo: return False, f"config/algo mismatch ep={r.get('episode')}"
        for k in REQ_FIELDS:
            if k not in r: return False, f"missing field {k} ep={r.get('episode')}"
        S = bool(r["success"]); T = int(r["valid_service_count"]); D = float(r["cumulative_e2e_ms"]); L = r.get("avg_single_step_latency_ms")
        if T != int(r["completed_inference_count"]) or T != int(r["T_i"]): return False, f"T mismatch ep={r.get('episode')}"
        if abs(float(r["alpha"]) - 0.1) > 1e-12 or abs(float(r["beta"]) - 0.9) > 1e-12 or abs(float(r["lambda_hist"]) - c["lambda_hist"]) > 1e-12:
            return False, f"reward weights mismatch ep={r.get('episode')}"
        if abs(float(r["d_ref_ms"]) - 400.0) > 1e-9: return False, f"d_ref mismatch ep={r.get('episode')}"
        Hraw = float(r["history_sr_raw"]); Hclip = float(r["history_sr_clipped"]); Heff = float(r["history_sr_effective"])
        if abs(Hclip - min(1.0, max(0.2, Hraw))) > 1e-12: return False, f"H clip mismatch ep={r.get('episode')}"
        if abs(Heff - ((1.0 - c["lambda_hist"]) + c["lambda_hist"] * Hclip)) > 1e-12: return False, f"H_eff mismatch ep={r.get('episode')}"
        B_exp = 400.0 if cfg == "K10-A" else 200.0 * (1.0 + Hclip)
        if abs(float(r["latency_denominator_ms"]) - B_exp) > 1e-9: return False, f"denominator mismatch ep={r.get('episode')}"
        if T == 0:
            nzero += 1
            if S or L is not None or abs(float(r["actual_episode_reward"])) > 1e-12: return False, f"zero-service rule mismatch ep={r.get('episode')}"
            exp = 0.0; refA = ref9A = ref9C = 0.0; c_exp = 0.0
        else:
            if L is None or abs(float(L) - D / T) > 1e-7: return False, f"L mismatch ep={r.get('episode')}"
            c_exp = D / (T * B_exp); exp = 0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - c_exp)
            L_exp = D / T
            refA = 0.1 * (1.0 if S else 0.0) + 0.9 * (1.0 - L_exp / 400.0)
            ref9A = ((0.3 + 0.7 * (1.0 - L_exp / 400.0)) if S else 0.0)
            ref9C = ((1.0 - L_exp / 400.0) if S else 0.0)
        if abs(float(r["c_i"]) - c_exp) > 1e-9: return False, f"c mismatch ep={r.get('episode')}"
        rw = float(r["actual_episode_reward"])
        if abs(rw - exp) > 1e-6 or abs(float(r["formula_episode_reward"]) - exp) > 1e-6 or abs(float(r["reward_consistency_error"])) > 1e-5:
            return False, f"formula mismatch ep={r.get('episode')}"
        if abs((float(r["step_latency_feedback_sum"]) + float(r["terminal_reward"])) - rw) > 1e-7 or abs(float(r["sum_step_rewards"]) - rw) > 1e-7:
            return False, f"step sum mismatch ep={r.get('episode')}"
        if abs(float(r["reward_identity_abs_err"])) > 1e-5 or abs(float(r["step_sum_identity_diff"])) > 1e-7:
            return False, f"identity error ep={r.get('episode')}"
        if abs(float(r["r_ref_A"]) - refA) > 1e-9 or abs(float(r["r_ref_9A"]) - ref9A) > 1e-9 or abs(float(r["r_ref_9C"]) - ref9C) > 1e-9:
            return False, f"ref reward mismatch ep={r.get('episode')}"
        if T > 0:
            if abs(float(r["success_reward_component"]) - 0.1 * (1.0 if S else 0.0)) > 1e-12: return False, f"success comp mismatch ep={r.get('episode')}"
            if abs(float(r["latency_reward_component"]) - 0.9 * (1.0 - c_exp)) > 1e-7: return False, f"latency comp mismatch ep={r.get('episode')}"
            if abs(float(r["terminal_reward"]) - (0.9 + 0.1 * (1.0 if S else 0.0))) > 1e-8: return False, f"terminal reward mismatch ep={r.get('episode')}"
        if int(r["terminal_events"]) != 1: return False, f"terminal events ep={r.get('episode')}"
        if not bool(r.get("buffer_reward_matches_log")): return False, f"buffer mismatch ep={r.get('episode')}"
        max_id = max(max_id, abs(rw - exp)); max_step = max(max_step, abs(float(r["step_sum_identity_diff"])))
    for fn in ("last.pt", "stage_5000.pt", "final_buffer_audit.json", "training_summary.json") + tuple(f"stage_stats_ep{k}.json" for k in (1000, 2000, 3000, 4000, 5000)):
        if not (out / fn).exists(): return False, f"missing {fn}"
    try:
        fba = json.loads((out / "final_buffer_audit.json").read_text())
        if not fba.get("pass"): return False, "final buffer audit not pass"
        summ = json.loads((out / "training_summary.json").read_text())
        if summ.get("config_name") != cfg or summ.get("algorithm") != algo: return False, "summary config mismatch"
        if abs(float(summ.get("alpha", -1)) - 0.1) > 1e-12 or abs(float(summ.get("beta", -1)) - 0.9) > 1e-12 or abs(float(summ.get("lambda_hist", -1)) - c["lambda_hist"]) > 1e-12:
            return False, "summary reward config mismatch"
    except Exception as e: return False, f"audit json parse {e}"
    return True, f"ok n=5000 max_id={max_id:.3e} max_step={max_step:.3e} zero={nzero}"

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
    extra, note = prepare_launch_files(t); out = Path(t["out"]); logp = LOGD / f"train_{t['run_id']}.log"
    cmd = [PY, "-I", str(TRAIN), "--algorithm", t["algo"], "--config-name", t["config_name"],
           "--episodes", "5000", "--seed", "42", "--device", f"cuda:{gpu}", "--out", str(out), "--save-every", "100"] + extra
    env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"; env["S17C_THREADS"] = "4"
    lf = open(logp, "a"); lf.write(f"\n===== [{nowstr()}] LAUNCH {t['run_id']} gpu={gpu} cmd={' '.join(cmd)} =====\n"); lf.flush()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(HERE), env=env, start_new_session=True); lf.close()
    t.update({"pid": p.pid, "gpu": int(gpu), "status": "running", "started": time.time(),
              "attempts": int(t.get("attempts", 0)) + 1, "launch_note": note, "wait_logged": False})
    log(f"START_TRAIN {t['run_id']} cfg={t['config_name']} algo={t['algo']} gpu={gpu} pid={p.pid} attempt={t['attempts']} {note}")
def pick_gpu(t, snap, live_all, reserved):
    used = {p.get("gpu") for p in live_all if p.get("gpu") is not None} | set(reserved.keys())
    cnt = {}
    for g in used: cnt[g] = cnt.get(g, 0) + 1
    cands = [g for g in snap if snap[g]["free"] >= SINGLE_NEED_MIB and cnt.get(g, 0) < MAX_PER_GPU]
    if not cands: return None
    pref = t.get("preferred_gpu")
    if pref in cands and cnt.get(pref, 0) < MAX_PER_GPU: return int(pref)
    return int(max(cands, key=lambda g: snap[g]["free"] - cnt.get(g, 0) * 14000))
def main():
    lockf = open(LOCK, "w")
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another k10_queue running"); return 0
    PIDF.write_text(str(os.getpid()) + "\n")
    st = load_state(); save_state(st)
    log(f"K10_QUEUE_START pid={os.getpid()} tasks=6 gpu_map={st.get('gpu_map')} gpu_selection={st.get('gpu_selection')} max_per_gpu={MAX_PER_GPU} global_max={GLOBAL_MAX}")
    while True:
        if (LOGD / "FINAL_K10_PUBLISHED").exists():
            log("FINAL_K10_PUBLISHED exists; queue exiting"); return 0
        try:
            ps = ps_lines(); procs = parse_train_procs(ps); snap = gpu_snap()
            procs_by_id = {}
            for p in procs: procs_by_id.setdefault(p["run_id"], []).append(p)
            for rid in st.get("queue_order", []):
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
                        if (out / "NUMERIC_FAILURE.json").exists(): log(f"NUMERIC_FAILURE seen for {rid}")
                        if t["failures"] >= MAX_FAIL: t["status"] = "blocked"; log(f"TRAIN_BLOCKED {rid} reason={why}")
                        else: t["status"] = "pending"; t["cooldown_until"] = time.time() + 60
            live_all = [p for rid, tt in st["train"].items() if tt.get("status") == "running" for p in procs_by_id.get(rid, [])]
            reserved = {}; launched = 0
            for rid in st.get("queue_order", []):
                t = st["train"][rid]
                if t.get("status") != "pending": continue
                if time.time() < float(t.get("cooldown_until", 0)): continue
                if len(live_all) + launched >= GLOBAL_MAX: break
                g = pick_gpu(t, snap, live_all + [{"gpu": k} for k in reserved], reserved)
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
