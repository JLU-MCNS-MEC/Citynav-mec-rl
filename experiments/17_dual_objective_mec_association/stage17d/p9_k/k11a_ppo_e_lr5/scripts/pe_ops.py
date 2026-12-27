#!/usr/bin/env python3
"""Independent GPU-aware ops scheduler for K11-A-PPO-E-LR5.

Owns ONLY pe_train.py / pe_eval_worker.py processes of this experiment.
Never touches Baseline-Final, DDQN/DDPG-B64-LR5e5, other users or their files.
Coordinates resource use via fresh nvidia-smi snapshots + read-only checks of
existing experiments' states, reserves headroom, waits/records explicitly when
GPU memory is insufficient, auto-resumes own training from own checkpoints,
and drives training -> LR5 decision -> C1 Dev-300 -> Val-Seen closed loop.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pe_common as pc

STATE_P = pc.OPS / "state.json"
HB_P = pc.OPS / "ops_heartbeat.json"
PID_P = pc.OPS / "ops.pid"
LOCK_P = pc.OPS / "ops.lock"
REC_LOG = pc.LOGS / "RECOVERY_LOG.md"
OPS_LOG = pc.LOGS / "ops.log"
BASE_OPS = Path("/data/citynav_mec/runs/p9_k/k11a_baseline_final/ops/state.json")
BB_OPS = Path("/data/citynav_mec/runs/p9_k/k11a_ddqn_ddpg_b64_lr5e5/ops/state.json")
EST_TRAIN = int(pc.CONFIG["gpu_scheduler"]["estimated_task_memory_mib"])
RESERVE = int(pc.CONFIG["gpu_scheduler"]["reserve_mib"])
REQ_TRAIN = int(pc.CONFIG["gpu_scheduler"]["required_free_mib_train"])
REQ_EVAL = int(pc.CONFIG["gpu_scheduler"]["required_free_mib_eval"])
MAX_TRAIN = int(pc.CONFIG["gpu_scheduler"]["max_own_train_concurrent"])
MAX_EVAL = int(pc.CONFIG["gpu_scheduler"]["max_own_eval_concurrent"])
MAX_PER_GPU = int(pc.CONFIG["gpu_scheduler"]["max_per_gpu"])
OTHER_EST = 9000
SMOKE_EPISODES = 5
SMOKE_ROLLOUT = 128


def log(msg):
    line = f"{pc.now_bjt()} {msg}"
    try:
        with open(OPS_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def rec(msg):
    try:
        with open(REC_LOG, "a", encoding="utf-8") as f:
            f.write(f"- {pc.now_bjt()} {msg}\n")
    except Exception:
        pass
    log(msg)


def load_state():
    s = pc.read_json(STATE_P, {}) or {}
    s.setdefault("tasks", {})
    s.setdefault("eval_jobs", {})
    s.setdefault("lr5_decisions", {})
    s.setdefault("c1", {})
    s.setdefault("recovered", [])
    for t in pc.TASKS:
        d = s["tasks"].setdefault(t["id"], {"status": "waiting_gpu", "attempts": 0, "resume_count": 0,
                                             "smoke_status": "pending", "smoke_attempts": 0,
                                             "pid": None, "gpu": None})
    return s


def save_state(s):
    s["updated_at"] = pc.now_bjt()
    s["epoch"] = time.time()
    pc.write_json_atomic(STATE_P, s)
    pc.write_json_atomic(HB_P, {"time": pc.now_bjt(), "epoch": time.time(), "pid": os.getpid(),
                                "status": s.get("status"), "heartbeat": True})


def gpu_env(gpu, threads=4):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["S17C_THREADS"] = str(threads)
    env.setdefault("CITYNAV_DATA", "/data/citynav_mec/datasets/citynav_data")
    return env


def spawn(cmd, log_path, gpu, threads=4):
    lp = Path(log_path); lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "a", encoding="utf-8") as f:
        f.write(f"\n===== [{pc.now_bjt()}] LAUNCH gpu={gpu} cmd={' '.join(str(x) for x in cmd)} =====\n")
        f.flush()
        p = subprocess.Popen([str(x) for x in cmd], cwd=str(pc.ROOT), env=gpu_env(gpu, threads),
                             stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    return int(p.pid)


def other_reserved_by_gpu(snap=None):
    """Estimated memory other own schedulers may launch soon, using LIVE GPU apps + read-only states."""
    if snap is None:
        snap = pc.gpu_snapshot()
    apps = snap.get("apps", []) or []
    res = {int(g["index"]): 0.0 for g in snap.get("gpus", [])}
    base_live = {g: 0 for g in res}; bb_live = {g: 0 for g in res}
    for a in apps:
        gi = a.get("gpu_index")
        if gi is None or int(gi) not in res: continue
        cmd = a.get("cmdline", "") or ""
        recognized = False
        if "k11a_baseline_final" in cmd and ("bl_eval_worker.py" in cmd or "bl_train.py" in cmd):
            base_live[int(gi)] += 1; recognized = True
        if "k11a_ddqn_ddpg_b64_lr5e5" in cmd and "bb_train.py" in cmd:
            bb_live[int(gi)] += 1; recognized = True
        if recognized:
            # A newly spawned Baseline/BB job is visible in nvidia-smi before its
            # CUDA allocation finishes (used_memory ≈ 0). Reserve the missing
            # growth up to OTHER_EST so we never count a loading job's free
            # memory as available; also adds >=~0.9GB conservative margin for
            # already-loaded jobs (actual ~8.1GB).
            try:
                used = float(a.get("used_memory_mib") or 0.0)
            except Exception:
                used = 0.0
            res[int(gi)] += max(0.0, float(OTHER_EST) - used)
    # Baseline-Final: reserve only for genuinely queued/not-yet-running jobs.
    # All-running jobs (e.g. 4 Val-Seen workers) cannot trigger another launch.
    try:
        bs = pc.read_json(BASE_OPS, {}) or {}
        ev = bs.get("eval_jobs", {}) or {}
        tasks = bs.get("tasks", {}) or {}
        pending = sum(1 for v in ev.values() if v.get("status") in ("queued", "waiting", "pending", "retry"))
        pending += sum(1 for v in tasks.values() if v.get("status") in ("waiting_gpu", "smoke_retry", "smoke_running", "recover", "waiting", "retry"))
        if pending > 0:
            for g in res:
                slots = max(0, 2 - base_live.get(g, 0))
                res[g] += OTHER_EST * min(slots, pending)
    except Exception:
        pass
    # DDQN/DDPG-B64-LR5e5: active training, max concurrent 2 total
    try:
        bbs = pc.read_json(BB_OPS, {}) or {}
        tasks = bbs.get("tasks", {}) or {}
        # only tasks that are known pending (not running/done/blocked) can cause a new BB launch
        pending = sum(1 for v in tasks.values() if v.get("status") in ("waiting_gpu", "smoke_retry", "smoke_running", "recover", "waiting", "retry"))
        if pending > 0:
            for g in res:
                gpu_slots = max(0, 2 - bb_live.get(g, 0))
                res[g] += OTHER_EST * min(gpu_slots, pending)
    except Exception:
        pass
    return res


def _other_activity_and_live(snap):
    apps = snap.get("apps", []) or []
    res_idx = {int(g["index"]) for g in snap.get("gpus", [])}
    base_live = {g: 0 for g in res_idx}; bb_live = {g: 0 for g in res_idx}
    for a in apps:
        gi = a.get("gpu_index")
        if gi is None or int(gi) not in res_idx: continue
        cmd = a.get("cmdline", "") or ""
        if "k11a_baseline_final" in cmd and ("bl_eval_worker.py" in cmd or "bl_train.py" in cmd):
            base_live[int(gi)] += 1
        if "k11a_ddqn_ddpg_b64_lr5e5" in cmd and "bb_train.py" in cmd:
            bb_live[int(gi)] += 1
    base_active = False; bb_pending = 0
    try:
        bs = pc.read_json(BASE_OPS, {}) or {}
        ev = bs.get("eval_jobs", {}) or {}
        tasks = bs.get("tasks", {}) or {}
        base_active = any(v.get("status") in ("queued", "running") for v in ev.values()) or any(v.get("status") == "running" for v in tasks.values())
    except Exception:
        pass
    try:
        bbs = pc.read_json(BB_OPS, {}) or {}
        tasks = bbs.get("tasks", {}) or {}
        bb_pending = sum(1 for v in tasks.values() if v.get("status") in ("waiting_gpu", "smoke_retry", "smoke_running", "recover", "waiting", "retry"))
    except Exception:
        pass
    return base_live, bb_live, base_active, bb_pending


def check_launch_safe(snap, own_pending, gpu, need_mib, kind):
    """Fresh same-instant safety check.

    Reserve (a) missing growth of already-visible Baseline/BB jobs still loading
    CUDA memory, (b) one OTHER_EST slot per still-queued Baseline/BB job, plus
    (c) our own pending jobs and RESERVE headroom. Launch only if
    free - own_pending - other_reserved >= need + reserve.
    """
    snap2 = pc.gpu_snapshot()
    free = pc.free_mib_map(snap2)
    if gpu not in free:
        return False, f"gpu{gpu} absent"
    base_live, bb_live, base_active, bb_pending = _other_activity_and_live(snap2)
    other_res = other_reserved_by_gpu(snap2).get(gpu, 0.0)
    avail = free[gpu] - own_pending.get(gpu, 0.0) - other_res
    need = need_mib + RESERVE
    return avail >= need, f"free={free[gpu]:.0f}MiB own_pending={own_pending.get(gpu,0):.0f} other_reserved={other_res:.0f} base_live={base_live.get(gpu,0)} bb_live={bb_live.get(gpu,0)} base_active={base_active} bb_pending={bb_pending} avail={avail:.0f} need={need} kind={kind}"


def choose_gpu(snap, own_pending, own_counts, preferred=None, need_mib=EST_TRAIN):
    snap = pc.gpu_snapshot()
    free = pc.free_mib_map(snap)
    cands = []
    for g in sorted(free):
        if own_counts.get(g, 0) >= MAX_PER_GPU:
            continue
        ok, why = check_launch_safe(snap, own_pending, g, need_mib, "train")
        if ok:
            cands.append((g, free[g] - own_pending.get(g, 0.0), why))
    if not cands:
        return None, None
    if preferred is not None:
        for g, a, why in cands:
            if g == int(preferred):
                chosen = (g, why); break
        else:
            chosen = None
    else:
        chosen = None
    if chosen is None:
        cands.sort(key=lambda x: (-x[1], x[0]))
        chosen = (cands[0][0], cands[0][2])
    # stability rechecks (~10s total) before returning; this avoids transient free-memory spikes
    # during job turnover or while another scheduler's newly spawned job is still loading CUDA memory
    for wait_s in (5, 5):
        time.sleep(wait_s)
        ok2, why2 = check_launch_safe(None, own_pending, chosen[0], need_mib, "train")
        if not ok2:
            return None, why2
    return chosen[0], why2


def gpu_counts_own():
    tc = {}; ec = {}
    for p in pc.own_training_processes():
        g = _argval(p["cmd"], "--gpu-idx")
        try: g = int(g) if g is not None else None
        except Exception: g = None
        if g is not None: tc[g] = tc.get(g, 0) + 1
    for p in pc.own_eval_processes():
        g = _argval(p["cmd"], "--gpu-idx")
        # eval worker doesn't record gpu idx in cmd; parse CUDA_VISIBLE_DEVICES not in cmdline; derive from /proc environ unreadable? use nvidia-smi mapping by pid instead
    try:
        snap = pc.gpu_snapshot()
        pid2gpu = {int(a["pid"]): int(a["gpu_index"]) for a in snap.get("apps", []) if a.get("pid") and a.get("gpu_index") is not None and a.get("gpu_index") >= 0}
    except Exception:
        pid2gpu = {}
    for p in pc.own_eval_processes():
        g = pid2gpu.get(int(p["pid"]))
        if g is not None: ec[g] = ec.get(g, 0) + 1
    return tc, ec, pid2gpu


def _argval(cmd, flag):
    toks = str(cmd).split()
    for i, t in enumerate(toks):
        if t == flag and i + 1 < len(toks):
            return toks[i + 1]
        if t.startswith(flag + "="):
            return t.split("=", 1)[1]
    return None


def adopt_processes(state):
    # training adoption
    for p in pc.own_training_processes():
        tid = _argval(p["cmd"], "--task")
        if tid in state["tasks"]:
            d = state["tasks"][tid]
            if d.get("pid") != p["pid"]:
                d["pid"] = p["pid"]
                d["status"] = "smoke_running" if "--smoke" in p["cmd"] else "running"
                d["adopted_at"] = pc.now_bjt()
    # eval adoption
    for p in pc.own_eval_processes():
        split = _argval(p["cmd"], "--split"); task = _argval(p["cmd"], "--task"); ep = _argval(p["cmd"], "--episode")
        out = _argval(p["cmd"], "--out")
        key = None
        for k, j in state["eval_jobs"].items():
            if j.get("split") == split and j.get("task_key") == task and str(j.get("episode")) == str(ep) and (out is None or j.get("out") == out):
                key = k; break
        if key and state["eval_jobs"][key].get("pid") != p["pid"]:
            state["eval_jobs"][key].update({"pid": p["pid"], "status": "running", "adopted_at": pc.now_bjt()})
            log(f"ADOPT eval {key} pid={p['pid']}")


def choose_resume_checkpoint(rd):
    rd = Path(rd)
    for name in ("last.pt", "prev.pt"):
        p = rd / name
        if p.exists() and p.stat().st_size > 1000:
            try:
                import torch
                ck = torch.load(p, map_location="cpu", weights_only=False)
                if isinstance(ck, dict) and "policy" in ck and "episode" in ck:
                    return p, {"source": name, "episode": int(ck["episode"])}
            except Exception as e:
                log(f"checkpoint load failed {p}: {type(e).__name__}: {e}")
    stages = sorted(rd.glob("stage_*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
    for p in stages:
        try:
            import torch
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if isinstance(ck, dict) and "policy" in ck and "episode" in ck:
                return p, {"source": p.name, "episode": int(ck["episode"])}
        except Exception:
            continue
    return None, None


def verify_smoke(task_id, out):
    out = Path(out)
    if not (out / "DONE").exists():
        return False, "DONE missing"
    rows = pc.read_history(out / "history.jsonl")
    eps = [int(r.get("episode", -1)) for r in rows]
    if eps != list(range(1, SMOKE_EPISODES + 1)):
        return False, f"smoke history not contiguous 1..{SMOKE_EPISODES}: {eps[:5]}..{eps[-3:] if eps else []}"
    for r in rows:
        for k in ("episode_reward", "avg_single_step_latency_ms", "learning_rate"):
            v = r.get(k)
            if isinstance(v, float) and not __import__("math").isfinite(v):
                return False, f"nonfinite {k}"
        if r.get("success") and int(r.get("valid_mec_service_count", 0)) <= 0:
            return False, "success with T<=0"
    fo = pc.read_json(out / "fresh_origin.json", {}) or {}
    if fo.get("smoke") is not True:
        return False, "fresh_origin not smoke"
    if task_id == "ppo_e":
        trig = sum(int(r.get("pe_mask_triggered_steps", 0)) for r in rows)
        if trig <= 0:
            return False, "PPO-E smoke had zero dominance mask triggers; implementation/environment check required"
    # archive evidence and clear smoke temp state
    adir = pc.AUDIT / "smoke" / task_id
    adir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out / "history.jsonl", adir / "history.jsonl")
    for fn in ("fresh_origin.json", "effective_config.json", "training_summary.json", "audit_ep1.json", "audit_ep100.json"):
        if (out / fn).exists():
            shutil.copy2(out / fn, adir / fn)
    if (out / "last.pt").exists():
        import torch
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        pc.write_json_atomic(adir / "checkpoint_audit.json", {
            "episode": ck.get("episode"), "task_key": ck.get("task_key"), "task_name": ck.get("task_name"),
            "hidden_dims": ck.get("hidden_dims"), "dominance_mask": ck.get("dominance_mask"),
            "lr_mode": ck.get("lr_mode"), "param_count": pc.ppo_checkpoint_param_count(),
            "optimizer_keys": sorted((ck.get("optimizers") or {}).keys()),
            "sha256": pc.sha256_file(out / "last.pt")})
    summary = {"time": pc.now_bjt(), "task_key": task_id, "episodes": len(rows), "pass": True,
               "pe_mask_triggered_steps_total": sum(int(r.get("pe_mask_triggered_steps", 0)) for r in rows) if task_id == "ppo_e" else None,
               "cleared_temp_state": str(out)}
    pc.write_json_atomic(adir / "smoke_result.json", summary)
    # clear own smoke temp output directory contents
    for child in list(out.iterdir()):
        try:
            if child.is_dir(): shutil.rmtree(child)
            else: child.unlink()
        except Exception:
            pass
    rec(f"SMOKE_PASS {task_id} episodes={len(rows)} temp_state_cleared={out}")
    return True, summary


def launch_smoke_or_formal(tid, state, snap, own_pending):
    t = pc.task_by_id(tid); d = state["tasks"][tid]; rd = Path(t["run_dir"])
    if d.get("status") == "done":
        return
    if (rd / "DONE").exists() and pc.count_lines(rd / "history.jsonl") >= 6000:
        d.update({"status": "done", "pid": None, "done_at": d.get("done_at") or pc.now_bjt()})
        rec(f"DONE_TRAIN {tid} {t['task_name']} verified rows=6000")
        return
    own_trains = pc.own_training_processes()
    if d.get("pid") and pc.pid_alive(d["pid"], "pe_train.py"):
        return
    if d.get("pid") and not pc.pid_alive(d["pid"], "pe_train.py"):
        # previous process ended unexpectedly
        if d.get("status") in ("running", "smoke_running"):
            if d["status"] == "smoke_running":
                ok, info = verify_smoke(tid, pc.SERVER_ROOT / "smoke" / tid)
                if ok:
                    d.update({"smoke_status": "passed", "status": "waiting_gpu", "pid": None})
                else:
                    d.update({"smoke_status": "failed", "last_error": info, "pid": None, "status": "smoke_retry"})
                    rec(f"SMOKE_FAIL {tid}: {info}")
                save_state(state)
                return
            rec(f"TRAIN_EXIT_UNDONE {tid} pid={d['pid']} attempts={d.get('attempts')} -> auto recovery/retry")
        d["pid"] = None
        d["status"] = "recover"
    if d.get("status") == "smoke_running":
        return
    if d.get("smoke_status") != "passed":
        smoke_out = pc.SERVER_ROOT / "smoke" / tid
        # check if smoke already DONE from prior process
        if (smoke_out / "DONE").exists():
            ok, info = verify_smoke(tid, smoke_out)
            if ok:
                d.update({"smoke_status": "passed", "status": "waiting_gpu"})
                save_state(state); return
            else:
                d.update({"smoke_status": "failed", "last_error": info, "status": "smoke_retry"})
                rec(f"SMOKE_VALIDATION_FAIL {tid}: {info}")
                # archive invalid smoke output then retry
                adir = pc.SERVER_ROOT / "smoke" / f"{tid}_invalid_{pc.now_bjt_compact()}"
                try: shutil.move(str(smoke_out), str(adir))
                except Exception: pass
        if len(own_trains) >= MAX_TRAIN:
            return
        # choose GPU
        tc, ec, _ = gpu_counts_own()
        own_counts = {g: tc.get(g, 0) + ec.get(g, 0) for g in set(list(tc) + list(ec))}
        g, why = choose_gpu(snap, own_pending, own_counts, preferred=t.get("preferred_gpu"), need_mib=EST_TRAIN)
        if g is None:
            d["waiting_reason"] = "insufficient safe GPU memory for smoke"
            return
        smoke_out = pc.SERVER_ROOT / "smoke" / tid
        if smoke_out.exists():
            # ensure clean
            for child in smoke_out.iterdir():
                if child.is_dir(): shutil.rmtree(child)
                else: child.unlink()
        smoke_out.mkdir(parents=True, exist_ok=True)
        cmd = [pc.PY, "-I", pc.ROOT / "scripts/pe_train.py", "--task", tid, "--episodes", str(SMOKE_EPISODES),
               "--seed", "42", "--device", "cuda", "--gpu-idx", str(g), "--out", str(smoke_out),
               "--save-every", "1", "--schedule", "4000", "--ppo-rollout", str(SMOKE_ROLLOUT), "--smoke"]
        pid = spawn(cmd, pc.LOGS / f"smoke_{tid}.log", g, threads=4)
        d.update({"status": "smoke_running", "smoke_attempts": int(d.get("smoke_attempts", 0)) + 1,
                  "smoke_pid": pid, "smoke_gpu": g, "smoke_started_at": pc.now_bjt()})
        own_pending[g] = own_pending.get(g, 0.0) + EST_TRAIN
        rec(f"LAUNCH_SMOKE {tid} pid={pid} gpu={g} episodes={SMOKE_EPISODES} rollout={SMOKE_ROLLOUT} ({why})")
        save_state(state)
        return
    # formal launch / resume
    if len(own_trains) >= MAX_TRAIN:
        return
    tc, ec, _ = gpu_counts_own()
    own_counts = {g: tc.get(g, 0) + ec.get(g, 0) for g in set(list(tc) + list(ec))}
    g, why = choose_gpu(snap, own_pending, own_counts, preferred=t.get("preferred_gpu"), need_mib=EST_TRAIN)
    if g is None:
        d["waiting_reason"] = "insufficient safe GPU memory for formal training"
        return
    attempts = int(d.get("attempts", 0))
    if attempts >= 20:
        d.update({"status": "blocked_error", "last_error": "max attempts"}); save_state(state); return
    resume_p = None; resume_meta = None
    if rd.exists() and any(rd.iterdir()):
        resume_p, resume_meta = choose_resume_checkpoint(rd)
        if resume_p is None and (rd / "DONE").exists():
            # DONE but rows less than 6000? shouldn't happen; archive and fresh
            resume_p = None
        if resume_p is None:
            # no valid ckpt: archive incomplete own dir before fresh relaunch
            arch = pc.RUNS_ROOT / f"{t['task_name']}_failed_attempt{attempts+1}_{pc.now_bjt_compact()}"
            try:
                shutil.move(str(rd), str(arch))
                rd.mkdir(parents=True, exist_ok=True)
                rec(f"ARCHIVE_INCOMPLETE {tid} {rd} -> {arch} (no valid checkpoint; fresh seed42 relaunch)")
            except Exception as e:
                log(f"archive fail {e}")
    cmd = [pc.PY, "-I", pc.ROOT / "scripts/pe_train.py", "--task", tid, "--episodes", "6000", "--seed", "42",
           "--device", "cuda", "--gpu-idx", str(g), "--out", str(rd), "--save-every", "100",
           "--schedule", "4000", "--ppo-rollout", "2048"]
    mode = "fresh_ep0_seed42"
    if resume_p is not None:
        cmd += ["--resume", str(resume_p)]
        mode = f"resume_own_checkpoint_{resume_meta.get('source')}_ep{resume_meta.get('episode')}"
    pid = spawn(cmd, pc.LOGS / f"train_{tid}.log", g, threads=4)
    d.update({"status": "running", "pid": pid, "gpu": g, "attempts": attempts + 1,
              "resume_count": int(d.get("resume_count", 0)) + (1 if resume_p is not None else 0),
              "mode": mode, "last_launch_at": pc.now_bjt(), "last_launch_epoch": time.time(),
              "started_at": d.get("started_at") or pc.now_bjt(), "waiting_reason": None})
    own_pending[g] = own_pending.get(g, 0.0) + EST_TRAIN
    rec(f"LAUNCH_TRAIN {tid} {t['task_name']} mode={mode} pid={pid} gpu={g} free_snapshot={pc.free_mib_map(snap).get(g)} ({why})")
    save_state(state)


def run_script(args, name, timeout=600):
    lp = pc.LOGS / f"{name}.log"
    try:
        r = subprocess.run([pc.PY, "-I"] + [str(x) for x in args], cwd=str(pc.ROOT), capture_output=True,
                           text=True, timeout=timeout)
        with open(lp, "a", encoding="utf-8") as f:
            f.write(f"\n==== {pc.now_bjt()} rc={r.returncode} ====\n{(r.stdout or '')[-5000:]}\n{(r.stderr or '')[-5000:]}\n")
        log(f"RUN {name} rc={r.returncode}")
        return r.returncode, (r.stdout or "") + "\n" + (r.stderr or "")
    except Exception as e:
        log(f"RUN {name} error {type(e).__name__}: {e}")
        return 1, str(e)


def maybe_decide_and_c1(state):
    # LR5 decisions after each 6000 done
    for tid in ("ppo_lr5_decay", "ppo_lr5_fixed"):
        t = pc.task_by_id(tid); rd = Path(t["run_dir"])
        if not ((rd / "DONE").exists() and pc.count_lines(rd / "history.jsonl") == 6000):
            continue
        if state["lr5_decisions"].get(tid, {}).get("done"):
            continue
        if state["lr5_decisions"].get(tid, {}).get("running"):
            continue
        state["lr5_decisions"][tid] = {"running": True, "started_at": pc.now_bjt()}
        save_state(state)
        rc, out = run_script([pc.ROOT / "scripts/pe_lr5_decision.py", "--task", tid], f"lr5_decision_{tid}")
        res = pc.read_json(pc.DATA / f"{tid}_lr5_decision.json", {}) or {}
        state["lr5_decisions"][tid] = {"done": True, "rc": rc, "qualifies": bool(res.get("qualifies")),
                                       "time": pc.now_bjt(), "report": res.get("report_path"),
                                       "triggered_conditions": res.get("triggered_conditions")}
        rec(f"LR5_DECISION {tid}: qualifies={res.get('qualifies')} conditions={res.get('triggered_conditions')} rc={rc}")
        save_state(state)
    # initialize Dev-300 jobs for PPO-E always and qualifying LR5
    for tid in pc.TASK_ID_ORDER:
        t = pc.task_by_id(tid); rd = Path(t["run_dir"])
        if not ((rd / "DONE").exists() and pc.count_lines(rd / "history.jsonl") == 6000):
            continue
        if tid != "ppo_e":
            dec = state["lr5_decisions"].get(tid, {})
            if not dec.get("done") or not dec.get("qualifies"):
                continue
        have = any(j.get("task_key") == tid and j.get("split") == "dev300" for j in state["eval_jobs"].values())
        if not have:
            for ep in pc.CAND_EPISODES:
                ck = rd / f"stage_{ep}.pt"
                key = f"dev300:{tid}:ep{ep}"
                if not ck.exists():
                    state["eval_jobs"][key] = {"kind": "dev300", "split": "dev300", "task_key": tid,
                                               "episode": ep, "status": "checkpoint_missing", "out": str(pc.SERVER_ROOT / "dev300" / tid / f"ep{ep}")}
                    continue
                state["eval_jobs"][key] = {"kind": "dev300", "split": "dev300", "task_key": tid, "episode": ep,
                                           "status": "queued", "attempts": 0, "pid": None,
                                           "checkpoint": str(ck), "checkpoint_sha256": pc.sha256_file(ck),
                                           "out": str(pc.SERVER_ROOT / "dev300" / tid / f"ep{ep}")}
            rec(f"INIT_DEV300_JOBS {tid} candidates={len(pc.CAND_EPISODES)}")
            save_state(state)
        # C1 when all 11 done
        dev_done = all(state["eval_jobs"].get(f"dev300:{tid}:ep{ep}", {}).get("status") == "done" for ep in pc.CAND_EPISODES)
        if dev_done and not state["c1"].get(tid, {}).get("done"):
            c1_out = pc.ROOT / "dev300"
            rc, out = run_script([pc.ROOT / "scripts/pe_c1.py", "--task", tid, "--dev-root", str(pc.SERVER_ROOT / "dev300" / tid),
                                  "--ckpt-root", str(rd), "--out-dir", str(c1_out)], f"c1_{tid}")
            selp = c1_out / f"{tid}_selected_checkpoint.json"
            sel = pc.read_json(selp, {}) or {}
            state["c1"][tid] = {"done": True, "rc": rc, "selected_episode": sel.get("selected_episode"),
                                "checkpoint_path": sel.get("checkpoint_path"), "checkpoint_sha256": sel.get("checkpoint_sha256"),
                                "time": pc.now_bjt(), "all_candidates_csv": str(c1_out / f"{tid}_dev300_all_candidates.csv"),
                                "selection_zero_sle_not_used": True}
            rec(f"C1_DONE {tid} selected_ep={sel.get('selected_episode')} dev_reward={sel.get('dev300_avg_reward')} rc={rc}")
            save_state(state)
            if rc == 0 and sel.get("checkpoint_path"):
                vkey = f"val_seen:{tid}"
                state["eval_jobs"][vkey] = {"kind": "val_seen", "split": "val_seen", "task_key": tid,
                                            "episode": int(sel["selected_episode"]),
                                            "status": "queued", "attempts": 0, "pid": None,
                                            "checkpoint": sel["checkpoint_path"], "checkpoint_sha256": sel["checkpoint_sha256"],
                                            "out": str(pc.SERVER_ROOT / "val_seen" / tid)}
                save_state(state)


def launch_eval_jobs(state, snap, own_pending, own_eval_count):
    if own_eval_count >= MAX_EVAL:
        return
    # priority: ppo_e dev300, ppo_e val_seen, others
    def prio(key):
        j = state["eval_jobs"][key]
        tk = j["task_key"]
        order = {"ppo_e": 0, "ppo_lr5_decay": 1, "ppo_lr5_fixed": 2}
        return (order.get(tk, 9), 0 if j["split"] == "val_seen" else 1, int(j.get("episode", 0)))
    keys = sorted(state["eval_jobs"].keys(), key=prio)
    for key in keys:
        j = state["eval_jobs"][key]
        if j.get("status") == "done":
            continue
        out = Path(j["out"])
        if (out / "DONE").exists() and (out / "complete.json").exists() and not j.get("smoke_max"):
            # verify not required here; mark done
            j.update({"status": "done", "pid": None, "done_at": j.get("done_at") or pc.now_bjt()})
            comp = pc.read_json(out / "complete.json", {}) or {}
            j["metrics"] = {k: comp.get("metrics", {}).get(k) for k in ("avg_reward", "sr", "success_avg_single_step_latency_ms", "swse", "sle")}
            rec(f"EVAL_DONE {key} rows={comp.get('n_rows')} audit_pass={comp.get('audit_pass')} avg_reward={comp.get('metrics',{}).get('avg_reward')}")
            save_state(state)
            continue
        if j.get("status") == "checkpoint_missing":
            continue
        own_evals = pc.own_eval_processes()
        if j.get("pid") and pc.pid_alive(j["pid"], "pe_eval_worker.py"):
            continue
        if j.get("pid") and not pc.pid_alive(j["pid"], "pe_eval_worker.py"):
            rec(f"EVAL_EXIT_UNDONE {key} pid={j['pid']} attempts={j.get('attempts')} -> retry/resume from journal if valid")
            j["pid"] = None
        if len(own_evals) >= MAX_EVAL:
            break
        attempts = int(j.get("attempts", 0))
        if attempts >= 12:
            j.update({"status": "blocked_error", "last_error": "max attempts"}); save_state(state); continue
        tc, ec, _ = gpu_counts_own()
        own_counts = {g: tc.get(g, 0) + ec.get(g, 0) for g in set(list(tc) + list(ec))}
        pref = pc.task_by_id(j["task_key"]).get("preferred_gpu")
        g, why = choose_gpu(snap, own_pending, own_counts, preferred=pref, need_mib=EST_TRAIN)
        if g is None:
            j["waiting_reason"] = "insufficient safe GPU memory for eval"
            continue
        cmd = [pc.PY, "-I", pc.ROOT / "scripts/pe_eval_worker.py", "--split", j["split"], "--task", j["task_key"],
               "--episode", str(j["episode"]), "--checkpoint", j["checkpoint"],
               "--checkpoint-sha256", j["checkpoint_sha256"], "--out", j["out"], "--device", "cuda",
               "--seed", "42", "--gpu-idx", str(g)]
        logp = pc.LOGS / f"eval_{j['split']}_{j['task_key']}_ep{j['episode']}.log"
        pid = spawn(cmd, logp, g, threads=2)
        j.update({"status": "running", "pid": pid, "gpu": g, "attempts": attempts + 1,
                  "last_launch_at": pc.now_bjt(), "waiting_reason": None})
        own_pending[g] = own_pending.get(g, 0.0) + EST_TRAIN
        rec(f"LAUNCH_EVAL {key} pid={pid} gpu={g} ckpt_ep={j['episode']} ({why})")
        own_eval_count += 1
        save_state(state)
        if own_eval_count >= MAX_EVAL:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=45)
    args = ap.parse_args()
    pc.ensure_dirs()
    lf = open(LOCK_P, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ANOTHER PE OPS HOLDS LOCK", flush=True); return 3
    PID_P.write_text(str(os.getpid()) + "\n")
    log(f"PE OPS START pid={os.getpid()} experiment={pc.EXP} tasks={pc.TASK_ID_ORDER}")
    state = load_state()
    state["ops_started_at"] = pc.now_bjt(); state["ops_pid"] = os.getpid()
    if not state.get("status") or state.get("status") in ("completed",):
        state["status"] = "training" if not any(v.get("status") == "done" for v in state["tasks"].values()) else "mixed"
    save_state(state)
    while True:
        try:
            if (pc.OPS / "STOP_OPS").exists():
                log("STOP_OPS detected; ops exiting (training processes not killed)"); break
            adopt_processes(state)
            own_trains = pc.own_training_processes()
            own_evals = pc.own_eval_processes()
            # update done training statuses
            for tid in pc.TASK_ID_ORDER:
                t = pc.task_by_id(tid); rd = Path(t["run_dir"]); d = state["tasks"][tid]
                if d.get("status") == "running" and (rd / "DONE").exists() and pc.count_lines(rd / "history.jsonl") == 6000:
                    d.update({"status": "done", "pid": None, "done_at": d.get("done_at") or pc.now_bjt()})
                    rec(f"DONE_TRAIN {tid} {t['task_name']} verified rows=6000")
                if d.get("status") == "smoke_running" and d.get("smoke_pid") and not pc.pid_alive(d["smoke_pid"], "pe_train.py"):
                    ok, info = verify_smoke(tid, pc.SERVER_ROOT / "smoke" / tid)
                    if ok:
                        d.update({"smoke_status": "passed", "status": "waiting_gpu", "smoke_pid": None})
                    else:
                        d.update({"smoke_status": "failed", "last_error": info, "smoke_pid": None, "status": "smoke_retry"})
                        rec(f"SMOKE_FAIL {tid}: {info}")
            maybe_decide_and_c1(state)
            snap = pc.gpu_snapshot()
            state["gpu_snapshot"] = {"time": snap.get("time"), "error": snap.get("error"),
                                     "gpus": snap.get("gpus"), "apps": snap.get("apps")}
            state["free_mib"] = pc.free_mib_map(snap)
            own_pending = {}
            # launch trainings priority order
            for tid in pc.TASK_ID_ORDER:
                if len(pc.own_training_processes()) >= MAX_TRAIN:
                    break
                launch_smoke_or_formal(tid, state, snap, own_pending)
                save_state(state)
            # launch eval jobs
            launch_eval_jobs(state, snap, own_pending, len(pc.own_eval_processes()))
            # phase/status summary
            td = [state["tasks"][tid].get("status") for tid in pc.TASK_ID_ORDER]
            trains_done = all(x == "done" for x in td)
            active_eval = [j for j in state["eval_jobs"].values() if j.get("status") in ("queued", "running")]
            if trains_done and not active_eval:
                # decisions may still be running for LR5; check
                need_dec = any(not state["lr5_decisions"].get(tid, {}).get("done") for tid in ("ppo_lr5_decay", "ppo_lr5_fixed"))
                need_c1 = any(not state["c1"].get(tid, {}).get("done") for tid in pc.TASK_ID_ORDER
                              if (state["tasks"][tid].get("status") == "done" and
                                  (tid == "ppo_e" or state["lr5_decisions"].get(tid, {}).get("qualifies"))))
                need_val = any(pc.task_by_id(tid).get("must_closed_loop") or state["lr5_decisions"].get(tid, {}).get("qualifies")
                               for tid in pc.TASK_ID_ORDER) and not all(
                    state["eval_jobs"].get(f"val_seen:{tid}", {}).get("status") == "done"
                    for tid in pc.TASK_ID_ORDER if tid == "ppo_e" or state["lr5_decisions"].get(tid, {}).get("qualifies"))
                if need_dec or need_c1 or need_val:
                    state["status"] = "deciding_or_eval_transition"
                else:
                    state["status"] = "all_work_done"
                    if not (pc.OPS / "ALL_WORK_DONE.json").exists():
                        pc.write_json_atomic(pc.OPS / "ALL_WORK_DONE.json", {"time": pc.now_bjt(),
                            "tasks": {tid: state["tasks"][tid].get("status") for tid in pc.TASK_ID_ORDER},
                            "lr5_decisions": state["lr5_decisions"], "c1": state["c1"],
                            "eval_jobs": state["eval_jobs"]})
            else:
                state["status"] = "training" if not trains_done else ("evaluating" if active_eval else "waiting")
            save_state(state)
        except Exception as e:
            log(f"OPS LOOP EXCEPTION {type(e).__name__}: {e}\n{traceback.format_exc()[-1200:]}")
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
