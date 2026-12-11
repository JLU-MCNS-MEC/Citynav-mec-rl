#!/usr/bin/env python3
"""P9-G revised experiment queue (G1 reward-weight groups).

One lane per GPU.  Each lane runs at most two algorithms in parallel:
DQN and SAC first, then PPO starts as soon as either finishes.  Every run
gets a 20-episode smoke first (same slot, same GPU); a run only starts its
formal 4000-episode training after the smoke history is complete.

Usage:
  python -I queue_p9g_revised.py --plan configs/queue_g1.json

The plan file (written after the GPU resource check) is e.g.
  {"lanes": [{"gpu": 1, "runs": ["G1-A/dqn", "G1-A/sac", "G1-A/ppo"]},
             {"gpu": 0, "runs": ["G1-B/dqn", "G1-B/sac", "G1-B/ppo"]}]}
Run names map to runs/<group>/<algo> directories and to the group config.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P9 = HERE.parent
REPO = P9.parents[3]
PY = "/home/zhangty/envs/citynav-mec/bin/python"
DATA_ENV = {"CITYNAV_DATA": "/data/citynav_mec/datasets/citynav_data",
            "S17C_THREADS": "4"}
TRAIN = P9 / "scripts/train_p9g_revised.py"
NORM = "/data/citynav_mec/features/normalization_statistics_stage14_retrain.json"
GROUPS = {"G1-A": P9 / "configs/g1_A.json", "G1-B": P9 / "configs/g1_B.json",
          "G1-C": P9 / "configs/g1_C.json", "G1-D": P9 / "configs/g1_D.json",
          "G1-E": P9 / "configs/g1_E.json", "G1-F": P9 / "configs/g1_F.json",
          "G2-500": P9 / "configs/g2_500.json", "G2-250": P9 / "configs/g2_250.json"}
SMOKE_EPISODES = 20
FORMAL_EPISODES = 4000
EXTEND = False
GPU_MIN_FREE_MIB = 10500
EXPECTED_PROC_MIB = 10000
# Peak per-process GPU memory observed after the 5 experts are loaded:
# dqn ~13.7 GiB (G2 measurement), td3 ~12.4 GiB, ppo ~13.7 GiB; the old
# 9.7 GiB DQN reading was taken mid-load just before an OOM.
NEED_MIB = {"dqn": 14000, "sac": 14000, "ppo": 14500, "td3": 14000, "ddpg": 14000}
_ACTIVE = {}
_PENDING = {}
_REQUEUE = {}
_LAUNCH_LOCK = __import__("threading").Lock()
# Optional global cap on concurrently running G2 trainers (including
# orphans started by an earlier queue).  0 disables the cap.
MAX_TOTAL = 0
CAP_FILE = P9 / "runs/g2_max_total.txt"  # optional dynamic cap override
_LOCAL_PIDS = set()
_GATE = __import__("threading").Lock()


def current_cap():
    try:
        return int(CAP_FILE.read_text().strip())
    except Exception:
        return MAX_TOTAL


def count_g2_trainers():
    """Number of live train_p9g_revised processes for G2 runs (ours + orphans)."""
    n = len(_LOCAL_PIDS)
    try:
        out = subprocess.check_output(["pgrep", "-af", "train_p9g_revised.py"],
                                      text=True)
    except Exception:
        return n
    for line in out.splitlines():
        try:
            pid = int(line.split()[0])
        except (ValueError, IndexError):
            continue
        if pid in _LOCAL_PIDS:
            continue
        if "/runs/G2-" in line:
            n += 1
    return n


def launch_with_cap(cmd, out, tag):
    """Wait for a global slot, then launch so the check+launch is atomic."""
    while True:
        cap = current_cap()
        with _GATE:
            if cap <= 0 or count_g2_trainers() < cap:
                p, fh = launch(cmd, out, tag)
                _LOCAL_PIDS.add(p.pid)
                return p, fh
        if cap > 0:
            log(f"{tag}: global cap {cap} reached "
                f"({count_g2_trainers()} running); waiting")
        time.sleep(30)


def reserve_gpu(gpu, need_mib=GPU_MIN_FREE_MIB, timeout=6 * 3600):
    """Atomically reserve need_mib on a GPU before launching.

    Processes take ~1-2 min to load experts, during which nvidia-smi still
    reports the memory as free.  _PENDING tracks those in-flight reservations
    for 240 s so two launches cannot overcommit the same free block.
    """
    t0 = time.time()
    while time.time() - t0 < timeout:
        with _LAUNCH_LOCK:
            now = time.time()
            lst = [(t, m) for (t, m) in _PENDING.get(gpu, []) if now - t < 240]
            _PENDING[gpu] = lst
            pending = sum(m for _, m in lst)
            free = gpu_free_mib(gpu)
            if free - pending >= need_mib:
                lst.append((now, need_mib))
                return True
        log(f"GPU{gpu} free={free}MiB pending={pending}MiB need={need_mib}MiB; waiting")
        time.sleep(30)
    return False


def release_gpu(gpu):
    with _LAUNCH_LOCK:
        _ACTIVE[gpu] = max(0, _ACTIVE.get(gpu, 0) - 1)


def oom_in_log(path, tail_bytes=200000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - tail_bytes))
            return "OutOfMemoryError" in f.read().decode("utf-8", "ignore")
    except Exception:
        return False


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def gpu_free_mib(gpu):
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             "-i", str(gpu)], text=True)
        return int(out.strip())
    except Exception:
        return -1


def wait_for_gpu(gpu, need=GPU_MIN_FREE_MIB, timeout=6 * 3600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        free = gpu_free_mib(gpu)
        if free >= need:
            return True
        log(f"GPU{gpu} free={free}MiB < {need}MiB; waiting")
        time.sleep(30)
    return False


def run_name_parts(name):
    group, algo = name.split("/")
    return group, algo


def load_group_cfg(group):
    return json.loads(GROUPS[group].read_text())


def train_cmd(group_cfg, algo, gpu, out, episodes, resume=""):
    cmd = [PY, "-I", str(TRAIN), "--algorithm", algo,
           "--reward-a", str(group_cfg["reward_a"]),
           "--reward-b", str(group_cfg["reward_b"]),
           "--d-upper-ms", str(group_cfg["d_upper_ms"])]
    if group_cfg.get("reward_mode"):
        cmd += ["--reward-mode", str(group_cfg["reward_mode"])]
    for k in ("tasks_file", "orders_file"):
        if group_cfg.get(k):
            cmd += [f"--{k.replace('_', '-')}", str(P9 / group_cfg[k])]
    if group_cfg.get("schedule"):
        cmd += ["--schedule", str(group_cfg["schedule"])]
    cmd += [
           "--episodes", str(episodes), "--seed", str(group_cfg["seed"]),
           "--save-every", "100", "--pool-version", "stage14r",
           "--norm-file", NORM, "--device", f"cuda:{gpu}", "--out", str(out)]
    if algo == "sac":
        cmd += ["--sac-alpha-init", "0.01", "--sac-alpha-max", "0.02"]
    if resume:
        cmd += ["--resume", resume]
    return cmd


def validate_smoke(path: Path):
    """One service at most per step and every counted service <= 400 ms.

    Also checks D <= 200*400 = 80000 so the theoretical reward upper bound
    really holds; any violation is an environment bug to surface, never a
    reason to clip the reward.
    """
    bad = []
    if not path.exists():
        return ["missing history"]
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        steps = int(r.get("steps", 0))
        svc = int(r.get("service_count", 0))
        d = float(r.get("d_sum_ms", 0.0))
        if svc > steps:
            bad.append({"episode": r.get("episode"), "reason": "service_count>steps",
                        "service_count": svc, "steps": steps})
        if d > 400.0 * max(svc, 1) + 1e-6:
            bad.append({"episode": r.get("episode"),
                        "reason": "service latency > 400ms",
                        "d_sum_ms": d, "service_count": svc})
        if d > 80000.0 + 1e-6:
            bad.append({"episode": r.get("episode"),
                        "reason": "D > D_upper", "d_sum_ms": d})
    return bad


def history_lines(path):
    try:
        with open(path, "rb") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def launch(cmd, out, tag):
    out.mkdir(parents=True, exist_ok=True)
    logf = out / "train.log"
    fh = open(logf, "a")
    env = dict(os.environ)
    env.update(DATA_ENV)
    p = subprocess.Popen(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT,
                         env=env, start_new_session=True)
    log(f"launched {tag} pid={p.pid} -> {out}")
    return p, fh


def wait_proc(p):
    while p.poll() is None:
        time.sleep(15)
    return p.returncode


def do_run(name, gpu, lane_log):
    group, algo = run_name_parts(name)
    gcfg = load_group_cfg(group)
    out = P9 / "runs" / group / algo
    out.mkdir(parents=True, exist_ok=True)
    run_need = NEED_MIB.get(algo, GPU_MIN_FREE_MIB)
    done_marker = out / "DONE.json"
    if done_marker.exists():
        try:
            ep_done = int(json.loads(done_marker.read_text()).get("episode", 0))
        except Exception:
            ep_done = FORMAL_EPISODES
        if ep_done >= FORMAL_EPISODES:
            log(f"{name} already DONE at episode {ep_done}; skip")
            return True
        log(f"{name}: extending {ep_done} -> {FORMAL_EPISODES}")

    # ---- smoke (20 episodes, same GPU) ---------------------------------
    smoke = out / "smoke"
    smoke_done = smoke / "SMOKE_DONE.json"
    last_for_ext = out / "last.pt"
    if EXTEND and last_for_ext.exists():
        log(f"{name}: extension mode, skip smoke")
        smoke_done.write_text(json.dumps({"episodes": SMOKE_EPISODES,
                                          "skipped": "extension"}))
    if not smoke_done.exists():
        if not reserve_gpu(gpu, run_need):
            lane_log(f"{name}: GPU{gpu} never freed for smoke")
            return False
        cmd = train_cmd(gcfg, algo, gpu, smoke, SMOKE_EPISODES)
        p, fh = launch_with_cap(cmd, smoke, f"{name} smoke")
        rc = wait_proc(p)
        _LOCAL_PIDS.discard(p.pid)
        fh.close()
        release_gpu(gpu)
        n = history_lines(smoke / "history.jsonl")
        if rc != 0 or n < SMOKE_EPISODES:
            lane_log(f"{name}: smoke FAILED rc={rc} history={n}")
            (out / "FAILED.json").write_text(json.dumps(
                {"stage": "smoke", "rc": rc, "history": n,
                 "time": time.strftime("%F %T")}, indent=2))
            return False
        bad = validate_smoke(smoke / "history.jsonl")
        if bad:
            lane_log(f"{name}: smoke INVALID latency accounting: {bad[:3]}")
            (out / "SMOKE_INVALID.json").write_text(json.dumps(bad[:20], indent=2))
            return False
        smoke_done.write_text(json.dumps({"episodes": n,
                                          "time": time.strftime("%F %T")}))
        log(f"{name}: smoke OK ({n} episodes, latency accounting valid)")

    # ---- formal --------------------------------------------------------
    attempt = 0
    while attempt < 2:
        attempt += 1
        resume = ""
        last = out / "last.pt"
        start_ep = 0
        if last.exists():
            try:
                import torch
                ck = torch.load(last, map_location="cpu", weights_only=False)
                start_ep = int(ck.get("episode", 0))
                resume = str(last)
            except Exception as e:
                lane_log(f"{name}: could not read last.pt: {e}")
                start_ep = 0
        if start_ep >= FORMAL_EPISODES:
            log(f"{name}: already at episode {start_ep}; DONE")
            done_marker.write_text(json.dumps({"episode": start_ep}))
            return True
        if not reserve_gpu(gpu, run_need):
            lane_log(f"{name}: GPU{gpu} never freed for formal")
            return False
        cmd = train_cmd(gcfg, algo, gpu, out, FORMAL_EPISODES, resume)
        p, fh = launch_with_cap(cmd, out, f"{name} formal attempt {attempt} resume={bool(resume)}")
        rc = wait_proc(p)
        _LOCAL_PIDS.discard(p.pid)
        fh.close()
        release_gpu(gpu)
        n = history_lines(out / "history.jsonl")
        if rc == 0 and n >= FORMAL_EPISODES:
            done_marker.write_text(json.dumps(
                {"episode": n, "rc": rc, "time": time.strftime("%F %T")}))
            log(f"{name}: formal DONE rc={rc} history={n}")
            return True
        lane_log(f"{name}: formal exit rc={rc} history={n} (attempt {attempt})")
        if oom_in_log(out / "train.log"):
            lane_log(f"{name}: OOM on entry; requeue (GPU memory may free later)")
            return "OOM"
        (out / "FAILED.json").write_text(json.dumps(
            {"stage": "formal", "rc": rc, "history": n, "attempt": attempt,
             "time": time.strftime("%F %T")}, indent=2))
        if rc == 0:
            break
    return False


def lane_loop(gpu, runs, status_path):
    pending = list(runs)
    active = []
    while pending or active:
        while pending and len(active) < 2:
            name = pending.pop(0)
            # start each run in a child thread so two run concurrently
            import threading
            th = threading.Thread(target=_lane_run_wrapper,
                                  args=(name, gpu, str(status_path)), daemon=True)
            th.start()
            active.append((name, th))
        time.sleep(5)
        still = []
        for name, th in active:
            if th.is_alive():
                still.append((name, th))
            else:
                log(f"[GPU{gpu}] slot freed by {name}")
        active = still
        with _LAUNCH_LOCK:
            retry = _REQUEUE.pop(gpu, [])
        if retry:
            pending.extend(retry)
            log(f"[GPU{gpu}] requeued after OOM: {retry}")
            time.sleep(60)
    log(f"[GPU{gpu}] lane finished")


def _lane_run_wrapper(name, gpu, status_path):
    def lane_log(msg):
        log(f"[GPU{gpu}] {msg}")
    ok = do_run(name, gpu, lane_log)
    if ok == "OOM":
        with _LAUNCH_LOCK:
            _REQUEUE.setdefault(gpu, []).append(name)
    st = {}
    sp = Path(status_path)
    try:
        st = json.loads(sp.read_text()) if sp.exists() else {}
    except Exception:
        st = {}
    st[name] = {"ok": ok, "gpu": gpu, "time": time.strftime("%F %T")}
    sp.write_text(json.dumps(st, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--status", default=str(P9 / "runs/queue_status.json"))
    ap.add_argument("--episodes", type=int, default=0,
                    help="override formal episode target (e.g. 6000)")
    ap.add_argument("--extend", action="store_true",
                    help="continue runs whose DONE episode is below the target")
    ap.add_argument("--max-total", type=int, default=0,
                    help="global cap on concurrently running G2 trainers (0 = no cap)")
    args = ap.parse_args()
    global FORMAL_EPISODES, EXTEND, MAX_TOTAL
    if args.episodes:
        FORMAL_EPISODES = int(args.episodes)
    EXTEND = bool(args.extend)
    MAX_TOTAL = int(args.max_total)
    plan = json.loads(Path(args.plan).read_text())
    lanes = plan["lanes"]
    import threading
    threads = []
    for lane in lanes:
        th = threading.Thread(target=lane_loop,
                              args=(int(lane["gpu"]), list(lane["runs"]),
                                    args.status), daemon=True)
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    log("queue finished")


if __name__ == "__main__":
    main()
