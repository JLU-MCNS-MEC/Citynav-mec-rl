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
GROUPS = {"G1-A": P9 / "configs/g1_A.json", "G1-B": P9 / "configs/g1_B.json"}
SMOKE_EPISODES = 20
FORMAL_EPISODES = 4000
GPU_MIN_FREE_MIB = 9000
EXPECTED_PROC_MIB = 10000
_ACTIVE = {}
_LAUNCH_LOCK = __import__("threading").Lock()


def reserve_gpu(gpu, timeout=6 * 3600):
    """Atomically reserve ~EXPECTED_PROC_MIB on a GPU before launching."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        with _LAUNCH_LOCK:
            free = gpu_free_mib(gpu)
            need = GPU_MIN_FREE_MIB + EXPECTED_PROC_MIB * _ACTIVE.get(gpu, 0)
            if free >= need:
                _ACTIVE[gpu] = _ACTIVE.get(gpu, 0) + 1
                return True
        log(f"GPU{gpu} free={free}MiB need={need}MiB (active={_ACTIVE.get(gpu,0)}); waiting")
        time.sleep(30)
    return False


def release_gpu(gpu):
    with _LAUNCH_LOCK:
        _ACTIVE[gpu] = max(0, _ACTIVE.get(gpu, 0) - 1)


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
           "--d-upper-ms", str(group_cfg["d_upper_ms"]),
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
    done_marker = out / "DONE.json"
    if done_marker.exists():
        log(f"{name} already DONE; skip")
        return True

    # ---- smoke (20 episodes, same GPU) ---------------------------------
    smoke = out / "smoke"
    smoke_done = smoke / "SMOKE_DONE.json"
    if not smoke_done.exists():
        if not reserve_gpu(gpu):
            lane_log(f"{name}: GPU{gpu} never freed for smoke")
            return False
        cmd = train_cmd(gcfg, algo, gpu, smoke, SMOKE_EPISODES)
        p, fh = launch(cmd, smoke, f"{name} smoke")
        rc = wait_proc(p)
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
        if not reserve_gpu(gpu):
            lane_log(f"{name}: GPU{gpu} never freed for formal")
            return False
        cmd = train_cmd(gcfg, algo, gpu, out, FORMAL_EPISODES, resume)
        p, fh = launch(cmd, out, f"{name} formal attempt {attempt} resume={bool(resume)}")
        rc = wait_proc(p)
        fh.close()
        release_gpu(gpu)
        n = history_lines(out / "history.jsonl")
        if rc == 0 and n >= FORMAL_EPISODES:
            done_marker.write_text(json.dumps(
                {"episode": n, "rc": rc, "time": time.strftime("%F %T")}))
            log(f"{name}: formal DONE rc={rc} history={n}")
            return True
        lane_log(f"{name}: formal exit rc={rc} history={n} (attempt {attempt})")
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
    log(f"[GPU{gpu}] lane finished")


def _lane_run_wrapper(name, gpu, status_path):
    def lane_log(msg):
        log(f"[GPU{gpu}] {msg}")
    ok = do_run(name, gpu, lane_log)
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
    args = ap.parse_args()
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
