#!/usr/bin/env python3
"""Stage 17-P4 detached orchestrator.

State machine:
  WAIT_SMALL_R3 -> SMALL_R3_VAL_SEEN_EVALUATION -> FREEZE_P4_EXPERT_POOL
  -> P4_DEPLOYMENT_AUDIT -> P4_DRL_SMOKE_TEST -> P4_FIVE_ALGORITHM_TRAINING
  -> P4_EVALUATION -> P4_BASELINE_EVALUATION -> FINAL_REPORT_AND_GITHUB_PUSH

It never touches the running Small-R3 trainer; it waits for it to finish
(process + history + status, not GPU idleness), then runs the two-shard
Small Val-Seen eval, freezes the P4 pool, audits it, smoke-tests the DRL
concurrency, trains five algorithms from scratch, and evaluates them on the
2,498 Val-Seen tasks (two shards + merge).  A file lock prevents duplicates.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

P4 = Path(__file__).resolve().parent
ROOT17 = P4.parents[1]
REPO = ROOT17.parents[1]
EXP14 = REPO / "experiments/14_mec_expert_retraining"
SMALL = EXP14 / "small_r3_original_architecture"
SMALL_BEST = SMALL / "checkpoints/Small-R3/best.pt"
SMALL_HIST = SMALL / "results/Small-R3/training_history.jsonl"
SMALL_PROG = SMALL / "results/Small-R3/train_progress.json"
SMALL_STATUS = SMALL / "status.json"
SMALL_EVAL = SMALL / "evaluation/val_seen_summary.json"
MANIFEST = (REPO / "experiments/06_closed_loop_success_rate"
            "/results/seed42/manifest.json")
POOL_CFG = ROOT17 / "configs/expert_pool_p4.json"
STATE = P4 / "state.json"
EVAL_DEFERRED = P4 / "EVAL_DEFERRED.json"
LOCK = P4 / "orchestrator.lock"
LOG = P4 / "orchestrator.log"
PY = sys.executable
ENV = {**os.environ, "CITYNAV_DATA": os.environ.get(
    "CITYNAV_DATA", "/home/20261024_1/Workspace/DATA"), "PYTHONUNBUFFERED": "1",
    "S17C_THREADS": "4"}
ALGOS = ["dqn", "ddpg", "td3", "sac", "ppo"]
PAIRS = [["dqn", "ddpg"], ["td3", "sac"], ["ppo"]]
SHARDS = [P4 / "configs/val_seen_ids_a.txt", P4 / "configs/val_seen_ids_b.txt"]
BASELINES = ["random", "min_latency", "max_quality"]
CONC = {"algo": None, "phase": None, "proc": None}   # PPO-concurrent eval


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(msg):
    line = f"[{now()}] {msg}"
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def read_jsonl(p: Path):
    out = []
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except Exception:  # noqa: BLE001
        pass
    return out


def atomic_json(p: Path, obj):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, p)


def state(**kw):
    d = read_json(STATE) or {}
    d.update(kw)
    d["updated"] = now()
    atomic_json(STATE, d)
    return d


def sha256(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pgrep(pattern: str):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True,
                         text=True).stdout
    return [int(x) for x in out.split() if x.isdigit()]


def launch(cmd, logpath: Path):
    logpath.parent.mkdir(parents=True, exist_ok=True)
    fh = logpath.open("ab")
    log(f"launch: {' '.join(cmd)} -> {logpath}")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                            env=ENV, start_new_session=True)


def wait_all(procs, poll=30):
    while True:
        if not any(p.poll() is None for p in procs.values()):
            return {k: p.returncode for k, p in procs.items()}
        time.sleep(poll)


def gpu_mem():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    try:
        used, free, util = [float(x) for x in out.strip().split(",")]
        return used, free, util
    except Exception:  # noqa: BLE001
        return None, None, None


# ---------------------------------------------------------------- Small-R3
def small_alive():
    return bool(pgrep("train_small_r3.py --epochs 20"))


def small_finished():
    if small_alive():
        return False
    hist = read_jsonl(SMALL_HIST)
    if not hist:
        return False
    prog = read_json(SMALL_PROG) or {}
    status = read_json(SMALL_STATUS) or {}
    last_ep = int(hist[-1]["epoch"])
    done = (bool(prog.get("done")) or last_ep >= 19
            or status.get("stage") == "train_done")
    return done and SMALL_BEST.exists()


def small_eval_complete():
    s = read_json(SMALL_EVAL)
    return bool(s and s.get("complete")
                and int(s.get("completed_episodes", 0)) == 2498)


def ensure_shard_files():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ids = [t["episode_id"] for t in manifest["tasks"]
           if t.get("split") == "val_seen"]
    assert len(ids) == 2498 and len(set(ids)) == 2498
    half = 1249
    for p, part in zip(SHARDS, (ids[:half], ids[half:])):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(part) + "\n", encoding="utf-8")


def write_small_report():
    s = read_json(SMALL_EVAL) or {}
    hist = read_jsonl(SMALL_HIST)
    best = max(hist, key=lambda r: r["dev"]["macro_f1"]) if hist else {}
    (SMALL / "EVAL_REPORT.md").write_text(
        "# Stage 14 Small-R3 · Val-Seen Closed Loop\n\n"
        f"- Best checkpoint: `{SMALL_BEST}`\n"
        f"- SHA256: `{sha256(SMALL_BEST)}`\n"
        f"- Best epoch: {best.get('epoch')} · Train-Dev Macro-F1: "
        f"{best.get('dev', {}).get('macro_f1')}\n"
        f"- Eval: 2,498 Val-Seen (two 1,249 shards + merge)\n\n"
        f"| Metric | Small-R3 | Old Small (Stage-11) |\n"
        f"|---|---:|---:|\n"
        f"| SR | {s.get('sr')} | 0.3467 |\n"
        f"| OSR | {s.get('osr')} | 0.3519 |\n"
        f"| SPL | {s.get('spl')} | 0.3269 |\n"
        f"| NE (m) | {s.get('ne_m')} | 91.61 |\n"
        f"| Mean steps | {s.get('mean_steps')} | 63.02 |\n\n"
        "Old Small was selected on Val-Seen; Small-R3 on Train-internal Dev. "
        "The two selection protocols differ.\n", encoding="utf-8")


def run_small_eval():
    ensure_shard_files()
    shard_files = [SMALL / "eval_shards/val_seen_ids_a.txt",
                   SMALL / "eval_shards/val_seen_ids_b.txt"]
    outs = [SMALL / "evaluation_shard_a", SMALL / "evaluation_shard_b"]
    for attempt in (1, 2):
        procs = {}
        for i, (shard, out) in enumerate(zip(shard_files, outs)):
            cmd = [PY, "-I", str(SMALL / "eval_small_r3.py"),
                   "--ckpt", str(SMALL_BEST), "--manifest", str(MANIFEST),
                   "--task-file", str(shard), "--out-dir", str(out),
                   "--step-cap", "200", "--device", "cuda"]
            procs[str(i)] = launch(cmd, SMALL / f"eval_shard_{i}.log")
        rcs = wait_all(procs)
        log(f"Small eval attempt {attempt} rcs={rcs}")
        if all(v == 0 for v in rcs.values()):
            break
        if attempt == 2:
            raise RuntimeError(f"Small eval shards failed: {rcs}")
    merge = launch([PY, "-I", str(SMALL / "merge_eval_shards.py")],
                   SMALL / "merge_eval.log")
    if merge.wait() != 0:
        raise RuntimeError("Small eval merge failed")
    if not small_eval_complete():
        raise RuntimeError("Small eval incomplete after merge")
    write_small_report()
    log("Small-R3 Val-Seen eval complete")


# ---------------------------------------------------------------- pool
def pool_ready():
    cfg = read_json(POOL_CFG)
    ver = read_json(P4 / "EXPERT_POOL_VERIFY.json")
    e = (cfg or {}).get("experts", {}).get("small", {})
    return bool(cfg and cfg.get("frozen") and ver and ver.get("PASS")
                and SMALL_BEST.exists() and e.get("sha256")
                and sha256(SMALL_BEST) == e["sha256"])


def freeze_pool():
    if pool_ready():
        log("P4 pool already frozen/verified; skip rebuild")
        return
    r = launch([PY, "-I", str(P4 / "build_p4_pool.py")],
               P4 / "build_pool.log")
    rc = r.wait()
    if rc != 0 or not POOL_CFG.exists():
        raise RuntimeError(f"P4 pool freeze failed rc={rc}")
    cfg = read_json(POOL_CFG)
    state(phase="FREEZE_P4_EXPERT_POOL",
          p4_pool={"frozen": bool(cfg.get("frozen")),
                   "manifest": str(POOL_CFG),
                   "experts": {k: {"sha256": v["sha256"],
                                   "epoch": v["ckpt_epoch"],
                                   "dev_macro_f1": v["dev_macro_f1"]}
                               for k, v in cfg["experts"].items()}})
    log("P4 expert pool frozen")


def audit_pool():
    if pool_ready():
        log("P4 deployment audit already PASS; skip re-audit")
        state(phase="P4_DEPLOYMENT_AUDIT", deployment_audit="PASS")
        return
    r = launch([PY, "-I", str(P4 / "verify_p4_pool.py")],
               P4 / "verify_pool.log")
    rc = r.wait()
    res = read_json(P4 / "EXPERT_POOL_VERIFY.json") or {}
    if rc != 0 or not res.get("PASS"):
        raise RuntimeError(f"P4 deployment audit failed rc={rc}")
    state(phase="P4_DEPLOYMENT_AUDIT", deployment_audit="PASS")
    log("P4 deployment/identity audit PASS")


# ---------------------------------------------------------------- training
def train_cmd(algo, out, episodes=4000):
    return [PY, "-I", str(ROOT17 / "stage17c/train17c.py"),
            "--algorithm", algo, "--pool", "p4", "--episodes", str(episodes),
            "--seed", "42", "--out", str(out),
            "--eval-every", ("0" if episodes <= 2 else "100")]


def update_progress(algo):
    d = P4 / algo
    hist = read_jsonl(d / "history.jsonl")
    if not hist:
        return None
    dev = read_jsonl(d / "dev.jsonl")
    last = hist[-1]
    rec = {"episode": int(last["episode"]), "updated": now()}
    tail = hist[-100:]
    rec["train_sr_ma100"] = sum(1 for r in tail if r.get("success")) / len(tail)
    rec["reward_ma100"] = sum(float(r.get("reward", 0)) for r in tail) / len(tail)
    rec["d_sum_ma100"] = sum(float(r.get("d_sum_ms", 0)) for r in tail) / len(tail)
    rec["energy_ma100"] = sum(float(r.get("energy_j", 0)) for r in tail) / len(tail)
    if len(hist) >= 200:
        e0, e1 = hist[-200]["episode"], hist[-1]["episode"]
        t0, t1 = hist[-200]["elapsed_sec"], hist[-1]["elapsed_sec"]
        if e1 > e0 and t1 > t0:
            eps = (e1 - e0) / (t1 - t0)
            rec["ep_s"] = eps
            rec["eta_min"] = round(max(0, 4000 - e1) / eps / 60, 1)
    if dev:
        best = max(dev, key=lambda r: float(r.get("score", -1e9)))
        rec.update(dev_sr=dev[-1].get("sr"),
                   dev_d_sum_ms=dev[-1].get("d_sum_ms"),
                   best_dev_score=best.get("score"),
                   best_episode=best.get("episode"))
    atomic_json(d / "progress.json", rec)
    return rec


def milestone(threshold):
    path = P4 / "reports" / f"ep_{threshold}.md"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["# Stage 17-P4 · Episode %d snapshot" % threshold, "",
            f"Generated: {now()}", "",
            "| Algorithm | Episode | Train SR MA100 | Reward MA100 | "
            "CCSL MA100 (ms) | Energy MA100 (J) | Dev SR | Best Dev Score | "
            "Best Ep | ETA (min) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    any_ready = False
    for algo in ALGOS:
        rec = read_json(P4 / algo / "progress.json") or {}
        ep = rec.get("episode")
        if ep is None:
            rows.append(f"| {algo.upper()} | QUEUED | — | — | — | — | — | — | — | — |")
            continue
        any_ready = any_ready or int(ep) >= threshold
        fm = lambda v, p=4: "—" if v is None else f"{float(v):.{p}f}"  # noqa: E731
        rows.append(
            f"| {algo.upper()} | {ep} | {fm(rec.get('train_sr_ma100'))} | "
            f"{fm(rec.get('reward_ma100'))} | {fm(rec.get('d_sum_ma100'), 1)} | "
            f"{fm(rec.get('energy_ma100'), 1)} | {fm(rec.get('dev_sr'))} | "
            f"{fm(rec.get('best_dev_score'))} | {rec.get('best_episode', '—')} | "
            f"{rec.get('eta_min', '—')} |")
    if any_ready:
        details = []
        for algo in ALGOS:
            h = read_jsonl(P4 / algo / "history.jsonl")
            if not h:
                continue
            cur, prev = h[-500:], h[-1000:-500]

            def sr(rs):
                return (sum(1 for r in rs if r.get("success")) / len(rs)
                        if rs else None)

            def mean(rs, key):
                return (sum(float(r.get(key, 0)) for r in rs) / len(rs)
                        if rs else None)

            def delta(f, key=None):
                a, b = f(cur, key) if key else f(cur), \
                    (f(prev, key) if key else f(prev)) if prev else None
                return (a - b) if (a is not None and b is not None) else None
            fails = Counter(r.get("failure", "unknown") for r in cur)
            shares = {}
            for r in cur:
                for k, v in (r.get("expert_selection") or {}).items():
                    shares[k] = shares.get(k, 0) + int(v)
            tot = sum(shares.values()) or 1
            share_s = ", ".join(f"{k}:{v / tot:.2f}"
                                for k, v in sorted(shares.items()) if v)
            fmt = lambda v, p=3: "—" if v is None else f"{v:.{p}f}"  # noqa: E731
            details.append(
                f"| {algo.upper()} | {len(h)} | {fmt(delta(sr))} | "
                f"{fmt(delta(mean, 'reward'))} | {fmt(delta(mean, 'd_sum_ms'), 1)} | "
                f"{dict(fails)} | {share_s or '—'} | "
                f"{fmt((h[-1].get('elapsed_sec') or 0) / 3600, 2)} |")
        if details:
            rows += ["", "## Last-500 detail", "",
                     "| Algorithm | Total Ep | ΔSR | ΔReward | ΔCCSL (ms) | "
                     "Failures | Expert shares | Elapsed (h) |",
                     "|---|---:|---:|---:|---:|---|---|---:|"] + details
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        log(f"milestone report {path}")


def train_group(group, episodes=4000, concurrent_evals=False):
    procs = {}
    for algo in group:
        d = P4 / algo
        if (d / "TRAINING_FINISHED").exists():
            log(f"{algo}: already FINISHED, skip")
            continue
        if pgrep(f"train17c.py.*--algorithm {algo}.*--pool p4"):
            log(f"{algo}: live trainer detected; waiting (no duplicate)")
            continue
        if d.exists() and (d / "history.jsonl").exists():
            arch = P4 / "archive" / f"{algo}_{int(time.time())}"
            arch.parent.mkdir(parents=True, exist_ok=True)
            d.rename(arch)
            log(f"{algo}: archived incomplete dir -> {arch}")
        d.mkdir(parents=True, exist_ok=True)
        procs[algo] = launch(train_cmd(algo, d, episodes), d / "train.log")
    while True:
        for algo in group:
            update_progress(algo)
        for t in range(500, 4001, 500):
            milestone(t)
        if concurrent_evals:
            conc_tick()
        alive = {a: p for a, p in procs.items() if p.poll() is None}
        attached = [a for a in group
                    if a not in procs and pgrep(
                        f"train17c.py.*--algorithm {a}.*--pool p4")]
        if not alive and not attached:
            break
        time.sleep(60)
    if concurrent_evals:
        conc_finish()
    for algo in group:
        p = procs.get(algo)
        if p is not None and p.returncode not in (0, None):
            raise RuntimeError(f"{algo} training failed rc={p.returncode}")
        d = P4 / algo
        if not (d / "best.pt").exists():
            raise RuntimeError(f"{algo}: best.pt missing")
        dev = read_jsonl(d / "dev.jsonl")
        best = max(dev, key=lambda r: float(r.get("score", -1e9))) if dev else {}
        pr = update_progress(algo) or {}
        atomic_json(d / "TRAINING_FINISHED", {
            "algorithm": algo, "episode": pr.get("episode"),
            "best_dev_score": best.get("score"),
            "best_episode": best.get("episode"),
            "best_pt": str(d / "best.pt"), "last_pt": str(d / "last.pt"),
            "best_sha256": sha256(d / "best.pt"),
            "finished": now()})
        log(f"{algo}: TRAINING_FINISHED best_score={best.get('score')}")


def algo_live(algo):
    return bool(pgrep(f"train17c.py.*--algorithm {algo}.*--pool p4"))


def algo_finished(algo, episodes=4000):
    d = P4 / algo
    if (d / "TRAINING_FINISHED").exists():
        return True
    if algo_live(algo):
        return False
    hist = read_jsonl(d / "history.jsonl")
    last_ep = int(hist[-1].get("episode", 0)) if hist else 0
    return last_ep >= episodes and (d / "best.pt").exists()


def ensure_algo(algo, episodes=4000):
    """Attach to a live trainer, accept a completed dir, or launch from scratch."""
    d = P4 / algo
    if (d / "TRAINING_FINISHED").exists():
        return None
    if algo_live(algo):
        log(f"{algo}: live trainer detected; attach (no duplicate)")
        return None
    hist = read_jsonl(d / "history.jsonl")
    last_ep = int(hist[-1].get("episode", 0)) if hist else 0
    if last_ep >= episodes and (d / "best.pt").exists():
        return None
    if d.exists() and (d / "history.jsonl").exists():
        arch = P4 / "archive" / f"{algo}_{int(time.time())}"
        arch.parent.mkdir(parents=True, exist_ok=True)
        d.rename(arch)
        log(f"{algo}: archived incomplete dir -> {arch}")
    d.mkdir(parents=True, exist_ok=True)
    return launch(train_cmd(algo, d, episodes), d / "train.log")


def finalize_algo(algo):
    d = P4 / algo
    if (d / "TRAINING_FINISHED").exists():
        return
    if not (d / "best.pt").exists():
        raise RuntimeError(f"{algo}: best.pt missing")
    dev = read_jsonl(d / "dev.jsonl")
    best = max(dev, key=lambda r: float(r.get("score", -1e9))) if dev else {}
    pr = update_progress(algo) or {}
    atomic_json(d / "TRAINING_FINISHED", {
        "algorithm": algo, "episode": pr.get("episode"),
        "best_dev_score": best.get("score"),
        "best_episode": best.get("episode"),
        "best_pt": str(d / "best.pt"), "last_pt": str(d / "last.pt"),
        "best_sha256": sha256(d / "best.pt"),
        "finished": now()})
    log(f"{algo}: TRAINING_FINISHED best_score={best.get('score')}")


def train_td3_sac_ppo(episodes=4000):
    """TD3+SAC pair, then hand over TD3's GPU slot to PPO as soon as TD3
    finishes while SAC is still running (2 trainers max, ~27.4 GB peak).
    After SAC ends, PPO runs solo and evaluates finished algorithms one shard
    at a time.  If PPO dies during the SAC overlap it is retried solo."""
    for algo in ("td3", "sac"):
        ensure_algo(algo, episodes)
    ppo_started = ((P4 / "ppo" / "TRAINING_FINISHED").exists()
                   or algo_live("ppo"))
    ppo_retry = False
    while True:
        for algo in ("td3", "sac"):
            update_progress(algo)
        for t in range(500, 4001, 500):
            milestone(t)
        for algo in ("td3", "sac"):
            if not algo_live(algo) and not algo_finished(algo, episodes):
                pr = read_json(P4 / algo / "progress.json") or {}
                raise RuntimeError(
                    f"{algo} trainer exited before {episodes} episodes "
                    f"(ep={pr.get('episode')})")
        if (ppo_started and not ppo_retry and not algo_live("ppo")
                and not algo_finished("ppo", episodes)):
            log("handoff: PPO exited during SAC overlap; retry after SAC")
            ppo_retry = True
            ppo_started = False
        if not ppo_started and algo_finished("td3", episodes):
            finalize_algo("td3")
            free = gpu_free_mib()
            if free is not None and free >= 16000:
                try:
                    ensure_algo("ppo", episodes)
                    ppo_started = True
                    log(f"handoff: PPO launched while SAC still training "
                        f"(free={free:.0f} MiB)")
                except Exception as exc:  # noqa: BLE001
                    log(f"handoff: PPO launch failed ({exc}); retry after SAC")
            else:
                log(f"handoff: TD3 done, free={free} MiB < 16000; wait")
        if (algo_finished("td3", episodes)
                and algo_finished("sac", episodes)):
            finalize_algo("td3")
            finalize_algo("sac")
            break
        time.sleep(60)
    if not ppo_started or ppo_retry:
        ensure_algo("ppo", episodes)
        ppo_started = True
        log("handoff: PPO started after SAC")
    while not algo_finished("ppo", episodes):
        update_progress("ppo")
        for t in range(500, 4001, 500):
            milestone(t)
        conc_tick()
        if not algo_live("ppo") and not algo_finished("ppo", episodes):
            raise RuntimeError("ppo trainer exited before 4000 episodes")
        time.sleep(60)
    conc_finish()
    finalize_algo("ppo")


def smoke_test():
    smoke = P4 / "smoke"
    res_path = smoke / "smoke.json"
    if res_path.exists():
        r = read_json(res_path) or {}
        if r.get("pass"):
            return int(r.get("concurrency", 2))
    smoke.mkdir(parents=True, exist_ok=True)
    procs = {}
    for algo in ("dqn", "ddpg"):
        procs[algo] = launch(train_cmd(algo, smoke / algo, episodes=2),
                             smoke / f"{algo}.log")
    peak = 0.0
    while any(p.poll() is None for p in procs.values()):
        used, _, _ = gpu_mem()
        peak = max(peak, used or 0.0)
        time.sleep(3)
    rcs = {a: p.returncode for a, p in procs.items()}
    logs = "".join((smoke / f"{a}.log").read_text(errors="replace")
                   for a in procs)
    oom = ("out of memory" in logs or "CUDA error" in logs
           or "Traceback" in logs)
    ok = all(v == 0 for v in rcs.values()) and not oom
    if not ok:
        log(f"two-way smoke failed rcs={rcs} oom={oom}; trying single-way")
        p = launch(train_cmd("dqn", smoke / "dqn_single", episodes=2),
                   smoke / "dqn_single.log")
        rc = p.wait()
        txt = (smoke / "dqn_single.log").read_text(errors="replace")
        if rc != 0 or "out of memory" in txt or "Traceback" in txt:
            raise RuntimeError("P4 DRL smoke test failed even single-way")
        atomic_json(res_path, {"pass": True, "concurrency": 1,
                               "peak_gpu_mib": peak, "rcs": rcs})
        return 1
    atomic_json(res_path, {"pass": True, "concurrency": 2,
                           "peak_gpu_mib": peak, "rcs": rcs})
    log(f"P4 DRL smoke PASS concurrency=2 peak={peak:.0f} MiB")
    return 2


# ---------------------------------------------------------------- eval
def eval_algorithm(algo):
    final = P4 / "evaluation" / algo
    if (final / "summary.json").exists():
        return
    for attempt in (1, 2):
        procs = {}
        for i, shard in enumerate(SHARDS):
            out = P4 / f"evaluation/{algo}_shard_{'ab'[i]}"
            cmd = [PY, "-I", str(P4 / "evaluate_p4_val_seen.py"),
                   "--ckpt", str(P4 / algo / "best.pt"),
                   "--algorithm", algo, "--pool", "p4",
                   "--task-file", str(shard), "--out-dir", str(out),
                   "--baselines", "", "--device", "cuda"]
            procs[str(i)] = launch(cmd, P4 / f"eval_{algo}_{'ab'[i]}.log")
        rcs = wait_all(procs)
        log(f"{algo} eval attempt {attempt} rcs={rcs}")
        if all(v == 0 for v in rcs.values()):
            break
        if attempt == 2:
            raise RuntimeError(f"{algo} Val-Seen shards failed: {rcs}")
    m = launch([PY, "-I", str(P4 / "merge_p4_eval.py"),
                "--shard-a", str(P4 / f"evaluation/{algo}_shard_a"),
                "--shard-b", str(P4 / f"evaluation/{algo}_shard_b"),
                "--out-dir", str(final), "--method", algo],
               P4 / f"merge_{algo}.log")
    if m.wait() != 0:
        raise RuntimeError(f"{algo} eval merge failed")
    write_eval_report(algo)


def write_eval_report(algo):
    final = P4 / "evaluation" / algo
    s = read_json(final / "summary.json") or {}
    if int(s.get("n", 0)) != 2498:
        raise RuntimeError(f"{algo} eval incomplete n={s.get('n')}")
    (final / "FINAL_EVAL_REPORT.md").write_text(
        f"# P4 {algo.upper()} Val-Seen\n\n"
        f"- SR {s.get('sr')} · OSR {s.get('osr')} · SPL {s.get('spl')} · "
        f"NE {s.get('ne_m')} m\n- d_sum {s.get('d_sum_ms')} ms · energy "
        f"{s.get('energy_j')} J · steps {s.get('mean_steps')}\n"
        f"- stop_rate {s.get('stop_rate')} · stop_precision {s.get('stop_precision')}\n"
        f"- taxonomy {json.dumps(s.get('failure_taxonomy'))}\n"
        f"- expert shares {json.dumps(s.get('model_selection_share'))}\n",
        encoding="utf-8")
    log(f"{algo} Val-Seen eval complete SR={s.get('sr')}")


def _shard_cmd(algo, i):
    return [PY, "-I", str(P4 / "evaluate_p4_val_seen.py"),
            "--ckpt", str(P4 / algo / "best.pt"), "--algorithm", algo,
            "--pool", "p4", "--task-file", str(SHARDS[i]),
            "--out-dir", str(P4 / f"evaluation/{algo}_shard_{'ab'[i]}"),
            "--baselines", "", "--device", "cuda"]


def _merge_cmd(algo):
    return [PY, "-I", str(P4 / "merge_p4_eval.py"),
            "--shard-a", str(P4 / f"evaluation/{algo}_shard_a"),
            "--shard-b", str(P4 / f"evaluation/{algo}_shard_b"),
            "--out-dir", str(P4 / "evaluation" / algo), "--method", algo]


def conc_tick():
    """One eval shard at a time while PPO trains (PPO ~13.7 GB + eval ~9.5 GB)."""
    if EVAL_DEFERRED.exists():
        return
    p = CONC.get("proc")
    if p is not None:
        if p.poll() is None:
            return
        rc, phase, algo = p.returncode, CONC["phase"], CONC["algo"]
        log(f"concurrent eval {algo} {phase} rc={rc}")
        if phase == "shard_a" and rc == 0:
            CONC.update(phase="shard_b",
                        proc=launch(_shard_cmd(algo, 1),
                                    P4 / f"eval_{algo}_shard_b.log"))
            return
        if phase == "shard_b" and rc == 0:
            CONC.update(phase="merge",
                        proc=launch(_merge_cmd(algo),
                                    P4 / f"merge_{algo}.log"))
            return
        CONC.update(algo=None, phase=None, proc=None)
        return
    pending = [a for a in ALGOS
               if (P4 / a / "TRAINING_FINISHED").exists()
               and not (P4 / "evaluation" / a / "summary.json").exists()]
    if not pending:
        return
    free = gpu_free_mib()
    if free is None or free < 9000:
        log(f"concurrent eval: free={free} MiB < 9000; wait")
        return
    algo = pending[0]
    log(f"concurrent eval: start {algo} shard_a (free={free} MiB)")
    CONC.update(algo=algo, phase="shard_a",
                proc=launch(_shard_cmd(algo, 0),
                            P4 / f"eval_{algo}_shard_a.log"))


def conc_finish():
    """Complete the in-flight algorithm before the final eval loop."""
    while CONC.get("proc") is not None:
        p = CONC["proc"]
        if p.poll() is None:
            time.sleep(10)
            continue
        rc, phase, algo = p.returncode, CONC["phase"], CONC["algo"]
        log(f"concurrent eval finish {algo} {phase} rc={rc}")
        if phase == "shard_a" and rc == 0:
            CONC.update(phase="shard_b",
                        proc=launch(_shard_cmd(algo, 1),
                                    P4 / f"eval_{algo}_shard_b.log"))
            continue
        if phase == "shard_b" and rc == 0:
            CONC.update(phase="merge",
                        proc=launch(_merge_cmd(algo),
                                    P4 / f"merge_{algo}.log"))
            continue
        CONC.update(algo=None, phase=None, proc=None)


def eval_all_parallel(max_shards=2):
    """After all training: run up to two eval shards concurrently, possibly
    from different algorithms (each shard ~9.5 GB; 2 x 9.5 GB fits, 4 does not).
    Merges run alongside as they become ready."""
    if EVAL_DEFERRED.exists():
        log("eval_all_parallel: EVAL_DEFERRED marker present; skip")
        return
    shard_procs = {}   # (algo, shard_idx) -> Popen
    merge_procs = {}   # algo -> Popen
    done = {}          # algo -> set(shard_idx)
    merged = set()
    while True:
        for key, p in list(shard_procs.items()):
            if p.poll() is not None:
                algo, i = key
                rc = p.returncode
                del shard_procs[key]
                log(f"parallel eval {algo} shard {'ab'[i]} rc={rc}")
                if rc != 0:
                    raise RuntimeError(f"{algo} shard {'ab'[i]} rc={rc}")
                done.setdefault(algo, set()).add(i)
        for algo, p in list(merge_procs.items()):
            if p.poll() is not None:
                rc = p.returncode
                del merge_procs[algo]
                log(f"parallel eval {algo} merge rc={rc}")
                if rc != 0:
                    raise RuntimeError(f"{algo} eval merge rc={rc}")
                write_eval_report(algo)
                merged.add(algo)
        pending = [a for a in ALGOS
                   if (P4 / a / "TRAINING_FINISHED").exists()
                   and a not in merged
                   and not (P4 / "evaluation" / a / "summary.json").exists()]
        if not pending and not shard_procs and not merge_procs:
            break
        for algo in pending:
            if algo in merge_procs or len(done.get(algo, set())) < 2:
                continue
            merge_procs[algo] = launch(_merge_cmd(algo),
                                       P4 / f"merge_{algo}.log")
        for i in (0, 1):
            for algo in pending:
                if algo in merge_procs:
                    continue
                if i in done.get(algo, ()) or (algo, i) in shard_procs:
                    continue
                if len(shard_procs) >= max_shards:
                    break
                free = gpu_free_mib()
                if free is None or free < 10000:
                    log(f"parallel eval: free={free} MiB < 10000; wait")
                    break
                shard_procs[(algo, i)] = launch(
                    _shard_cmd(algo, i),
                    P4 / f"eval_{algo}_shard_{'ab'[i]}.log")
                log(f"parallel eval: start {algo} shard {'ab'[i]} "
                    f"(free={free:.0f} MiB)")
        time.sleep(30)
    for algo in ALGOS:
        if ((P4 / algo / "TRAINING_FINISHED").exists()
                and not (P4 / "evaluation" / algo / "summary.json").exists()):
            raise RuntimeError(f"{algo} eval missing")


def gpu_free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    try:
        return float(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def eval_pending():
    """Evaluate finished algorithms only when no trainer is alive and the GPU
    has enough free memory for two 5-expert eval shards (~20 GB)."""
    if pgrep("train17c.py"):
        log("eval_pending: a trainer is alive; defer")
        return
    pending = [a for a in ALGOS
               if (P4 / a / "TRAINING_FINISHED").exists()
               and not (P4 / "evaluation" / a / "summary.json").exists()]
    if not pending:
        return
    free = gpu_free_mib()
    if free is None or free < 20000:
        log(f"eval_pending: free={free} MiB < 20000; defer {pending}")
        return
    for algo in pending:
        log(f"eval_pending: evaluating {algo} (free={gpu_free_mib()} MiB)")
        eval_algorithm(algo)


def eval_baselines():
    if all((P4 / "baselines" / n / "summary.json").exists()
           for n in BASELINES):
        return
    for attempt in (1, 2):
        procs = {}
        for i, shard in enumerate(SHARDS):
            out = P4 / f"baselines_shard_{'ab'[i]}"
            cmd = [PY, "-I", str(P4 / "evaluate_p4_val_seen.py"),
                   "--pool", "p4", "--task-file", str(shard),
                   "--out-dir", str(out), "--device", "cuda",
                   "--baselines", ",".join(BASELINES)]
            procs[str(i)] = launch(cmd, P4 / f"baselines_{'ab'[i]}.log")
        rcs = wait_all(procs)
        log(f"baselines attempt {attempt} rcs={rcs}")
        if all(v == 0 for v in rcs.values()):
            break
        if attempt == 2:
            raise RuntimeError(f"P4 baselines failed: {rcs}")
    for name in BASELINES:
        m = launch([PY, "-I", str(P4 / "merge_p4_eval.py"),
                    "--shard-a", str(P4 / f"baselines_shard_a/{name}"),
                    "--shard-b", str(P4 / f"baselines_shard_b/{name}"),
                    "--out-dir", str(P4 / f"baselines/{name}"),
                    "--method", name],
                   P4 / f"merge_baseline_{name}.log")
        if m.wait() != 0:
            raise RuntimeError(f"baseline {name} merge failed")
    log("P4 baselines complete")


def plots_and_final():
    mq = read_json(P4 / "baselines/max_quality/summary.json") or {}
    extra = []
    if mq.get("sr") is not None:
        extra += ["--ref-sr", str(mq["sr"]),
                  "--ref-label", "Max-Quality (P4 Val-Seen)"]
    if mq.get("d_sum_ms") is not None:
        extra += ["--ref-ccsl", str(mq["d_sum_ms"])]
    subprocess.run([PY, "-I", str(ROOT17 / "stage17d/plot_ma100.py"),
                    "--root", str(P4), "--out", str(P4 / "figures"), *extra],
                   capture_output=True, text=True)
    lines = ["# Stage 17-P4 · Final Report", "",
             f"Generated: {now()}", "",
             "Updated expert pool: Small-R3 + Large-R4 (Medium/TS/TM-R3 "
             "unchanged). Reward/env/algorithm parameters are identical to P3.",
             "",
             "## P4 Val-Seen (2,498 tasks)", "",
             "| Method | SR | OSR | SPL | NE (m) | CCSL (ms) | Energy (J) | Steps |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in BASELINES + ALGOS:
        s = read_json(P4 / ("baselines/" + name if name in BASELINES
                            else "evaluation/" + name) / "summary.json")
        if not s:
            continue
        fm = lambda v: "—" if v is None else (f"{v:.4f}" if isinstance(v, float)
                                              else str(v))  # noqa: E731
        lines.append(f"| {name} | {fm(s.get('sr'))} | {fm(s.get('osr'))} | "
                     f"{fm(s.get('spl'))} | {fm(s.get('ne_m'))} | "
                     f"{fm(s.get('d_sum_ms'))} | {fm(s.get('energy_j'))} | "
                     f"{fm(s.get('mean_steps'))} |")
    lines += ["", "## P3 comparability", "",
              "P3 trained on V1 and is incomplete (only DQN/DDPG partial; no "
              "TD3/SAC/PPO, no Val-Seen baseline). P3 and P4 are not directly "
              "comparable; the P4 change is the frozen expert pool, not a DRL "
              "algorithm change.", ""]
    (P4 / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    log("FINAL_REPORT.md written")


def git_sync():
    try:
        (P4 / ".gitignore").write_text(
            "**/*.pt\n**/episodes/\n**/journal*.jsonl\n**/replay*\n"
            "**/smoke/\n**/archive/\n**/baselines_shard_*/\n"
            "**/evaluation/*_shard_*/\n", encoding="utf-8")
        subprocess.run(["git", "add", "experiments/17_dual_objective_"
                        "mec_association/stage17d/p4",
                        "experiments/17_dual_objective_mec_association/"
                        "src/pool17.py",
                        "experiments/17_dual_objective_mec_association/"
                        "stage17c",
                        "experiments/14_mec_expert_retraining/"
                        "small_r3_original_architecture/EVAL_REPORT.md"],
                       cwd=REPO, capture_output=True, text=True)
        subprocess.run(["git", "commit", "-m",
                        "Stage 17-P4: expert pool, orchestration, training/eval"],
                       cwd=REPO, capture_output=True, text=True)
        r = subprocess.run(["git", "push"], cwd=REPO, capture_output=True,
                           text=True, timeout=120)
        log(f"git push rc={r.returncode} {r.stderr.strip()[:200]}")
    except Exception as exc:  # noqa: BLE001
        log(f"git sync skipped: {exc}")


def main():
    P4.mkdir(parents=True, exist_ok=True)
    lock = LOCK.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another P4 orchestrator is running", file=sys.stderr)
        return 1
    lock.write(str(os.getpid()))
    lock.flush()
    log(f"orchestrator start pid={os.getpid()}")
    state(phase="WAIT_SMALL_R3", orchestrator_pid=os.getpid())
    while True:
        if small_finished():
            break
        hist = read_jsonl(SMALL_HIST)
        state(phase="WAIT_SMALL_R3",
              small_r3={"status": "RUNNING" if small_alive() else "WAITING",
                        "last_epoch": int(hist[-1]["epoch"]) if hist else None})
        time.sleep(60)
    state(phase="SMALL_R3_TRAINING_COMPLETE",
          small_r3={"status": "FINISHED",
                    "best_pt": str(SMALL_BEST),
                    "best_sha": sha256(SMALL_BEST)})
    log("Small-R3 training FINISHED")
    try:
        if not small_eval_complete():
            state(phase="SMALL_R3_VAL_SEEN_EVALUATION")
            run_small_eval()
        state(phase="SMALL_R3_VAL_SEEN_EVALUATION", small_eval="FINISHED")
        freeze_pool()
        audit_pool()
        conc = smoke_test()
        state(phase="P4_FIVE_ALGORITHM_TRAINING", concurrency=conc)
        state(phase="P4_FIVE_ALGORITHM_TRAINING", group=["dqn", "ddpg"])
        train_group(["dqn", "ddpg"])
        state(phase="P4_FIVE_ALGORITHM_TRAINING", group=["td3", "sac", "ppo"])
        # PPO takes TD3's slot as soon as TD3 finishes; after SAC ends PPO
        # runs solo and evaluates finished algorithms one shard at a time.
        train_td3_sac_ppo()
        if EVAL_DEFERRED.exists():
            state(phase="PPO_TRAINING_FINISHED_EVAL_DEFERRED",
                  training="FINISHED", eval="DEFERRED")
            log("EVAL_DEFERRED marker present; stop after PPO training "
                "(no closed-loop evaluation)")
            return 0
        state(phase="P4_EVALUATION", training="FINISHED")
        eval_all_parallel()
        state(phase="P4_BASELINE_EVALUATION")
        eval_baselines()
        plots_and_final()
        git_sync()
        state(phase="FINISHED")
        log("orchestrator FINISHED")
    except Exception as exc:  # noqa: BLE001
        log(f"FAILED_NEEDS_ATTENTION: {exc}")
        state(phase="FAILED_NEEDS_ATTENTION", error=str(exc))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
