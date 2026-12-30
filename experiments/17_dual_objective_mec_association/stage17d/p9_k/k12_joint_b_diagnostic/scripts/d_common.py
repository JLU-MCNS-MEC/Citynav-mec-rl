#!/usr/bin/env python3
"""Shared read-only utilities for K12-Joint-B-Diagnostic offline analysis."""
from __future__ import annotations
import csv, gzip, hashlib, json, math, os, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT.parent
REPO = ROOT.parents[4]
B_ROOT = BASE / "k12_joint_b"; A_ROOT = BASE / "k12_joint_a"
B_SCRIPTS = B_ROOT / "scripts"
if str(B_SCRIPTS) not in sys.path: sys.path.append(str(B_SCRIPTS))
CONFIG = json.loads((ROOT / "configs" / "diagnostic_config.json").read_text(encoding="utf-8"))
SERVER_OUT = Path(CONFIG["server_output_root"]); SERVER_LOG = Path(CONFIG["server_log_root"])
AUDIT = ROOT / "audit"; DATA = ROOT / "data"; PLOTS = ROOT / "plots"; SRC = PLOTS / "source"
REPORTS = ROOT / "reports"; FINAL = ROOT / "final_status"; STAGES = ROOT / "stages"; MONITOR = ROOT / "monitor"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
BJ = timezone(timedelta(hours=8))
B_RUNS = {k: Path(v) for k, v in CONFIG["k12b_runs"].items()}
A_RUNS = {k: Path(v) for k, v in CONFIG["k12a_runs"].items()}
ALGOS = ["ppo", "sac", "ddqn", "ddpg", "dqn", "td3"]
MAIN3 = ["dqn", "ddqn", "sac"]
LABEL = {"ppo": "PPO", "sac": "SAC", "ddqn": "DDQN", "ddpg": "DDPG", "dqn": "DQN", "td3": "TD3"}
COLOR = {"ppo": "#1F4E79", "sac": "#2E8B57", "ddpg": "#C2185B", "ddqn": "#6A3D9A", "dqn": "#E67E22", "td3": "#5F7A8A"}
P_SET_W = [0.05, 0.10, 0.15, 0.20]
B_SET_HZ = [2e6, 4e6, 5e6, 6e6, 8e6, 10e6]
B_SET_MHZ = [2, 4, 5, 6, 8, 10]
P_MAX_W = 0.20; B_MAX_HZ = 10e6; P_MIN_W = 0.05; B_MIN_HZ = 2e6
PAYLOAD_BITS = 4281664.0
D_UAV_MS = 7.664742570666666
EXTRA_UAV_MS = 0.00365
HOVER_POWER_W = 168.49
P_ENC_W = 15.0
EXTRA_ENERGY_J = 15.0 * 0.00365 / 1000.0
D_REF_MS = 400.0

def now_bjt(): return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")
def ensure_dirs():
    for d in [ROOT, AUDIT, DATA, PLOTS, SRC, REPORTS, FINAL, STAGES, MONITOR, ROOT/"logs", SERVER_OUT, SERVER_LOG,
              SERVER_OUT/"audit", SERVER_OUT/"data", SERVER_OUT/"plots", SERVER_OUT/"reports", SERVER_OUT/"results", SERVER_OUT/"ops", SERVER_OUT/"logs", SERVER_OUT/"figures", SERVER_LOG/"jobs"]:
        d.mkdir(parents=True, exist_ok=True)

def sha256_file(path):
    p = Path(path)
    if not p.exists(): return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def write_json(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

def write_text(path, text):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text, encoding="utf-8")

def write_csv(path, rows, fields=None):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows); fields = fields or (list(rows[0].keys()) if rows else [])
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def read_json(path, default=None):
    try: return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception: return default

def read_jsonl(path, gz=False, limit=None, tolerant=False):
    p = Path(path); out = []
    if not p.exists(): return out
    if str(p).endswith(".gz") or gz:
        try:
            f = gzip.open(p, "rt", encoding="utf-8", errors="replace")
        except Exception: return out
    else:
        f = open(p, encoding="utf-8", errors="replace")
    try:
        for ln in f:
            ln = ln.strip()
            if not ln: continue
            try: out.append(json.loads(ln))
            except Exception:
                if not tolerant: continue
            if limit and len(out) >= limit: break
    except (EOFError, OSError, gzip.BadGzipFile):
        if not tolerant: raise
    finally:
        try: f.close()
        except Exception: pass
    return out

def load_history(run_dir, algo=None):
    rows = read_jsonl(Path(run_dir) / "history.jsonl")
    rows.sort(key=lambda r: int(r.get("episode", 0)))
    return rows

def load_updates(run_dir, limit=None):
    return read_jsonl(Path(run_dir) / "updates.jsonl", limit=limit)

def load_offline_states(run_dir):
    return read_jsonl(Path(run_dir) / "offline_states.jsonl")

def iter_steps(run_dir):
    p = Path(run_dir) / "steps.jsonl.gz"
    if not p.exists(): return
    try:
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                try: yield json.loads(ln)
                except Exception: continue
    except (EOFError, OSError, gzip.BadGzipFile):
        return

def load_ckpt_index():
    """Load read-only checkpoint SHA/size index from K12-A/B final manifests; verify files exist/size."""
    rows = []
    for exp, manifest in (("K12-Joint-B", B_ROOT/"final_status"/"checkpoint_manifest.csv"), ("K12-Joint-A", A_ROOT/"final_status"/"checkpoint_manifest.csv")):
        if not manifest.exists(): continue
        for r in csv.DictReader(open(manifest, encoding="utf-8")):
            algo = r.get("algorithm") or r.get("algorithm_id") or ""
            if algo not in ALGOS: continue
            path = r.get("path") or r.get("server_path") or ""
            try: size = int(float(r.get("size_bytes", 0)))
            except Exception: size = 0
            ep = r.get("checkpoint_episode") or ""
            if not ep:
                fn = r.get("file", "")
                if fn.startswith("stage_") and fn.endswith(".pt"): ep = fn.split("_")[1].split(".")[0]
                elif fn == "last.pt": ep = "last"
            rows.append({"experiment": exp, "algorithm": algo, "file": r.get("file"), "path": path,
                         "size_bytes": size, "size_bytes_on_disk": Path(path).stat().st_size if Path(path).exists() else None,
                         "exists": Path(path).exists(), "sha256": r.get("sha256"), "episode": str(ep)})
    return rows

def cp_index_map():
    out = {}
    for r in load_ckpt_index():
        out[(r["experiment"], r["algorithm"], r["file"])] = r
    return out

def gpu_snapshot():
    import subprocess
    out = {"time": now_bjt(), "gpus": [], "apps": []}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        for ln in q.stdout.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 6:
                def f(x):
                    try: return float(x)
                    except Exception: return None
                out["gpus"].append({"index": int(p[0]), "util_pct": f(p[1]), "mem_used_mib": f(p[2]), "mem_total_mib": f(p[3]), "mem_free_mib": f(p[4]), "temp_c": f(p[5])})
        q2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        for ln in q2.stdout.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 2: out["apps"].append({"pid": int(p[0]) if p[0].isdigit() else None, "used_memory_mib": float(p[1]) if p[1] else None})
    except Exception as e:
        out["error"] = str(e)
    return out

def noise_power_w(b_hz):
    # matches comm17 NOISE_PSD_DBM_HZ + 10log10(B_Hz) + NOISE_FIGURE_DB converted from dBm to W
    from comm17 import NOISE_PSD_DBM_HZ, NOISE_FIGURE_DB, dbm_to_watt
    return float(dbm_to_watt(NOISE_PSD_DBM_HZ + 10.0 * math.log10(max(float(b_hz), 1e-30)) + NOISE_FIGURE_DB))

NOISE_REF_5MHZ = None
def _ref_noise():
    global NOISE_REF_5MHZ
    if NOISE_REF_5MHZ is None: NOISE_REF_5MHZ = noise_power_w(5e6)
    return NOISE_REF_5MHZ

def recover_state_physics(s):
    """Recover per-node channel gain g[10], inference latency inf_ms[10], distance[10] from 159-d state.
    Validated against state[77:87]*400 reference service latency (P_ref=0.1W,B_ref=5MHz) to ~4e-5 ms."""
    s = np.asarray(s, np.float64)
    Lref = s[77:87] * 400.0
    inf = np.array([s[8 + 7 * i] * 25.0 for i in range(10)], np.float64)
    dist = np.array([s[6 + 7 * i] * 500.0 for i in range(10)], np.float64)
    g = np.zeros(10, np.float64); valid = np.zeros(10, bool)
    for i in range(10):
        up = Lref[i] - D_UAV_MS - inf[i] - EXTRA_UAV_MS
        if up > 1e-9 and Lref[i] < 399.999:
            rate = PAYLOAD_BITS / (up / 1000.0)
            snr = 2.0 ** (rate / 5e6) - 1.0
            if snr > 0 and np.isfinite(snr):
                g[i] = snr * _ref_noise() / 0.1; valid[i] = True
    return g, inf, dist, valid, Lref

def latency_from_gain_inf(g, inf, p_w, b_hz):
    """Exact Stage17 service latency for scalar/broadcast arrays."""
    g = np.asarray(g, np.float64); p = np.asarray(p_w, np.float64); b = np.asarray(b_hz, np.float64)
    noise = np.array([noise_power_w(float(x)) for x in np.ravel(b)], np.float64).reshape(np.shape(b))
    snr = p * g / np.maximum(noise, 1e-18)
    rate = np.maximum(b * np.log2(1.0 + np.maximum(snr, 0.0)), 1e-15)
    up_ms = PAYLOAD_BITS / rate * 1000.0
    return D_UAV_MS + up_ms + inf + EXTRA_UAV_MS

def metrics_from_gain(g, inf, p_w, b_hz):
    g = np.asarray(g, np.float64); p = np.asarray(p_w, np.float64); b = np.asarray(b_hz, np.float64)
    noise = noise_power_w(float(b))
    snr = p * g / max(noise, 1e-18)
    rate = max(b * math.log2(1.0 + max(snr, 0.0)), 1e-15)
    d_up = PAYLOAD_BITS / rate * 1000.0
    L = D_UAV_MS + d_up + float(inf) + EXTRA_UAV_MS
    e_hover = HOVER_POWER_W * (L / 1000.0); e_enc = P_ENC_W * (D_UAV_MS / 1000.0); e_tx = float(p) * (d_up / 1000.0)
    total_e = e_hover + e_enc + e_tx + EXTRA_ENERGY_J
    return {"uplink_rate_bps": float(rate), "uplink_latency_ms": float(d_up), "service_latency_ms": float(L),
            "hovering_energy_j": float(e_hover), "transmission_energy_j": float(e_tx), "total_service_energy_j": float(total_e)}

def write_recovery(msg):
    p = ROOT / "RECOVERY_LOG.md"
    try:
        with open(p, "a", encoding="utf-8") as f: f.write(f"- {now_bjt()}: {msg}\n")
    except Exception: pass

# ---- aliases for Git push helper ----
OPS = SERVER_OUT / "ops"
write_json_atomic = write_json
