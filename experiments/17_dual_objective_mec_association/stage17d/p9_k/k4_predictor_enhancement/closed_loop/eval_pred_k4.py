#!/usr/bin/env python3
"""P9-J2: prediction-driven MEC association closed-loop evaluator.

Reference = Max-Quality (TS).  The predictor decides, before the expert
forward, which expert types are trusted; only the chosen MEC's expert runs.
An optional post-decision TS diagnostic query is used ONLY for offline
error analysis and never feeds back into the decision.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9J = HERE.parents[2] / "p9_j"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(P9J / "scripts"))

import j0_common as jc                                # noqa: E402
import j1_data as jd                                  # noqa: E402
import eval_p9g_revised as ev                         # noqa: E402
from train_predictor import ActionNet, AgreeNet       # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                      "architecture_ablation"))
import k4_models                                      # noqa: E402

AGREE_TYPES = (0, 1, 3, 4)     # small, medium, tm, large (TS = 2)
UAV_FLOPS = 1.5e12


def load_model(model_dir: Path, device: str, arch: str = "M0"):
    cfg = json.loads((model_dir / "config.json").read_text())
    ck = torch.load(model_dir / "best.pt", map_location=device,
                    weights_only=False)
    model = k4_models.build(cfg["task"], arch, cfg["d_in"], cfg["hidden"],
                            cfg.get("disagree_head", False)).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    return model, cfg


def featurize(env, percept, state129, norm, mode):
    f = jc.extract_features(env, percept, state129)
    if mode == "S":
        arrays = [("state129", f["state129"])]
    else:
        arrays = [("state129", f["state129"]), ("cur_pool", f["cur_pool"]),
                  ("target", f["target"]), ("hist_vis", f["hist_vis"]),
                  ("belief", f["belief"]), ("match", f["match"]),
                  ("landmarks", f["landmarks"]), ("uav", f["uav"]),
                  ("hist_pose", f["hist_pose"]), ("hist_act", f["hist_act"])]
    parts = []
    for name, a in arrays:
        st = norm[name]
        mean = np.asarray(st["mean"], np.float32)
        std = np.asarray(st["std"], np.float32)
        parts.append((a.astype(np.float32) - mean) / np.maximum(std, 1e-6))
    return np.concatenate(parts)[None]


def predict(model, cfg, x, device):
    with torch.no_grad():
        xb = torch.as_tensor(x, device=device)
        if cfg["task"] == "action":
            P = torch.softmax(model(xb), -1)[0].cpu().numpy()  # 5,4
            prob = np.asarray([np.sum(P[k] * P[2]) for k in AGREE_TYPES],
                              np.float32)
            dis = 1.0 - float(np.prod([np.sum(P[k] * P[2])
                                        for k in range(5)]))
            return prob, dis
        o, d = model(xb)
        prob = torch.sigmoid(o)[0].cpu().numpy()
        dis = float(torch.sigmoid(d)[0]) if d is not None else None
        return prob, dis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tau", type=float, default=0.95)
    ap.add_argument("--gate-thr", type=float, default=0.0,
                    help=">0 enables disagreement gate fallback")
    ap.add_argument("--policy", default="max_quality", choices=["max_quality"])
    ap.add_argument("--tasks-json", default="")
    ap.add_argument("--split", default="", choices=["", "train", "val", "test"])
    ap.add_argument("--arch", default="M0", choices=["M0", "M1", "M2"])
    ap.add_argument("--norm-dir", default=str(jd.DATA))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--diagnose-ts", action="store_true", default=True)
    ap.add_argument("--no-diagnose-ts", dest="diagnose_ts", action="store_false")
    args = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("S17C_THREADS", "6")))
    model, cfg = load_model(Path(args.model_dir), args.device, args.arch)
    norm = json.loads((Path(args.norm_dir) / "norm_stats.json").read_text())
    if args.tasks_json:
        raw = json.loads(Path(args.tasks_json).read_text())
        tasks = raw["tasks"] if isinstance(raw, dict) else raw
        for t in tasks:
            t.setdefault("episode_id", f"train:{t.get('index', -1)}")
        if args.split:
            splits = json.loads((jc.P9J / "configs/splits.json").read_text())
            tasks = [t for t in tasks
                     if splits[str(int(t["index"]))] == args.split]
    else:
        tasks = ev.load_tasks("", 0)
        if args.limit:
            tasks = tasks[:args.limit]
    if args.num_shards > 1:
        tasks = tasks[args.shard::args.num_shards]
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    journal = out / "journal.jsonl"
    done = set()
    rows = []
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:
                r = json.loads(line); done.add(r["episode_id"]); rows.append(r)
            except json.JSONDecodeError:
                pass
    todo = [t for t in tasks if t["episode_id"] not in done]
    pool = jc.lean_pool(args.device)
    env, cfg17 = jc.build_env(args.device, pool)
    flops_predictor = None
    t0 = time.time()
    with journal.open("a") as jf, gzip.open(out / "steps.jsonl.gz", "at") as sf:
        for ti, task in enumerate(todo):
            env.start(task); env.clear_cache()
            steps = []
            pred_ms_total = 0.0
            while not env.done:
                table = env.candidate_table()
                feas = [i for i, r in enumerate(table) if r["feasible"]]
                ref_node = ev.choose_fixed(table, feas, pool, args.policy) \
                    if feas else None
                if ref_node is None:
                    env.step(None)
                    steps.append({"step": int(env.step_idx), "n_feasible": 0})
                    break
                min_d = float(min(table[i]["latency"]["d_coll_ms"] for i in feas))
                pre_pos = (float(env.pos[0]), float(env.pos[1]))
                pre_yaw = float(env.yaw)
                percept = env.perceive()
                s129, _ = ev.state129(env, cfg17, 0.5)
                x = featurize(env, percept, s129, norm, cfg["mode"])
                prob, dis = predict(model, cfg, x, args.device)
                # predictor overhead (theoretical, UAV FLOPs)
                if flops_predictor is None:
                    flops_predictor = estimate_flops(cfg)
                pred_ms = flops_predictor / UAV_FLOPS * 1e3
                pred_ms_total += pred_ms
                trusted = {2}
                for k, t in enumerate(AGREE_TYPES):
                    if prob[k] >= args.tau:
                        trusted.add(t)
                gated = False
                if args.gate_thr > 0 and dis is not None and dis >= args.gate_thr:
                    trusted = {2}
                    gated = True
                cand = [i for i in feas if (i % 5) in trusted]
                if not cand:
                    cand = [ref_node]
                chosen = min(cand, key=lambda i: table[i]["latency"]["d_coll_ms"])
                ch_type = int(chosen) % 5
                d_ref = float(table[ref_node]["latency"]["d_coll_ms"])
                d_ch = float(table[chosen]["latency"]["d_coll_ms"])
                # post-decision TS diagnostic (never fed back)
                ref_action = None
                if args.diagnose_ts and ch_type != 2:
                    rep_ts = next(i for i in range(10) if i % 5 == 2)
                    dec = env.decide(rep_ts, percept)
                    ref_action = int(dec["nav_action"])
                env.prepare(percept)          # cache percept only
                _, _, info = env.step(chosen)
                env.clear_cache()
                steps.append({
                    "episode_id": task["episode_id"], "step": int(env.step_idx) - 1,
                    "n_feasible": len(feas), "ref_node": int(ref_node),
                    "chosen_node": int(chosen), "chosen_type": ch_type,
                    "min_d_ms": min_d,
                    "d_ref_ms": d_ref, "d_chosen_ms": d_ch,
                    "saved_ms": d_ref - d_ch,
                    "prob": [float(v) for v in prob],
                    "disagree_prob": dis, "gated": gated,
                    "trusted_types": sorted(trusted),
                    "nav_action": int(info.get("nav_action", -1)),
                    "ref_action": ref_action,
                    "error_swap": int(ref_action is not None
                                      and info.get("nav_action") != ref_action),
                    "predictor_ms": pred_ms,
                    "pre_x": pre_pos[0], "pre_y": pre_pos[1], "pre_yaw": pre_yaw,
                    "nav_action": int(info.get("nav_action", -1)),
                    "regret_ms": d_ch - min_d,
                })
            import hashlib
            traj = [f"{s['step']}|{s.get('pre_x',0):.6f}|{s.get('pre_y',0):.6f}|"
                    f"{s.get('pre_yaw',0):.6f}|{s.get('nav_action',-1)}"
                    for s in steps]
            traj_hash = hashlib.sha256(("\n".join(traj) + "\n").encode()).hexdigest()
            act_hash = hashlib.sha256((",".join(
                str(s.get("nav_action", -1)) for s in steps)).encode()).hexdigest()
            regrets = [s["regret_ms"] for s in steps if "regret_ms" in s]
            rec = {
                "episode_id": task["episode_id"], "map": task["map"],
                "index": int(task.get("index", -1)),
                "traj_hash": traj_hash, "action_seq_hash": act_hash,
                "regret_mean": float(np.mean(regrets)) if regrets else None,
                "final_pos": [float(env.pos[0]), float(env.pos[1])],
                "n_steps_logged": len(steps),
                "success": bool(env.success), "failure": env.failure,
                "steps": int(env.step_idx),
                "d_sum_ms": float(env.cumulative_coll_latency_ms),
                "mean_step_latency_ms": float(env.cumulative_coll_latency_ms)
                / max(int(env.service_attempt_count), 1),
                "energy_j": float(env.cumulative_energy_j),
                "energy_ratio": float(env.cumulative_energy_j)
                / max(env.energy_budget_j, 1e-9),
                "min_dist_m": float(env.min_dist),
                "osr": int(env.success or env.min_dist <= 20.0),
                "spl": float(env.success) * (min(
                    1.0, float(np.linalg.norm(
                        np.asarray([task["start_x"], task["start_y"]])
                        - np.asarray([task["target_x"], task["target_y"]])))
                    / max(float(env.n_forward * cfg17.forward_m), 1e-9))),
                "ne_m": float(np.linalg.norm(
                    np.asarray(env.pos) - np.asarray(
                        [task["target_x"], task["target_y"]]))),
                "n_switch": int(sum(s["chosen_node"] != s["ref_node"]
                                    for s in steps if "chosen_node" in s)),
                "swap_rate": float(np.mean([s["chosen_node"] != s["ref_node"]
                                            for s in steps
                                            if "chosen_node" in s]))
                if steps else 0.0,
                "n_error_swap": int(sum(s.get("error_swap", 0) for s in steps)),
                "n_diagnosed_swaps": int(sum(1 for s in steps
                                             if s.get("ref_action") is not None)),
                "n_gated": int(sum(s.get("gated", False) for s in steps)),
                "saved_ms": float(sum(s.get("saved_ms", 0.0) for s in steps)),
                "predictor_ms_total": float(pred_ms_total),
                "predictor_flops": flops_predictor,
                "tau": args.tau, "gate_thr": args.gate_thr,
                "model": str(args.model_dir),
                "wall_seconds": None,
            }
            jf.write(json.dumps(rec) + "\n"); jf.flush()
            for s in steps:
                sf.write(json.dumps(s) + "\n")
            sf.flush()
            rows.append(rec)
            if (ti + 1) % 10 == 0:
                print(f"[{ti+1}/{len(todo)}] {task['episode_id']} "
                      f"success={rec['success']} d={rec['d_sum_ms']:.0f} "
                      f"switch={rec['swap_rate']:.2f}", flush=True)
            if (len(rows) % 100 == 0) or (ti + 1 == len(todo)):
                write_summary(out, rows, args)
    write_summary(out, rows, args)
    print(json.dumps({"episodes": len(rows),
                      "sr": float(np.mean([r["success"] for r in rows]))
                      if rows else None}))


def estimate_flops(cfg):
    d = cfg["d_in"]; h = cfg.get("hidden", 256)
    fl = 2 * d * h + 2 * h * h
    if cfg["task"] == "action":
        fl += 5 * 2 * h * 4
    else:
        fl += 4 * 2 * h + (2 * h if cfg.get("disagree_head") else 0)
    return float(fl)


def write_summary(out, rows, args):
    succ = [r for r in rows if r["success"]]
    d = [r["d_sum_ms"] for r in rows]
    net = [r["d_sum_ms"] + r["predictor_ms_total"] for r in rows]
    n = max(len(rows), 1)
    steps = sum(r["steps"] for r in rows)
    swaps = sum(r["n_switch"] for r in rows)
    diag = sum(r["n_diagnosed_swaps"] for r in rows)
    err = sum(r["n_error_swap"] for r in rows)
    s = {
        "n": len(rows), "sr": float(np.mean([r["success"] for r in rows])) if rows else None,
        "osr": float(np.mean([r["osr"] for r in rows])) if rows else None,
        "spl": float(np.mean([r["spl"] for r in rows])) if rows else None,
        "d_sum_ms": float(np.mean(d)) if d else None,
        "d_sum_success_ms": float(np.mean([r["d_sum_ms"] for r in succ])) if succ else None,
        "d_per_success_ms": float(np.sum(d) / max(len(succ), 1)) if d else None,
        "net_d_sum_ms": float(np.mean(net)) if net else None,
        "mean_step_latency_ms": float(np.mean(
            [r["mean_step_latency_ms"] for r in rows])) if rows else None,
        "latency_regret_mean": float(np.mean(
            [r["regret_mean"] for r in rows
             if r.get("regret_mean") is not None])) if rows else None,
        "predictor_ms_mean": float(np.mean(
            [r["predictor_ms_total"] / max(r["steps"], 1) for r in rows])) if rows else None,
        "swap_rate": swaps / max(steps, 1),
        "error_swap_rate": err / max(diag, 1),
        "n_swaps": swaps, "n_diagnosed_swaps": diag, "n_error_swaps": err,
        "gated_rate": sum(r["n_gated"] for r in rows) / max(steps, 1),
        "energy_j": float(np.mean([r["energy_j"] for r in rows])) if rows else None,
        "tau": args.tau, "gate_thr": args.gate_thr,
        "completed": len(rows),
    }
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")


if __name__ == "__main__":
    main()
