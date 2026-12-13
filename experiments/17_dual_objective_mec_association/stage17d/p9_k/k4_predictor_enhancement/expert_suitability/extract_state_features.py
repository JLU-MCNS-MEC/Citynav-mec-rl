#!/usr/bin/env python3
"""Extract 4786-d features + five-expert suitability labels at selected states."""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
STAGE17D = P9K.parent
sys.path.insert(0, str(STAGE17D / "p9_j/scripts"))

import j0_common as jc                                # noqa: E402
import eval_p9g_revised as ev                         # noqa: E402

SEL = Path("/data/citynav_mec/runs/p9_k/k4d/selected/selected_states.jsonl")
BR = Path("/data/citynav_mec/runs/p9_k/k4d/branches")
TASKS = P9K / "k4_predictor_enhancement/datasets/k4_train_tasks_500.json"
OUT = Path("/data/citynav_mec/runs/p9_k/k4d/features")
KEYS = ["small", "medium", "ts", "tm", "large"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--states", default=str(SEL))
    ap.add_argument("--branch-dir", default=str(BR))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    states = [json.loads(l) for l in Path(args.states).read_text().splitlines()
              if l.strip()]
    labels = {}
    for p in glob.glob(str(Path(args.branch_dir) / "shard*" / "*.json")):
        d = json.loads(Path(p).read_text())
        labels[(d["task_index"], d["ref_policy"], d["step"])] = d
    by = defaultdict(list)
    for s in states:
        key = (int(s["task_index"]), s["ref_policy"], int(s["step"]))
        if key in labels:
            by[(key[0], key[1])].append((s, labels[key]))
    groups = sorted(by)
    groups = groups[args.shard::args.num_shards]
    raw = json.loads(TASKS.read_text())
    tasks = {int(t["index"]): t for t in
             (raw["tasks"] if isinstance(raw, dict) else raw)}
    splits = {int(k): v for k, v in raw["splits"].items()}
    out = Path(args.out) / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    pool = jc.lean_pool(args.device)
    env, cfg = jc.build_env(args.device, pool)
    t0 = time.time(); n = 0
    for gi, (tid, ref) in enumerate(groups):
        todo = sorted(by[(tid, ref)], key=lambda x: x[0]["step"])
        task = tasks[tid]
        env.start(task); env.clear_cache()
        si = 0
        while not env.done and si < len(todo):
            env.clear_cache()
            st, lab = todo[si]
            if int(env.step_idx) == int(st["step"]):
                percept = env.perceive()
                s129, _ = ev.state129(env, cfg, 0.5)
                feat = jc.extract_features(env, percept, s129)
                y = np.full(5, np.nan, np.float32); m = np.zeros(5, np.uint8)
                for b in lab["branches"]:
                    for t in b["types"]:
                        if t in KEYS:
                            y[KEYS.index(t)] = 1.0 if b["success"] else 0.0
                            m[KEYS.index(t)] = 1
                path = out / f"state_{tid}_{ref}_{st['step']:03d}.npz"
                if not path.exists():
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez(tmp, **{k: np.asarray(v) for k, v in feat.items()},
                             y=y, mask=m, task_index=tid, ref_policy=ref,
                             step=lab["step"], class_=lab["class"],
                             ref_success=lab["ref_success"],
                             split=np.asarray(splits[tid]))
                    tmp.replace(path)
                    n += 1
                si += 1
            table = env.candidate_table()
            feas = [i for i, r in enumerate(table) if r["feasible"]]
            if not feas:
                env.step(None); break
            node = ev.choose_fixed(table, feas, pool, ref)
            percept = env.perceive(); env.prepare(percept); env.step(node)
        if (gi + 1) % 20 == 0:
            print(f"[{gi+1}/{len(groups)}] states={n} "
                  f"rate={n/max(time.time()-t0,1e-9):.2f}/s", flush=True)
    print(json.dumps({"groups": len(groups), "states": n,
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
