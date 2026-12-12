#!/usr/bin/env python3
"""Merge Dataset-R shards into J1 memmaps with task-level splits and norms."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j0_common as jc                                # noqa: E402

POLICIES = ["max_quality", "weighted05", "min_latency"]
FIELDS = {
    "state129": (np.float32, (129,)),
    "cur_pool": (np.float16, (2048,)),
    "target": (np.float16, (512,)),
    "hist_vis": (np.float16, (2048,)),
    "belief": (np.float32, (10,)),
    "match": (np.float32, (5,)),
    "landmarks": (np.float32, (24,)),
    "uav": (np.float32, (3,)),
    "hist_pose": (np.float32, (3,)),
    "hist_act": (np.float32, (4,)),
    "actions": (np.int8, (5,)),
    "logits": (np.float16, (5, 4)),
    "agree": (np.uint8, (4,)),
    "disagree": (np.uint8, ()),
    "ref_node": (np.int8, ()),
    "ref_action": (np.int8, ()),
    "step": (np.int16, ()),
    "n_feasible": (np.int16, ()),
    "d_coll": (np.float32, (10,)),
    "feasible": (np.uint8, (10,)),
}
NORM_FIELDS = ("state129", "cur_pool", "target", "hist_vis", "belief",
               "match", "landmarks", "uav", "hist_pose", "hist_act")


def main():
    import os
    src = Path(os.environ.get("P9J_DATASET_SRC", str(jc.DATASET)))
    files = sorted(src.glob("shard*/*/*.npz"))
    splits = {int(k): v for k, v in
              json.loads((jc.P9J / "configs/splits.json").read_text()).items()}
    split_code = {"train": 0, "val": 1, "test": 2}
    policy_code = {p: i for i, p in enumerate(POLICIES)}
    maps = {}
    N = 0
    for p in files:
        with np.load(p) as d:
            n = len(d["step"])
            m = json.loads(str(d["meta_json"]))
        if m["map"] not in maps:
            maps[m["map"]] = len(maps)
        N += n
    out = Path(os.environ.get("P9J_J1_DATA", str(jc.RUNS / "j1_data")))
    out.mkdir(parents=True, exist_ok=True)
    arrs = {}
    for name, (dtype, shape) in FIELDS.items():
        arrs[name] = np.lib.format.open_memmap(
            out / f"{name}.npy", mode="w+", dtype=dtype, shape=(N,) + shape)
    task = np.zeros(N, np.int32); mapc = np.zeros(N, np.uint8)
    polc = np.zeros(N, np.uint8); split = np.zeros(N, np.uint8)
    succ = np.zeros(N, np.uint8); stepm = np.zeros(N, np.int16)
    pos = 0
    for p in files:
        with np.load(p) as d:
            n = len(d["step"])
            m = json.loads(str(d["meta_json"]))
            pol = m["policy"]; t = int(m["task_index"]); mp = m["map"]
            sl = slice(pos, pos + n)
            for name in FIELDS:
                arrs[name][sl] = d[name]
            task[sl] = t
            mapc[sl] = maps[mp]
            polc[sl] = policy_code[pol]
            split[sl] = split_code[splits[t]]
            succ[sl] = int(m["success"])
            stepm[sl] = d["step"]
        pos += n
        if pos % 10000 < n:
            print(f"merged {pos}/{N}", flush=True)
    for a in arrs.values():
        a.flush()
    np.save(out / "task.npy", task); np.save(out / "map.npy", mapc)
    np.save(out / "policy.npy", polc); np.save(out / "split.npy", split)
    np.save(out / "success.npy", succ); np.save(out / "step.npy", stepm)
    idx = {name: np.where(split == i)[0] for i, name in
           enumerate(("train", "val", "test"))}
    for name, v in idx.items():
        np.save(out / f"idx_{name}.npy", v)
    # train-set normalisation statistics
    tr = idx["train"]
    norms = {}
    for name in NORM_FIELDS:
        a = arrs[name]
        s = np.zeros(a.shape[1:], np.float64)
        ss = np.zeros(a.shape[1:], np.float64)
        cnt = 0
        for lo in range(0, len(tr), 20000):
            chunk = np.asarray(a[tr[lo:lo + 20000]], np.float64)
            s += chunk.sum(0); ss += (chunk ** 2).sum(0); cnt += len(chunk)
        mean = s / max(cnt, 1)
        var = np.maximum(ss / max(cnt, 1) - mean ** 2, 1e-8)
        norms[name] = {"mean": mean.tolist(), "std": np.sqrt(var).tolist()}
    (out / "norm_stats.json").write_text(json.dumps(norms))
    manifest = {"n_states": N, "n_files": len(files),
                "split_counts": {k: int(len(v)) for k, v in idx.items()},
                "maps": len(maps), "map_codes": maps,
                "policies": policy_code,
                "fields": {k: [str(v[0].__name__), list(v[1])]
                           for k, v in FIELDS.items()},
                "source": str(jc.DATASET)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["split_counts"], indent=1))


if __name__ == "__main__":
    main()
