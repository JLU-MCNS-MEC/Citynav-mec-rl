#!/usr/bin/env python3
"""Build the K4-B1 memmap: Dataset-R + independent fixed-policy R2.

Task-level splits are inherited (Dataset-R: P9-J splits; R2: K4 500-task
split).  No DRL data is included.  Normalisation statistics are computed on
the combined training split only.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
STAGE17D = P9K.parent
P9J = STAGE17D / "p9_j"
sys.path.insert(0, str(P9J / "scripts"))
import j0_common as jc                                # noqa: E402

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
POLICIES = ["max_quality", "weighted05", "min_latency"]


def main():
    r_files = sorted((jc.DATASET).glob("shard*/*/*.npz"))
    r2_files = sorted(Path("/data/citynav_mec/runs/p9_k/k4/dataset_r2").glob(
        "shard*/*/*.npz"))
    r_split = {int(k): v for k, v in json.loads(
        (P9J / "configs/splits.json").read_text()).items()}
    r2_cfg = json.loads((P9K / "k4_predictor_enhancement/datasets/"
                         "k4_train_tasks_500.json").read_text())
    r2_split = {int(k): v for k, v in r2_cfg["splits"].items()}
    split_code = {"train": 0, "val": 1, "test": 2}
    pcode = {p: i for i, p in enumerate(POLICIES)}
    files = [("R", p) for p in r_files] + [("R2", p) for p in r2_files]
    N = 0
    maps = {}
    for src, p in files:
        with np.load(p) as d:
            n = len(d["step"])
            m = json.loads(str(d["meta_json"]))
        maps.setdefault(m["map"], len(maps))
        N += n
    out = P9K / "k4_predictor_enhancement/data_ablation/j1_mix"
    out.mkdir(parents=True, exist_ok=True)
    arrs = {}
    for name, (dtype, shape) in FIELDS.items():
        arrs[name] = np.lib.format.open_memmap(
            out / f"{name}.npy", mode="w+", dtype=dtype, shape=(N,) + shape)
    task = np.zeros(N, np.int32); mapc = np.zeros(N, np.uint8)
    polc = np.zeros(N, np.uint8); split = np.zeros(N, np.uint8)
    succ = np.zeros(N, np.uint8); stepm = np.zeros(N, np.int16)
    source = np.zeros(N, np.uint8)
    pos = 0
    for src, p in files:
        with np.load(p) as d:
            n = len(d["step"])
            m = json.loads(str(d["meta_json"]))
            t = int(m["task_index"]); mp = m["map"]
            sl = slice(pos, pos + n)
            for name in FIELDS:
                arrs[name][sl] = d[name]
            task[sl] = t
            mapc[sl] = maps[mp]
            polc[sl] = pcode[m["policy"]]
            split[sl] = split_code[(r_split if src == "R" else r2_split)[t]]
            succ[sl] = int(m["success"])
            stepm[sl] = d["step"]
            source[sl] = 0 if src == "R" else 1
        pos += n
        if pos % 20000 < n:
            print(f"merged {pos}/{N}", flush=True)
    for a in arrs.values():
        a.flush()
    np.save(out / "task.npy", task); np.save(out / "map.npy", mapc)
    np.save(out / "policy.npy", polc); np.save(out / "split.npy", split)
    np.save(out / "success.npy", succ); np.save(out / "step.npy", stepm)
    np.save(out / "source.npy", source)
    idx = {name: np.where(split == i)[0] for i, name in
           enumerate(("train", "val", "test"))}
    for name, v in idx.items():
        np.save(out / f"idx_{name}.npy", v)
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
                "source_counts": {"R": int((source == 0).sum()),
                                  "R2": int((source == 1).sum())},
                "split_counts": {k: int(len(v)) for k, v in idx.items()},
                "maps": len(maps), "map_codes": maps,
                "policies": pcode,
                "fields": {k: [str(v[0].__name__), list(v[1])]
                           for k, v in FIELDS.items()},
                "sources": [str(jc.DATASET),
                            "/data/citynav_mec/runs/p9_k/k4/dataset_r2"],
                "drl_data_used": False}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["split_counts"], indent=1))


if __name__ == "__main__":
    main()
