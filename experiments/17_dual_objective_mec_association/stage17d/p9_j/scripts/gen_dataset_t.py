#!/usr/bin/env python3
"""P9-J0: Dataset-T — sampled teacher-trajectory states with five-expert labels.

Uses the materialised Stage-11 teacher memmap (1.28M states).  Only a
stratified sample is labelled; `current` visual features are produced from the
same frozen ResNet-50 encoder used by the experts (RasterStore crop + Encoder).
No 129-dim P9 state exists for teacher states, so this set evaluates Feature-M
only (state129 slot filled with zeros and flagged).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j0_common as jc                                # noqa: E402

MEM = Path("/data/citynav_mec/features/11b_data/train_seen_memmap")
OUT = jc.RUNS / "dataset_t"
HISTORY_LEN = 16
AGREE_ORDER = ("small", "medium", "tm", "large")


def make_batches(idx, z, norm):
    """Yield (start, end, expert_batch_raw) without running the encoder."""
    for lo in range(0, len(idx), 256):
        ii = idx[lo:lo + 256]
        b = len(ii)
        hist_vis = np.asarray(z["hist_vis"][ii], np.float32)
        hist_pose = np.asarray(z["hist_pose"][ii], np.float32)
        hist_act = np.eye(4, dtype=np.float32)[np.asarray(z["hist_act"][ii],
                                                          np.int64)]
        hmask = np.asarray(z["hist_mask"][ii], np.float32)
        yield lo, ii, {
            "target_emb": np.asarray(z["target_emb"][ii], np.float32),
            "history_vis": hist_vis,
            "history_pose": hist_pose,
            "history_action": hist_act,
            "history_mask": hmask,
            "belief": np.asarray(z["belief"][ii], np.float32),
            "match": np.asarray(z["match"][ii], np.float32),
            "states": np.asarray(z["states"][ii], np.float32),
            "landmarks": np.asarray(z["landmarks"][ii], np.float32),
            "maps": np.asarray(z["maps"][ii], np.int64),
            "labels": np.asarray(z["labels"][ii], np.int64),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--shift", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("S17C_THREADS", "6")))
    out = Path(args.out); (out / "parts").mkdir(parents=True, exist_ok=True)
    meta = json.loads((MEM / "meta.json").read_text())
    maps = np.asarray(np.load(MEM / "maps.npy", mmap_mode="r"))
    labels = np.asarray(np.load(MEM / "labels.npy", mmap_mode="r"))
    N = int(meta["n_states"])
    rng = np.random.default_rng(args.seed)
    # map-stratified sample by shifting a random permutation within each map
    map_ids, counts = np.unique(maps, return_counts=True)
    per = args.n // len(map_ids)
    chosen = []
    for m, c in zip(map_ids, counts):
        pool = np.where(maps == m)[0]
        take = min(per, len(pool))
        chosen.append(rng.choice(pool, size=take, replace=False))
    idx = np.sort(np.concatenate(chosen))
    idx = idx[::max(1, len(idx) // args.n)][:args.n]
    idx = np.roll(idx, -args.shift)[:args.n]
    z = {k: np.load(MEM / f"{k}.npy", mmap_mode="r")
         for k in ("hist_vis", "hist_pose", "hist_act", "hist_mask", "belief",
                   "match", "target_emb", "states", "landmarks", "maps",
                   "labels")}
    norm = jc.ev.load_norm_file(jc.NORM)
    pool = jc.lean_pool(args.device)
    from dataset_v2 import RasterStore
    rasters = RasterStore()
    # FrozenEncoder from env16 (same instance class as the experts were trained
    # with); build through the env to guarantee identical preprocessing.
    env, _ = jc.build_env(args.device, pool)
    torch.cuda.empty_cache()
    inv_maps = {v: k for k, v in meta["map_codes"].items()}
    parts = []
    total = 0
    act_counts = np.zeros(4, np.int64)
    agree_sum = np.zeros(4, np.float64)
    for lo, ii, raw in make_batches(idx, z, norm):
        b = len(ii)
        # current visual features
        imgs = []
        for k in range(b):
            name = inv_maps[int(raw["maps"][k])]
            x, y, yaw = raw["states"][k]
            imgs.append(rasters.get(name).heading_crop(float(x), float(y),
                                                       float(yaw)))
        cur = env.enc4(np.asarray(imgs))          # B,49,2048 on GPU
        base = {k: torch.as_tensor(v, device=args.device)
                for k, v in raw.items() if k not in ("maps", "labels")}
        base["current"] = cur
        acts, logits = {}, {}
        for key in jc.KEYS:
            bb = dict(base)
            if key in ("ts", "tm", "large"):
                bb["belief"] = ((bb["belief"] - torch.as_tensor(
                    norm["belief"][0], device=args.device)) /
                    torch.as_tensor(norm["belief"][1], device=args.device))
                bb["match"] = ((bb["match"] - torch.as_tensor(
                    norm["match"][0], device=args.device)) /
                    torch.as_tensor(norm["match"][1], device=args.device))
                bb["history_pose"] = ((bb["history_pose"] - torch.as_tensor(
                    norm["history_pose"][0], device=args.device)) /
                    torch.as_tensor(norm["history_pose"][1],
                                    device=args.device))
            with torch.no_grad():
                lg = pool.models[key](bb)
            logits[key] = lg.cpu().numpy().astype(np.float16)
            acts[key] = lg.argmax(-1).cpu().numpy().astype(np.int8)
        A = np.stack([acts[k] for k in jc.KEYS], axis=1)     # b,5
        L = np.stack([logits[k] for k in jc.KEYS], axis=1)   # b,5,4
        agree = np.stack([(acts[k] == acts["ts"]).astype(np.uint8)
                          for k in AGREE_ORDER], axis=1)
        dis = (np.ptp(A, axis=1) > 0).astype(np.uint8)
        # pooled current (same formula as history pool)
        maps_np = cur.cpu().numpy().reshape(b, 49, 2048)
        pooled = maps_np.mean(1)
        pooled = pooled / np.maximum(np.linalg.norm(pooled, axis=1,
                                                    keepdims=True), 1e-9)
        hmask = raw["history_mask"]
        denom = np.maximum(hmask.sum(1, keepdims=True), 1.0)
        hist_vis = (raw["history_vis"] * hmask[..., None]).sum(1) / denom
        hist_pose = (raw["history_pose"] * hmask[..., None]).sum(1) / denom
        hist_act = (raw["history_action"] * hmask[..., None]).sum(1) / denom
        part = {
            "state129": np.zeros((b, 129), np.float32),
            "cur_pool": pooled.astype(np.float16),
            "target": raw["target_emb"].astype(np.float16),
            "hist_vis": hist_vis.astype(np.float16),
            "belief": raw["belief"].astype(np.float32),
            "match": raw["match"].astype(np.float32),
            "landmarks": raw["landmarks"].reshape(b, 24).astype(np.float32),
            "uav": raw["states"].astype(np.float32),
            "hist_pose": hist_pose.astype(np.float32),
            "hist_act": hist_act.astype(np.float32),
            "actions": A, "logits": L, "agree": agree, "disagree": dis,
            "teacher_label": raw["labels"].astype(np.int8),
            "map_code": raw["maps"].astype(np.uint8),
            "state_index": ii.astype(np.int64),
        }
        p = out / "parts" / f"part_{lo:07d}.npz"
        np.savez(p, **part)
        parts.append(str(p))
        total += b
        act_counts += np.bincount(A.ravel(), minlength=4)
        agree_sum += agree.sum(0)
        if lo % 2560 == 0:
            print(f"labelled {total}/{len(idx)}", flush=True)
    summary = {"n_states": total, "n_parts": len(parts),
               "seed": args.seed, "source": str(MEM),
               "disagree_rate": float(np.mean([
                   np.load(p)["disagree"].mean() for p in parts])),
               "action_distribution": (act_counts / max(act_counts.sum(), 1)).tolist(),
               "agreement_with_ts": (agree_sum / max(total, 1)).tolist(),
               "note": "state129 is a zero placeholder (teacher memmap has no "
                       "pre-association node/energy state)"}
    (out / "meta.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
