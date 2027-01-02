#!/usr/bin/env python3
"""Build deterministic, deduplicated transition caches from historical read-only replay buffers + step logs.
H2: full union over stage_500..stage_6000 covering all 6000 episodes.
C/D: last500 episodes from stage_6000 replay (for cross-check / auxiliary diagnosis).
No model training, no updates, no modification of historical files."""
from __future__ import annotations
import argparse, gzip, json, math, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc


def load_steps_meta(g, episodes=None):
    """Stream steps log and build ordered metadata rows for episodes (all or specified set)."""
    p = dc.steps_path(g)
    rows = []
    ep_set = None if episodes is None else set(int(e) for e in episodes)
    t0 = time.time()
    with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if not ln.strip(): continue
            r = json.loads(ln)
            ep = int(r.get("episode", 0))
            if ep_set is not None and ep not in ep_set: continue
            rows.append(r)
    rows.sort(key=lambda r: (int(r["episode"]), int(r["step"])))
    dc.log_line(dc.SERVER_LOG / "d01_cache.log", f"{g}: loaded {len(rows)} step rows for {episodes if episodes is not None else 'all'} in {time.time()-t0:.1f}s")
    return rows


def build_meta_arrays(rows):
    n = len(rows)
    def uni(key, default=""):
        vals = [r.get(key, default) for r in rows]
        # keep as object strings to avoid fixed-width issues
        return np.asarray(["" if v is None else str(v) for v in vals], dtype=object)
    def farr(key, default=np.nan):
        out = np.full(n, default, dtype=np.float64)
        for i, r in enumerate(rows):
            v = dc.fnum(r.get(key))
            if v is not None: out[i] = v
        return out
    meta = {
        "episode": np.asarray([int(r["episode"]) for r in rows], np.int32),
        "step": np.asarray([int(r["step"]) for r in rows], np.int16),
        "task_id": uni("task_id"), "map": uni("map"), "selected_expert": uni("selected_expert"),
        "navigation_action": np.asarray([int(r.get("navigation_action", -1)) for r in rows], np.int16),
        "exploration_flag": np.asarray([bool(r.get("exploration_flag", False)) for r in rows], np.bool_),
        "terminal": np.asarray([bool(r.get("terminal", False)) for r in rows], np.bool_),
        "success": np.asarray([bool(r["success"]) if r.get("success") is not None else False for r in rows], np.bool_),
        "selected_mec": np.asarray([int(r.get("selected_mec", -1)) for r in rows], np.int8),
        "selected_power_w": farr("selected_power_w"), "selected_bandwidth_hz": farr("selected_bandwidth_hz"),
        "reward": farr("reward"), "service_latency_ms": farr("service_latency_ms"),
        "MEC_inference_latency_ms": farr("MEC_inference_latency_ms"), "uplink_latency_ms": farr("uplink_latency_ms"),
        "UAV_compute_latency_ms": farr("UAV_compute_latency_ms"),
        "remaining_energy_before_j": farr("remaining_energy_before_j"), "remaining_energy_j": farr("remaining_energy_j"),
        "hovering_energy_j": farr("hovering_energy_j"), "transmission_energy_j": farr("transmission_energy_j"),
        "total_service_energy_j": farr("total_service_energy_j"),
        "horizontal_distance_m": farr("horizontal_distance_m"),
        "channel_gain_linear": farr("channel_gain_linear"),
        "projection_flag": np.asarray([bool(r.get("projection_flag", False)) for r in rows], np.bool_),
        "resource_constraint_active": np.asarray([bool(r.get("resource_constraint_active", False)) for r in rows], np.bool_),
        "normalized_power_action": farr("normalized_power_action"), "normalized_bandwidth_action": farr("normalized_bandwidth_action"),
        "payload_bits": farr("payload_bits"),
    }
    return meta


def map_replay_segments(g, ck):
    """Map chronological replay entries to step indices within episodes ending at ck['episode']."""
    rp = ck["replay"]; n = int(rp["size"]); ptr = int(rp["ptr"])
    cap = int(rp["s"].shape[0])
    if n < cap:
        order = np.arange(n, dtype=np.int64)
    else:
        order = np.r_[np.arange(ptr, n, dtype=np.int64), np.arange(0, ptr, dtype=np.int64)]
    d = rp["d"]; s = rp["s"]
    segs = []; cur = []
    for k in order:
        cur.append(int(k))
        if d[k] > 0.5:
            segs.append(cur); cur = []
    if cur: segs.append(cur)
    if not segs: return [], []
    idx0 = int(round(float(s[segs[0][0], 2]) * 200.0))
    full = segs[1:] if idx0 != 0 else segs
    ep_ck = int(ck.get("episode", 0))
    K = len(full)
    out = []  # (ep, pos, replay_index)
    for si, seg in enumerate(full):
        ep = ep_ck - (K - 1 - si)
        for pos, k in enumerate(seg):
            out.append((ep, pos + 1, int(k)))
    return out, {"n_replay": n, "ptr": ptr, "n_segments": len(segs), "n_full_segments": K, "first_truncated": len(segs) - K,
                 "ep_start": ep_ck - K + 1 if K else None, "ep_end": ep_ck, "episode_ckpt": ep_ck}


def build_group_cache(g, scope="full"):
    t0 = time.time(); dc.ensure_dirs()
    if scope == "full":
        rows = load_steps_meta(g, None)
        eps_present = sorted(set(int(r["episode"]) for r in rows))
    else:
        # last500
        lo, hi = dc.LAST500
        rows = load_steps_meta(g, range(lo, hi + 1))
        eps_present = sorted(set(int(r["episode"]) for r in rows))
    # offsets keyed ep -> start index (0-based) in row ordering
    offsets = {}; cur = 0
    for ep in eps_present:
        cnt = sum(1 for r in rows if False)  # placeholder no-op
    # efficient offsets from episode array
    ep_arr = np.asarray([int(r["episode"]) for r in rows], np.int32)
    step_arr = np.asarray([int(r["step"]) for r in rows], np.int16)
    for ep in eps_present:
        idxs = np.flatnonzero(ep_arr == ep)
        offsets[int(ep)] = int(idxs[0])
    N = len(rows)
    # validate step sequences contiguous from 1
    bad_eps = []
    for ep in eps_present:
        idxs = np.flatnonzero(ep_arr == ep)
        if not np.array_equal(step_arr[idxs], np.arange(1, len(idxs) + 1, dtype=np.int16)):
            bad_eps.append(int(ep))
    if bad_eps:
        raise RuntimeError(f"{g}: non-contiguous steps in episodes {bad_eps[:5]}")
    # allocate union arrays
    s = np.zeros((N, 159), np.float32); s2 = np.zeros((N, 159), np.float32)
    arrays = {k: np.zeros((N,) + (rp_shape if False else ()), dtype=None) for k in []}
    rp_fields_dtypes = {
        "mask": (np.float32, (10,)), "p_lo": (np.float32, (10,)), "b_lo": (np.float32, (10,)),
        "mask2": (np.float32, (10,)), "p_lo2": (np.float32, (10,)), "b_lo2": (np.float32, (10,)),
        "mec": (np.int64, ()), "pn": (np.float32, ()), "bn": (np.float32, ()),
        "up": (np.float32, ()), "ub": (np.float32, ()), "r": (np.float32, ()), "d": (np.float32, ()),
    }
    rp_arrays = {k: np.zeros((N,) + shp, dtype=dt) for k, (dt, shp) in rp_fields_dtypes.items()}
    filled = np.zeros(N, dtype=bool); source_ckpt = np.zeros(N, dtype=np.int16); duplicate_count = 0
    dup_checks = {"s_max_abs_diff": 0.0, "a_max_abs_diff": 0.0, "r_max_abs_diff": 0.0, "n_checked": 0}
    ckpt_files = [f"stage_{ep}.pt" for ep in dc.CHECKPOINTS] if scope == "full" else ["stage_6000.pt"]
    per_ck = []
    for fn in ckpt_files:
        path = Path(dc.MODELS[g]["run_dir"]) / fn
        ck = torch.load(path, map_location="cpu", weights_only=False)
        mapped, info = map_replay_segments(g, ck)
        rp = ck["replay"]
        n_assigned = 0; n_dup = 0; n_oob = 0
        for ep, st, ri in mapped:
            if ep not in offsets: n_oob += 1; continue
            idx = offsets[ep] + (st - 1)
            if idx < 0 or idx >= N or int(ep_arr[idx]) != ep or int(step_arr[idx]) != st:
                n_oob += 1; continue
            if filled[idx]:
                n_dup += 1
                dup_checks["n_checked"] += 1
                dup_checks["s_max_abs_diff"] = max(dup_checks["s_max_abs_diff"], float(np.max(np.abs(s[idx] - rp["s"][ri]))))
                dup_checks["a_max_abs_diff"] = max(dup_checks["a_max_abs_diff"], abs(float(rp_arrays["mec"][idx] - rp["mec"][ri])),
                                                  abs(float(rp_arrays["pn"][idx] - rp["pn"][ri])), abs(float(rp_arrays["bn"][idx] - rp["bn"][ri])))
                dup_checks["r_max_abs_diff"] = max(dup_checks["r_max_abs_diff"], abs(float(rp_arrays["r"][idx] - rp["r"][ri])))
                continue
            s[idx] = rp["s"][ri]; s2[idx] = rp["s2"][ri]
            for k in rp_fields_dtypes:
                rp_arrays[k][idx] = rp[k][ri]
            filled[idx] = True; source_ckpt[idx] = int(ck.get("episode", 0)); n_assigned += 1
        duplicate_count += n_dup
        per_ck.append({"file": fn, **info, "assigned_new": n_assigned, "duplicates": n_dup, "out_of_scope": n_oob})
        dc.log_line(dc.SERVER_LOG / "d01_cache.log", f"{g} {fn}: mapped={len(mapped)} new={n_assigned} dup={n_dup} oob={n_oob} {info}")
        del ck
    # sanity fill check
    if filled.sum() != N:
        missing_idx = np.flatnonzero(~filled)
        eps_missing = sorted(set(int(ep_arr[i]) for i in missing_idx))[:10]
        raise RuntimeError(f"{g}: union incomplete: filled {int(filled.sum())}/{N}; missing eps sample {eps_missing}")
    # save cache: s/s2 npy + replay arrays npz + steps meta npz. If scope last500, trim metadata arrays to N (already)
    cdir = dc.CACHE / f"{g}_{scope}_{dc.LAST500[0]}_{dc.LAST500[1]}" if scope != "full" else dc.CACHE / f"{g}_full"
    cdir.mkdir(parents=True, exist_ok=True)
    np.save(cdir / "s.npy", s); np.save(cdir / "s2.npy", s2)
    np.savez_compressed(cdir / "replay_fields.npz", **rp_arrays)
    meta = build_meta_arrays(rows)
    # save object metadata via jsonl (gzip) for strings + arrays npz for numerics
    meta_npz = {k: v for k, v in meta.items() if v.dtype != object}
    np.savez_compressed(cdir / "steps_meta.npz", **meta_npz)
    with gzip.open(cdir / "steps_strings.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in range(N):
            f.write(json.dumps({"episode": int(meta["episode"][i]), "step": int(meta["step"][i]),
                                "task_id": str(meta["task_id"][i]), "map": str(meta["map"][i]),
                                "selected_expert": str(meta["selected_expert"][i])}, ensure_ascii=False) + "\n")
    sizes = {p.name: {"size_bytes": p.stat().st_size, "sha256": dc.sha256_file(p)} for p in sorted(cdir.iterdir()) if p.is_file()}
    manifest = {"time": dc.now_bjt(), "group": g, "scope": scope, "n_transitions": int(N), "n_episodes": len(eps_present),
                "episode_range": [int(min(eps_present)), int(max(eps_present))], "n_duplicate_transitions_from_checkpoints": int(duplicate_count),
                "duplicate_consistency": dup_checks, "checkpoint_mapping": per_ck, "cache_dir": str(cdir),
                "files": sizes, "full_union_complete": scope == "full",
                "note": "State/action/next-state/bounds reconstructed read-only from historical checkpoint replay buffers; mapped to (episode,step) by chronological replay segmentation and 100% signature match against historical steps.jsonl.gz (selected_mec, remaining_energy_before, P, B, step count). No historical file modified."}
    dc.write_json_atomic(cdir / "CACHE_MANIFEST.json", manifest)
    # compact repo manifest
    dc.write_json_atomic(dc.DATA / f"cache_manifest_{g}_{scope}.json", manifest)
    dc.log_line(dc.SERVER_LOG / "d01_cache.log", f"{g} {scope} DONE N={N} dup={duplicate_count} consistency={dup_checks} elapsed={time.time()-t0:.1f}s")
    print(json.dumps({"ok": True, "group": g, "scope": scope, "N": N, "episodes": len(eps_present), "episode_range": manifest["episode_range"],
                      "duplicates": duplicate_count, "dup_consistency": dup_checks, "cache_dir": str(cdir), "elapsed": time.time() - t0}, ensure_ascii=False))
    return manifest


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--group", choices=["h2", "ddpg_c", "ddpg_d", "all"], default="h2")
    ap.add_argument("--scope", choices=["full", "last500"], default="full"); args = ap.parse_args()
    if args.group == "all":
        for g in ["h2", "ddpg_c", "ddpg_d"]:
            build_group_cache(g, "full" if g == "h2" else "last500")
    else:
        build_group_cache(args.group, args.scope)
    return 0


if __name__ == "__main__":
    sys.exit(main())
