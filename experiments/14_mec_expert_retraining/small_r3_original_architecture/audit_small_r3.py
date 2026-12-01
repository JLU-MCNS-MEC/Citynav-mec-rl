#!/usr/bin/env python3
"""Read-only audit for Stage 14 Small-R3.

Verifies, with no GPU work and no file modification besides the audit JSON:
  * SmallMEC4(d_model=256, dropout=0.1) has exactly 2,239,236 parameters;
  * the Stage-13 module-level FLOP counter reproduces 4,473,344 FLOPs
    (0.004473344 GFLOPs) and the model returns 4 logits;
  * the Stage 14 episode split (seed 42, dev_frac 0.02) reproduces
    dev 370 eps / 25,089 states and train 18,151 eps / 1,254,793 states;
  * model11_small.py SHA256 matches the audited copy.
Writes architecture_audit.json next to this file.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parents[1]
SCRIPTS_11B = (REPO / "experiments/11_teacher_geometry_ablation"
               "/11B_transformer_m_v4/scripts")
SCRIPTS_13 = REPO / "experiments/13_mec_architecture_sizing/scripts"
sys.path.insert(0, str(SCRIPTS_13))
sys.path.insert(0, str(SCRIPTS_11B))

from model11_small import SmallMEC4  # noqa: E402
from analyze_model_flops import count_flops, make_batch  # noqa: E402

EXPECTED_PARAMS = 2_239_236
EXPECTED_FLOPS = 4_473_344
EXPECTED_SHA = ("f2c8b9ca63854d73bddbd61c4158922b53f2bf1107fa7dd432c0c44d9bf3633e")
FAIL = []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(name: str, got, want) -> None:
    ok = got == want
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {got!r}"
          + ("" if ok else f" (expected {want!r})"))
    if not ok:
        FAIL.append(name)


def main() -> int:
    model = SmallMEC4(d_model=256, dropout=0.1).eval()
    n_params = sum(p.numel() for p in model.parameters())
    flops, breakdown, out = count_flops(model, make_batch())

    print("SmallMEC4")
    check("params", n_params, EXPECTED_PARAMS)
    check("flops", flops, EXPECTED_FLOPS)
    check("output_shape", tuple(out.shape), (1, 4))
    check("input_dims.current", tuple(make_batch()["current"].shape),
          (1, 49, 2048))

    print("Stage 14 data split (mirrors train_expert.py:66-88)")
    data = (REPO / "experiments/11_teacher_geometry_ablation"
            "/11B_transformer_m_v4/results/data/train_seen_memmap")
    ep = {int(k): (int(v[0]), int(v[1])) for k, v in
          json.loads((data / "ep_ranges.json").read_text()).items()}
    meta = json.loads((data / "meta.json").read_text())
    ep_list = np.asarray(sorted(ep), dtype=np.int64)
    rng = np.random.default_rng(42 * 7777 + 14)
    perm = rng.permutation(ep_list)
    n_dev = max(1, int(round(len(ep_list) * 0.02)))
    dev_eps = sorted(int(x) for x in perm[:n_dev])
    dev_set = set(dev_eps)
    train_eps = [k for k in sorted(ep) if k not in dev_set]
    n_dev_states = int(sum(ep[k][1] - ep[k][0] for k in dev_eps))
    n_train_states = int(sum(ep[k][1] - ep[k][0] for k in train_eps))
    check("total_episodes", len(ep_list), 18521)
    check("total_states", int(meta["n_states"]), 1279882)
    check("dev_episodes", len(dev_eps), 370)
    check("dev_states", n_dev_states, 25089)
    check("train_episodes", len(train_eps), 18151)
    check("train_states", n_train_states, 1254793)

    model_file = SCRIPTS_11B / "model11_small.py"
    fsha = sha256(model_file)
    print("Provenance")
    check("model11_small.sha256", fsha, EXPECTED_SHA)

    result = {
        "model": "SmallMEC4",
        "source": str(model_file),
        "source_sha256": fsha,
        "d_model": 256,
        "dropout": 0.1,
        "params": n_params,
        "flops": flops,
        "flops_giga": flops / 1e9,
        "flop_counter": "stage13 analyze_model_flops.count_flops "
                        "(2x MACs on Linear/MHA)",
        "output_shape": list(out.shape),
        "flop_breakdown": breakdown,
        "data": {
            "ep_ranges": str(data / "ep_ranges.json"),
            "meta": str(data / "meta.json"),
            "total_episodes": len(ep_list),
            "total_states": int(meta["n_states"]),
            "dev_episodes": len(dev_eps),
            "dev_states": n_dev_states,
            "train_episodes": len(train_eps),
            "train_states": n_train_states,
            "split": "seed 42, dev_frac 0.02, episode-level hold-out",
        },
        "PASS": not FAIL,
        "failed_checks": FAIL,
    }
    (HERE / "architecture_audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"PASS": result["PASS"], "failed": FAIL}))
    return 0 if result["PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
