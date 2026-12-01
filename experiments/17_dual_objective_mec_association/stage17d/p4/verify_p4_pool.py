#!/usr/bin/env python3
"""Stage 17-P4 expert-pool identity audit.

Proves that the P4 PoolSpec loads the intended Stage-14 checkpoints, produces
the same logits as direct construction, keeps Small/Medium un-normalised,
and charges inference latency from the same FLOPs map.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT17 = HERE.parents[1]
REPO = ROOT17.parents[1]
for p in [ROOT17 / "src", ROOT17 / "stage17c",
          REPO / "experiments/16_cumulative_e2e_association/p1",
          REPO / "experiments/14_mec_expert_retraining",
          REPO / "experiments/11_teacher_geometry_ablation"
                 "/11B_transformer_m_v4/scripts"]:
    sys.path.insert(0, str(p))

from config17 import load_config                     # noqa: E402
from env16 import MODEL_ORDER, build_deployment_by_map  # noqa: E402
from env17 import NORMALIZED_MODELS                  # noqa: E402
from latency17 import d_inf_ms                      # noqa: E402
from pool17 import KEYS, load_pool, normalized_models  # noqa: E402

OUT = HERE / "EXPERT_POOL_VERIFY.json"
EXPECTED_PARAMS = {"small": 2_239_236, "medium": 166_011_908,
                   "ts": 211_181_060, "tm": 498_567_684,
                   "large": 1_034_877_444}
EXPECTED_D_INF = {"small": 0.0004473344, "medium": 1.4978528,
                  "ts": 3.9671126, "tm": 10.0025418,
                  "large": 19.9723981}


def batch(dev="cpu"):
    B = 1
    return {k: v.to(dev) for k, v in {
        "current": torch.randn(B, 49, 2048),
        "target_emb": torch.randn(B, 512),
        "history_vis": torch.randn(B, 16, 2048),
        "history_pose": torch.randn(B, 16, 3),
        "history_action": torch.randn(B, 16, 4),
        "history_mask": torch.ones(B, 16),
        "belief": torch.randn(B, 10),
        "match": torch.randn(B, 5),
        "landmarks": torch.randn(B, 8, 3),
        "states": torch.randn(B, 3)}.items()}


def main() -> int:
    dev = "cuda"
    cfg = load_config(ROOT17 / "configs/default.json")
    pool = load_pool("p4", dev)
    res = {"pool_version": pool.version, "checks": {}}

    res["checks"]["version_p4"] = pool.version == "p4"
    res["checks"]["keys"] = set(pool.models) == set(KEYS) == set(MODEL_ORDER)
    res["checks"]["flops_keys"] = set(pool.flops) == set(KEYS)
    res["checks"]["sha_keys"] = set(pool.sha256) == set(KEYS)

    # deployment: 10 nodes, 2 per expert
    dep = build_deployment_by_map()
    per = {m: sum(1 for n in next(iter(dep.values())) if n["model_type"] == m)
           for m in KEYS}
    res["deployment"] = {"maps": len(dep), "per_model": per}
    res["checks"]["deployment"] = (len(dep) > 0
                                   and all(v == 2 for v in per.values()))

    # normalization
    res["normalized"] = sorted(normalized_models(pool))
    res["checks"]["normalization"] = (
        normalized_models(pool) == NORMALIZED_MODELS == {"ts", "tm", "large"}
        and "small" not in normalized_models(pool)
        and "medium" not in normalized_models(pool))

    # FLOPs / latency map
    lat = {k: d_inf_ms(k, cfg, pool.flops) for k in KEYS}
    res["d_inf_ms"] = lat
    res["checks"]["flops_latency"] = all(
        abs(lat[k] - EXPECTED_D_INF[k]) < 1e-9 for k in KEYS)

    # direct-construction equivalence
    from models import build_model
    from model11_small import SmallMEC4
    equiv = {}
    for key in KEYS:
        ck_cfg = json.loads((ROOT17 / "configs/expert_pool_p4.json").read_text())
        e = ck_cfg["experts"][key]
        ck = REPO / e["checkpoint"]
        if e["loader"] == "stage11_small_mec4":
            direct = SmallMEC4(**e.get("kwargs", {}))
        else:
            direct = build_model(key)
        sd = torch.load(ck, map_location=dev, weights_only=False)
        direct.load_state_dict(sd["model"])
        direct.to(dev).eval()
        for prm in direct.parameters():
            prm.requires_grad_(False)
        b = batch(dev)
        with torch.no_grad():
            a = pool.models[key](b)
            r = direct(b)
        diff = float((a - r).abs().max())
        equiv[key] = {"max_abs_diff": diff, "out_shape": list(a.shape),
                      "params": sum(p.numel() for p in pool.models[key].parameters()),
                      "ckpt_epoch": sd.get("epoch")}
        del direct
        torch.cuda.empty_cache()
    res["equivalence"] = equiv
    res["checks"]["logits_identical"] = all(
        v["max_abs_diff"] == 0.0 for v in equiv.values())
    res["checks"]["shapes"] = all(v["out_shape"] == [1, 4]
                                  for v in equiv.values())
    res["checks"]["params"] = all(
        equiv[k]["params"] == EXPECTED_PARAMS[k] for k in KEYS)

    res["PASS"] = all(bool(v) for v in res["checks"].values())
    OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"PASS": res["PASS"], "checks": res["checks"],
                      "d_inf_ms": lat,
                      "equiv": {k: v["max_abs_diff"] for k, v in equiv.items()}},
                     indent=1))
    return 0 if res["PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
