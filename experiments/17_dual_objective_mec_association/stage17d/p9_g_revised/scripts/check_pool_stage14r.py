#!/usr/bin/env python3
"""Load the stage14r pool (SHA-checked) and report per-expert status."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P9 = HERE.parent
ROOT17 = P9.parents[1]
REPO = ROOT17.parents[1]
sys.path.insert(0, str(ROOT17 / "src"))
sys.path.insert(0, str(REPO / "experiments/14_mec_expert_retraining"))
sys.path.insert(0, str(REPO / "experiments/16_cumulative_e2e_association/p1"))
sys.path.insert(0, str(REPO / "experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/scripts"))

from pool17 import load_pool  # noqa: E402

for dev in (sys.argv[1] if len(sys.argv) > 1 else "cpu",):
    p = load_pool("stage14r", dev, verify_sha=True)
    print("pool", p.version, "device", dev)
    for k in ("small", "medium", "ts", "tm", "large"):
        m = p.models[k]
        n = sum(x.numel() for x in m.parameters())
        print(k, "params", n, "gflops", p.flops[k],
              "quality", p.quality[k], "sha_ok", bool(p.sha256.get(k)))
    print("ALL_MODELS_LOADED_OK")
