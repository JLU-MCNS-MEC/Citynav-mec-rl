#!/usr/bin/env python3
"""P9-J3: predictor compute overhead (params, FLOPs, measured latency)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j1_data as jd                                  # noqa: E402
from train_predictor import ActionNet, AgreeNet       # noqa: E402

P9J = HERE.parent
BASE = P9J / "j1_predictors"
OUT = P9J / "j3_overhead"
UAV_FLOPS = 1.5e12
MODELS = [
    ("J1A_S", "action_prediction/J1A_S"),
    ("J1A_M", "action_prediction/J1A_M"),
    ("J1B_S", "agreement_prediction/J1B_S"),
    ("J1B_M", "agreement_prediction/J1B_M"),
    ("J1BC_S", "disagreement_detection/J1BC_S"),
    ("J1BC_M", "disagreement_detection/J1BC_M"),
]


def flops_of(cfg):
    d = cfg["d_in"]; h = cfg.get("hidden", 256)
    fl = 2 * d * h + 2 * h * h
    if cfg["task"] == "action":
        fl += 5 * 2 * h * 4
    else:
        fl += 4 * 2 * h + (2 * h if cfg.get("disagree_head") else 0)
    return float(fl)


def measure(model, d_in, device, iters=2000, warmup=200):
    x = torch.randn(1, d_in, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize(device)
        ts = []
        for _ in range(iters):
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            model(x)
            t1.record()
            torch.cuda.synchronize(device)
            ts.append(t0.elapsed_time(t1))
    ts = np.asarray(ts)
    return {"mean_ms": float(ts.mean()), "p50_ms": float(np.percentile(ts, 50)),
            "p95_ms": float(np.percentile(ts, 95))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out = {}
    for name, rel in MODELS:
        d = BASE / rel
        cfg = json.loads((d / "config.json").read_text())
        ck = torch.load(d / "best.pt", map_location=device, weights_only=False)
        if cfg["task"] == "action":
            model = ActionNet(cfg["d_in"], cfg["hidden"]).to(device)
        else:
            model = AgreeNet(cfg["d_in"], cfg["hidden"],
                             cfg.get("disagree_head", False)).to(device)
        model.load_state_dict(ck["model"]); model.eval()
        params = int(sum(p.numel() for p in model.parameters()))
        fl = flops_of(cfg)
        lat = measure(model, cfg["d_in"], device)
        out[name] = {
            "mode": cfg["mode"], "task": cfg["task"],
            "params": params, "flops": fl,
            "uav_theoretical_ms": fl / UAV_FLOPS * 1e3,
            "gpu_batch1": lat,
            "model_bytes_fp32": params * 4,
        }
        print(name, out[name])
    (OUT / "overhead.json").write_text(json.dumps(out, indent=1) + "\n")
    L = ["# P9-J3 预测器计算开销", "",
         "| 模型 | 输入 | 参数量 | FLOPs | UAV 理论时延 | GPU 实测均值/P95 |",
         "|---|---:|---:|---:|---:|---|"]
    for k, v in out.items():
        L.append(f"| {k} | {v['mode']} | {v['params']/1e3:.1f}k | "
                 f"{v['flops']/1e6:.3f}M | {v['uav_theoretical_ms']*1e3:.2f} µs | "
                 f"{v['gpu_batch1']['mean_ms']:.4f} / "
                 f"{v['gpu_batch1']['p95_ms']:.4f} ms |")
    L += ["", "UAV 计算能力取系统配置 `uav_tflops=1.5e12` FLOPs/s；"
          "GPU 实测仅用于参考，不代表真实 UAV 部署时延。", ""]
    (P9J / "reports/P9_J3_OVERHEAD.md").write_text("\n".join(L) + "\n")
    print("wrote", OUT / "overhead.json")


if __name__ == "__main__":
    main()
