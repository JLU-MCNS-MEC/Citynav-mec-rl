#!/usr/bin/env python3
"""P9-J2 dev screening: compare candidates against Max-Quality and select one."""
from __future__ import annotations

import json
from pathlib import Path

P9J = Path(__file__).resolve().parents[1]
DEV = Path("/data/citynav_mec/runs/p9_j/j2_dev")


def load(name):
    p = DEV / name / "summary.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    if "d_sum_ms" not in s and "net_d_sum_ms" in s:
        pass
    return s


def main():
    base = load("base_max_quality")
    w05 = load("base_weighted05")
    if base is None:
        raise SystemExit("missing base_max_quality")
    rows = []
    for d in sorted(DEV.iterdir()):
        if not d.is_dir() or d.name.startswith("base_"):
            continue
        s = load(d.name)
        if not s or s.get("completed", 0) < 50:
            continue
        sr = s.get("sr", 0.0)
        net = s.get("net_d_sum_ms") or s.get("d_sum_ms")
        rows.append({
            "name": d.name, "sr": sr, "d_sum_ms": s.get("d_sum_ms"),
            "net_d_sum_ms": net, "predictor_ms": s.get("predictor_ms_mean"),
            "regret": s.get("latency_regret_mean"),
            "swap_rate": s.get("swap_rate"), "error_swap_rate": s.get("error_swap_rate"),
            "gated_rate": s.get("gated_rate"), "completed": s.get("completed"),
            "delta_sr_pp": 100 * (sr - base["sr"]),
            "delta_net_ms": (net or 1e9) - base["d_sum_ms"],
        })
    # selection: SR within 1pp of Max-Quality, lowest net E2E
    ok = [r for r in rows if r["delta_sr_pp"] >= -1.0]
    selected = min(ok, key=lambda r: r["net_d_sum_ms"]) if ok else \
        max(rows, key=lambda r: r["sr"]) if rows else None
    out = {"base_max_quality": base, "base_weighted05": w05,
           "candidates": rows, "selected": selected}
    (P9J / "j2_closed_loop").mkdir(parents=True, exist_ok=True)
    (P9J / "j2_closed_loop/dev_selection.json").write_text(
        json.dumps(out, indent=1) + "\n")
    L = ["# P9-J2 开发集筛选（100 条预测器测试任务）", "",
         "| 候选 | SR | ΔSR vs Max-Q | 原始E2E | 预测器开销 | 净E2E | Δ净E2E | Regret | 替换率 | 错误替换率 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L.append(f"| Max-Quality | {100*base['sr']:.1f}% | 0.0 | "
             f"{base['d_sum_ms']:.0f} | - | {base['d_sum_ms']:.0f} | 0 | - | - | - |")
    if w05:
        L.append(f"| Weighted05 | {100*w05['sr']:.1f}% | "
                 f"{100*(w05['sr']-base['sr']):+.1f} | {w05['d_sum_ms']:.0f} | - | "
                 f"{w05['d_sum_ms']:.0f} | {w05['d_sum_ms']-base['d_sum_ms']:+.0f} | - | - | - |")
    for r in rows:
        L.append(f"| {r['name']} | {100*r['sr']:.1f}% | {r['delta_sr_pp']:+.1f} | "
                 f"{r['d_sum_ms']:.0f} | {r['predictor_ms']:.3f} | "
                 f"{r['net_d_sum_ms']:.0f} | {r['delta_net_ms']:+.0f} | "
                 f"{r['regret']:.2f} | {100*(r['swap_rate'] or 0):.1f}% | "
                 f"{100*(r['error_swap_rate'] or 0):.1f}% |")
    if selected:
        L += ["", f"**选中配置：`{selected['name']}`**（SR 与 Max-Quality 差 "
              f"{selected['delta_sr_pp']:+.1f}pp，净 E2E 变化 "
              f"{selected['delta_net_ms']:+.0f} ms）", ""]
    (P9J / "j2_closed_loop/dev_selection.md").write_text("\n".join(L) + "\n")
    print(json.dumps(selected, indent=1))


if __name__ == "__main__":
    main()
