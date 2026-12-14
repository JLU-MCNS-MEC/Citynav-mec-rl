#!/usr/bin/env python3
"""K7 final metrics, K6-B/K7 comparison and K5/K6/K7 historical table."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("/data/citynav_mec/runs/p9_k")
OUT = Path(__file__).resolve().parents[1] / "reports"
K6B = {"experiment": "K6-B", "path": ROOT / "k6" / "{algo}", "state": 159,
       "mechanism": "historical-SR weighted 0.1/0.9"}
K7 = {"A": ("固定尺度", "K7-A"), "B": ("成功终止+逐步时延", "K7-B"),
      "C": ("纯成功门控", "K7-C")}
ALGOS = ("dqn", "sac")
WINDOWS = ((100, "last100"), (500, "last500"), (1000, "last1000"))


def rows(p):
    p = Path(p)
    return ([json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            if p.exists() else [])


def metrics(rs, n):
    r = rs[-n:]
    if not r:
        return None
    sr = np.mean([x["success"] for x in r])
    d = np.mean([x["d_sum_ms"] for x in r])
    succ = [x["d_sum_ms"] for x in r if x["success"]]
    fail = [x["d_sum_ms"] for x in r if not x["success"]]
    ref = np.mean([0.1 * (1 if x["success"] else 0)
                   + 0.9 * (1 - x["d_sum_ms"] / 80000) for x in r])
    sref = np.mean([0.1 * (1 if x["success"] else 0)
                    + 0.9 * (1 - x["d_sum_ms"]
                             / (80000 * max(x.get("sr_hist_base", 0.5), 1e-6)))
                    for x in r])
    ss = np.mean([x["steps"] for x in r if x["success"]]) if succ else float("nan")
    sf = np.mean([x["steps"] for x in r if not x["success"]]) if fail else float("nan")
    return {"n": len(r), "actual": float(np.mean([x["reward"] for x in r])),
            "ref": float(ref), "sr_ref": float(sref), "sr": float(sr),
            "e2e": float(d),
            "e2e_succ": float(np.mean(succ)) if succ else float("nan"),
            "e2e_fail": float(np.mean(fail)) if fail else float("nan"),
            "regret": float(np.mean([x.get("latency_regret_mean", 0) for x in r])),
            "e2e_over_sr": float(d / sr) if sr > 0 else float("nan"),
            "steps_succ": float(ss), "steps_fail": float(sf)}


def main():
    out = []
    for algo in ALGOS:
        for n, label in WINDOWS:
            m = metrics(rows(ROOT / "k6" / f"B_{algo}" / "history.jsonl"), n)
            if m:
                out.append({"experiment": "K6-B", "algo": algo.upper(),
                            "state": 159, "mechanism": K6B["mechanism"],
                            "window": label, **m})
    for g, (mech, name) in K7.items():
        for algo in ALGOS:
            for n, label in WINDOWS:
                m = metrics(rows(ROOT / "k7" / f"{g}_{algo}" / "history.jsonl"), n)
                if m:
                    out.append({"experiment": name, "algo": algo.upper(),
                                "state": 159, "mechanism": mech,
                                "window": label, **m})
    p = OUT / "k7_final_metrics.csv"
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    comp = [r for r in out if r["experiment"] in
            ("K6-B", "K7-A", "K7-B", "K7-C")]
    p2 = OUT / "k6b_k7_comparison.csv"
    with p2.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp[0]))
        w.writeheader(); w.writerows(comp)
    print("wrote", p, p2, len(out), len(comp))

    # Historical comparison (common 1-5000 windows)
    hist = []
    for name in ("K5",):
        for algo in ALGOS:
            rs = rows(ROOT / "k5/k5" / algo / "history.jsonl")
            for n, label in WINDOWS:
                m = metrics(rs[:5000], n)
                if m:
                    hist.append({"experiment": name, "algo": algo.upper(),
                                 "state": 164, "window": label, **m})
    for name, path in (("K6-A", ROOT / "k6/A_{algo}"),
                       ("K6-B", ROOT / "k6/B_{algo}"),
                       ("K6-C", ROOT / "k6/C_{algo}")):
        for algo in ALGOS:
            rs = rows(ROOT / "k6" / f"{name[-1]}_{algo}" / "history.jsonl")
            for n, label in WINDOWS:
                m = metrics(rs, n)
                if m:
                    hist.append({"experiment": name, "algo": algo.upper(),
                                 "state": 159, "window": label, **m})
    for g, (mech, name) in K7.items():
        for algo in ALGOS:
            rs = rows(ROOT / "k7" / f"{g}_{algo}" / "history.jsonl")
            for n, label in WINDOWS:
                m = metrics(rs, n)
                if m:
                    hist.append({"experiment": name, "algo": algo.upper(),
                                 "state": 159, "window": label, **m})
    lines = ["# K5/K6/K7 历史对比（严格前 5000 Episode 窗口）", "",
             "K5=164 维/历史SR加权/0.01-0.99；K6-A=159/历史SR/0.01-0.99；"
             "K6-B=159/历史SR/0.10-0.90；K6-C=159/历史SR/0.20-0.80；"
             "K7-A/B/C=159/固定尺度/成功终止/纯成功门控，均 0.10-0.90。", "",
             "Ref=0.1S+0.9(1−D/80000)，跨机制比较以 Ref/SR/E2E 为准。", ""]
    for n, label in WINDOWS:
        lines += [f"## {label}", "",
                  "| 实验 | 算法 | State | Actual | Ref | SR Ref | SR | E2E | E2E_succ | Regret |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in hist:
            if r["window"] != label:
                continue
            lines.append(f"| {r['experiment']} | {r['algo']} | {r['state']} | "
                         f"{r['actual']:.4f} | {r['ref']:.4f} | {r['sr_ref']:.4f} | "
                         f"{r['sr']*100:.1f}% | {r['e2e']:.0f} | {r['e2e_succ']:.0f} | "
                         f"{r['regret']:.1f} |")
        lines.append("")
    (OUT / "K7_HISTORICAL_COMPARISON.md").write_text("\n".join(lines) + "\n")
    print("wrote historical")


if __name__ == "__main__":
    main()
