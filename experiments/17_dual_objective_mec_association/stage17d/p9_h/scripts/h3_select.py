#!/usr/bin/env python3
"""Select 1-2 H3 deployments from the audit and write position files."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P9H = HERE.parent
AUD = P9H / "h3_deployment/deployment_audit"
OUT = P9H / "h3_deployment/candidate_analysis"


def main():
    stats = json.loads((AUD / "deployment_audit.json").read_text())
    cand = json.loads((AUD / "candidate_deployments.json").read_text())["candidates"]
    m0 = stats["M0_current"]
    rows = []
    for name in ("M1_uniform", "M2_mixed", "M3_density"):
        s = stats[name]
        ok = (s["zero_frac"] <= 0.02
              and s["n_feasible_mean"] >= 0.8 * m0["n_feasible_mean"])
        score = ((m0["all10_frac"] - s["all10_frac"])
                 + 0.001 * (s["latency_spread_mean_ms"] or 0.0))
        rows.append((name, ok, score, s))
    rows.sort(key=lambda r: (not r[1], -r[2]))
    OUT.mkdir(parents=True, exist_ok=True)
    selected = []
    for name, ok, score, s in rows:
        if ok and len(selected) < 2:
            selected.append(name)
    if not selected:
        raise SystemExit("no candidate passed the coverage constraints")
    sel = {"M0_current": {"note": "control; reuse G1-E results"},
           "selected": selected,
           "constraints": {"zero_frac_max": 0.02,
                           "n_feasible_min_ratio_vs_M0": 0.8},
           "stats": {n: stats[n] for n in ["M0_current"] + selected}}
    (OUT / "selected.json").write_text(json.dumps(sel, indent=2) + "\n")
    for name in selected:
        (OUT / f"positions_{name}.json").write_text(
            json.dumps(cand[name], indent=1) + "\n")
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
