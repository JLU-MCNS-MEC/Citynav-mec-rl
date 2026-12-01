# Stage 17-P5 progress

Updated: 2026-12-01 18:55 (Asia/Shanghai) — **complete**

## Status

| Part | Status |
|---|---|
| P5-A existing-record diagnosis | complete |
| P5-A A0–A3 weight sensitivity | complete (A1/A2/A3 1000 episodes) |
| P5-B expert complementarity | complete (256 / 1,574 / 5k / 20k states) |
| Final reports | `reports/P5A_REPORT.md`, `reports/P5B_REPORT.md`, `reports/P5_SYNTHESIS.md` |

## P5-A final summary

- Reward code audit: `T_max*D_max = 200*400 = 80,000 ms`; reward
  reconstruction error ≤5e-16.
- λ_D 0.5 / 1 / 2 / 4: train SR 53.9 / 55.7 / 53.3 / 52.3%; success delay
  8.53 / 8.38 / 8.52 / 8.21 s; failure delay 16.5 / 18.1 / 17.7 / 17.3 s;
  premature stop 9.5 / 9.1 / 9.3 / 9.5%.
- No failure/early-stop gaming; an 8× latency weight gives no material
  improvement.
- Dev final reference reward 0.495 / 0.550 / 0.528 / 0.538; high variance.
- P4 diagnostics: epsilon floor at ~850/4000; Q-gradient growth; PPO
  entropy/KL volatility; DDPG/PPO expert collapse.
- Sync correlation 0.45–0.54; map eta-squared 1–3%.

## P5-B final summary

- 20k Train-Dev: best single TS 0.796; Oracle 0.850 (+5.42 pp); turns
  Oracle gain +9.4/+8.6 pp; unique-correct 0.25–0.70%; low/high-complexity
  disagreement 3.0–4.0%.
- Val-Seen: best single 0.8069; Oracle 0.8545 (+4.76 pp).

## Conclusion

Instability is primarily a DRL mechanism problem; task difficulty is a
secondary shared component; the latency scale is a weak knob. Expert
complementarity is real, state-dependent and concentrated in turns, and
supports a lightweight state-aware scorer with a modest expected gain.

## Artifacts

- `p5a/configs/`, `p5a/analyze_p5a.py`, `p5a/results/`
- `p5b/expert_complementarity.py`, `p5b/results_*/`
- `reports/P5A_REPORT.md`, `reports/P5B_REPORT.md`, `reports/P5_SYNTHESIS.md`
- GitHub branch `exp/citynav-mec-fixed50m-topdown`; weights/checkpoints stay
  on the server (not pushed).
