# Stage 17-P5 progress

Updated: 2026-12-01 16:56 (Asia/Shanghai)

## P5-B: state-level complementarity — analysis complete

- 256-state smoke, 1,574 Val-Seen, 5,000 and 20,000 Train-Dev states; five
  frozen P4 experts on identical inputs, with each expert's training-time
  preprocessing.
- 20k Train-Dev: accuracies 0.784–0.796 (TS best 0.796); macro-F1 0.605–0.652
  (TS best); Oracle 0.850 vs best single 0.796 (+5.42 pp).
- Unique-correct: small 0.70%, tm 0.62%, medium 0.50%, large 0.41%, ts 0.25%.
- Largest complementary pairs: small–tm 8.9%, small–large 8.2%, medium–tm 8.0%,
  small–ts 7.8%; ts–large and ts–tm are the most redundant.
- Low-complexity correct / high-complexity wrong: 3.0–4.0% of states.
- State dependence: turns are the weak class (0.20–0.34 on 20k); TS/TM lead on
  turns; Stop favors medium/small; distance and bearing effects are weak;
  history length shows an early-stage dip.
- Report: `reports/P5B_REPORT.md`; figures under `p5b/results_train_dev_20k/`.

Caveat: Oracle is offline only and single-step accuracy is not closed-loop SR.

## P5-A: reward / training-mechanism diagnosis — in progress

- Existing-record analysis done (first pass):
  - reward decomposition matches logged reward to ~4e-16; normaliser is
    `T_max * D_max = 200 * 400 = 80,000 ms`;
  - per-episode reward correlations across P4 algorithms are ~0.45–0.54,
    consistent with a shared task order/difficulty component but not
    explaining all variance;
  - P4 diagnostics: epsilon reaches 0.05, DQN `grad_q` grows strongly in the
    second half, PPO entropy/approx-KL are volatile, DDPG and PPO collapse
    toward the large expert;
  - weak classes are turns and long-horizon failures; out-of-bounds dominates.
- Latency-weight experiment:
  - A0 reused from P4 DQN episodes 1–1000 (lambda_D=0.5). Task order verified
    identical; DQN epsilon depends only on total_steps, so the first 1000
    episodes are unaffected by the 4000-episode total.
  - A1 (lambda_D=1.0) running; A2 (2.0) and A3 (4.0) queued behind it.
  - Early A1 (200 episodes): Dev SR 0.533, delay 12.66 s at ep200; not yet
    comparable to A0.
- Code/configs: `p5a/`, `p5a/results/` (preliminary until A1–A3 finish).

## Next

1. Finish A1, A2, A3 (1000 episodes each).
2. Re-run `p5a/analyze_p5a.py`; produce the final P5-A report.
3. Write the P5 synthesis answering (1) instability source and (2) whether
   expert complementarity supports a lightweight state-aware scorer.
4. Push code, configs, logs, figures, reports; keep checkpoints on the server.
