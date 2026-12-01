# Stage 17-P5-B: state-level complementarity of the five frozen experts

Date: 2026-12-01. Status: analysis complete.
Code: `stage17d/p5/p5b/expert_complementarity.py`.
This is an **offline** diagnostic. True action labels are not an online
association input; single-step accuracy is not a closed-loop success rate.

## 1. Setup

- Experts: the five frozen P4 experts (small = SmallMEC4; medium = Medium;
  ts = Transformer-S; tm = Transformer-M12Fix; large = Transformer-L).
- Data: the Stage 14/11B teacher-state memmap. `train_dev` uses the 370
  Stage-14 Dev-holdout episodes (disjoint from training); `val_seen` uses the
  1,574 materialised Val-Seen teacher states.
- Inputs: exactly the same state for all five experts. small/medium receive
  raw inputs; ts/tm/large receive the Stage-14 Train-only normalisation
  (`normalization_statistics.json`) used at their training time. BF16
  autocast, argmax over the four actions.
- Samples: 256-state smoke, 1,574 Val-Seen, 5,000 and 20,000 Train-Dev states
  (random, seed 42).

## 2. Single-step accuracy

### 20,000 Train-Dev states

| Expert | Accuracy | Macro-F1 | Stop | Forward | TurnLeft | TurnRight |
|---|---:|---:|---:|---:|---:|---:|
| small | 0.7839 | 0.6113 | 0.868 | 0.952 | 0.236 | 0.261 |
| medium | 0.7892 | 0.6054 | 0.921 | 0.967 | 0.202 | 0.239 |
| ts | **0.7960** | **0.6516** | 0.905 | 0.947 | 0.310 | 0.317 |
| tm | 0.7921 | 0.6413 | 0.875 | 0.939 | 0.308 | 0.339 |
| large | 0.7933 | 0.6312 | 0.796 | 0.946 | 0.294 | 0.331 |

### 1,574 Val-Seen states

| Expert | Accuracy | Macro-F1 | Stop | Forward | TurnLeft | TurnRight |
|---|---:|---:|---:|---:|---:|---:|
| small | 0.7859 | 0.7143 | 0.882 | 0.933 | 0.442 | 0.459 |
| medium | 0.7961 | 0.7175 | 0.912 | 0.951 | 0.428 | 0.433 |
| ts | **0.8069** | **0.7451** | 0.920 | 0.928 | 0.505 | 0.498 |
| tm | 0.7884 | 0.7268 | 0.873 | 0.918 | 0.486 | 0.502 |
| large | 0.7649 | 0.7052 | 0.785 | 0.921 | 0.486 | 0.485 |

Overall accuracy is dominated by Stop/Forward. **Turns are the weak class**
(20k train-dev: 0.20–0.34). TS/TM are strongest on turns; small/medium are
competitive on Stop and sometimes better than large.

## 3. Complementarity

### Oracle and unique correctness (20,000 states)

| Metric | Value |
|---|---:|
| Best single expert (TS) | 0.7960 |
| Oracle (at least one correct) | **0.8502** |
| Best-single → Oracle gap | **+5.42 pp** |
| small uniquely correct | 0.70% |
| medium uniquely correct | 0.50% |
| ts uniquely correct | 0.25% |
| tm uniquely correct | 0.62% |
| large uniquely correct | 0.41% |

Val-Seen: best single 0.8069, Oracle 0.8545, gap **+4.76 pp**.
5,000 Train-Dev: best single 0.8000, Oracle 0.8550, gap **+5.50 pp**.

### Pairwise (20,000 states)

| Pair | Agreement | Both correct | Both wrong | Complementary correct |
|---|---:|---:|---:|---:|
| small–medium | 0.948 | 0.762 | 0.189 | 0.049 |
| small–ts | 0.918 | 0.751 | 0.171 | 0.078 |
| small–tm | 0.906 | 0.743 | 0.168 | **0.089** |
| small–large | 0.914 | 0.748 | 0.171 | 0.082 |
| medium–ts | 0.930 | 0.759 | 0.174 | 0.068 |
| medium–tm | 0.916 | 0.751 | 0.169 | 0.080 |
| medium–large | 0.922 | 0.754 | 0.171 | 0.075 |
| ts–tm | 0.953 | 0.772 | 0.184 | 0.045 |
| ts–large | 0.959 | 0.775 | 0.186 | 0.038 |
| tm–large | 0.948 | 0.768 | 0.183 | 0.049 |

The largest complementary pairs are **small–tm (8.9%)**, small–large (8.2%),
medium–tm (8.0%) and small–ts (7.8%). The high-capacity pairs (ts–large,
ts–tm) are the most redundant.

### Where the Oracle gain lives (20,000 states)

| True action | n | Best single | Best expert | Oracle | Oracle − best |
|---|---:|---:|---|---:|---:|
| Stop | 304 | 0.921 | medium | 0.964 | +4.3 pp |
| Forward | 14,953 | 0.967 | medium | 0.986 | +1.9 pp |
| TurnLeft | 2,352 | 0.310 | ts | 0.404 | **+9.4 pp** |
| TurnRight | 2,391 | 0.339 | tm | 0.425 | **+8.6 pp** |

On Val-Seen the same pattern holds: TurnRight +8.2 pp, TurnLeft +5.3 pp,
Forward +1.2 pp, Stop +4.5 pp. The complementarity is therefore concentrated
in turn decisions, not in straight-line/stop states.

### Low-complexity correct, high-complexity wrong (20,000 states)

| Pair | Count | Rate |
|---|---:|---:|
| small correct / ts wrong | 656 | 3.28% |
| small correct / tm wrong | 808 | 4.04% |
| small correct / large wrong | 724 | 3.62% |
| medium correct / ts wrong | 606 | 3.03% |
| medium correct / tm wrong | 772 | 3.86% |
| medium correct / large wrong | 706 | 3.53% |

A non-trivial 3–4% of states are solved by a low-complexity expert and missed
by a high-complexity one. This is a necessary condition for a state-aware
scorer to beat always choosing the largest model.

## 4. State dependence

- **Action type** is the dominant factor: turns are much harder for every
  expert; TS/TM lead on turns, small/medium are competitive on Stop.
- **History length (stage proxy)**: accuracy is ~0.63–0.67 with no history,
  rises to ~0.83 with 5–9 steps, then ~0.78–0.80 for ≥10 steps; expert
  differences within a stage are small.
- **Target distance** (match-offset magnitude): accuracy is essentially flat
  (~0.78–0.80) across 0–20, 20–50 and 50–100 m bins.
- **Bearing / geometry**: small differences (≈0.78–0.80); TS is usually best
  in the half-planes, large wins one bin; no strong geometry-specific expert.

Figures (20k): `../p5b/results_train_dev_20k/` —
`expert_accuracy_f1.png`, `pairwise_agreement.png`,
`pairwise_complementary.png`, `accuracy_by_action.png`,
`accuracy_by_distance_m.png`, `accuracy_by_stage.png`,
`accuracy_by_bearing.png`, `best_single_vs_oracle.png`.

## 5. Interpretation and limits

- There is **measurable but modest** complementarity: Oracle is +4.8 to +5.5 pp
  over the best single expert; unique-correct rates are below 1% per expert.
- Complementarity is state-dependent mainly through **action type** (turns) and
  **history stage**; the low-complexity/high-complexity disagreement is 3–4%.
- The Oracle is an upper bound that uses labels; it does **not** prove a learned
  scorer can realize the gain, and single-step gains need not translate into
  closed-loop SR gains.
- This result supports a **lightweight state-aware expert-scoring** direction,
  but with a realistic expectation: target the turn-heavy and early-stage
  states where small/medium and TS/TM disagree, rather than assuming a large
  Oracle margin everywhere.
