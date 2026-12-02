# P8 reward specification

For each valid navigation decision:

r_t = -0.2 * D_coll_t / 10000 + 1[t == T_i and success]

Episode return: G_i = S_i - 0.2 * D_sum_i / 10000.

- Delay weight 0.2, reference scale 10,000 ms, gamma 1.
- Success bonus only on the successful terminal step.
- Failure terminal gets no extra reward/penalty.
- No historical SR, prediction, progress, remaining-length or potential term.
- No truncation of D_coll; constraints remain hard.
- A terminal action with no actual service contributes 0 delay cost.
- Unit test: `scripts/test_reward_p8.py`.
