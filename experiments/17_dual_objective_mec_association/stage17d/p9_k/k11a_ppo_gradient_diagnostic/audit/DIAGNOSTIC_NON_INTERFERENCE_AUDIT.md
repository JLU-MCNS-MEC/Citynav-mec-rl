# Diagnostic Non-Interference Audit

- Time: 2026-12-26 08:49:03
- Real historical K11-A PPO stage_500 checkpoint residual buffer (rows=1004) used read-only; original ppo_update_p9 vs instrumented ppo_update_diag under identical RNG seed, identical initial parameters/optimizer/rollout buffer.
- Original update time: 0.164s; diagnostic update time: 1.312s; overhead ratio: 7.99x (includes all shadow/heldout/diagnostic work)

| Check | Max Abs Error | Max Rel Error | Status |
|---|---:|---:|---|
| Logits after update | 0.000e+00 | 0.000e+00 | PASS |
| Action probabilities after update | 0.000e+00 | 0.000e+00 | PASS |
| Final model parameters | 0.000e+00 | 0.000e+00 | PASS |
| Adam optimizer state (step/exp_avg/exp_avg_sq) | 0.000e+00 | 0.000e+00 | PASS |
| Last PPO minibatch metric values | — | — | PASS |
| Advantage/reward identity max errors | see decomposition audit | — | PASS |
| Gradient clip identity max rel error M1 | — | 3.901e-06 | PASS |
| Shadow original Adam update max rel error | — | 2.801e-06 | PASS |

## Last-metrics detailed errors
```json
{
  "approx_kl": {
    "orig": 0.00915223266929388,
    "diag": 0.00915223266929388,
    "abs_err": 0.0
  },
  "clip_frac": {
    "orig": 0.09259258955717087,
    "diag": 0.09259258955717087,
    "abs_err": 0.0
  },
  "grad_pi": {
    "orig": 0.31987870731362017,
    "diag": 0.31987870731362017,
    "abs_err": 0.0
  },
  "loss_pi": {
    "orig": 0.006461892277002335,
    "diag": 0.006461892277002335,
    "abs_err": 0.0
  },
  "loss_v": {
    "orig": 0.001291296910494566,
    "diag": 0.001291296910494566,
    "abs_err": 0.0
  },
  "policy_entropy": {
    "orig": 2.1726319789886475,
    "diag": 2.1726319789886475,
    "abs_err": 0.0
  },
  "ppo_epochs_done": {
    "orig": 4.0,
    "diag": 4.0,
    "abs_err": 0.0
  }
}
```

## Test design notes
- Diagnostics use torch.autograd.grad on sub-objectives of the same forward graph; .grad is never written by diagnostics; actual loss.backward() / base.grad_norm / clip_grad_norm_(1.0) / opt.step() run in original order.
- Diagnostics call no torch RNG (no rand/randperm beyond original per-epoch randperm); shadow optimizer uses separate cloned parameters and cloned Adam state; real optimizer state is not mutated by shadow.
- The historical residual buffer test includes a synthetic causal value proxy path to exercise M1 cross-fitting; actual training uses only previously completed 4000-episode run episodes.
- Overall Non-Interference Audit: **PASS**
- Overall Shadow Optimizer Identity Audit: **PASS**
