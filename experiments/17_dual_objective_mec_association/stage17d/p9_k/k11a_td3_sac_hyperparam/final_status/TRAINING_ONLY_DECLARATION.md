# Training-Only Declaration (K11-A-TD3-SAC-Hyperparam)

- This experiment performed ONLY four fresh-Ep0 training runs (T1/T2: 5000 episodes; S3/S4: 4000 episodes) plus training-state diagnostics.
- NO Dev-300 evaluation, NO C1 checkpoint selection, NO Val-Seen, NO Val-Unseen, NO Test, and NO closed-loop evaluation was run.
- TD3 offline probe evaluates saved actor checkpoints on a fixed Gaussian state tensor (`torch.manual_seed(20261228); torch.randn(500,159)`) with NO environment rollout.
- SLE_train is a training proxy (`SR*(1-0.9*L/400)`), not closed-loop SLE.
- No extra training/6000-episode continuation was auto-started; no historical run was modified or overwritten.
