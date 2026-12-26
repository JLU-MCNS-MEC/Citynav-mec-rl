# Network & Fixed-LR Audit — K11-A-PPO-FixedLR
- Time: 2026-12-26 20:36:54
- ActorCritic17: Linear(159,256)-ReLU-Linear(256,256)-ReLU; pi=Linear(256,10); v=Linear(256,1); 109579 params; no forbidden modules.
- FixedLR-2 optimizer param_groups LR=2e-4 all; FixedLR-3 LR=3e-4 all; no scheduler/decay/warmup; LR set at every episode start; checkpoint roundtrip preserves LR.
- K11-A-PPO-FixedLR-2: fixed_lr=0.0002, optimizer_lrs=[0.0002], arch_ok=True, lr_ok=True
- K11-A-PPO-FixedLR-3: fixed_lr=0.0003, optimizer_lrs=[0.0003], arch_ok=True, lr_ok=True
