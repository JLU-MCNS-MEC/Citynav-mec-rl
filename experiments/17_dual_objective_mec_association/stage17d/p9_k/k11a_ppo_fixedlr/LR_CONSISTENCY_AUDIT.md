# LR Consistency Audit — K11-A-PPO-FixedLR
- Time: 2026-12-27 01:07:18
- Fixed LR is set on every optimizer param_group at every episode start (episodes 1..6000); no scheduler/decay/warmup/cosine/OneCycle/ReduceLROnPlateau; original target-KL early stop preserved.
- Checkpoints save actual optimizer LR and lr_meta (lr_schedule_disabled=True, scheduler=None); resume validates/restores fixed LR.

| Task | Variant | Configured LR | Actual min LR | Actual max LR | Distinct LR values | LR deviation episodes | Abnormal episode positions | Update-level min/max LR | Update-level deviations | Resume events | All OK |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---|
| K11-A-PPO-FixedLR-2 | fixedlr_2 | 0.0002 | 0.0002 | 0.0002 | 1 | 0 | [] | 0.0002 / 0.0002 | 0 | [] | True |
| K11-A-PPO-FixedLR-3 | fixedlr_3 | 0.0003 | 0.0003 | 0.0003 | 1 | 0 | [] | 0.0003 / 0.0003 | 0 | [] | True |

- Node checks (Episode 1,100,500,1000,2000,3000,4000,5000,6000 and every checkpoint/resume): trainer asserts target LR each episode before training; audit CSV `audit/lr_schedule_check.csv`; history per episode records actual learning_rate.
- Temporary smoke resume from ep2->ep3 verified both variants kept fixed LR; checkpoint roundtrip preserved LR and ppo_buf/RNG/optimizer state.
