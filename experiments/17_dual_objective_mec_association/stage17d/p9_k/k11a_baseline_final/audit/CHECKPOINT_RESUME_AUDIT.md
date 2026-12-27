# K11-A-Baseline-Final Checkpoint & Strict Resume Audit

- Time (Beijing): 2026-12-27 19:21:21
- Scope: four K11-A-NetDepth-FixedLR Episode-5000 recovery checkpoints, read-only historical source.
- Resume policy: strict resume from full Episode-5000 `last.pt`; no warm-start; new episodes exactly Episode 5001..6000 (1000 per algorithm).
- All four strict_resume_ready: **True**

## 1. DDQN implementation audit (must be true Double DQN)
- Source file: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9/scripts/updates_p9.py`
- Online q selects argmax next action: **True**
- Target qt evaluates selected action: **True**
- Update uses dqn_target: **True**
- Not Standard DQN (target argmax over all actions), not Dueling DQN: verified from original `updates_p9.dqn_target`; historical and new DDQN checkpoints use `QNetNetDepth` q/qt.

## 2. Episode-5000 recovery checkpoint summary
| Algorithm | last.pt SHA256 | stage_5000.pt SHA256 | SHA equal | episode | params | policy keys | optimizer LRs | replay size/ptr | global_step | updates | hist_sr | strict resume ready |
|---|---|---|---|---:|---:|---|---|---|---:|---:|---:|---|
| DDQN | `71030b3266f76099b0920713a66a5cd4fbfea2b94e7fdb626676c68b87093c0a` | `71030b3266f76099b0920713a66a5cd4fbfea2b94e7fdb626676c68b87093c0a` | True | 5000 | 350228 | q,qt | opt:[0.0001] | 50000/44559 | 344559 | 85639 | 100 | **True** |
| DDPG | `6ac1f82c5fcbdd4ad5526ae4b0e020652f389b655a8d101d6963380259a6c522` | `6ac1f82c5fcbdd4ad5526ae4b0e020652f389b655a8d101d6963380259a6c522` | True | 5000 | 700970 | pi,pit,q,qt | opt_q:[0.0001]; opt_pi:[0.0001] | 50000/39261 | 339261 | 84316 | 100 | **True** |
| TD3 | `e26911317e6ab5145f1316f63749ba11520048745c078b275525b6fa582ccebc` | `e26911317e6ab5145f1316f63749ba11520048745c078b275525b6fa582ccebc` | True | 5000 | 1051198 | pi,pit,q1,q1t,q2,q2t | opt_q:[0.0001]; opt_pi:[0.0001] | 50000/15596 | 315596 | 78400 | 100 | **True** |
| SAC | `c18f392a4c99324c1838ad239d20dc37f1b0954503732218d32e9157b4d008dc` | `c18f392a4c99324c1838ad239d20dc37f1b0954503732218d32e9157b4d008dc` | True | 5000 | 875828 | ac,log_alpha,q1,q1t,q2,q2t | opt_q:[0.0001]; opt_pi:[0.0001]; opt_alpha:[0.0001] | 50000/35770 | 285770 | 70943 | 100 | **True** |

## 3. Per-algorithm detailed validation

### DDQN — K11-A-NetDepth-FixedLR-DDQN

- Historical server dir (read-only): `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-DDQN`
- last.pt absolute path: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-DDQN/last.pt`; size=97024613 bytes; SHA256=`71030b3266f76099b0920713a66a5cd4fbfea2b94e7fdb626676c68b87093c0a`
- stage_5000.pt absolute path: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-DDQN/stage_5000.pt`; SHA256=`71030b3266f76099b0920713a66a5cd4fbfea2b94e7fdb626676c68b87093c0a`; identical to last.pt: True
- Episode: 5000; global_step: 344559; updates: 85639; critic/actor/target counters in checkpoint: 85639/0/0
- Parameter count: 350228; policy keys: q,qt; optimizer keys: opt; optimizer steps: {"opt": 85639}
- Replay: size=50000, ptr=44559, effective length=None, has replay RNG=True; state keys: np_rng,perm,perm_rng,ptr; RNG keys: cuda,numpy,python,torch
- History SR deque length: 100; LR/epsilon restore: 1e-4 fixed LR; constant 0.05 after original 4000-episode schedule
- Completeness: complete; validation: **PASS**; notes: DDQN target_updates not persisted in checkpoint (0); derived from critic_updates // target_sync_steps(200) = 428; next target sync at critic_update 85800; target qt state is present
- History file: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-DDQN/history.jsonl`; rows=5000; episodes contiguous 1..5000=True; unique=True; missing required keys=0; reward formula max error=8.327e-16; LR max error=0.000e+00; epsilon max error=0.000e+00; task order mismatches=0; task id mismatches=0; nonfinite=0
- Historical candidate checkpoints (episodes 1000..5000) present and metadata/count verified: 9/9; all metadata_pass=True

### DDPG — K11-A-NetDepth-FixedLR-DDPG

- Historical server dir (read-only): `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-DDPG`
- last.pt absolute path: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-DDPG/last.pt`; size=100366945 bytes; SHA256=`6ac1f82c5fcbdd4ad5526ae4b0e020652f389b655a8d101d6963380259a6c522`
- stage_5000.pt absolute path: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-DDPG/stage_5000.pt`; SHA256=`6ac1f82c5fcbdd4ad5526ae4b0e020652f389b655a8d101d6963380259a6c522`; identical to last.pt: True
- Episode: 5000; global_step: 339261; updates: 84316; critic/actor/target counters in checkpoint: 0/0/0
- Parameter count: 700970; policy keys: pi,pit,q,qt; optimizer keys: opt_pi,opt_q; optimizer steps: {"opt_q": 84316, "opt_pi": 84316}
- Replay: size=50000, ptr=39261, effective length=None, has replay RNG=True; state keys: np_rng,perm,perm_rng,ptr; RNG keys: cuda,numpy,python,torch
- History SR deque length: 100; LR/epsilon restore: 1e-4 fixed LR; constant 0.05 after original 4000-episode schedule
- Completeness: complete; validation: **PASS**; notes: critic_updates/actor_updates not persisted in checkpoint (0); actual optimizer steps opt_q=84316, opt_pi=84316; global updates=84316; resume will initialize counters from actual optimizer steps/global updates and record this explicitly
- History file: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-DDPG/history.jsonl`; rows=5000; episodes contiguous 1..5000=True; unique=True; missing required keys=0; reward formula max error=6.661e-16; LR max error=0.000e+00; epsilon max error=0.000e+00; task order mismatches=0; task id mismatches=0; nonfinite=0
- Historical candidate checkpoints (episodes 1000..5000) present and metadata/count verified: 9/9; all metadata_pass=True

### TD3 — K11-A-NetDepth-FixedLR-TD3

- Historical server dir (read-only): `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3`
- last.pt absolute path: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/last.pt`; size=103117763 bytes; SHA256=`e26911317e6ab5145f1316f63749ba11520048745c078b275525b6fa582ccebc`
- stage_5000.pt absolute path: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/stage_5000.pt`; SHA256=`e26911317e6ab5145f1316f63749ba11520048745c078b275525b6fa582ccebc`; identical to last.pt: True
- Episode: 5000; global_step: 315596; updates: 78400; critic/actor/target counters in checkpoint: 78400/39200/39200
- Parameter count: 1051198; policy keys: pi,pit,q1,q1t,q2,q2t; optimizer keys: opt_pi,opt_q; optimizer steps: {"opt_q": 78400, "opt_pi": 39200}
- Replay: size=50000, ptr=15596, effective length=None, has replay RNG=True; state keys: np_rng,perm,perm_rng,ptr; RNG keys: cuda,numpy,python,torch
- History SR deque length: 100; LR/epsilon restore: 1e-4 fixed LR; constant 0.05 after original 4000-episode schedule
- Completeness: complete; validation: **PASS**; notes: none
- History file: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-TD3/history.jsonl`; rows=5000; episodes contiguous 1..5000=True; unique=True; missing required keys=0; reward formula max error=8.882e-16; LR max error=0.000e+00; epsilon max error=0.000e+00; task order mismatches=0; task id mismatches=0; nonfinite=0
- Historical candidate checkpoints (episodes 1000..5000) present and metadata/count verified: 9/9; all metadata_pass=True

### SAC — K11-A-NetDepth-FixedLR-SAC

- Historical server dir (read-only): `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-SAC`
- last.pt absolute path: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-SAC/last.pt`; size=102484303 bytes; SHA256=`c18f392a4c99324c1838ad239d20dc37f1b0954503732218d32e9157b4d008dc`
- stage_5000.pt absolute path: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-SAC/stage_5000.pt`; SHA256=`c18f392a4c99324c1838ad239d20dc37f1b0954503732218d32e9157b4d008dc`; identical to last.pt: True
- Episode: 5000; global_step: 285770; updates: 70943; critic/actor/target counters in checkpoint: 70943/0/0
- Parameter count: 875828; policy keys: ac,log_alpha,q1,q1t,q2,q2t; optimizer keys: opt_alpha,opt_pi,opt_q; optimizer steps: {"opt_q": 70943, "opt_pi": 70943, "opt_alpha": 70943}
- Replay: size=50000, ptr=35770, effective length=None, has replay RNG=True; state keys: np_rng,perm,perm_rng,ptr; RNG keys: cuda,numpy,python,torch
- History SR deque length: 100; LR/epsilon restore: 1e-4 fixed LR; no epsilon (SAC soft stochastic policy; deterministic eval)
- Completeness: complete; validation: **PASS**; notes: SAC actor_updates not persisted in checkpoint (0; history row actor_updates=see history audit); actual opt_pi steps=70943; resume restores local actor_updates from opt_pi steps and updates=70943
- History file: `/data/citynav_mec/runs/p9_k/k11a_netdepth_fixedlr/runs/K11-A-NetDepth-FixedLR-SAC/history.jsonl`; rows=5000; episodes contiguous 1..5000=True; unique=True; missing required keys=0; reward formula max error=6.661e-16; LR max error=0.000e+00; epsilon max error=0.000e+00; task order mismatches=0; task id mismatches=0; nonfinite=0
- Historical candidate checkpoints (episodes 1000..5000) present and metadata/count verified: 9/9; all metadata_pass=True

## 4. Known historical checkpoint counter-persistence findings (explicit, no silent fallback)
- DDPG historical `last.pt` stores optimizer states (opt_q/opt_pi steps=84316) and global `updates=84316`, but stores `critic_updates=0`, `actor_updates=0`, `target_updates=0` because the original NetDepth trainer only persisted counters attached to the agent dict. Actual model/optimizer/target/replay/RNG state is complete. On resume, the new trainer initializes logging counters from actual optimizer step counts / global updates and explicitly records the recovery mapping; this does not alter any training dynamics.
- SAC historical `last.pt` stores `updates=70943`, `critic_updates=70943`, opt_pi/opt_q/opt_alpha steps=70943, and complete `log_alpha`+optimizer state; `actor_updates` was not stored (0) though original history row showed 61058 because an earlier historical restart reset the local logging counter. On resume, `actor_updates` is restored from actual opt_pi steps (70943) and recorded explicitly; no impact on learning dynamics.
- DDQN historical `last.pt` stores `critic_updates=85639` and complete `qt` target network, while `target_updates` was not stored (0); derived target update count = floor(85639/200)=428, matching original history row. Next target sync occurs at the normal multiple of 200 (update 85800) using restored critic_updates; exact true Double DQN target state preserved.
- TD3 historical `last.pt` stores critic/actor/target counters 78400/39200/39200, policy_delay=2, and all six policy/target networks; consistent.
- None of these findings requires warm-start; strict recovery uses full policy, optimizer, target, replay buffer (size 50000 + ptr + RNG), state perm/ptr, RNG, hist_sr and fixed LR states. All four checkpoints are strict-resume ready.
