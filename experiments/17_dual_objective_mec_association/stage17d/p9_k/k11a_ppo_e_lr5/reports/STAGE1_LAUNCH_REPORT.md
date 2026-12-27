# K11-A-PPO-E-LR5 — Stage1 Launch Report

- Report time (Beijing): 2026-12-27 21:05
- Experiment: `K11-A-PPO-E-LR5`
- Experiment dir: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_e_lr5`
- Server run root: `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5`
- Log root: `/data/citynav_mec/logs/p9_k/k11a_ppo_e_lr5`
- Branch: `exp/citynav-mec-fixed50m-topdown`
- Status: **PREPARED / WAITING SAFE GPU MEMORY** (ops scheduler running; unit tests 11/11 pass; config audit pass; smoke will auto-run then formal fresh Ep0 seed42 training auto-starts when safe GPU headroom is available; no prior experiment touched).

## 1. Three New Formal Tasks (only these 3; fresh Ep0 seed42 → 6000 each)

| Task | Name | Server run dir | Network | LR | Mechanism |
|---|---|---|---|---|---|
| PPO-E | `K11-A-PPO-E` | `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-E` | ActorCritic17 [256,256] | 3e-4→1e-4 decay over4000 then1e-4 | physical dominance mask |
| PPO-LR5-Decay | `K11-A-PPO-LR5-Decay` | `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Decay` | ActorCritic17 [256,256] | 5e-4→1e-4 decay over4000 then1e-4 | original PPO (no mask) |
| PPO-LR5-Fixed | `K11-A-PPO-LR5-Fixed` | `/data/citynav_mec/runs/p9_k/k11a_ppo_e_lr5/runs/K11-A-PPO-LR5-Fixed` | ActorCritic17 [256,256] | fixed 5e-4 all 6000 | original PPO (no mask) |

- Total new episodes 3×6000=18000; no historical weights/optimizer/rollout buffer loaded; own-checkpoint-only resume.
- Original K11-A PPO config/history verified read-only: `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/ppo/history.jsonl` (first6000); Episode 4501–5000 Reward 0.671659 / SR 55.80% / L 123.877 ms; Episode 5501–6000 Reward 0.672952 / SR 52.60% / L 122.500 ms (matches provided references).
- PPO-SEML Dev-300 summary rechecked: baseline SR55.333%, AvgReward0.690669, L114.507ms, SLE0.410772; SEML AvgReward0.704632 (+0.013963), L109.660ms (-4.847ms), SLE0.416807 (+0.006035), SR unchanged.

## 2. Code, Config, Audits, Unit Tests (Stage1)

- `configs/config.json` complete task/protocol/historical/manifests/SHA/GPU/report config.
- `scripts/pe_common.py`: shared read-only historical imports (`k11_common`, `k10_common`, `k_common`, `train17c`, `ActorCritic17`, `co_common`), env/state/reward builders, decision-time dominance mask + diagnostics, checkpoint validation, LR functions.
- `scripts/pe_ppo.py`: verified original PPO update semantics with per-minibatch logging (copy of historical `fl_core`; uses buffered mask `M[idx]` in new log-prob/ratio/entropy).
- `scripts/pe_train.py`: unified 3-task trainer, fresh Ep0 seed42, exact original PPO pipeline; PPO-E dominance mask applied to sampling + rollout buffer + old logp; LR modes exact schedule; checkpoints last every100 + stage500..6000 + milestone1000; reward/buffer identity assertions.
- `scripts/pe_eval_worker.py`: deterministic Dev-300/Val-Seen worker (PPO-E mask active; LR5 original feasible mask); strict journal/audit/reward/history-SR checks; extra PPO-E per-step regret/first-order diagnostics.
- `scripts/pe_ops.py`: independent GPU-aware scheduler (own lock/state/PID, safe headroom check incl. read-only other scheduler reservation, smoke then formal, auto own-checkpoint recovery, LR5 decision→C1→Val-Seen job management).
- `scripts/pe_state.py`, `scripts/pe_watchdog.py`, `scripts/pe_git_push.py`: independent 30-min report, 5-min watchdog (20 checks), selective Git commit/push coordinated with shared Baseline lock.
- `scripts/pe_config_audit.py` + `CONFIG_CONSISTENCY_AUDIT.md` + `audit/config_consistency_audit.json/csv`: **all_pass true**; unchanged config fields vs Original K11-A PPO; only LR schedule mode / PPO-E mask differ; param count 109,579; source audit all pass.
- `tests/test_ppo_e.py` → `audit/unit_test_results.json`: **11/11 pass**: strict dominance, energy tradeoff keep, different expert keep, single feasible, no feasible, equal latency keep, all non-dominatable, multiple same-expert nodes, buffer mask/old-logp/new-logp consistency, deterministic mask & conservative info, LR schedules. 10-d action output/state159/param count checked.
- Dominance code audit details in `reports/EXPERIMENT_DESIGN.md` §4 (same model/weights per expert type; same input→same nav action; node identity affects only latency/energy/cumulative quantities and non-state counters; no queue/switching; decision-time legal meta; conservative limitation no global MDP optimality claimed).

## 3. GPU & Previous Experiments at Launch (21:01 CST snapshot)

- GPU0: util 91%, 24413/32607 MiB used (free 7699): Baseline eval + other processes + new DDQN/DDPG task (see processes; none of this experiment's GPU tasks yet).
- GPU1: util 65%, 16283/32607 MiB used (free 15829 initially then filled to ~7705 by Baseline/own prior task): prior experiments.
- GPU2: util 87%, 25414/32607 MiB used (free 6698): mainly other users (~25 GB).
- Baseline-Final status read-only: `dev300_running` (done 13/44, running 4, queued 27 at 21:01; watchdog/report independent).
- DDQN/DDPG-B64-LR5e5 read-only: DDQN rows1399/5000, DDPG rows1346/5000 running (independent ops/watchdog).
- Our scheduler estimation: historical PPO/eval process ~8150 MiB; safe launch requires free memory >= 8500 + 3000 reserve plus potential other-scheduler launch reservation; current free memory insufficient → all three tasks `waiting_gpu` (smoke pending), logged and reported; GPU checked every ~45s and tasks auto-launch as soon as safe headroom (priority PPO-E → LR5-Decay → LR5-Fixed; smoke temp cleared before formal).
- Note at 21:01 GPU1 had temporary free 15.8 GB but Baseline active eval scheduler had a free slot on GPU1 (potential next ~8 GB job), so our conservative reservation did not take it to avoid causing OOM in existing Baseline work. This is intentional protection of prior tasks.

## 4. Automation / Reporting

- tmux session `citynav_k11a_ppo_e_lr5`: windows `ops` (pid 482317, interval45s), `watchdog` (pid 482992, 5min); autopilot to be launched after remaining scripts ready.
- Independent cron line added: `*/30 * * * * ... pe_state.py --report --trigger cron_30min ... # K11-A-PPO-E-LR5-report`; Baseline and DDQN/DDPG cron lines untouched.
- Initial report `monitor/latest.md` + `monitor/report_state.json` generated 21:01:15 (trigger initial_launch); first scheduled cron report at 21:30.
- Watchdog initial check only `20_recovery_log_exists` failed before log init; log initialized immediately after; subsequent checks expected 20/20 (recorded in RECOVERY_LOG.md).
- Watchdog repairs own reporting/ops only; never restarts normal training; does not touch Baseline/BB/watchdogs.

## 5. Stage1 Git Push

Selective push via `scripts/pe_git_push.py` (shared Baseline coordination lock + own lock; only this experiment directory files; exact SHA/remote verify). Commit info recorded in `ops/push_status.json` after push and in final report/manifest.
