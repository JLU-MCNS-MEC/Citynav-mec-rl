# ROUTE_B_RESUME_AUDIT — K12-Joint-B (PPO/DDPG/TD3 Continue4000→6000)

- Generated: 2026-12-30 17:30:04 (Beijing); K12-Joint-A reference commit `bef20c2e999ced9dfa53328c4b68988af76a4bfa`
- Scope: **Route B is continuation, NOT fresh training of 6000.** Each algorithm resumes from K12-Joint-A Episode-4000 full state (`last.pt`) and trains new Episodes 4001–6000 (2000 new episodes each; total 6000 new episodes across PPO/DDPG/TD3). K12-Joint-A Episodes 1–4000 history is reused read-only and concatenated with new records; target run dir is independent under `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/`.

| Algorithm | Source K12-A checkpoint | episode | checkpoint SHA256 (prefix) | source history rows / SHA | new run dir | Ep range | LR policy |
|---|---|---:|---|---|---|---|---|
| PPO-Continue6000 | `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/K12-Joint-A-PPO-LR5-Decay/last.pt` | 4000 | `2b6ef4f863796ee1…` | 4000 / `f6d0a95d9056dab3…` | `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-PPO-Continue6000` | 4001-6000 | PPO original schedule capped at Ep4000; Ep4001-6000 lr=1e-4 (floor), no reset/no stretch to 6000 |
| DDPG-Continue6000 | `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/K12-Joint-A-DDPG-D2-B64/last.pt` | 4000 | `4a8709f967cb9361…` | 4000 / `ed2993652cfc69d8…` | `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-DDPG-Continue6000` | 4001-6000 | fixed LR unchanged; no hyperparameter/network/batch change |
| TD3-Continue6000 | `/data/citynav_mec/runs/p9_k/k12_joint_a/runs/K12-Joint-A-TD3-T0/last.pt` | 4000 | `204f71af254113cd…` | 4000 / `1ede94a455d697d3…` | `/data/citynav_mec/runs/p9_k/k12_joint_b/runs/K12-Joint-B-TD3-Continue6000` | 4001-6000 | fixed LR unchanged; no hyperparameter/network/batch change |

## Required complete-state restoration (verified by `scripts/j01_route_b_audit.py`; see `audit/ROUTE_B_RESUME_CHECKPOINT_AUDIT.json`)
- Checkpoint `episode=4000`, schema `k12_joint_a_checkpoint_v1`, task identity matches source.
- Model weights: PPO actor+value; DDPG actor/target actor/online critic/target critic; TD3 actor/target actor/twin online critics/twin target critics.
- Optimizer states restored (`opt` PPO; `opt_pi`/`opt_q` DDPG/TD3) with original param groups; no optimizer reset.
- Replay buffer restored: DDPG/TD3 `JointReplay` capacity50000 with full contents/ptr/RNG state; PPO `JointPPOBuffer` state restored (length at Ep4000 checkpoint; no reset). No buffer clearing.
- RNG states: numpy generator (`rng`), torch CPU, CUDA states, numpy global, python random restored; initial torch RNG deserialization handles list→uint8 properly (K12-A bug fixed).
- Counters/steps: `global_step`, `updates`, `critic_updates`, `actor_updates`, `target_updates`, `hist_sr` (last100 history SR deque) restored; initial task pointer `start_episode=4000`, next task Episode 4001 from official mapping; no duplicate Ep4000, no skipped Ep4001.
- Target networks are restored from checkpoint (never re-initialized); exploration plan is episode-based and continues at cap (PPO lr floor 1e-4 after Ep4000; DDPG/TD3 fixed LR; epsilon=0.05 floor after 4000); no re-stretch of PPO schedule to6000.
- Prefix history Ep1–4000 is copied byte-identically into `new_run_dir/history.jsonl` before new rows are appended; SHA256 of the copied first4000 lines equals source history SHA; new rows strictly Ep4001–6000; final merged file 6000 rows continuous, no duplicates.
- Raw step/offline logs for new episodes 4001–6000 are written in new run dir; original K12-A step/offline logs remain read-only retained at their original server paths (prefix raw step logs referenced in audit manifest; not regenerated).
- No old K12-A 4000-stop condition/DONE/watchdog/scheduler is used: K12-Joint-B uses independent scheduler/watchdog/run dirs and natural end episode 6000 for Route B.
