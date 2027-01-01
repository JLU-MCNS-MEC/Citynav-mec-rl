# K12-Joint-DDPG-Improve Recovery Log

- 2027-01-01 18:10 Experiment initialized; Stage0 audit & 18-item smoke tests developed. Smoke fixes: (1) smoke_test dict indexing / autograd requires_grad; (2) DDPG-D descent flatten reshape for res_head rows; (3) DDPG-D gradient diagnostic tensor serialization stripped of g_base/g_nav/g_lat tensors; (4) smoke fresh_origin validation only (formal initial_state audited after launch). All smoke reruns passed 18/18 before formal launch. No formal training data existed during these fixes.

## 2027-01-01 18:31:35 K12-Joint-DDPG-Improve anomaly: ddpg_d process exited before DONE
- last_ep=299, rows=299; latest_valid_ckpt=/data/citynav_mec/runs/p9_k/k12_joint_ddpg_improve/runs/K12-Joint-DDPG-D-GradientCoordination/last.pt; auto-restart scheduled from latest valid checkpoint; hyperparameters unchanged.

## 2027-01-01 18:31:56 K12-Joint-DDPG-Improve recovery: own ddpg_d relaunched by i_ops from checkpoint
- resume=/data/citynav_mec/runs/p9_k/k12_joint_ddpg_improve/runs/K12-Joint-DDPG-D-GradientCoordination/last.pt; attempt=2; gpu=cuda:2; pid=3915734. Formal hyperparameters unchanged; no other process touched.

## 2027-01-01 18:34 K12-Joint-DDPG-Improve DDPG-D numeric boundary infeasibility crash & automatic resume
- At ~18:31 DDPG-D (episode 299) terminated with RuntimeError "infeasible joint action executed: node=3 P=0.050000000745 B=4246630.0 deadline_ok=False d_coll=400.0000043545277" (float32-rounded conditional lower bound B_lo stored in meta vs float64 hard deadline). i_ops detected process not alive without DONE and automatically resumed from latest valid last.pt checkpoint (episode 200) after trimming history to checkpoint; no hyperparameter/reward/environment change.
- Root fix in trainer action execution (numerical only): for ddpg_c/ddpg_d, after the standard H2 float32 conditional-bound mapping, if the mapped action fails the exact `env.phys.feasible_pred` hard-constraint due to float rounding, re-map using the same formula with exact float64 conditional bounds from `env.phys.node_bounds` (and a tiny upward relative nudge within [P_min/P_max],[B_min/B_max] only if still needed); logs `numeric_bound_fallback` in raw_policy_output/steps. Environment/reward/mask/action mapping formulas/training hyperparameters unchanged; remaining-energy/deadline/energy constraints still strictly enforced. A running process retains old code until restart; any boundary crash auto-resumes from latest valid checkpoint using patched code.

## 2027-01-01 18:41:05 K12-Joint-DDPG-Improve anomaly: ddpg_d process exited before DONE
- last_ep=299, rows=299; latest_valid_ckpt=/data/citynav_mec/runs/p9_k/k12_joint_ddpg_improve/runs/K12-Joint-DDPG-D-GradientCoordination/last.pt; auto-restart scheduled from latest valid checkpoint; hyperparameters unchanged.

## 2027-01-01 18:41:25 K12-Joint-DDPG-Improve recovery: own ddpg_d relaunched by i_ops from checkpoint
- resume=/data/citynav_mec/runs/p9_k/k12_joint_ddpg_improve/runs/K12-Joint-DDPG-D-GradientCoordination/last.pt; attempt=3; gpu=cuda:2; pid=3935260. Formal hyperparameters unchanged; no other process touched.
