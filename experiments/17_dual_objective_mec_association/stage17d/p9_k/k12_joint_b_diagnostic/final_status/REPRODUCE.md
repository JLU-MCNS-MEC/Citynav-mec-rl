# K12-Joint-B-Diagnostic Reproduce

- Environment: `/home/zhangty/envs/citynav-mec/bin/python` (torch cu128, RTX 5090); all original training artifacts are read-only.
- Stage 0 (data/checkpoint/action/replay/state/reward/physical audit): `python -I scripts/d00_stage0_audit.py`
- Diagnostic-1 (DQN/DDQN exploration coverage/resource distribution): `python -I scripts/d01_exploration.py`
- Diagnostic-2 (DQN/DDQN Q monotonicity/ranking/value; uses GPU0 when available): `python -I scripts/d02_qvalues.py --device cuda:0`
- Diagnostic-2b (reward credit assignment): `python -I scripts/d02b_credit.py`
- Diagnostic-3 (SAC hybrid action/entropy/probability density/random-vs-deterministic): `python -I scripts/d03_sac.py --device cuda:0`
- Diagnostic-4 (six-algorithm same-state resource counterfactual, Resource/Association latency regret decomposition): `python -I scripts/d04_counterfactual.py`
- Supplementary 159-d state information audit: `python -I scripts/d05_state_info.py`
- Figures 1–17 (PNG 300dpi + PDF + source CSV + script): `python -I scripts/d06_plots.py`
- Final report/acceptance/manifests: `python -I scripts/d07_final_report.py`
- Constraints: no new DRL training, no resume, no optimizer.step, no target update, no closed-loop navigation tests, no Dev-300/C1/Val-Seen/Val-Unseen/Test; all checkpoints loaded read-only with map_location=cpu / eval / no_grad or inference_mode. Large checkpoints/logs stay on server paths recorded in final_status/checkpoint_manifest.
