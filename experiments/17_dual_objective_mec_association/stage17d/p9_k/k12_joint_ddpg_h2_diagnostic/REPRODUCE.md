# Reproduce — K12-Joint-DDPG-H2-Diagnostic

Python: `/home/zhangty/envs/citynav-mec/bin/python -I`.

1. `scripts/d00_audit.py` — read-only provenance/config/reference/checkpoint/data audit.
2. `scripts/d01_build_cache.py --group all` — build H2 full union replay cache and C/D last500 caches on server (do not commit large arrays).
3. `scripts/d_validate.py` — physics/state reconstruction and historical DDPG-C cross-check.
4. Six diagnostic scripts (`d02_diag12.py`, `d03_diag3.py`, `d04_diag4.py`, `d05_diag5.py`, `d06_diag6.py`, `d07_plots.py`, `d08_final_report.py`) — figures/CSV/report.
5. Stage pushes via `scripts/d_git_push.py`; final acceptance via `scripts/d_final_verify.py`.
