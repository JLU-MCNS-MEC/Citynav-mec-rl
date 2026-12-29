# DDQN-D3-B128 — Val-Seen 2498 Complete Closed-Loop Report (B128 Supplement)

- Generated: 2026-12-29 21:09:00
- Selected C1 checkpoint: Episode 4000; candidates strictly 3500–6000; new B128 checkpoint only
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DDQN-D3-B128/stage_4000.pt` SHA256 `2f6b51765b6a11011d509eac0491c171fa8936cd8d12084b1b9854a7b8a33e8a`
- Result: n=2498 unique=2498 order_match=True audit_pass=True; no sharding, no online learning/replay updates
- **AvgReward=0.6331718731; SR=45.1161% (1127/2498); L_success=134.9121 ms; C_success=5946.4818 ms; SLE=0.314210**
- SLE dual verification: per-task sum(S_i*R_i)/N=0.3142100497024783 vs SR*(1-0.9*L/400)=0.3142100497024786 diff=3.3306690738754696e-16
- max_node_share=0.322150946680093, norm_entropy=0.8217481274024061, node ratios={"0": 0.024894640659381642, "1": 0.15190392719949278, "2": 0.012991210731113017, "3": 0.02766071184375738, "4": 0.0595233655316451, "5": 0.18968410845485398, "6": 0.12782356816966894, "7": 0.015489998632504134, "8": 0.06787752209749003, "9": 0.322150946680093}
- failure distribution={'premature_stop': 195, 'success': 1127, 'out_of_bounds': 1149, 'step_cap': 27}

