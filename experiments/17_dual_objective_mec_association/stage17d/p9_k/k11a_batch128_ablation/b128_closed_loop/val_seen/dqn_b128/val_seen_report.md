# Standard-DQN-B128 — Val-Seen 2498 Complete Closed-Loop Report (B128 Supplement)

- Generated: 2026-12-29 21:52:44
- Selected C1 checkpoint: Episode 6000; candidates strictly 3500–6000; new B128 checkpoint only
- Checkpoint: `/data/citynav_mec/runs/p9_k/k11a_batch128_ablation/runs/K11-A-DQN-B128/stage_6000.pt` SHA256 `6dbb7958621496ed6a22f392f582050b83486880e8bb6c522cab2b90766cc2cd`
- Result: n=2498 unique=2498 order_match=True audit_pass=True; no sharding, no online learning/replay updates
- **AvgReward=0.6572743292; SR=50.6405% (1265/2498); L_success=125.8542 ms; C_success=6002.5696 ms; SLE=0.363005**
- SLE dual verification: per-task sum(S_i*R_i)/N=0.3630054251069695 vs SR*(1-0.9*L/400)=0.3630054251069692 diff=2.7755575615628914e-16
- max_node_share=0.37403354249101833, norm_entropy=0.7598325430059645, node ratios={"0": 0.08711224427851635, "1": 0.006258174533534213, "2": 0.12083133281457813, "3": 0.011843071030832823, "4": 0.0012913693481895994, "5": 0.37403354249101833, "6": 0.016313195697642974, "7": 0.19504643962848298, "8": 0.06553975375683625, "9": 0.12173087642036831}
- failure distribution={'premature_stop': 209, 'success': 1265, 'out_of_bounds': 841, 'step_cap': 183}

