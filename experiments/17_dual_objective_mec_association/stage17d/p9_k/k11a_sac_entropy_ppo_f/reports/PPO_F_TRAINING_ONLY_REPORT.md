# K11-A PPO-F — Training-Only Analysis and Mechanism Audit

- Generated: 2026-12-28 15:49:05
- Status: **COMPLETED 6000/6000**; DONE marker=True
- Scope (user directive 2026-12-28): PPO-F is **training-only**; C1/Dev-300 screening and Val-Seen/Val-Unseen/Test closed-loop are cancelled/not executed. No closed-loop claim is made.
- Hyperparameters: [256,256] shared trunk ReLU dual value heads, actor/critic Adam, LR linear 5e-4→1e-4 over Ep1–4000 then 1e-4, seed42, fresh Ep0, 6000 episodes; PPO rollout 2048/minibatch128/epochs4/clip0.2/entropy0.001/value_loss_coef0.5, GAE lambda0.99, gamma1, grad clip1.0.

## 1. Training metrics (real history)

- M100: Reward=0.6577865364556559, SR%=45.0, L(ms)=126.29032864314728, SLE_train=0.3221310422488134, n=100
- M200: Reward=0.6505828769061301, SR%=42.0, L(ms)=128.525869013448, SLE_train=0.2985430537822916, n=200
- First500: Reward=0.5474084200997268, SR%=45.6, L(ms)=174.66855463379792, SLE_train=0.27679006294572334, n=500
- Last100: Reward=0.6577865364556559, SR%=45.0, L(ms)=126.29032864314728, SLE_train=0.3221310422488134, n=100
- Last200: Reward=0.6505828769061301, SR%=42.0, L(ms)=128.525869013448, SLE_train=0.2985430537822916, n=200
- Last500: Reward=0.655599112406501, SR%=43.0, L(ms)=126.02689492713685, SLE_train=0.3080689791579951, n=500
- Last1000: Reward=0.6590456508148297, SR%=45.1, L(ms)=125.33787206082019, SLE_train=0.3238133943262827, n=1000
- Last row diagnostics: {"episode": 6000, "learning_rate": 9.999999999999999e-05, "policy_entropy": 0.8252784823998809, "asym_trigger": 0.04150390625, "typeI_frac": 0.11279296875, "typeII_frac": 0.1044921875, "sign_conflict_frac": 0.49609375, "orig_clip_theory": 0.045654296875, "approx_kl": 0.0033107335738125883, "policy_entropy_pf": 0.8252784823998809, "policy_grad_diff": 0.1171505816600984, "loss_vs": 0.0009238056100002723, "loss_vl": 0.000651767478302645, "value_loss": 0.00077768974006176}

## 2. PPO-LR5-Decay training-only reference (same training-episode metric; NOT closed-loop)

- last500: Reward=0.6736111802188429, SR%=53.6, L(ms)=123.45446919669625, SLE_train=0.3871139101487844, n=500
- last1000: Reward=0.6725142428795612, SR%=52.400000000000006, L(ms)=123.92519240402368, SLE_train=0.37789219815565606, n=1000
- last100: Reward=0.6707127762748047, SR%=56.00000000000001, L(ms)=129.5896353052024, SLE_train=0.396717059515445, n=100; last200: Reward=0.6650579992584389, SR%=50.5, L(ms)=125.77730559326733, SLE_train=0.36208553651965, n=200; M100: Reward=0.6707127762748047, SR%=56.00000000000001, L(ms)=129.5896353052024, SLE_train=0.396717059515445, n=100; M200: Reward=0.6650579992584389, SR%=50.5, L(ms)=125.77730559326733, SLE_train=0.36208553651965, n=200

## 3. LR / integrity verification

- LR deviation rows vs exact linear schedule: 0; batch values observed: []; nonfinite fields: 0.
- Reward branch identity max abs error: 1.1102230246251565e-16 (weighted additive decomposition r_S=0.1·1{terminal and success}; r_L=r_t−r_S; zero-service T=0 failure r_S=r_L=0; joint A=A_S+A_L without double weighting; joint normalized once).

## 4. Mechanism / asymmetric-update evidence (real logged diagnostics)

| Window | n | sign_conflict | TypeI | TypeII | other | asym_trigger | orig_clip_theory | std_clip | asym_specific | grad_diff | grad_cos | approx_KL | policy_entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| first500 | 500 | 0.49089060011942676 | 0.1710881518710191 | 0.059602449907112526 | 0.7693093982218684 | 0.059187773686305734 | 0.03802580944798301 | 0.02108395327428344 | 0.04269195362261147 | 0.05478800945371547 | 0.9730811202629892 | 0.005330238258290716 | 2.2553480564598827 |
| last500 | 500 | 0.5038193359375 | 0.1665859375 | 0.05872265625 | 0.77469140625 | 0.038353271484375 | 0.0433623046875 | 0.023474609375 | 0.019484619140625 | 0.10105820331796894 | 0.9880360202059918 | 0.003489333323065576 | 0.8800984622202813 |
| last1000 | 1000 | 0.49381640625 | 0.15646826171875 | 0.065724609375 | 0.77780712890625 | 0.0392261962890625 | 0.0434388427734375 | 0.023502197265625 | 0.0203646240234375 | 0.09555393668278697 | 0.9888618352247922 | 0.0036052001111599933 | 0.9459527682801708 |
| full | 6000 | 0.4820800535923631 | 0.14913651660107186 | 0.06743743850485681 | 0.7834260448940713 | 0.056486130719048316 | 0.054171905747571594 | 0.029910150035065315 | 0.03225504080268171 | 0.08320350030209694 | 0.9853095544949712 | 0.005017492136661889 | 1.604903810147057 |

### Ratio and value-loss diagnostics (last500 / full)

- ratio quantiles last500 mean: {"ratio_q10": 0.9055310351457447, "ratio_q25": 0.9713451991211624, "ratio_q50": 1.000521920580417, "ratio_q75": 1.0260332737453282, "ratio_q90": 1.0865764737725259}
- value losses full mean: VS=0.001003528333448183, VL=0.001690810078713226, value_loss=0.0012042739741620237, combined=0.0012042739741620237
- branch reward sums full mean: success=0.04808333333333333, latency=0.568412732708006; branch identity error max=1.1102230246251565e-16
- **Did PPO-F actually change conflict-sample updates?** `{"sign_conflict_present": true, "typeI_or_II_present": true, "asym_trigger_actual_mean": 0.056486130719048316, "orig_clip_theoretical_mean": 0.054171905747571594, "standard_clip_trigger_mean": 0.029910150035065315, "asym_specific_trigger_mean": 0.03225504080268171, "asym_objective_differs_mean": 0.03225504080268171, "policy_grad_diff_norm_mean": 0.08320350030209694, "policy_grad_cos_mean": 0.9853095544949712, "approx_kl_mean": 0.005017492136661889, "ratio_quantiles_last500": {"ratio_q10": 0.9055310351457447, "ratio_q25": 0.9713451991211624, "ratio_q50": 1.000521920580417, "ratio_q75": 1.0260332737453282, "ratio_q90": 1.0865764737725259}, "branch_identity_error_max": 1.1102230246251565e-16, "changed_conflict_sample_updates": true}`
  - This records only that asymmetric bounds were genuinely applied to a nonzero fraction of conflicting-advantage samples and changed logged policy-gradient direction/norm; it does not by itself prove closed-loop improvement, and closed-loop evaluation was cancelled by user directive.

## 5. Notes on requested PPO-F questions

- Whether PPO-F improves final reward / preserves SR / reduces latency is answered only on **training-episode** metrics above; there is no PPO-F Dev-300/C1/Val-Seen/closed-loop result.
- The SLE>0.4039 and closed-loop reward>0.7069 thresholds cannot be verified for PPO-F because those evaluations were not executed per user directive; no assumed improvement is claimed.
- Training metrics and closed-loop (Dev-300/Val-Seen) metrics are distinct and not interchangeable; all values here come from real training history rows.
