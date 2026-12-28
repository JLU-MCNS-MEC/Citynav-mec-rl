# K11-A PPO-F — Training-Only Analysis and Mechanism Audit

- Generated: 2026-12-28 14:03:32
- Status: **IN PROGRESS 3766/6000 (not final)**; DONE marker=False
- Scope (user directive 2026-12-28): PPO-F is **training-only**; C1/Dev-300 screening and Val-Seen/Val-Unseen/Test closed-loop are cancelled/not executed. No closed-loop claim is made.
- Hyperparameters: [256,256] shared trunk ReLU dual value heads, actor/critic Adam, LR linear 5e-4→1e-4 over Ep1–4000 then 1e-4, seed42, fresh Ep0, 6000 episodes; PPO rollout 2048/minibatch128/epochs4/clip0.2/entropy0.001/value_loss_coef0.5, GAE lambda0.99, gamma1, grad clip1.0.

## 1. Training metrics (real history)

- M100: Reward=0.6433312170913915, SR%=48.0, L(ms)=132.80571861065874, SLE_train=0.3365698239004885, n=100
- M200: Reward=0.6391711873776861, SR%=49.0, L(ms)=135.12513892556686, SLE_train=0.34102453433456253, n=200
- First500: Reward=0.5474084200997268, SR%=45.6, L(ms)=174.66855463379792, SLE_train=0.27679006294572334, n=500
- Last100: Reward=0.6433312170913915, SR%=48.0, L(ms)=132.80571861065874, SLE_train=0.3365698239004885, n=100
- Last200: Reward=0.6391711873776861, SR%=49.0, L(ms)=135.12513892556686, SLE_train=0.34102453433456253, n=200
- Last500: Reward=0.6224309847138602, SR%=44.4, L(ms)=138.9428286804183, SLE_train=0.3051961141482621, n=500
- Last1000: Reward=0.6190374511212553, SR%=46.5, L(ms)=142.52387999096615, SLE_train=0.31588439055945167, n=1000
- Last row diagnostics: {"episode": 3766, "learning_rate": 0.0001234058514628657, "policy_entropy": 1.4191758017987013, "asym_trigger": 0.05810546875, "typeI_frac": 0.150390625, "typeII_frac": 0.0517578125, "sign_conflict_frac": 0.5390625, "orig_clip_theory": 0.057373046875, "approx_kl": 0.005296496130313532, "policy_entropy_pf": 1.4191758017987013, "policy_grad_diff": 0.12098779165535234, "loss_vs": 0.001267741998162819, "loss_vl": 0.0011369017220204114, "value_loss": 0.0010646588634699583}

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
| last500 | 500 | 0.4707158203125 | 0.16387109375 | 0.0638818359375 | 0.7722470703125 | 0.057725341796875 | 0.051282958984375 | 0.0286513671875 | 0.034340576171875 | 0.11057007557997713 | 0.982390771356839 | 0.004897442855908623 | 1.4951235848292708 |
| last1000 | 1000 | 0.47826220703125 | 0.15377978515625 | 0.06780859375 | 0.77841162109375 | 0.057052734375 | 0.0527552490234375 | 0.0296212158203125 | 0.032969482421875 | 0.09841428354830833 | 0.9846509332197434 | 0.004959538829964119 | 1.5796649824324995 |
| full | 3766 | 0.4798162275053519 | 0.14997930325127107 | 0.06846834651792882 | 0.7815523502308 | 0.06591594349996655 | 0.06107448529903666 | 0.03412049793450629 | 0.038446627997892696 | 0.07742003948764431 | 0.9831635778771074 | 0.005730924780914336 | 1.9028179436575163 |

### Ratio and value-loss diagnostics (last500 / full)

- ratio quantiles last500 mean: {"ratio_q10": 0.8813432287704199, "ratio_q25": 0.9395087978858501, "ratio_q50": 0.9991512909829616, "ratio_q75": 1.0573328554034234, "ratio_q90": 1.1204210420176386}
- value losses full mean: VS=0.001018149280484956, VL=0.0021391998129034633, value_loss=0.0013824766810345674, combined=0.0013824766810345674
- branch reward sums full mean: success=0.04912373871481678, latency=0.5460267022795703; branch identity error max=1.1102230246251565e-16
- **Did PPO-F actually change conflict-sample updates?** `{"sign_conflict_present": true, "typeI_or_II_present": true, "asym_trigger_actual_mean": 0.06591594349996655, "orig_clip_theoretical_mean": 0.06107448529903666, "standard_clip_trigger_mean": 0.03412049793450629, "asym_specific_trigger_mean": 0.038446627997892696, "asym_objective_differs_mean": 0.038446627997892696, "policy_grad_diff_norm_mean": 0.07742003948764431, "policy_grad_cos_mean": 0.9831635778771074, "approx_kl_mean": 0.005730924780914336, "ratio_quantiles_last500": {"ratio_q10": 0.8813432287704199, "ratio_q25": 0.9395087978858501, "ratio_q50": 0.9991512909829616, "ratio_q75": 1.0573328554034234, "ratio_q90": 1.1204210420176386}, "branch_identity_error_max": 1.1102230246251565e-16, "changed_conflict_sample_updates": true}`
  - This records only that asymmetric bounds were genuinely applied to a nonzero fraction of conflicting-advantage samples and changed logged policy-gradient direction/norm; it does not by itself prove closed-loop improvement, and closed-loop evaluation was cancelled by user directive.

## 5. Notes on requested PPO-F questions

- Whether PPO-F improves final reward / preserves SR / reduces latency is answered only on **training-episode** metrics above; there is no PPO-F Dev-300/C1/Val-Seen/closed-loop result.
- The SLE>0.4039 and closed-loop reward>0.7069 thresholds cannot be verified for PPO-F because those evaluations were not executed per user directive; no assumed improvement is claimed.
- Training metrics and closed-loop (Dev-300/Val-Seen) metrics are distinct and not interchangeable; all values here come from real training history rows.
