# EXT7000 断点恢复审计报告（K10-A-7000 / K11-A-7000）

- 生成时间：2026-12-21 10:38:30
- 审计任务数：10；可完整恢复：10/10；全部可恢复：**True**
- 原则：仅从原始真实 Episode 5000 `last.pt` 恢复；不使用 Dev-300 C1 best checkpoint；不从低于 5000 的断点开始；不重新初始化 Replay/Optimizer/RNG；原文件只读。

## 任务级断点与恢复能力

| 实验 | 算法 | 原始目录 | Checkpoint ep | SHA256 | History 行/连续性 | Global step / updates | Replay size/ptr | PPO buf rows | RNG 原始 GPU 索引 / cuda list len | 恢复能力 |
|---|---|---|---|---|---|---|---|---|---|---|
| K10-A | DQN | `K10-A/D_dqn` | 5000 | `30bf8ca3a5e8cb67…` | 5000 / True | 346035 / 86008 | 50000/46035 | - | 0 / 3 | **full_state_restore_complete** |
| K10-A | DDPG | `K10-A/D_ddpg` | 5000 | `f43ec6058366d7f0…` | 5000 / True | 348055 / 86514 | 50000/48055 | - | 1 / 3 | **full_state_restore_complete** |
| K10-A | TD3 | `K10-A/D_td3` | 5000 | `6cdee5a2edf4a08a…` | 5000 / True | 286191 / 71048 | 50000/36191 | - | 1 / 3 | **full_state_restore_complete** |
| K10-A | SAC | `K10-A/D_sac` | 5000 | `36acde0c5d5c47bc…` | 5000 / True | 270183 / 67046 | 50000/20183 | - | 2 / 3 | **full_state_restore_complete** |
| K10-A | PPO | `K10-A/D_ppo` | 5000 | `81d40075ec7e71bf…` | 5000 / True | 351598 / 172 | -/- | 0 | 2 / 3 | **full_state_restore_complete** |
| K11-A | DQN | `K11-A/D_dqn` | 5000 | `420a8e5df0360bb2…` | 5000 / True | 351048 / 87262 | 50000/1048 | - | 0 / 1 | **full_state_restore_complete** |
| K11-A | DDPG | `K11-A/D_ddpg` | 5000 | `9db4920142ba140e…` | 5000 / True | 348323 / 86581 | 50000/48323 | - | 0 / 1 | **full_state_restore_complete** |
| K11-A | TD3 | `K11-A/D_td3` | 5000 | `c392d4723354f442…` | 5000 / True | 283755 / 70439 | 50000/33755 | - | 0 / 1 | **full_state_restore_complete** |
| K11-A | SAC | `K11-A/D_sac` | 5000 | `2fcb30eeeaae8aab…` | 5000 / True | 271116 / 67280 | 50000/21116 | - | 0 / 1 | **full_state_restore_complete** |
| K11-A | PPO | `K11-A/D_ppo` | 5000 | `e06f4e95fcf23004…` | 5000 / True | 358629 / 176 | -/- | 0 | 0 / 1 | **full_state_restore_complete** |

## 完整训练状态核对（逐任务）

- **K10-A-7000_dqn**：policy keys=['q', 'qt']；optimizer keys=['opt']（state entries={'opt': 6}）；state keys=['np_rng', 'perm', 'perm_rng', 'ptr']；hist_sr=100且匹配最后100成功=True；reward α/β/λ/d_ref/γ=0.1/0.9/0.0/400.0/1.0；tasks/orders SHA匹配=True/True；q_SR prior匹配=N/A；errors=[]。
- **K10-A-7000_ddpg**：policy keys=['pi', 'pit', 'q', 'qt']；optimizer keys=['opt_pi', 'opt_q']（state entries={'opt_q': 6, 'opt_pi': 6}）；state keys=['np_rng', 'perm', 'perm_rng', 'ptr']；hist_sr=100且匹配最后100成功=True；reward α/β/λ/d_ref/γ=0.1/0.9/0.0/400.0/1.0；tasks/orders SHA匹配=True/True；q_SR prior匹配=N/A；errors=[]。
- **K10-A-7000_td3**：policy keys=['pi', 'pit', 'q1', 'q1t', 'q2', 'q2t']；optimizer keys=['opt_pi', 'opt_q']（state entries={'opt_q': 12, 'opt_pi': 6}）；state keys=['np_rng', 'perm', 'perm_rng', 'ptr']；hist_sr=100且匹配最后100成功=True；reward α/β/λ/d_ref/γ=0.1/0.9/0.0/400.0/1.0；tasks/orders SHA匹配=True/True；q_SR prior匹配=N/A；errors=[]。
- **K10-A-7000_sac**：policy keys=['ac', 'log_alpha', 'q1', 'q1t', 'q2', 'q2t']；optimizer keys=['opt_alpha', 'opt_pi', 'opt_q']（state entries={'opt_q': 12, 'opt_pi': 6, 'opt_alpha': 1}）；state keys=['np_rng', 'perm', 'perm_rng', 'ptr']；hist_sr=100且匹配最后100成功=True；reward α/β/λ/d_ref/γ=0.1/0.9/0.0/400.0/1.0；tasks/orders SHA匹配=True/True；q_SR prior匹配=N/A；errors=[]。
- **K10-A-7000_ppo**：policy keys=['ac']；optimizer keys=['opt']（state entries={'opt': 8}）；state keys=['np_rng', 'perm', 'perm_rng', 'ptr']；hist_sr=100且匹配最后100成功=True；reward α/β/λ/d_ref/γ=0.1/0.9/0.0/400.0/1.0；tasks/orders SHA匹配=True/True；q_SR prior匹配=N/A；errors=[]。
- **K11-A-7000_dqn**：policy keys=['q', 'qt']；optimizer keys=['opt']（state entries={'opt': 6}）；state keys=['np_rng', 'perm', 'perm_rng', 'ptr']；hist_sr=100且匹配最后100成功=True；reward α/β/λ/d_ref/γ=0.1/0.9/0.0/400.0/1.0；tasks/orders SHA匹配=True/True；q_SR prior匹配=True；errors=[]。
- **K11-A-7000_ddpg**：policy keys=['pi', 'pit', 'q', 'qt']；optimizer keys=['opt_pi', 'opt_q']（state entries={'opt_q': 6, 'opt_pi': 6}）；state keys=['np_rng', 'perm', 'perm_rng', 'ptr']；hist_sr=100且匹配最后100成功=True；reward α/β/λ/d_ref/γ=0.1/0.9/0.0/400.0/1.0；tasks/orders SHA匹配=True/True；q_SR prior匹配=True；errors=[]。
- **K11-A-7000_td3**：policy keys=['pi', 'pit', 'q1', 'q1t', 'q2', 'q2t']；optimizer keys=['opt_pi', 'opt_q']（state entries={'opt_q': 12, 'opt_pi': 6}）；state keys=['np_rng', 'perm', 'perm_rng', 'ptr']；hist_sr=100且匹配最后100成功=True；reward α/β/λ/d_ref/γ=0.1/0.9/0.0/400.0/1.0；tasks/orders SHA匹配=True/True；q_SR prior匹配=True；errors=[]。
- **K11-A-7000_sac**：policy keys=['ac', 'log_alpha', 'q1', 'q1t', 'q2', 'q2t']；optimizer keys=['opt_alpha', 'opt_pi', 'opt_q']（state entries={'opt_q': 12, 'opt_pi': 6, 'opt_alpha': 1}）；state keys=['np_rng', 'perm', 'perm_rng', 'ptr']；hist_sr=100且匹配最后100成功=True；reward α/β/λ/d_ref/γ=0.1/0.9/0.0/400.0/1.0；tasks/orders SHA匹配=True/True；q_SR prior匹配=True；errors=[]。
- **K11-A-7000_ppo**：policy keys=['ac']；optimizer keys=['opt']（state entries={'opt': 8}）；state keys=['np_rng', 'perm', 'perm_rng', 'ptr']；hist_sr=100且匹配最后100成功=True；reward α/β/λ/d_ref/γ=0.1/0.9/0.0/400.0/1.0；tasks/orders SHA匹配=True/True；q_SR prior匹配=True；errors=[]。

## 原始文件与脚本版本

- 当前仓库 HEAD（审计时）：`4fbe152f9eedf4766d98fa43cb923480d9447cef`。
- 原始 checkpoint 未嵌入 git commit 字段；`original_git_commit` 记录原始 trainer 脚本所在提交（`git log -1 -- <script>`），并记录原始 trainer/extension trainer 脚本及 effective_config 的 SHA256。
- K10-A 五个任务使用扩展目录中最小兼容副本（仅路径 + 3-GPU CUDA RNG 列表到单可见 GPU 的等价映射）；K11-A DQN/DDPG/PPO 使用原 `train_p9k11.py`，TD3 使用原 `ext_train.py`，SAC 使用只修复 tensor `log_alpha` 恢复与 RNG 兼容的副本。补丁差异见 `diagnostics/ext7000_trainer_patch.diff`。
- K10-A 原始进程可见 3 张 GPU，checkpoint 保存 3 个 CUDA RNG 状态；各任务原始使用设备索引按历史 gpu 字段确定：DQN=0、DDPG/TD3=1、SAC/PPO=2。扩展续训以单可见 GPU 运行，将原始使用设备的 RNG 状态原样恢复到逻辑设备 0；无额外随机采样。
- PPO：原始 Episode 5000 于训练末尾完成 final residual update 并清空 rollout buffer，故 `ppo_buf.rows_raw=0` 与原始已完成 rollout 边界一致（last history rollout_buffer_size 记录上述表/JSON）。不存在未完成 rollout 丢失。

## 历史保护承诺与基线

- 原始 `/data/citynav_mec/runs/p9_k/k10/K10-A/`、`/data/citynav_mec/runs/p9_k/k11/K11-A/`、`/data/citynav_mec/runs/p9_k/k11a_ext/K11-A/` 仅读取；本实验所有输出写入独立目录 `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/`。
- 续训前原 checkpoint/history SHA 已记录于 JSON；正式训练后再次核验原文件 SHA 不变。
