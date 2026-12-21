# DQN_IMPLEMENTATION_AUDIT — K10-A-DQN / K11-A-DQN 历史 DQN 真实实现审计

生成时间：2026-12-21（Asia/Shanghai）
仓库：`/home/zhangty/workspaces/Citynav-mec-rl`
分支：`exp/citynav-mec-fixed50m-topdown`
本地 HEAD：`80bb40e1a7f70d53c2098565360b496a6b1a6570`
远端最新提交（GitHub API 核验）：`80bb40e1a7f70d53c2098565360b496a6b1a6570`（与本地 HEAD 一致；本地工作区已有其他未提交修改，本次不回滚、不覆盖这些修改，只新增 `dqn_comparison/` 相关文件）

## 一、审计结论（先给出结论）

1. **原始算法名称**：历史实验中的 DQN（K10-A、K11-A、EXT7000 续训沿用同一实现）。
2. **实际算法名称**：**DDQN（Double DQN）**。
   - 网络：普通 Q 网络 `QNet17`（无 Dueling Value/Advantage 分支）。
   - 目标值：`updates_p9.py::dqn_target` 使用**在线网络** `ag["q"](s2)` 在可行动作掩码下选 `a_star`，再用**目标网络** `ag["qt"](s2)` 评估该动作，即 Double DQN 目标。
3. **是否具备 Double 机制**：是。K10-A 原始入口、K11-A 原始入口、EXT7000 续训入口均实际调用 `dqn_update_p9`，内部调用 `dqn_target`。
4. **是否具备 Dueling 结构**：否。`QNet17` 是 `Linear(159,256)-ReLU-Linear(256,256)-ReLU-Linear(256,10)` 的普通 Q 网络，没有 Value head、Advantage head、advantage中心化或等价结构。`ActorCritic17` 中的 `v` 分支属于 Actor-Critic/PPO/DDPG/TD3/SAC 的 critic，不是 QNet17 的 Dueling 分支，不能误判为 Dueling DQN。
5. **历史 checkpoint 的兼容性**：历史 checkpoint 中 `policy.q`/`policy.qt` 的 state_dict 键为 `net.0.weight/bias`、`net.2.weight/bias`、`net.4.weight/bias`；属于普通 `QNet17`，与本次 **Standard DQN** 的普通 Q 网络结构兼容，但与 **Dueling DQN** 结构不兼容（Dueling 新增 value head，参数名与形状不同）。按指令不加载任何历史 DRL 权重作为新训练初始化，历史 checkpoint 仅作为历史 DDQN 结果与后续筛选复用。
6. **本次需要新增训练的算法（4 个新增任务）**：
   - K10-A-DQN / Standard DQN：0→6000 Episode（新增训练）
   - K10-A-DQN / Dueling DQN：0→6000 Episode（新增训练）
   - K11-A-DQN / Standard DQN：0→6000 Episode（新增训练）
   - K11-A-DQN / Dueling DQN：0→6000 Episode（新增训练）
   - **DDQN 直接复用已有 K10-A、K11-A DQN 训练结果（Episode 1–6000）**，不重新训练已有的等价算法；本次不新增 Dueling DDQN，不设置 K13，不开展其他实验。
7. **本次双卡并行分配（实际可用 GPU 核验后）**：选择 GPU0、GPU1（当前均为空闲，无其他用户计算进程；GPU2 有 `gnome-remote-desktop-daemon` 约 506 MiB，按“只使用两张卡、不使用第三张卡”的要求不启用 GPU2）：
   - GPU0：K10-A-DQN / Standard DQN、K11-A-DQN / Standard DQN
   - GPU1：K10-A-DQN / Dueling DQN、K11-A-DQN / Dueling DQN
8. **初步预计完成时间**：依据 EXT7000 中 DQN 单进程约 26–30 ep/min（同卡 2 进程）估算，6000 Episode 约 3.3–3.9 小时；正式启动后由持久化 ops 按真实吞吐量动态更新 ETA。首次进度汇报将在训练启动后按 30 分钟周期输出，并配置服务器持久化报告与定时唤醒。

## 二、实际训练入口与运行时加载路径

通过 Python `inspect.getfile()`/`module.__file__` 在历史 trainer 使用的 sys.path 下实际导入确认：

| 项目 | 实际路径 |
|---|---|
| K10-A 原始训练入口 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/train_p9k10.py` |
| K11-A 原始训练入口 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/train_p9k11.py` |
| EXT7000 K10-A 续训入口（DQN 使用） | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10a_k11a_extended_training_7000/scripts/ext7000_k10_base_train.py`（原 `train_p9k10.py` 的最小 RNG 兼容副本） |
| EXT7000 K11-A 续训入口（DQN 使用） | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11_expert_quality_prior/scripts/train_p9k11.py` |
| 网络代码 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17c/nets17.py`（`nets17.QNet17`） |
| Agent 构造 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9/scripts/updates_p9.py::make_agents_p9` → `train_p7.py::make_agents` |
| DQN 目标值更新 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9/scripts/updates_p9.py::dqn_target` + `dqn_update_p9` |
| 动作选择 / epsilon | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p7/train_p7.py::act`；`stage17d/p6/train_p6.py::epsilon` |
| Replay / N-step / episode 采集 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/scripts/k10_common.py`（`K10Replay`, `K10NStep`, `run_episode_k10`） |
| 训练配置 | `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17c/train_config.json` |
| 任务/顺序文件 | `.../stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json`、`round_orders.json` |

## 三、目标值更新代码证据（Double DQN）

`stage17d/p9/scripts/updates_p9.py` 行 25–30：

```python
def dqn_target(ag, bs2, bm2, br, bd, gamma=1.0):
    with torch.no_grad():
        live = (bd < 0.5) & (bm2.sum(1) > 0.5)
        a_star = ag["q"](bs2).masked_fill(bm2 < 0.5, -1e18).argmax(1)   # 在线网络选择
        nxt = ag["qt"](bs2).gather(1, a_star[:, None]).squeeze(1)        # 目标网络评价
        return br + gamma * torch.where(live, nxt, torch.zeros_like(nxt))
```

行 46–64 `dqn_update_p9` 调用的目标是：

```python
tgt = dqn_target(ag, s2, m2, r, d, gamma)
q = ag["q"](s).gather(1, a[:, None]).squeeze(1)
loss = F.smooth_l1_loss(q, tgt)
```

实际调用链确认：
- K10-A 原始入口 `train_p9k10.py` 行 17 导入 `dqn_update_p9`，行 272 调用 `last = dqn_update_p9(ag, replay, args.device, 1.0, cfg)`；
- K11-A 原始入口 `train_p9k11.py` 行 23 导入 `dqn_update_p9`，行 335 调用 `last = dqn_update_p9(ag, replay, args.device, 1.0, cfg)`；
- EXT7000 K10-A 续训副本 `ext7000_k10_base_train.py` 行 20 导入、行 291 调用 `dqn_update_p9`；K11-A EXT7000 DQN 使用原始 `train_p9k11.py` 同一路径；
- `train_p7.py` 行 45–53 的 `make_agents("dqn", ...)` 构造 `q` 和 `qt`：均为 `QNet17(state_dim=state_dim, hidden=cfg["hidden"])`，且 `qt.load_state_dict(q.state_dict())`，不是 Dueling 网络。

因此历史 DQN 实际是 **普通 Q 网络 + Double 目标更新 = DDQN**。

## 四、网络结构审计（无 Dueling 结构）

`stage17c/nets17.py` 行 21–32：

```python
class QNet17(nn.Module):
    def __init__(self, state_dim: int = STATE17_DIM, hidden: int = 256, n_act: int = N_ACT):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_act))
    def forward(self, x):
        return self.net(x)
```

运行时参数核验（`state_dim=159`, `hidden=256`, `n_act=10`）：
- `net.0.weight (256,159)` 40704；`net.0.bias (256,)` 256；
- `net.2.weight (256,256)` 65536；`net.2.bias (256,)` 256；
- `net.4.weight (10,256)` 2560；`net.4.bias (10,)` 10；
- 总参数量 **109,322**；forward 输出 `(batch, 10)`；无 Value/Advantage 分支、无 advantage 中心化。
- 历史 checkpoint 的 `policy["q"]`/`policy["qt"]` 键与上述完全一致。

## 五、超参数、探索、N-step、动作掩码与奖励实现

- 配置（`stage17c/train_config.json` + trainer 覆盖）：
  - `state_dim=159`，`n_act=10`，`hidden=256`
  - `batch=128`，`warmup=2000`，`replay_cap=50000`
  - `lr_dqn=1e-4`，optimizer=Adam；学习率调度：`frac=min((ep-1)/(schedule-1),1)`，`schedule=4000`，DQN lr 从 `1e-4` 线性降至 `3e-5`（Ep≥4000 到下限；延长至6000不重置）
  - `gamma=1.0`，`target_sync_steps=200`（每 200 次 critic update 将 `q.state_dict()` 复制到 `qt`）
  - `update_every=4`（global_step 每 4 步更新一次；warmup=2000 transitions 后开始更新）
  - `N-step = 5`（`K10NStep(5, replay)`，gamma=1.0 的 undiscounted 5-step sum；episode terminal 时把剩余窗口全部退化为终止窗口；目标网络只在可行动作掩码内选择/评价，termination/no-feasible 不 bootstrap）
  - 探索：epsilon-greedy，`epsilon(ep, total=4000)=max(0.05, 1.0 - 0.95*(ep-1)/(total-1))`（`train_p6.py` 行 53–54），`train_p7.act` 用 `uniform_feasible(mask)` 探索，按可行动作掩码选择动作；Ep≥4000 epsilon=0.05 固定
  - 动作掩码：`Q(s,a)` 在可行动作掩码内 `masked_fill(mask<0.5, -1e18)` 后 `argmax`；无可行动作返回 `None`，环境按原始规则终止，不伪造服务；`run_episode_k10` 中无可行/提前终止路径原有处理不变
  - 奖励（`k10_common.K10Reward`）：`R_i = 0.1*S_i + 0.9*(1 - L_i/400)`，`L_i` 为任务平均单步服务时延，`zero-service T=0 failure -> R_i=0`；K10-A/K11-A 完全相同，未改权重/分母/门控/失败惩罚/累积时延等
  - 种子：42；任务采样顺序：原 `train1000_tasks.json` + `round_orders.json`，所有算法相同任务序列
  - Checkpoint 原有格式：policy `q`/`qt`、optimizers、replay（含 RNG）、K10Replay numpy RNG、torch/CUDA/numpy/python RNG、state（perm/ptr/perm_rng）、hist_sr、episode/global_step/updates/critic_updates、config、state_mode/state_dim、predictor_sha；K10RNG 兼容补丁仅用于 EXT7000 的 3-GPU→单可见 GPU 恢复。

## 六、历史 DDQN 数据复用核验（Episode 1–6000）

| 实验组 | 原始 0→5000 日志 | EXT7000 合并 1→7000 日志 | 前6000条 SHA256 | 状态 |
|---|---|---|---|---|
| K10-A-DQN (DDQN复用) | `/data/citynav_mec/runs/p9_k/k10/K10-A/D_dqn/history.jsonl` | `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K10-A-7000/dqn/history_1_7000.jsonl` | `cdc65eecc7e4cc9dbb02242dd917a3bdc0ab6aeec8d6ec04be4a5896db20d6fa` | 7000行连续，前5000行逐字节等于原日志；1–6000连续无重复/缺失；reward identity max err 1.22e-15 |
| K11-A-DQN (DDQN复用) | `/data/citynav_mec/runs/p9_k/k11/K11-A/D_dqn/history.jsonl` | `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/K11-A-7000/dqn/history_1_7000.jsonl` | `51626d1f84ce744496073de87c81b90d5ddac556cb2e67ade615f6c78a6c120c` | 7000行连续，前5000行逐字节等于原日志；1–6000连续无重复/缺失；reward identity max err 1.28e-15 |

- 历史 0→5000 与 EXT7000 5000→7000 真实续训的衔接核验：EXT7000 从原始 Episode 5000 `last.pt` 全状态恢复（policy/optimizer/replay/RNG/state/hist_sr），无状态重置；`schedule=4000` 学习率/epsilon 轨迹在 Ep5000 与 Ep5001 已到下限（DQN lr=3e-5、epsilon=0.05），延长到6000 与从 0 直接训练到6000 的同等 episode 调度一致。
- 原始日志路径、SHA256、Git 提交、trainer 脚本 SHA256 已记录于 `diagnostics/dqn_history_reuse_audit.json`；**不修改** `/data/citynav_mec/runs/p9_k/k10a_k11a_extended_training_7000/` 及原始 5000 Episode 目录与 checkpoint。
- 历史原始训练代码 Git 提交（来自 EXT7000 resume audit）：K10-A `0132cde59386756515de571f19c75b818b5c5fa2`；K11-A `fe38ec56048f4184a0ea52724ca6ab6c4c68e0ac`。

## 七、本次新增实现与变量控制

- 新增实现文件：
  - `scripts/dqn_nets.py`：`StandardQNet` 复用 `nets17.QNet17`；新增 `DuelingQNet17`（共享原 QNet17 前两层 `Linear(159,256)-ReLU-Linear(256,256)-ReLU`，独立 Value head `Linear(256,1)` 与 Advantage head `Linear(256,10)`，`Q=V+A-mean(A)`，随后按原规则 masked argmax/动作掩码）。
  - `scripts/dqn_compare_train.py`：统一训练入口，按 `variant=K10-A|K11-A`、`dqn_variant=standard|dueling` 从 Episode 0 随机初始化独立训练 6000 Episode；只改变 DQN 目标值更新方式（Standard 用目标网络同时选择与评估，Dueling 使用 Dueling 网络 + Standard 目标更新）和网络结构；DDQN 不新增训练。
  - 其余配置、奖励、状态构造、动作空间、任务顺序、epsilon/lr、Replay/N-step、batch/optimizer/warmup/target sync、环境、种子与历史完全一致。
- 参数量差异：Standard QNet17 **109,322**；Dueling QNet17 共享层 106,752 + Value head 257 + Advantage head 2,570 = **109,579**（增加 257 参数，唯一结构差异为独立 value head；advantage head 与普通输出层形状/参数量相同）。详细记录于 `DQN_CONFIG_IDENTITY_AUDIT.md` 与 `DQN_UNIT_TEST_REPORT.md`。

## 八、历史 checkpoint 兼容性与初始化

- 历史 DDQN checkpoint 的 `q`/`qt` keys `net.0.*`, `net.2.*`, `net.4.*` 可加载进普通 `QNet17`（Standard 网络类），因此后续可对历史 DDQN 与新增 Standard 权重做结构对照；但本次 4 个新任务全部从 Episode 0 随机初始化，**不加载任何已有DRL权重**。
- 历史 checkpoint 不能直接加载到 `DuelingQNet17`（缺少 `value_head`/`advantage_head` 键），新 Dueling checkpoint 会带 `dqn_variant="dueling"` 与 `network="DuelingQNet17"` 元数据；不得混用。
- 历史原始实验结果与 checkpoint 保持不变。

## 九、审计结论摘要（给用户）

历史 DQN = **普通 QNet17 + Double 目标更新 = DDQN**；无 Dueling 结构。本次复用 K10-A、K11-A 历史 DQN 1–6000 数据作为 DDQN，新增 **K10-A Standard DQN、K10-A Dueling DQN、K11-A Standard DQN、K11-A Dueling DQN** 共 4 个任务 × 6000 Episode = 24,000 Episode。计划使用 GPU0/GPU1 双卡并行，每卡2进程；不新增 Dueling DDQN、不新增 K13、不做闭环验证。
