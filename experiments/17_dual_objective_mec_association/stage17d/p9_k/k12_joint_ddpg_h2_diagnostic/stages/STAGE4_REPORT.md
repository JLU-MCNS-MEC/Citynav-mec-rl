# Stage 4 报告：诊断6 DDPG-D早期坍塌辅助诊断 + Fig7

## 核心结果
- 坍塌判定：Ep500（最早保存）已坍塌并持续至Ep6000；判据 max_node_share>=0.95 & entropy<=0.01 & raw_u_p<=-0.99。
- Ep500：node3占比0.9956、max_node_share0.9956、entropy1.088e-4、raw_u_p≤-0.9999999比例99.89%、P=条件下界100%、B=条件下界99.86%、P均值0.050W、B均值2.925MHz；Ep1000起raw_u_p/b精确-1比例100%、P/B条件边界相等100%、entropy3.07e-7；Ep6000 entropy8.57e-10、gap27.16、node3占比0.9956、node9 0.0044。res_head权重/偏置Ep500→1000变化0.00576，之后所有checkpoint完全相同（冻结于Ep1000；tanh饱和梯度消失）。
- 实际训练窗口：epsilon 0.941→0.05；实际exploration_flag比例0.939→0.047；实际max_node_share 0.200→0.955，实际动作集中度随探索衰减升高，确定性坍塌被探索掩盖。
- Critic资源敏感性（128状态×9×9 P/B网格）：Q_joint与-时延状态均值相关0.845-0.929（全正）；Ep6000 corr0.904、状态负相关比例0.008、dQ/dP均值0.509（负状态10.2%）、dQ/dB均值1.32e-8（负状态1.6%）；B方向正确但dB极小。
- 梯度审计（113199更新）：分组非零更新descent·g_final>0比例 shared85.97%、mec66.09%、power96.62%、bandwidth99.90%；全部更新比例（含零梯度）shared72.47%、mec60.23%、power6.91%、bandwidth5.43%；Stage2起power/bandwidth梯度均值0。代码确认 `actor_update_coordinated` 将上升梯度g_final直接写p_.grad后标准Adam.step无负号；投影公式、autograd.grad、分组、scatter、clip、soft_update、dual critic与reward分解实现均正确；`_descent_flat_group.whole`漏负号是诊断日志bug。
- Ep299恢复审计：存在数值边界崩溃与Ep200恢复记录；history 1-6000连续无重复，D replay buffer全量映射无损坏/重复证据；无映射/恢复异常支持；无Ep500前checkpoint无法排除时间巧合。
- 原因：A（符号实现错误）+C（tanh饱和冻结）直接证据最强且相互强化；B不支持为主要；D可能次要；E未获支持；F无证据；G无同超参无投影对照不能宣称单一原因。

## 图
Figure 7（2×3）：确定性MEC最大选择比例、功率条件/全局下界、带宽下界、熵与logit间距（对数轴）、Critic资源敏感性反例比例、探索调度与实际/确定性集中度。

## 文件
`diagnostics/d6_ddpg_d_collapse.json`, `d6_checkpoint_actor_stats.csv`, `d6_critic_sensitivity_by_checkpoint.csv`, `d6_output_layer_trajectory.csv`, `d6_actual_training_windows.csv`; `plots/fig7_ddpg_d_collapse_diagnosis.{png,pdf}`及source。
