# K12-Joint-DDPG-Hyperparam 最终13项汇报

- 时间：2027-01-01 18:47:00（北京时间）
- 运行状态：H1/H2/H3全部训练完成、Stage2分析/9图/报告完成；进度：新增18000/18000 Episode（H1/H2/H3各6000），H0只读复用；当前阶段：最终验收/推送/清理；ETA：已结束。

1. **H0-H3完整配置矩阵与单变量控制**：H0 B64-LR5e-5（K12-Joint-C原训练只读复用）；H1 B128-LR5e-5；H2 B64-LR1e-4；H3 B128-LR1e-4；hidden [256,256]、state159、12维actor、ReLU/Adam/Replay50000/warmup2000/update_every4/gamma1/tau0.005/eps1→0.05 over4000/grad_clip1.0/seed42/1000任务×6轮/K10-A奖励一致；配置差异审计=True。
2. **训练完成情况**：H1/H2/H3均fresh完成6000/6000 Episode（共18000），无预训练加载/中途重启续训；history连续1–6000；H0未重训且SHA与Stage0审计一致。
3. **四组末500轮核心指标**：H0 Reward=0.790536, SR=51.8000%, L=70.7948ms, SLE_train=0.435489；H1 0.790045/51.8000%/70.4941ms/0.435839；H2 0.792012/54.8000%/71.7310ms/0.459556；H3 0.785090/51.6000%/72.2170ms/0.432156。
4. **末500轮平均奖励最高配置**：H2 B64-LR1e-4；奖励排序（末500）：H2 B64-LR1e-4 (0.792012) > H0 B64-LR5e-5 (0.790536) > H1 B128-LR5e-5 (0.790045) > H3 B128-LR1e-4 (0.785090)。
5. **SR与成功单步时延权衡**：SR排序=H2 B64-LR1e-4 (54.800000) > H0 B64-LR5e-5 (51.800000) > H1 B128-LR5e-5 (51.800000) > H3 B128-LR1e-4 (51.600000)；成功单步时延从低到高排序=H1 B128-LR5e-5 (70.494072) > H0 B64-LR5e-5 (70.794845) > H2 B64-LR1e-4 (71.731023) > H3 B128-LR1e-4 (72.216971)。
6. **SLE_train最高配置**：H2 B64-LR1e-4；排序=H2 B64-LR1e-4 (0.459556) > H1 B128-LR5e-5 (0.435839) > H0 B64-LR5e-5 (0.435489) > H3 B128-LR1e-4 (0.432156)。
7. **稳定性及Q值/梯度诊断**：M200末1000 std H0=0.005559, H1=0.005874, H2=0.003594, H3=0.006197；全程MaxDD H0/H1/H2/H3=0.023760/0.024559/0.024443/0.024863；数值发散/硬坍塌/后期持续退化标记见acceptance与stability CSV；H0 TD error字段不可用如实标注；H1/H2/H3末500 mean_td_error H0/H1/H2/H3=—/0.003130/0.003406/0.003376；grad norm详见报告。
8. **MEC/功率/带宽资源与UAV能耗**：末500平均功率 H0/H1/H2/H3=0.182216/0.180161/0.196117/0.181185 W；平均带宽=9.812432/9.812919/9.689593/9.711878 MHz；JointSat95=0.8348/0.8163/0.9060/0.8061；平均任务能耗=19542.84/19963.55/17937.98/18202.54 J；约束/越界计数见报告第9章。
9. **收敛效率与样本效率**：稳定200窗口起始Ep（阈值0.75/0.78/0.79）：H0=3471；详见 `training/convergence_efficiency_all_groups.csv`；总训练耗时(s) H0/H1/H2/H3=18972.7/22234.7/21473.9/21166.2（受GPU并发影响仅描述性参考）。
10. **2×2交互作用及主效应**：末500 Reward ΔB@5e-5=-0.000490, ΔB@1e-4=-0.006921, ΔLR@B64=+0.001476, ΔLR@B128=-0.004955, Effect_B=-0.003706, Effect_LR=-0.001739, Interaction=-0.006431；SR/时延/SLE/资源等10指标完整结果见 `training/interaction_analysis.csv`；单seed描述性分析。
11. **后续C1/Val-Seen候选与改进起点建议**：按末500 SLE_train最高=H2 B64-LR1e-4、Reward最高=H2 B64-LR1e-4；建议优先以对应优势配置作为后续验证/改进候选，同时保留H0原始基线；本次未执行C1/Val-Seen，实际闭环优势待验证。
12. **异常及自动恢复情况**：RECOVERY_LOG事件条目=6（详见 `RECOVERY_LOG.md`，含H1/H2首次启动import配置缺失已修复后fresh重启、watchdog重复reporter修复、GPU显存诊断与nvidia-smi采样补充、H0历史字段不可用如实标注等）；无影响结果正确性的未修复故障。
13. **GitHub最终commit、报告/图片链接、验收与清理**：最终commit `3be8403ab2f33ef49a64200bbd016d557e3b2352`（remote_verified=True，tree_match=True，检查文件数=139）；分支 `exp/citynav-mec-fixed50m-topdown`；最终报告 `experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_ddpg_hyperparam/K12_JOINT_DDPG_HYPERPARAM_FINAL_REPORT.md`；Figure1–9位于 `plots/figures/`（PNG+PDF），源数据 `plots/source/`，绘图代码 `scripts/h_plots.py`；验收 21/21 PASS，状态=final_passed_remote_verified；服务器清理=将在验收+远端验证后由h_cleanup.py执行，仅停止本实验自有服务，保留全部结果/日志/checkpoint。
