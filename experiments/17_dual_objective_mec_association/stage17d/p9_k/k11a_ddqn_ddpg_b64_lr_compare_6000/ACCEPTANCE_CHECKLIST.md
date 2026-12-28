# 验收清单 — K11-A-DDQN-DDPG-B64-LR-Compare-6000

- 生成时间（北京时间）：2026-12-28 14:14:23
- 结果：**21/21 项通过**；all_pass=True
- 最终报告：`K11A_DDQN_DDPG_B64_LR_COMPARE_6000_FINAL_REPORT.md`
- 完成清单：`K11A_DDQN_DDPG_B64_LR_COMPARE_6000_COMPLETION_MANIFEST.json`
- GitHub branch: `exp/citynav-mec-fixed50m-topdown`, results_commit: `cb3fcc60e15adb5200b007b86a5088af5c3bf4c6`, remote_verified=True

| 编号 | 验收项 | 通过 | 证据 |
|---|---|---|---|
| A01 | D1 K11-A-DDQN-B64-LR5e5-6000 完成6000 Episode且审计通过 | ✅ | rows=6000, contiguous=True, audit_pass=True, errors=[] |
| A02 | D2 K11-A-DDPG-B64-LR5e5-6000 完成6000 Episode且审计通过 | ✅ | rows=6000, contiguous=True, audit_pass=True, errors=[] |
| A03 | D3 K11-A-DDQN-B64-LR1e3-6000 完成6000 Episode且审计通过 | ✅ | rows=6000, contiguous=True, audit_pass=True, errors=[] |
| A04 | D4 K11-A-DDPG-B64-LR1e3-6000 完成6000 Episode且审计通过 | ✅ | rows=6000, contiguous=True, audit_pass=True, errors=[] |
| A05 | 真实学习率审计通过（history逐条、updates、checkpoint优化器组） | ✅ | D1:lr_dev=0,upd_lr_dev=0,pass=True; D2:lr_dev=0,upd_lr_dev=0,pass=True; D3:lr_dev=0,upd_lr_dev=0,pass=True; D4:lr_dev=0,upd_lr_dev=0,pass=True |
| A06 | Batch Size 64审计通过（history/updates/checkpoint） | ✅ | D1:batch_dev=0,upd_batch_dev=0; D2:batch_dev=0,upd_batch_dev=0; D3:batch_dev=0,upd_batch_dev=0; D4:batch_dev=0,upd_batch_dev=0 |
| A07 | D1/D2 严格续训审计通过（Ep1–5000原样继承SHA一致，仅Ep5001–6000新增；policy/optimizer/replay/RNG/state恢复） | ✅ | D1:prefix_match=True,src_sha=3415cccf05c1; D2:prefix_match=True,src_sha=ca5d0292e4ef |
| A08 | D3/D4 全新训练审计通过（Episode0随机初始化，无历史权重/replay/RNG继承） | ✅ | D3:fresh={"experiment_name": "K11-A-DDQN-DDPG-B64-LR-Compare-6000", "task_name": "K11-A-D; D4:fresh={"experiment_name": "K11-A-DDQN-DDPG-B64-LR-Compare-6000", "task_name": "K11-A-D |
| A09 | 四组完整训练日志（history+updates） | ✅ | D1:history=6000,updates=102758; D2:history=6000,updates=90850; D3:history=6000,updates=98340; D4:history=6000,updates=93162 |
| A10 | 每任务轻量导出（gzip历史/updates、config、审计、checkpoint清单与SHA） | ✅ | ddqn_5e5:missing=[]; ddpg_5e5:missing=[]; ddqn_1e3:missing=[]; ddpg_1e3:missing=[] |
| A11 | 窗口统计与训练分析CSV完整；历史对照仅用真实日志（Original/B128=5000，PPO=6000，新四组=6000） | ✅ | missing=[]; ns={'b64_lr5e5_ddqn': 6000, 'b64_lr5e5_ddpg': 6000, 'b64_lr1e3_ddqn': 6000, 'b64_lr1e3_ddpg': 6000, 'orig_ddqn': 5000, 'orig_ddpg': 5000, 'b128_lr1e4_ddqn': 5000, 'b128_lr1e4_ddpg': 5000, 'b128_lr1e4_td3': 5000, 'b128_lr1e4_sac': 5000, 'original_ppo': 6000} |
| A12 | 图1–6（含图1固定0.5–1.0版本）PNG≥300dpi与矢量PDF完整 | ✅ | figs=['fig1', 'fig1_reward_ylim_0.5_1.0', 'fig2', 'fig3', 'fig4', 'fig5', 'fig6']; png_dpi={'fig1': 319.9892, 'fig1_reward_ylim_0.5_1.0': 319.9892, 'fig2': 319.9892, 'fig3': 319.9892, 'fig4': 319.9892, 'fig5': 319.9892, 'fig6': 319.9892} |
| A13 | 绘图源数据CSV完整（图1–6） | ✅ | missing_or_small=[] |
| A14 | 最终报告存在且完整回答13个必答问题并包含全部必需章节 | ✅ | bytes=29305; missing_questions=[]; missing_sections=[] |
| A15 | LR/Batch审计、续训审计、checkpoint清单、配置审计与恢复日志齐全 | ✅ | files=[('LR_BATCHSIZE_AUDIT.md', True), ('RESUME_CONTINUITY_AUDIT.md', True), ('checkpoint_manifest.csv', True), ('CONFIG_AUDIT.md', True), ('RECOVERY_LOG.md', True)] |
| A16 | Checkpoint SHA清单完整；仓库中无大型checkpoint权重文件（服务器路径已记录） | ✅ | checkpoint_rows=52; repo_pt_files=[] |
| A17 | 配置审计、smoke预检（实际LR/Batch）与resume预检通过 | ✅ | smoke_pass={'ddqn_1e3': True, 'ddpg_1e3': True}; resume_loaded_ok={'D1': True, 'D2': True} |
| A18 | 范围审计：未运行Dev-300/C1/Val-Seen/Val-Unseen/Test/闭环测试，无相关评估产物 | ✅ | forbidden_like_files=[] |
| A19 | 独立watchdog/恢复日志存在且记录最终检查状态 | ✅ | watchdog_time=2026-12-28 14:09:46, n_failed=0, recovery_log_bytes=3242 |
| A20 | 最终结果已选择性提交并推送GitHub，远端分支核对通过（非仅本地保存） | ✅ | branch=exp/citynav-mec-fixed50m-topdown, results_commit=cb3fcc60e15adb5200b007b86a5088af5c3bf4c6, remote_verified=True, verified_at=2026-12-28 14:14:22 |
| A21 | 最终报告与GitHub链接交付用户（自动检查报告就绪；最终回复附链接） | ✅ | report=K11A_DDQN_DDPG_B64_LR_COMPARE_6000_FINAL_REPORT.md; manifest=K11A_DDQN_DDPG_B64_LR_COMPARE_6000_COMPLETION_MANIFEST.json; delivery=included_in_final_assistant_response |

- 最终报告与 GitHub 链接由最终回复交付用户；本清单仅记录机器可核查证据与就绪状态。
- 大型 checkpoint 仅保存在服务器，路径与 SHA 见 `checkpoint_manifest.csv`；仓库未提交任何 `.pt` 文件。
