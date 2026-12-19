# K10-C / K10-D 异常与恢复日志

- 2026-12-19 07:34:29：正式训练启动（K10-C-DQN GPU0, K10-C-PPO GPU1, K10-C-DDPG GPU2；K10-D三Run排队，动态调度）；此前单元测试80 PASS、6 Run真实环境smoke全PASS、DQN/PPO断点恢复episode2逐字段一致；smoke临时目录已清理。
- 2026-12-19 07:34–07:52：无训练/编排异常；K10-A/B历史报告修正已单独提交并远端推送（79e73fdf5, 4fac31fed）。
- 2026-12-19 07:54：stage2 提交 cd4c0548f 首次推送因 GitHub 网络超时失败，本地提交已保留，随后自动重试；monitor 初版 config 路径拼接错误（C/D 而非 K10-C/K10-D，显示0条）已修复并仅重启本实验 monitor。
- 2026-12-19 08:08：终稿分析/绘图/报告脚本完成全流程离线dry-run（临时目录合成完整6×5000数据，未触碰正式训练/历史数据），发现并修复：1) analysis缺少last1000周期定义；2) PPO最终checkpoint buffer清空后审计需同时核对逐局n_learning_transitions与buffer_reward_log/final_buffer_audit（已增强）；3) report build_ckpt_manifest审计键大小写不一致；4) report f-string花括号/未定义mean helper/第5节表格行变量泄漏；5) plots各图source CSV裁剪为绘图所需字段以减小体积（仍保留完整M100源数据CSV与每图source CSV）；6) K9-A failure reward显示-0.0000格式归一。dry-run全流程analysis/plots/report draft/final均rc=0且verify all_required_present=True。
- 2026-12-19 09:52–10:00：09:50 进度快照本地提交 `520d52678` 已生成；GitHub 推送出现临时网络/TLS异常（ls-remote 报 GnuTLS recv error -110；publish 4次重试均失败：Operation too slow/无法连接 github.com:443），git_push_status 记录 last_success=false（上次成功远端 `5831b2417`）。训练与编排监控不受影响、未停止任何本实验服务；本地提交保留，下轮及手动重试推送。
- 2026-12-19 10:20–10:22：10:20 进度快照本地提交 `c3f259a13` 已生成；GitHub 再次出现临时网络缓慢/TLS问题（ls-remote 超时；publish 重试仍 Operation too slow <1000 B/s），git_push_status last_success=false（上次成功远端 `3829531cf`）。训练与编排监控不受影响、未停止服务；本地提交保留，下轮及手动重试推送。

- 2026-12-19 10:45:19：Run K10-D-PPO 异常退出未 DONE（attempts=1, ep=0, gpu=2），编排器将自动断点恢复/重试

- 2026-12-19 10:45:19：Run K10-D-DDPG 异常退出未 DONE（attempts=1, ep=0, gpu=2），编排器将自动断点恢复/重试
- 2026-12-19 10:44–10:45：K10-C-DDPG 于 10:44:18 完成（5000/5000，自动审计 PASS）并释放 GPU2；编排器 10:44:18 启动 K10-D-PPO（pid1836044, attempt1）后，10:44:39 又在 GPU2 启动 K10-D-DDPG（pid1836432, attempt1），两进程加载期间显存叠加，于 10:45:19 双双 OOM 退出（均 ep=0、未产生有效数据/checkpoint损失）。编排器自动检测 EXIT_WITHOUT_DONE，于 10:45:19 仅重启 D-PPO（pid1837198, attempt2 fresh，GPU2，运行正常、已产出100+ Episode），并将 D-DDPG 置回 pending（attempts=1）等待容量；未触碰其他用户进程，训练与监控服务未停止。后续仅剩1个 pending Run，不存在同卡双启动触发条件。
- 2026-12-19 10:53:03：K10-C-PPO 完成（5000/5000，审计 PASS）释放 GPU1 后，编排器自动启动 K10-D-DDPG attempt2（pid1843904，fresh，GPU1）；D-PPO attempt2 与 D-DDPG attempt2 分别独占 GPU2/GPU1 稳定训练，无再次 OOM。
