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
- 2026-12-19 12:00：应用户要求“利用空闲GPU资源补训K10-C TD3和SAC”，新增 cd_scripts/train_p9k10_cd_ext.py（K10-C reward 0.2/0.8、lambda_hist=0、D_ref=400、gamma=1；TD3/SAC 从0独立训练5000 Episode，沿用K10-A对应算法超参数）；1局真实环境smoke（TD3/SAC）与resume到ep2已验证通过、单元测试80 PASS；扩展训练器加入扩展编排队列（K10-C-TD3/K10-C-SAC）并重启自建orchestrator（仅自身进程，训练子进程未中断）。

- 2026-12-19 12:02:02：Run K10-D-PPO 异常退出未 DONE（attempts=2, ep=1759, gpu=2），编排器将自动断点恢复/重试

- 2026-12-19 12:02:02：Run K10-D-DDPG 异常退出未 DONE（attempts=2, ep=1990, gpu=1），编排器将自动断点恢复/重试
- 2026-12-19 12:02：为纳入 K10-C-TD3/K10-C-SAC 两个扩展 Run，重启自建 orchestrator（只操作本实验进程）。重启期间原 tmux queue 窗口子进程收到挂断，K10-D-PPO/K10-D-DDPG（原attempt2 ep约1759/1990）退出；新编排器自动检测 EXIT_WITHOUT_DONE，并从最近 prev.pt（ep1500）断点恢复为 attempt3，历史已备份为 history.jsonl.truncated_bak_20261219_120220 并截断到1500行后继续（当前1510+，连续无重复）；无数据文件损坏。新编排器同时自动启动 K10-C-TD3（GPU2，fresh，pid1902258）与 K10-C-SAC（GPU1，fresh，pid1902259）；两扩展 Run 已开始产出 Episode。监控/进度 daemon 同步更新为8 Run视图。
- 2026-12-19 13:51：13:50进度快照本地提交 `c5c856270` 已生成；GitHub 临时网络缓慢导致推送失败（Operation too slow <1000 B/s；ls-remote 超时），本地提交保留，待网络恢复重试；训练与监控服务继续正常运行未受影响。
- 2026-12-19 14:20：GitHub网络恢复，ls-remote成功；开始重试推送13:50进度（本地c5c856270）、恢复日志及14:20进度快照；训练继续正常。
