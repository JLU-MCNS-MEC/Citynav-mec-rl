# DQN 阶段3完成报告：K10-A-DQN_standard

- 生成时间：2026-12-21 19:08:23；实验组：K10-A-DQN；算法：standard；完成 Episode 6000。
- 验证：合并历史 6000 行连续 1..6000；奖励恒等误差 <= 1e-9；stage_500..6000 正式检查点与里程碑 1000..6000 存在；最后 last.pt = stage_6000.pt；最终 checkpoint 含 q/qt/optimizer/replay/nstep/RNG/state/hist_sr，episode=6000，dqn_variant=standard，target_mode=standard，dueling_double=False。
- 压缩历史：data/history_gz/K10-A-DQN_standard_history_1_6000.jsonl.gz（SHA256 8cf5f559840aafa8cb6893005210a2e6a6443eaf9881fabba8d2dece97320724）；压缩日志：K10-A-DQN_standard.log.gz（SHA256 887aab53182aacfcf6ac1501689ef80799e35688745596e3181b0c1d1ffca593）
- 检查点清单：manifests/DQN_K10-A-DQN_standard_ARTIFACT_MANIFEST.json（包含全部里程碑/last/prev 路径与 SHA256，大型 *.pt 保留服务器）
- 历史原始 7000-Episode 数据与 checkpoint 未修改。
