# DQN 阶段3完成报告：K11-A-DQN_standard

- 生成时间：2026-12-21 19:08:53；实验组：K11-A-DQN；算法：standard；完成 Episode 6000。
- 验证：合并历史 6000 行连续 1..6000；奖励恒等误差 <= 1e-9；stage_500..6000 正式检查点与里程碑 1000..6000 存在；最后 last.pt = stage_6000.pt；最终 checkpoint 含 q/qt/optimizer/replay/nstep/RNG/state/hist_sr，episode=6000，dqn_variant=standard，target_mode=standard，dueling_double=False。
- 压缩历史：data/history_gz/K11-A-DQN_standard_history_1_6000.jsonl.gz（SHA256 b8bb835057ad73baafe2c59e700d472e96984533de1aa9e96c262f75a716ce35）；压缩日志：K11-A-DQN_standard.log.gz（SHA256 47fc46fbe2376dc7950247417f8331bdd432faeef50494ef2478087e4b65a0f2）
- 检查点清单：manifests/DQN_K11-A-DQN_standard_ARTIFACT_MANIFEST.json（包含全部里程碑/last/prev 路径与 SHA256，大型 *.pt 保留服务器）
- 历史原始 7000-Episode 数据与 checkpoint 未修改。
