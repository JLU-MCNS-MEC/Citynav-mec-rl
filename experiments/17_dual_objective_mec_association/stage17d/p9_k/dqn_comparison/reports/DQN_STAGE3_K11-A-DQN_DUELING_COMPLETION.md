# DQN 阶段3完成报告：K11-A-DQN_dueling

- 生成时间：2026-12-21 19:09:07；实验组：K11-A-DQN；算法：dueling；完成 Episode 6000。
- 验证：合并历史 6000 行连续 1..6000；奖励恒等误差 <= 1e-9；stage_500..6000 正式检查点与里程碑 1000..6000 存在；最后 last.pt = stage_6000.pt；最终 checkpoint 含 q/qt/optimizer/replay/nstep/RNG/state/hist_sr，episode=6000，dqn_variant=dueling，target_mode=standard，dueling_double=False。
- 压缩历史：data/history_gz/K11-A-DQN_dueling_history_1_6000.jsonl.gz（SHA256 614da02215cb1df553359bae22c0558c4f4382f077e6d15ce192ae89d7b4846d）；压缩日志：K11-A-DQN_dueling.log.gz（SHA256 98ee9b3d23efd9d1632f6c531a22d9ad95d8222afc161f4d41b8e21e5f922caa）
- 检查点清单：manifests/DQN_K11-A-DQN_dueling_ARTIFACT_MANIFEST.json（包含全部里程碑/last/prev 路径与 SHA256，大型 *.pt 保留服务器）
- 历史原始 7000-Episode 数据与 checkpoint 未修改。
