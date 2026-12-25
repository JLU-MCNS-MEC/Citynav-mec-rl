# K11-A PPO 改进实验中期训练报告

- 生成时间：2026-12-25 12:27:02
- 数据来自服务器实时 history.jsonl；仅代表当前已完成 Episode，不是最终结果。

- **Original PPO**: episodes=6000 (last=6000); M100 reward=0.6801773528092006, SR=0.56, L_succ=123.0071310435541, SLE=0.4050110148851218, critic/aux diagnostics available=[]
- **K11-A-PPO-A**: episodes=0 (last=None); M100 reward=None, SR=None, L_succ=None, SLE=None, critic/aux diagnostics available=[]
- **K11-A-PPO-B**: episodes=626 (last=626); M100 reward=0.687887217348274, SR=0.62, L_succ=118.73022841931054, SLE=0.4543713313550618, critic/aux diagnostics available=[]
- **K11-A-PPO-C**: episodes=658 (last=658); M100 reward=0.5734047258057255, SR=0.59, L_succ=172.9315868350591, SLE=0.3604333184764591, critic/aux diagnostics available=['combined_explained_variance_mean']

调度器实际状态（服务器 ops/state.json，不伪造进度）：

- K11-A-PPO-A: status=waiting_gpu_memory ep=None waiting_free_mib=2448.0 gpu=None
- K11-A-PPO-B: status=running ep=626 waiting_free_mib=None gpu=1
- K11-A-PPO-C: status=running ep=658 waiting_free_mib=None gpu=2
