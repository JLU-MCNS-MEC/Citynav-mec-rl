# K11-A PPO 改进实验中期训练报告

- 生成时间：2026-12-25 12:31:59
- 数据来自服务器实时 history.jsonl；仅代表当前已完成 Episode，不是最终结果。

- **Original PPO**: episodes=6000 (last=6000); M100 reward=0.6801773528092006, SR=0.56, L_succ=123.0071310435541, SLE=0.4050110148851218, critic/aux diagnostics available=[]
- **K11-A-PPO-A**: episodes=0 (last=None); M100 reward=None, SR=None, L_succ=None, SLE=None, critic/aux diagnostics available=[]
- **K11-A-PPO-B**: episodes=755 (last=755); M100 reward=0.6824461093615158, SR=0.5, L_succ=117.24715129669012, SLE=0.3680969547912236, critic/aux diagnostics available=[]
- **K11-A-PPO-C**: episodes=783 (last=783); M100 reward=0.5873225478859273, SR=0.61, L_succ=161.45172710146767, SLE=0.38840750455323564, critic/aux diagnostics available=['combined_explained_variance_mean']

调度器实际状态（服务器 ops/state.json，不伪造进度）：

- K11-A-PPO-A: status=waiting_gpu_memory ep=None waiting_free_mib=3764.0 gpu=None
- K11-A-PPO-B: status=running ep=755 waiting_free_mib=None gpu=1
- K11-A-PPO-C: status=running ep=783 waiting_free_mib=None gpu=2
