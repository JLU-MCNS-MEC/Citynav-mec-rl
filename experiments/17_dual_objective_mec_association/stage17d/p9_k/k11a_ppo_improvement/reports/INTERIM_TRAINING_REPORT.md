# K11-A PPO 改进实验中期训练报告

- 生成时间：2026-12-25 12:42:26
- 数据来自服务器实时 history.jsonl；仅代表当前已完成 Episode，不是最终结果。

- **Original PPO**: episodes=6000 (last=6000); M100 reward=0.6801773528092006, SR=0.56, L_succ=123.0071310435541, SLE=0.4050110148851218, critic/aux diagnostics available=[]
- **K11-A-PPO-A**: episodes=0 (last=None); M100 reward=None, SR=None, L_succ=None, SLE=None, critic/aux diagnostics available=[]
- **K11-A-PPO-B**: episodes=974 (last=974); M100 reward=0.6734495930673688, SR=0.41, L_succ=116.99881399549619, SLE=0.30206859408915476, critic/aux diagnostics available=[]
- **K11-A-PPO-C**: episodes=1003 (last=1003); M100 reward=0.5852743780388241, SR=0.48, L_succ=160.2061405367809, SLE=0.3069773682202766, critic/aux diagnostics available=['combined_explained_variance_mean']

调度器实际状态（服务器 ops/state.json，不伪造进度）：

- K11-A-PPO-A: status=waiting_gpu_memory ep=None waiting_free_mib=4713.0 gpu=None
- K11-A-PPO-B: status=running ep=974 waiting_free_mib=None gpu=1
- K11-A-PPO-C: status=running ep=1003 waiting_free_mib=None gpu=2
