# K11-A-PPO-Improvement STATUS

- 生成时间：2026-12-25 12:26:52
- 累计运行：0.47 h；当前阶段：training；阶段计数：train 0/3, dev300 0/3, val_seen 0/3

## K11-A-PPO-A
- train: status=pending ep=None/None pid=None M100 reward=None SR=None L_succ=None ETA=None
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None
## K11-A-PPO-B
- train: status=running ep=620/6000 pid=3867046 M100 reward=0.6876819470242268 SR=0.62 L_succ=118.87737560500747 ETA=14279.6546942957
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None
## K11-A-PPO-C
- train: status=running ep=660/6000 pid=3867048 M100 reward=0.5750166491802251 SR=0.6 L_succ=172.6215673797756 ETA=13505.506871721962
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None

## GPU

- GPU0 NVIDIA GeForce RTX 5090: util=78.0% mem=29663/32607MiB free=2448MiB temp=44.0C
- GPU1 NVIDIA GeForce RTX 5090: util=86.0% mem=30219/32607MiB free=1893MiB temp=56.0C
- GPU2 NVIDIA GeForce RTX 5090: util=60.0% mem=30901/32607MiB free=1211MiB temp=54.0C

## Own experiment processes

- pid=3867046 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant B -`
- pid=3867048 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant C -`
- pid=3867076 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I scripts/imp_watchdog.py`
