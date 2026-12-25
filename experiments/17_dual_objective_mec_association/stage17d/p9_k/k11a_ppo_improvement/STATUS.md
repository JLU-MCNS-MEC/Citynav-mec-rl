# K11-A-PPO-Improvement STATUS

- 生成时间：2026-12-25 12:49:47
- 累计运行：0.86 h；当前阶段：training；阶段计数：train 0/3, dev300 0/3, val_seen 0/3

## K11-A-PPO-A
- train: status=waiting_gpu_memory ep=None/None pid=None M100 reward=None SR=None L_succ=None ETA=None
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None
## K11-A-PPO-B
- train: status=running ep=1090/6000 pid=3867046 M100 reward=0.6818567156096595 SR=0.52 L_succ=118.87222872633433 ETA=13567.606796072163
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None
## K11-A-PPO-C
- train: status=running ep=1120/6000 pid=3867048 M100 reward=0.5879220309643782 SR=0.54 L_succ=153.87120428761895 ETA=13163.837005189487
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None

## GPU

- GPU0 NVIDIA GeForce RTX 5090: util=74.0% mem=30127/32607MiB free=1985MiB temp=47.0C
- GPU1 NVIDIA GeForce RTX 5090: util=91.0% mem=18249/32607MiB free=13863MiB temp=65.0C
- GPU2 NVIDIA GeForce RTX 5090: util=92.0% mem=18891/32607MiB free=13221MiB temp=62.0C

## Own experiment processes

- pid=3867046 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant B -`
- pid=3867048 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant C -`
- pid=3928855 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I scripts/imp_watchdog.py`
