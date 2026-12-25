# K11-A-PPO-Improvement STATUS

- 生成时间：2026-12-25 12:31:49
- 累计运行：0.56 h；当前阶段：training；阶段计数：train 0/3, dev300 0/3, val_seen 0/3

## K11-A-PPO-A
- train: status=waiting_gpu_memory ep=None/None pid=None M100 reward=None SR=None L_succ=None ETA=None
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None
## K11-A-PPO-B
- train: status=running ep=750/6000 pid=3867046 M100 reward=0.6796801733021666 SR=0.49 L_succ=117.6130337007585 ETA=13610.35432624817
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None
## K11-A-PPO-C
- train: status=running ep=780/6000 pid=3867048 M100 reward=0.5873225478859273 SR=0.61 L_succ=161.45172710146767 ETA=13076.360485498722
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None

## GPU

- GPU0 NVIDIA GeForce RTX 5090: util=75.0% mem=28348/32607MiB free=3764MiB temp=45.0C
- GPU1 NVIDIA GeForce RTX 5090: util=84.0% mem=30219/32607MiB free=1893MiB temp=56.0C
- GPU2 NVIDIA GeForce RTX 5090: util=94.0% mem=30901/32607MiB free=1211MiB temp=58.0C

## Own experiment processes

- pid=3867046 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant B -`
- pid=3867048 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant C -`
- pid=3928855 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I scripts/imp_watchdog.py`
