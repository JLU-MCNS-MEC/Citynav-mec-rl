# K11-A-PPO-Improvement STATUS

- 生成时间：2026-12-25 12:42:19
- 累计运行：0.73 h；当前阶段：training；阶段计数：train 0/3, dev300 0/3, val_seen 0/3

## K11-A-PPO-A
- train: status=waiting_gpu_memory ep=None/None pid=None M100 reward=None SR=None L_succ=None ETA=None
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None
## K11-A-PPO-B
- train: status=running ep=970/6000 pid=3867046 M100 reward=0.6718453024134468 SR=0.4 L_succ=117.70324632355883 ETA=13306.438037660933
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None
## K11-A-PPO-C
- train: status=running ep=1000/6000 pid=3867048 M100 reward=0.5870527798188387 SR=0.49 L_succ=159.47051883624994 ETA=12853.857262134552
- dev300: 0/11 candidates done, best=None, selected=None
- val_seen: 0/2498 done=False pid=None metrics=None

## GPU

- GPU0 NVIDIA GeForce RTX 5090: util=83.0% mem=27399/32607MiB free=4713MiB temp=43.0C
- GPU1 NVIDIA GeForce RTX 5090: util=100.0% mem=18187/32607MiB free=13925MiB temp=64.0C
- GPU2 NVIDIA GeForce RTX 5090: util=82.0% mem=18889/32607MiB free=13223MiB temp=61.0C

## Own experiment processes

- pid=3867046 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant B -`
- pid=3867048 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k11a_ppo_improvement/scripts/imp_train.py --variant C -`
- pid=3928855 cmd=`/home/zhangty/envs/citynav-mec/bin/python -I scripts/imp_watchdog.py`
