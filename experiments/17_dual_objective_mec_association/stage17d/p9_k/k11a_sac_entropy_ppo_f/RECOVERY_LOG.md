- 2026-12-28 10:35:30 SF_OPS LAUNCH S1 script=sf_sac_train.py gpu=2 pid=1353292 resume=None free=15914.0
- 2026-12-28 10:35:30 SF_OPS LAUNCH S2 script=sf_sac_train.py gpu=2 pid=1353293 resume=None free=15914.0
- 2026-12-28 10:36:15 SF_OPS EXIT_UNDONE S2 rows=0 recover_ckpt=None
- 2026-12-28 10:35:30 SF_OPS bug: stale free snapshot allowed S1 and S2 to both launch on GPU2 while prior D2 + other users active. S2 startup CUDA OOM (0 history rows); S1 terminated at 4 history rows before first checkpoint (no checkpoint existed); prior D2/D3/D4 and other-user processes unaffected and kept running. Partial dirs archived to smoke/aborted_launch_20261228_103530; scheduler fixed to deduct each launched task's estimated memory from free_sim before next placement and require extra collocation margin; fresh Ep0 restart scheduled when safe GPU free exists.
- 2026-12-28 10:34 SAC entropy smoke (K11-A-SAC-Entropy03, --smoke, CPU, 1 ep) DONE; real target_entropy=0.6907755=0.3*ln(10), update temperature loss recorded, alpha auto-tuned near 3e-4, lr=1e-4; smoke data isolated under server smoke/ and not mixed with formal.
- 2026-12-28 10:37:50 SF_WATCHDOG report repaired=False err=tion/stage17d/p9_k/k11a_sac_entropy_ppo_f/scripts/sf_state.py", line 161, in main
    sc.write_text_atomic(sc.MONITOR/"PROGRESS_"+sc.now_bjt_compact()
- 2026-12-28 10:38:32 SF_OPS LAUNCH S1 script=sf_sac_train.py gpu=1 pid=1357690 resume=None free=15933.0
- 2026-12-28 10:42:19 SF_OPS LAUNCH S2 script=sf_sac_train.py gpu=0 pid=1362261 resume=None free=13444.0
- 2026-12-28 10:42:51 SF_WATCHDOG report repaired=False err=tion/stage17d/p9_k/k11a_sac_entropy_ppo_f/scripts/sf_state.py", line 161, in main
    sc.write_text_atomic(sc.MONITOR/"PROGRESS_"+sc.now_bjt_compact()
- 2026-12-28 10:45:20 SF_OPS LAUNCH PF script=pf_train.py gpu=2 pid=1365309 resume=None free=18085.0
- 2026-12-28 10:47:51 SF_WATCHDOG report repaired=False err=tion/stage17d/p9_k/k11a_sac_entropy_ppo_f/scripts/sf_state.py", line 161, in main
    sc.write_text_atomic(sc.MONITOR/"PROGRESS_"+sc.now_bjt_compact()
- 2026-12-28 10:52:52 SF_WATCHDOG report repaired=False err=tion/stage17d/p9_k/k11a_sac_entropy_ppo_f/scripts/sf_state.py", line 161, in main
    sc.write_text_atomic(sc.MONITOR/"PROGRESS_"+sc.now_bjt_compact()
- 2026-12-28 10:57:53 SF_WATCHDOG report repaired=False err=tion/stage17d/p9_k/k11a_sac_entropy_ppo_f/scripts/sf_state.py", line 161, in main
    sc.write_text_atomic(sc.MONITOR/"PROGRESS_"+sc.now_bjt_compact()
- 2026-12-28 11:00-11:01 PF logging bug: policy_update aggregate key `learning_rate` overwrote per-episode current scheduled LR in history rows after the first PPO update (actual optimizer LR followed schedule; history display field was stale). Fixed pf_train to store update_learning_rate. Cleanly stopped PF after completing Episode 300 checkpoint (history rows=300, last.pt saved), archived partial dir to smoke/aborted_pf_lr_logging_20261228_1100/PF_partial_300rows_ckpt300_lrfield_bug, and restarted PF fresh from Episode 0 with corrected logging; S1/S2 were NOT stopped and no prior D1-D4/other experiment touched. This is an own-log correction, not a numerical divergence.
- 2026-12-28 11:01:40 SF_OPS LAUNCH PF script=pf_train.py gpu=2 pid=1381674 resume=None free=18502.0
- 2026-12-28 12:29-12:30 USER_DIRECTIVE scope change: PPO-F is training-only; C1/Dev-300 screening and Val-Seen/closed-loop for PPO-F are cancelled. No PFDEV job had ever started; removed PFDEV jobs from scheduler/state; running PPO-F (fresh Ep0) continued uninterrupted; S1/S2/PF all adopted by restarted sf_ops pid=1465252; SAC Entropy03/07 + Dev-300 diagnostics, TD3 late selection + full 2498 Val-Seen, prior D1-D4 and other experiments remain unchanged. Documented in reports/SCOPE_CHANGE_PPO_F_TRAINING_ONLY.md.
- 2026-12-28 13:23:32 SF_OPS DONE S1 rows=4000
- 2026-12-28 13:23:32 SF_OPS LAUNCH TD3VAL script=sf_eval_worker.py gpu=2 pid=1514339 resume=None free=15747.0
- 2026-12-28 13:24:17 SF_OPS EXIT_UNDONE TD3VAL complete=False recover_ckpt=None
- 2026-12-28 13:24:17 SF_OPS LAUNCH TD3VAL script=sf_eval_worker.py gpu=2 pid=1514996 resume=None free=15747.0
- 2026-12-28 13:25:03 SF_OPS EXIT_UNDONE TD3VAL complete=False recover_ckpt=None
- 2026-12-28 13:25:03 SF_OPS LAUNCH TD3VAL script=sf_eval_worker.py gpu=2 pid=1516276 resume=None free=15744.0
- 2026-12-28 13:25:48 SF_OPS EXIT_UNDONE TD3VAL complete=False recover_ckpt=None
- 2026-12-28 13:26:34 SF_OPS LAUNCH TD3VAL script=sf_eval_worker.py gpu=2 pid=1518220 resume=None free=15013.0
- 2026-12-28 13:27:19 SF_OPS EXIT_UNDONE TD3VAL complete=False recover_ckpt=None
- 2026-12-28 13:29:38 SF_OPS LAUNCH TD3VAL script=sf_eval_worker.py gpu=1 pid=1521408 resume=None free=10303.0
- 2026-12-28 13:31:54 SF_OPS DONE S2 rows=4000
- 2026-12-28 13:31:54 SF_OPS LAUNCH SACDEV_S1_3000 script=sf_eval_worker.py gpu=0 pid=1524249 resume=None free=10058.0
- 2026-12-28 13:43:12 SF_OPS DONE SACDEV_S1_3000 complete=True
- 2026-12-28 13:43:12 SF_OPS LAUNCH SACDEV_S1_3500 script=sf_eval_worker.py gpu=0 pid=1536306 resume=None free=18334.0
- 2026-12-28 13:54:31 SF_OPS DONE SACDEV_S1_3500 complete=True
- 2026-12-28 13:54:31 SF_OPS LAUNCH SACDEV_S1_4000 script=sf_eval_worker.py gpu=0 pid=1550302 resume=None free=18260.0
- 2026-12-28 14:05:50 SF_OPS DONE SACDEV_S1_4000 complete=True
- 2026-12-28 14:05:50 SF_OPS LAUNCH SACDEV_S2_3000 script=sf_eval_worker.py gpu=0 pid=1564374 resume=None free=18438.0
- 2026-12-28 14:18:39 SF_OPS DONE SACDEV_S2_3000 complete=True
- 2026-12-28 14:18:39 SF_OPS LAUNCH SACDEV_S2_3500 script=sf_eval_worker.py gpu=0 pid=1580296 resume=None free=18417.0
- 2026-12-28 14:30:43 SF_OPS DONE SACDEV_S2_3500 complete=True
- 2026-12-28 14:30:44 SF_OPS LAUNCH SACDEV_S2_4000 script=sf_eval_worker.py gpu=0 pid=1593422 resume=None free=18285.0
- 2026-12-28 14:42:48 SF_OPS DONE SACDEV_S2_4000 complete=True
- 2026-12-28 15:07:40 SF_OPS DONE TD3VAL complete=True
- 2026-12-28 15:47:38 SF_OPS DONE PF rows=6000
