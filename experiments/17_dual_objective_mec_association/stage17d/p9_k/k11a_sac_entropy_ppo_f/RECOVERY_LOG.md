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
