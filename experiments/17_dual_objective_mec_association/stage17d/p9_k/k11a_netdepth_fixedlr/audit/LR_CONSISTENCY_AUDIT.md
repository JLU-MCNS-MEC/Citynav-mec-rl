# K11-A-NetDepth-FixedLR LR Consistency Audit

- Time: 2026-12-26 13:22:22
- Requirement: every optimizer effective LR must be exactly 1e-4 for all formal episodes 1..5000 (actor, critic, SAC alpha optimizer; DDQN Q optimizer; initial design 4000 extended to 5000 by user instruction 2026-12-26). No LR scheduler.
- Epsilon exploration decay remains the original linear schedule over 4000 episodes (independent of LR).

## D1 DDQN
- Rows 1..5000: 5000; actor LR min/max/mean = 0.0001/0.0001/0.0001; critic LR min/max/mean = 0.0001/0.0001/0.0001; alpha optimizer LR min/max/mean = None/None/None; LR deviation episodes=0; epsilon deviation episodes=0; all_ok=True

## D2 DDPG
- Rows 1..5000: 5000; actor LR min/max/mean = 0.0001/0.0001/0.0001; critic LR min/max/mean = 0.0001/0.0001/0.0001; alpha optimizer LR min/max/mean = None/None/None; LR deviation episodes=0; epsilon deviation episodes=0; all_ok=True

## D3 TD3
- Rows 1..5000: 5000; actor LR min/max/mean = 0.0001/0.0001/0.0001; critic LR min/max/mean = 0.0001/0.0001/0.0001; alpha optimizer LR min/max/mean = None/None/None; LR deviation episodes=0; epsilon deviation episodes=0; all_ok=True

## D4 SAC
- Rows 1..5000: 5000; actor LR min/max/mean = 0.0001/0.0001/0.0001; critic LR min/max/mean = 0.0001/0.0001/0.0001; alpha optimizer LR min/max/mean = 0.0001/0.0001/0.0001; LR deviation episodes=0; epsilon deviation episodes=0; all_ok=True

- Note: when history_rows_1_5000=0 (pre-training), static/smoke audit confirms all optimizer param groups initialized at 1e-4 and simulated episodes 1/1000/2000/3000/4000 (and 5000 after extension) all 1e-4; final post-training audit overwrites this file with real history statistics.
