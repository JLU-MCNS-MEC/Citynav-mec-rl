# Diagnostic-1: DQN/DDQN Joint Discrete Action Exploration Coverage and Resource Distribution

- Time: 2026-12-30 22:56:40 (Beijing)
- Data: real steps.jsonl.gz for K12-Joint-B DQN/DDQN (and K12-Joint-A DQN/DDQN control); feasibility masks from final_checkpoint replay buffers (50k transitions) and offline_states; no step mask for arbitrary historical steps (flagged).

## K12-Joint-B DQN (dqn)
- Steps=269524, episodes=4000; 240-action coverage=1.0000 (240/240); exploration coverage=1.0000; greedy coverage=1.0000.
- Joint entropy H=5.4402, norm=0.9926, N_eff=230.5; MEC H=2.3016, Power H=1.3859, BW H=1.7854; top5 share=0.049; count<1/10/50/100={'count_lt_1': 0, 'count_lt_10': 0, 'count_lt_50': 0, 'count_lt_100': 0}.
- Overall Power dist={'0.05': 0.24900194416823734, '0.1': 0.23910672147934878, '0.15': 0.25758374022350516, '0.2': 0.25430759412890874}; BW MHz dist={'2': 0.2015256526320476, '4': 0.18105623246909366, '5': 0.15615306985648775, '6': 0.16148840177498108, '8': 0.15472091539157923, '10': 0.1450557278758107}.
- Last500: 2MHz rate=0.3736 (exploration=0.1330, greedy=0.4034); maxP=0.3030, maxB=0.0761, bothMax=0.0226.
- Replay action distribution: {'n_transitions': 50000, 'n_distinct_actions': 240, 'H_joint': 4.9838579525952404, 'H_joint_norm': 0.9093571064076188, 'N_eff': 146.03669892108098, 'top5_share': 0.14578, 'spearman_vs_full_history_action_freq': 0.6649272814139868}.

## K12-Joint-B DDQN (ddqn)
- Steps=272010, episodes=4000; 240-action coverage=1.0000 (240/240); exploration coverage=1.0000; greedy coverage=1.0000.
- Joint entropy H=5.4505, norm=0.9945, N_eff=232.9; MEC H=2.2999, Power H=1.3859, BW H=1.7881; top5 share=0.038; count<1/10/50/100={'count_lt_1': 0, 'count_lt_10': 0, 'count_lt_50': 0, 'count_lt_100': 0}.
- Overall Power dist={'0.05': 0.2464247637954487, '0.1': 0.24275578103746187, '0.15': 0.24837689790816514, '0.2': 0.2624425572589243}; BW MHz dist={'2': 0.13841035256056763, '4': 0.16175875886915922, '5': 0.1832726737987574, '6': 0.1701702143303555, '8': 0.17339436050145215, '10': 0.1729936399397081}.
- Last500: 2MHz rate=0.1477 (exploration=0.1214, greedy=0.1511); maxP=0.2832, maxB=0.1337, bothMax=0.0386.
- Replay action distribution: {'n_transitions': 50000, 'n_distinct_actions': 240, 'H_joint': 5.18914765671351, 'H_joint_norm': 0.946814364035729, 'N_eff': 179.31564928805898, 'top5_share': 0.09468, 'spearman_vs_full_history_action_freq': 0.6280815947022349}.

## K12-Joint-A DQN (dqn)
- Steps=269483, episodes=4000; 240-action coverage=1.0000 (240/240); exploration coverage=1.0000; greedy coverage=1.0000.
- Joint entropy H=5.4677, norm=0.9976, N_eff=236.9; MEC H=2.3022, Power H=1.3861, BW H=1.7910; top5 share=0.032; count<1/10/50/100={'count_lt_1': 0, 'count_lt_10': 0, 'count_lt_50': 0, 'count_lt_100': 0}.
- Overall Power dist={'0.05': 0.24807872852833018, '0.1': 0.24532530808993516, '0.15': 0.2577565189640905, '0.2': 0.24883944441764416}; BW MHz dist={'2': 0.17716516440740232, '4': 0.17063414018695056, '5': 0.1689160355198658, '6': 0.16444822122360223, '8': 0.16189147367366402, '10': 0.15694496498851504}.
- Last500: 2MHz rate=0.2979 (exploration=0.1181, greedy=0.3201); maxP=0.2152, maxB=0.0932, bothMax=0.0201.
- Replay action distribution: {'n_transitions': 50000, 'n_distinct_actions': 240, 'H_joint': 5.290383654929409, 'H_joint_norm': 0.9652859327035235, 'N_eff': 198.4195354413162, 'top5_share': 0.0725, 'spearman_vs_full_history_action_freq': 0.708868943304252}.

## K12-Joint-A DDQN (ddqn)
- Steps=266476, episodes=4000; 240-action coverage=1.0000 (240/240); exploration coverage=1.0000; greedy coverage=1.0000.
- Joint entropy H=5.4308, norm=0.9909, N_eff=228.3; MEC H=2.3015, Power H=1.3856, BW H=1.7840; top5 share=0.043; count<1/10/50/100={'count_lt_1': 0, 'count_lt_10': 0, 'count_lt_50': 0, 'count_lt_100': 0}.
- Overall Power dist={'0.05': 0.24076839940557498, '0.1': 0.24144388237589876, '0.15': 0.25555397108932887, '0.2': 0.2622337471291974}; BW MHz dist={'2': 0.12659676668818204, '4': 0.15701226376859453, '5': 0.16866809768984825, '6': 0.18175745658145573, '8': 0.18391149672015492, '10': 0.1820539185517645}.
- Last500: 2MHz rate=0.1278 (exploration=0.1232, greedy=0.1284); maxP=0.2293, maxB=0.1475, bothMax=0.0318.
- Replay action distribution: {'n_transitions': 50000, 'n_distinct_actions': 240, 'H_joint': 4.957762620642033, 'H_joint_norm': 0.904595739654909, 'N_eff': 142.2751161181934, 'top5_share': 0.12048, 'spearman_vs_full_history_action_freq': 0.6434736953923351}.

