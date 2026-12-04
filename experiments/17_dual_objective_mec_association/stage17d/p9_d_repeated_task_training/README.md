# P9-D repeated-task training

1000 stratified Train tasks x 4 rounds = 4000 episodes, continuous agent,
replay, optimizer, history-SR window, LR and epsilon. C3 reward corrected to
lambda_D=lambda_S=1.0. No Dev-300 during training. Each round reshuffles the
same 1000 tasks; task order hashes are in `configs/selection_meta.json`.
