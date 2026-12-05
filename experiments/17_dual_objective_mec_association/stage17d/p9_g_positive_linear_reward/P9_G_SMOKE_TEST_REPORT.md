# P9-G smoke test report

Pending: 40-episode DQN/SAC smokes are queued until a P9-F run releases a GPU
slot. Required checks: reward telescope, actual replay reward, finite
loss/Q/gradient/SAC alpha/entropy, history-SR update, checkpoint restore, no
NaN/Inf/OOM, no illegal actions.
