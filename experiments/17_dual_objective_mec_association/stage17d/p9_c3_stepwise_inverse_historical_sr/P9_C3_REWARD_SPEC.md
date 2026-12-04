# P9-C3 reward specification

r_t = 1.0*(10000/(D_t+1000) - 10000/(D_{t-1}+1000))
      + 1[t=T_i] * 1.0*(S_i - SR_hist,i)

- D_t = cumulative edge-MEC service delay after the step; no-service terminal
  has r_lat=0.
- SR_hist,i = mean success of the previous <=100 training episodes, fixed at
  episode start; first episode 0.5; updated only after the episode.
- C3 episode return = 10000/(D_i+1000) - 10 + S_i - SR_hist,i.
- gamma=1; no success gate on the latency term; no extra rewards.
- Weighted components both 1.0; D0=1000 ms.
- State = S0 127 dims + normalized cumulative D/10000 + current SR_hist =129.
  This state expansion is required for the current-step reward/history
  baseline and is reported explicitly.
