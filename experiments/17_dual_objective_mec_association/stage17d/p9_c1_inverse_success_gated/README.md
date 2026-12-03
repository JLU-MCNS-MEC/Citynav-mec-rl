# P9-C1: success-gated inverse-delay reward

G_i = S_i + 0.3*S_i*10000/(D_i+1000); failed episode reward = 0.
All reward is on the terminal transition. D_i is cumulative edge-MEC service
delay in ms. Dev-300 and Train-4000 are the P8/P9 fixed splits.
