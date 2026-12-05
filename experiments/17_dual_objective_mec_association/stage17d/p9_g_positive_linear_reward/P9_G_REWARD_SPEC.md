# P9-G reward

F(D) = 2 * max(0, 1 - D/35000)
r_t = F(D_t)-F(D_{t-1}) + 1[t=T]*(S_i + 2)
gamma=1.

Episode return: G_i = S_i + F(D_i) = S_i + 2*max(0,1-D_i/35000).
D in ms. Dref=35000 is fixed before training, shared by DQN/SAC. No inverse
function, no historical-SR centering, no success gate, no progress/potential
reward, no clipping/scaling. No-service terminal has r_lat=0 but still gets
the terminal S+2 compensation. History SR is recorded/state feature only.
