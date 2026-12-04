# P9-E reward

r_t = 1.0*[10000/(D_t+1000) - 10000/(D_{t-1}+1000)]
    + 1[t=T_i]*1.0*(S_i - SR_hist,i)

D in ms, gamma=1, history SR window 100 fixed at episode start and updated
only after the episode. State 129 = S0 127 + D/10000 + SR_hist. No success
gate, progress, expert score, extra penalty, clipping or normalization.
Episode return = 10000/(D+1000)-10 + S-SR_hist. Fixed reference:
G_ref = S + 10000/(D+1000).
