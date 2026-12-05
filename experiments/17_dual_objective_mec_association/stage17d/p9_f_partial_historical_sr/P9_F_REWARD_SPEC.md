# P9-F reward

r_t = 1.0*[10000/(D_t+1000)-10000/(D_{t-1}+1000)]
    + 1[t=T_i]*(S_i - 0.5*SR_hist,i)

SR_hist is the previous <=100 training-episode success rate, fixed at episode
start. G_i = 10000/(D_i+1000)-10 + S_i - 0.5*SR_hist,i. gamma=1; success and
delay weights 1.0; no success gate/progress/extra penalties. State 129.
Fixed analysis reference: G_ref = S_i + 10000/(D_i+1000).
