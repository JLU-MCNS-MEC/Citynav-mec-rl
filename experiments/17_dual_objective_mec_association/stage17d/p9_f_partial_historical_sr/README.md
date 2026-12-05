# P9-F partial historical-SR centering

300 m coverage, 1000 tasks x4 rounds, 129-d state. Same stepwise inverse-delay
reward as P9-E, but terminal success bonus is `S_i - 0.5*SR_hist,i`
(beta=0.5). No Dev evaluation during training. Fresh DQN/SAC agents; SAC uses
the verified alpha init0.01 / max0.02 correction.
