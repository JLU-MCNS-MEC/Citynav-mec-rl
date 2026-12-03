# P9-C2: inverse-delay reward without success gate

G_i = S_i + 0.3*10000/D_i. Failed episodes keep the inverse-delay term.
All reward is on the terminal transition. The specified denominator has no
stabilizer; rare very-short failures can receive very large rewards, so early
failure shortening must be monitored. Formula was not modified.
