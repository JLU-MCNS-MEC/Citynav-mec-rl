# P9-B linear delay weight 0.4

G_i = S_i - 0.4*D_sum,i/10000. All other P9-A settings are unchanged.
This experiment is gated: it starts only after all six P9-C runs have
`DONE`; `scripts/start_b_after_c.sh` enforces this. Large checkpoints remain
server-side; each algorithm has isolated history/dev/log/config.
