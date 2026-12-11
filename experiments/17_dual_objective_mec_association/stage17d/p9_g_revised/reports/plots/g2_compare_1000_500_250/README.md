# G2 task-size comparison (1000 / 500 / 250 tasks)

Each algorithm has one 3x3 figure: rows = Reward / SR / cumulative E2E
(trailing-100 means); columns = 1000 tasks (G1-E), 500 tasks (G2-500),
250 tasks (G2-250).  Y ticks are fixed per metric across all figures.

Protocols: gated reward G=S*[0.01+0.99*(1-D/80000)], failure=0, five
frozen stage14r experts, 6000 episodes.  G1-E used the original
4000-episode LR/epsilon schedule and held it for episodes 4001-6000;
G2-500 (12 rounds) and G2-250 (24 rounds) decay over the full 6000.

Panels marked 'running' are partial curves and will be regenerated
when the run reaches 6000.
