# P8 state specification

All algorithms use S0 = original 127-d Stage-17 state (`build_state17`):
Stage-16 74-d base + energy/constraint/MEC features. 10 discrete node actions
with the original feasibility mask. No S1/S2, no visual/language tokens, no
success/length predictors, no expert-scoring network.
