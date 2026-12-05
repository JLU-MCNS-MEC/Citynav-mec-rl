# P9-F code audit

- Reward/P9FReward: beta=0.5 applied only to the historical SR baseline in
  the terminal success term; delay term unchanged from P9-E.
- Trainer: explicit beta recorded in effective_config and checkpoint config;
  state 129; no Dev evaluation; task manifests copied with identical hashes.
- Unit test verifies success/failure rewards at beta=.5 and episode telescope.
- SAC uses alpha init0.01/max0.02 to avoid the P9-D collapse; this is an
  inherited SAC correction, not a P9-F reward change.
