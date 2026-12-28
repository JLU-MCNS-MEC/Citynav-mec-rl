# Strict Resume Continuity Audit

- Generated: 2026-12-28 14:09:47

| Task | Source Task | Source Ep | Source History SHA256 | Inherited 1..5000 SHA256 | Match | Source Checkpoint SHA256 | Replay/RNG/State |
|---|---|---:|---|---|---|---|---|
| D1 | K11-A-DDQN-B64-LR5e5 | 5000 | `3415cccf05c1f275aa2a8823b8c2ff044249731c49baf07990abdbe08801b6ac` | `3415cccf05c1f275aa2a8823b8c2ff044249731c49baf07990abdbe08801b6ac` | True | `392ca89de5563900f408f277a549f230c1b237621db1979d68f8e1427812772e` | replay/RNG/state verified by checkpoint audit |
| D2 | K11-A-DDPG-B64-LR5e5 | 5000 | `ca5d0292e4eff3e095e68b09e3973611476503dd3f7d1f617573ea4c47f40fa7` | `ca5d0292e4eff3e095e68b09e3973611476503dd3f7d1f617573ea4c47f40fa7` | True | `0cb36561c07f1c970bab2894b3479eb22c0cf4243db9402eda72d5188dc8e182` | replay/RNG/state verified by checkpoint audit |

- D3/D4 fresh from Episode 0 seed=42; fresh_origin.json verified; no historical weight/optimizer/replay loaded.
