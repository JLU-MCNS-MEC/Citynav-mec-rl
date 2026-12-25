# K11-A-PPO-ABC-ClosedLoop Checkpoint 完整性审计

- 生成时间：2026-12-25 19:46:54
- 候选：PPO-A/B/C × 11 = 33 个（Episode 1000,1500,...,6000）；核验通过 33/33；all_ok=True
- 核验内容：存在性、文件大小、内部 Episode、variant、algorithm、state_dim=159、action_dim=10、参数量、state_dict 键完整性、strict 加载、CPU 前向推理、predictor SHA、manifest SHA、stage/milestone/last 同 Episode 一致性。
- 同一 Episode 仅使用一个规范候选（默认 stage_ep.pt；缺失时寻找同 Episode milestone 并记录）；milestone/last 与 stage 若存在则比对 SHA，避免重复纳入同一模型。

| variant | ep | path | bytes | sha256(16) | load | ep_ok | variant | state/action | params | keys | fwd | manifest | milestone | last | ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 1000 | stage_1000.pt | 5092765 | 5ca2e7058effcde5 | True | True | True | 159/10 | 109579 | True | True | True | True | None | True |
| A | 1500 | stage_1500.pt | 8925341 | 4a8e00c8c8c979bc | True | True | True | 159/10 | 109579 | True | True | True | None | None | True |
| A | 2000 | stage_2000.pt | 7401437 | a9b31533955c918f | True | True | True | 159/10 | 109579 | True | True | True | True | None | True |
| A | 2500 | stage_2500.pt | 7465821 | 607ded8d78543ef4 | True | True | True | 159/10 | 109579 | True | True | True | None | None | True |
| A | 3000 | stage_3000.pt | 9135261 | b9f71279445f7011 | True | True | True | 159/10 | 109579 | True | True | True | True | None | True |
| A | 3500 | stage_3500.pt | 4975453 | 14154a786b96aae0 | True | True | True | 159/10 | 109579 | True | True | True | None | None | True |
| A | 4000 | stage_4000.pt | 7176989 | 2b50f6bd5c23aaa6 | True | True | True | 159/10 | 109579 | True | True | True | True | None | True |
| A | 4500 | stage_4500.pt | 2980445 | 3af2c449f9a07810 | True | True | True | 159/10 | 109579 | True | True | True | None | None | True |
| A | 5000 | stage_5000.pt | 6683613 | 91c17c33d6dbeae1 | True | True | True | 159/10 | 109579 | True | True | True | True | None | True |
| A | 5500 | stage_5500.pt | 8851997 | 21ff1260648bb493 | True | True | True | 159/10 | 109579 | True | True | True | None | None | True |
| A | 6000 | stage_6000.pt | 1342621 | c4f655c155e64079 | True | True | True | 159/10 | 109579 | True | True | True | True | True | True |
| B | 1000 | stage_1000.pt | 2359133 | e924c384f7d5d6c0 | True | True | True | 159/10 | 109579 | True | True | True | True | None | True |
| B | 1500 | stage_1500.pt | 5006237 | 8edad172666623d4 | True | True | True | 159/10 | 109579 | True | True | True | None | None | True |
| B | 2000 | stage_2000.pt | 6551261 | 0ddfd8d87a26b529 | True | True | True | 159/10 | 109579 | True | True | True | True | None | True |
| B | 2500 | stage_2500.pt | 4127965 | 7a69f4dfeb7f1885 | True | True | True | 159/10 | 109579 | True | True | True | None | None | True |
| B | 3000 | stage_3000.pt | 6312989 | 1c40cf4fdbb446c2 | True | True | True | 159/10 | 109579 | True | True | True | True | None | True |
| B | 3500 | stage_3500.pt | 1542493 | 9086f7fb3d7f122a | True | True | True | 159/10 | 109579 | True | True | True | None | None | True |
| B | 4000 | stage_4000.pt | 7607517 | 3ddd940586b3002c | True | True | True | 159/10 | 109579 | True | True | True | True | None | True |
| B | 4500 | stage_4500.pt | 4585629 | e095695b4af32752 | True | True | True | 159/10 | 109579 | True | True | True | None | None | True |
| B | 5000 | stage_5000.pt | 5052317 | 56482c79f844e25f | True | True | True | 159/10 | 109579 | True | True | True | True | None | True |
| B | 5500 | stage_5500.pt | 8236061 | f4fa0be139bc24a7 | True | True | True | 159/10 | 109579 | True | True | True | None | None | True |
| B | 6000 | stage_6000.pt | 1342621 | cbd5f49ed60ad312 | True | True | True | 159/10 | 109579 | True | True | True | True | True | True |
| C | 1000 | stage_1000.pt | 3014437 | 01fde006fef1d484 | True | True | True | 159/10 | 109836 | True | True | True | True | None | True |
| C | 1500 | stage_1500.pt | 2847205 | 8383da0c2459a884 | True | True | True | 159/10 | 109836 | True | True | True | None | None | True |
| C | 2000 | stage_2000.pt | 5757093 | 4e8386cb9c9cf9c2 | True | True | True | 159/10 | 109836 | True | True | True | True | None | True |
| C | 2500 | stage_2500.pt | 4233061 | cc5fc639d9a70b59 | True | True | True | 159/10 | 109836 | True | True | True | None | None | True |
| C | 3000 | stage_3000.pt | 5284709 | 6dc8c8cac3ded0e6 | True | True | True | 159/10 | 109836 | True | True | True | True | None | True |
| C | 3500 | stage_3500.pt | 4051621 | f57c27a49bd9705c | True | True | True | 159/10 | 109836 | True | True | True | None | None | True |
| C | 4000 | stage_4000.pt | 2518117 | dd1492ea71bcd241 | True | True | True | 159/10 | 109836 | True | True | True | True | None | True |
| C | 4500 | stage_4500.pt | 2391077 | c74ee6d62c0299da | True | True | True | 159/10 | 109836 | True | True | True | None | None | True |
| C | 5000 | stage_5000.pt | 2786661 | 3545655f1fbc6558 | True | True | True | 159/10 | 109836 | True | True | True | True | None | True |
| C | 5500 | stage_5500.pt | 5146661 | 6052d95f454ef98c | True | True | True | 159/10 | 109836 | True | True | True | None | None | True |
| C | 6000 | stage_6000.pt | 1348069 | b287861e60d88069 | True | True | True | 159/10 | 109836 | True | True | True | True | True | True |
