# K10-A 奖励一致性审计

生成时间：2026-12-19 16:29:15。测试共 15 项，通过 15 项，失败 0 项，结论：PASS。

严格调用 K10-A 原始实现 `k10_common.K10Reward` 与 `ref_k10a`，公式为 G_i = 0.1*S_i + 0.9*(1 - L_i/400)，L_i = D_i/T_i；T_i>0 的成功任务 G=1-0.9*L/400，失败任务 G=0.9*(1-L/400)；T_i=0 的失败任务 G=0 且 L=null；不使用成功门控、不裁剪、不使用历史 SR 分母。

测试1（成功任务奖励）：PASS。success T=100 D=15000 L=150ms reward=0.662500000000 expected=0.6625。
测试2（失败任务奖励）：PASS。failure T=100 D=15000 L=150ms reward=0.562500000000 expected=0.5625。
测试3（同单步时延成功-失败差值0.1）：PASS。success-failure difference=0.100000000000 expected=0.1。
测试4（零有效服务边界）：PASS。T=0 failure -> reward 0, L=null, step reward 0; T=0 success raises as in original。
测试5（训练/Dev/Val/固定策略重算一致）：PASS。training/eval/fixed recompute use same K10-A implementation; checked 6 cases。
测试6（成功单步时延任务等权平均）：PASS。success avg single-step=150.000000ms (=(100+200)/2), avg cumulative=3500.000000ms (=(1000+6000)/2, not sumD/sumT=175.0)。
测试7（Dev-300分母300）：PASS。Dev-300 mean reward denominator verified 300 (including failures)。
测试8（Val-Seen分母2498）：PASS。Val-Seen mean reward denominator verified 2498 (including failures)。
测试9（每一步重新选择MEC）：PASS。per-step MEC selection verified: mock min-latency selected [0,1,0], actions==steps; DRL act_p9 inside while loop。
测试10（历史SR无当前任务泄露）：PASS。history_sr_before independent of current task; 0.5 -> 0.523809524 -> 0.500000000。
测试11（不同checkpoint历史SR窗口独立）：PASS。independent history windows: one reward object update does not affect another。
测试12（Dev-300按K10-A平均奖励选checkpoint）：PASS。selection by max full-precision K10-A mean reward only; exact tie chooses lower episode; SR ignored。
测试13（Val-Seen加载checkpoint SHA256一致）：PASS。checkpoint SHA256 verification before Val-Seen/Dev-300 load is enforced。
测试14（Max-Quality-SR无最低时延并列破除）：PASS。Max-Quality-SR tie selection independent of latency (both choose node 1); no latency tie-break。
测试15（Weighted05-SR使用正确历史闭环SR质量表）：PASS。frozen closed-loop SR prior verified: small=0.463333(139/300), medium=0.316667(95/300), ts=0.603333(181/300), tm=0.500000(150/300), large=0.553333(166/300); weighted05_sr formula check ok。

说明：Dev-300、Val-Seen 的 DRL 与固定策略重算均调用同一 K10Reward/ref_k10a 实现；eval_worker 在每条任务结束时核对实际逐步奖励和、K10Reward.components 与 ref_k10a 恒等式，误差超过 1e-9 立即失败退出；固定策略历史数据离线重算同样使用 K10Reward 原始公式。
