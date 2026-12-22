# SMOKE_EQUIVALENCE_REPORT — 统一评估器与历史闭环一致性的冒烟验证

生成时间：请以文件系统时间见 manifest。

测试目的：在正式复用历史结果前，验证统一评估器 co_eval_worker.py 对同一历史 checkpoint、同任务清单、同环境/状态/动作/奖励/确定性推理，产生与历史逐任务日志一致的结果。

## K10-A DDQN ep4000 (2 tasks, dev300)

- 任务数比较：2；逐字段比较字段数：15；不一致数：0。
- 结果：EXACT MATCH
- new journal SHA256: `b85a124a575b225f4bf9f06c9ff1922612ae5cc6a0f222e18d68410af0f7a43d`
- historical journal SHA256: `0f947543d4f99071d3247ddeea093114762f8ba29328f2a88234faa3714cfc38`

## K11-A DDQN ep5000 (2 tasks, val_seen)

- 任务数比较：2；逐字段比较字段数：15；不一致数：0。
- 结果：EXACT MATCH
- new journal SHA256: `f9a81b164d84c003558ace0e945d21f2962577e69b6f79250efaed23ffee825b`
- historical journal SHA256: `c041d5c36bd86e307f8d03e0f2e237e9a00f629aae22b868440b1af7fe84d7d1`

## 新实现与固定策略冒烟

- K10-A Standard DQN ep6000 1 task（新网络 QNet17/Standard target）：成功运行并产生完整行。
- K10-A Dueling DQN ep6000 1 task（DuelingQNet17，Standard target，非Double）：成功运行并产生完整行。
- K11-A Standard DQN ep6000 1 task、K11-A Dueling DQN ep6000 1 task：成功运行，K11-A 159-d状态构造正常。
- RAGA-F1 Val-Seen 1 task：成功运行，Q_F1 原值来源通过质量审计；随后按精确 double Q_F1 重启完整正式任务并在 recovery_log 记录。
- 单元测试 tests/test_unified_eval.py：7项全部通过（奖励/SWSE恒等式、C1 tie rule、RAGA-F1规则、质量来源、checkpoint范围与历史审计）。

