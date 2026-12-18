# K10 异常与恢复日志

- 2026-12-18 20:48:23：ISSUES: monitor state unavailable: [Errno 2] No such file or directory: '/data/citynav_mec/logs/p9_k10/monitor_state.json'
- 2026-12-18 21:13:24：ISSUES: GitHub push failed recently: push timeout 120s
- 2026-12-18 22:43:05：22:39 进度增量 commit 9cdffbe38 本地提交成功，但 GitHub 推送遇 TLS 连接超时（--push-timeout 60s），已记录并将在下一轮自动重试；不影响训练/编排进程。
- 2026-12-18 23:41:33：23:39 进度增量 commit fb01800f1 本地提交成功，GitHub 推送连接超时（45s）暂未成功，已记录并在下一轮自动重试；不影响训练/编排进程。
- 2026-12-18 23:43:28：ISSUES: GitHub push failed recently: push timeout 45s
- 2026-12-18 23:48:28：ISSUES: GitHub push failed recently: push timeout 45s
- 2026-12-18 23:53:28：ISSUES: GitHub push failed recently: push timeout 45s
- 2026-12-18 23:58:28：ISSUES: GitHub push failed recently: push timeout 45s
- 2026-12-19 00:03:29：ISSUES: GitHub push failed recently: push timeout 45s
- 2026-12-19 00:08:29：ISSUES: GitHub push failed recently: push timeout 45s
- 2026-12-19 00:12:03：基础 6 Run 全部完成（audit PASS）。GPU 资源动态变化：其他用户 qiuyh 在 GPU0/1/2 各占约11GB，原“GPU0 双TD3”不可行；动态调度器改为 GPU1 K10-A-TD3、GPU0 K10-B-TD3、GPU2 K10-A-PPO 三卡并行、K10-B-PPO 排队。启动瞬间（00:10:15）调度器因加载期显存未完全计入而误启动第4个 K10-B-PPO（GPU0），在写入任何数据前（00:10:51）立即停止该自启动进程并清理空目录，随后为调度器加入“未落盘加载中扩展进程预留13750MiB”规则防止过载 OOM；未触碰任何其他用户进程/文件/显存设置。
