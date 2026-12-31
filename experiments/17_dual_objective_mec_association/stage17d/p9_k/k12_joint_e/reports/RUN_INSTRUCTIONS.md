# K12-Joint-E 服务器运行说明 (RUN_INSTRUCTIONS)

## 路径

- 实验仓库目录：`/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e/`
- 正式 runs：`/data/citynav_mec/runs/p9_k/k12_joint_e/runs/`
- 日志：`/data/citynav_mec/logs/p9_k/k12_joint_e/`
- 调度/状态：`/data/citynav_mec/runs/p9_k/k12_joint_e/ops/`
- 独立 smoke（非正式）：`/data/citynav_mec/runs/p9_k/k12_joint_e/smoke/`

## tmux 会话（仅 E 自己）

会话 `citynav_k12_joint_e`：
- 窗口 `ops`：`e_ops.py --interval 10`
- 窗口 `report`：`e_reporter.py --interval 1800`
- 窗口 `watch`：`e_watchdog.py --interval 300`

启动方式（示例）：
```bash
tmux new-session -d -s citynav_k12_joint_e -n ops \
  "cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e && /home/zhangty/envs/citynav-mec/bin/python -I scripts/e_ops.py --interval 10"
tmux new-window -t citynav_k12_joint_e -n report \
  "cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e && /home/zhangty/envs/citynav-mec/bin/python -I scripts/e_reporter.py --interval 1800"
tmux new-window -t citynav_k12_joint_e -n watch \
  "cd /home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_k/k12_joint_e && /home/zhangty/envs/citynav-mec/bin/python -I scripts/e_watchdog.py --interval 300"
```

## 正式启动门禁

1. `audit/PRETRAIN_VALIDATION.json` 必须 `all_passed=true` (17/17)。
2. `e_ops.py` 读取 K12-Joint-D 的 `ops_state.json`（只读）：
   - D 尚有待启动/重试任务、Dev-300 未 18/18、Val-Seen 未创建/未全部启动，或 D running worker
     PID 消失 → 写 `ops/E_YIELD_FOR_D`，不启动 E；运行中的 E 仅在**完整 episode 边界**保存
     `last.pt` 后以 exit code 77 让出显存，等 D 不需要 launch 后再从 `last.pt` 恢复。
   - D 进入最终 Val-Seen 阶段（18 dev 完成、3 val 全部 running/completed、pending=0、无死 worker）
     或 D 完成后，E 才在 GPU 空闲显存满足 `worker_memory_estimate_mib=8200 + safety=3000`
     （并扣除加载中预留）时按优先级 `SAC-Hybrid > DDQN-Branch > DDPG-A > DDPG-B` 启动；
     每 GPU 最多 2 个 E worker，4 个总并发上限。
3. 每个 E 进程约占用 7.4–8.2 GiB 显存；GPU 上已有其他用户约 8 GiB 作业和 D worker 时，调度器不会
   强行启动，绝不通过 OOM 换取并发。

## Smoke / resume 验证

- 10-episode 独立 smoke 目录：`smoke/<algo>_full/`（SAC-Hybrid/DDQN-Branch/DDPG-A/DDPG-B）。
- 严格 resume：从 `smoke_ep10.pt` 运行 `--resume` 到 Ep12，历史仅保留 Ep1–10 前缀并继续 Ep11–12；
  证据汇总到 `smoke/smoke_resume_evidence.json`，由 `e_validate.py` 第15项检查。
- 所有 smoke 均在 `smoke/` 下，不进入正式 runs；正式训练 `fresh_episode0_seed42` 不加载 smoke 权重。

## 日常查看

```bash
cat /data/citynav_mec/runs/p9_k/k12_joint_e/ops/ops_state.json | python -m json.tool | head -80
cat reports/PROGRESS_LATEST.md
tail -50 /data/citynav_mec/logs/p9_k/k12_joint_e/ops.log
cat RECOVERY_LOG.md
```

## 恢复与清理

- 任何异常恢复均记录到 `RECOVERY_LOG.md`；调度器重试从 `last.pt` 恢复，不修改超参/奖励/网络/任务序列。
- 最终验收与远端验证通过后，`scripts/e_cleanup.py` 仅停止 E 自己的 ops/reporter/watchdog/tmux；
  不停止 K12-Joint-D，不删除日志/checkpoint，不启动下一阶段训练。
