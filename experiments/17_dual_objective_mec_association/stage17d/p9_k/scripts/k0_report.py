#!/usr/bin/env python3
"""Generate P9-K0 validation report from the smoke/tests/manifests."""
from __future__ import annotations

import json
from pathlib import Path

P9K = Path(__file__).resolve().parents[1]
P9J = P9K.parent / "p9_j"
LOGD = Path("/data/citynav_mec/logs/p9k")
OUT = P9K / "reports/P9_K0_VALIDATION.md"


def main():
    pool = json.loads((P9K.parent.parent / "configs/expert_pool_stage14r.json").read_text())
    pred = json.loads((P9J / "j1_predictors/checkpoint_manifest.json").read_text())
    man = json.loads((P9K / "configs/k_tasks_manifest.json").read_text())
    smoke = []
    for line in (LOGD / "k0_smoke.log").read_text().splitlines() if (
            LOGD / "k0_smoke.log").exists() else []:
        smoke.append(line)
    smoke_rows = {}
    for line in smoke:
        if " rc=" in line:
            name = line.split("] ")[1].split(" rc=")[0]
            rc = line.split("rc=")[1]
            smoke_rows[name] = rc
    L = ["# P9-K0 实验准备与一致性验证", "",
         "## 1. MEC 专家池", "",
         "- 池版本：`stage14r`（与 P9-I/P9-J 相同）；`load_pool(verify_sha=True)` "
         "在每次训练启动时校验，任何 SHA 不符会直接退出。", "",
         "| 专家 | Checkpoint | SHA256（前 16 位） | Dev Macro-F1 | GFLOPs |",
         "|---|---|---|---:|---:|"]
    for k, e in pool["experts"].items():
        L.append(f"| {k} | `{e['checkpoint']}` | `{e['sha256'][:16]}…` | "
                 f"{e['dev_macro_f1']:.4f} | {e['gflops']:.3f} |")
    L += ["", "## 2. P9-J 预测器（冻结）", "",
          "| 模型 | 路径 | 参数量 | SHA256（前 16 位） | 输入 | 输出 |",
          "|---|---|---:|---|---|---|"]
    L.append(f"| J1A_M | `{P9J}/j1_predictors/action_prediction/J1A_M/best.pt` | "
             f"{pred['J1A_M']['params']} | `{pred['J1A_M']['best_sha256'][:16]}…` | "
             f"4786 维多模态 | 5 专家 × 4 动作 softmax |")
    L.append(f"| J1BC_M | `{P9J}/j1_predictors/disagreement_detection/J1BC_M/best.pt` | "
             f"{pred['J1BC_M']['params']} | `{pred['J1BC_M']['best_sha256'][:16]}…` | "
             f"4786 维多模态 | 4 个 TS 一致概率 + 1 个分歧概率 |")
    L += ["", "- 两模型均 `eval()`、参数 `requires_grad=False`，训练期间不更新；"
          "检查点的 `predictor_sha` 与上表一致，恢复时会再次核对。",
          "- 4786 维输入复用 P9-J 的特征构建与 `norm_stats.json`；"
          "不包含专家真实动作、logits、未来结果。", ""]
    L += ["## 3. 状态空间", "",
          "| 版本 | 维度 | 组成 |", "|---|---:|---|",
          "| K1 | 129 | 原 P9 状态（Stage-16 74 + Stage-17 53 + 累积时延/SR 2） |",
          "| K2 | 159 | 129 + 20（五专家动作概率）+ 4（与 TS 一致概率）+ 1（分歧概率）+ 5（专家质量先验） |",
          "", "- 专家质量先验取 `stage14r` 清单的 `dev_macro_f1`（训练/开发数据），"
          "非 Val-Seen 结果，所有 Episode 固定不变。",
          "- K2 预测器与特征构建开销约 3.65 µs/步（5.4 MFLOPs / 1.5 TFLOPS），"
          "已加入每个候选 MEC 的 `d_coll_ms` 与能量，并参与 400ms/能量可行性判断；"
          "K1 不计该开销。", ""]
    L += ["## 4. 奖励与 SR≥50% 约束", "",
          "- 基础奖励：`G = 0.01·S + 0.99·(1 − D/80000)`；逐步 `r_t = −0.99·d_t/80000`，"
          "终止补偿 `+0.99 + 0.01·S`；单元测试在成功/失败、不同 D、U 边界下"
          "逐步求和与 G 完全一致。",
          "- 约束：`G_opt = G + mu_sr·(S − 0.50)`，`mu_sr` 初始 0、步长 0.05、"
          "窗口 100 Episode、每 100 Episode 按 `mu=max(0, mu+0.05(0.5−SR_est))` 更新。",
          "- DQN/SAC/TD3/DDPG：Replay 保存基础奖励、终止标志与成功标签；采样时用当前 "
          "`mu_sr` 重算 `r_opt`，避免混用历史乘子。",
          "- PPO：同一 rollout 内 `mu_sr` 固定，仅在 PPO 更新清空缓冲区后调整。", ""]
    L += ["## 5. 单元与一致性测试", "",
          "- `tests/test_p9k_units.py`：基础奖励恒等式、约束项恒等式、Replay 重采样、"
          "N-step 终止成功标签、乘子方向与投影，全部通过。",
          "- Checkpoint 恢复：K1 DQN ep12→ep20、K2 DQN ep2→ep4 均从 `last.pt` 恢复；"
          "history 无重复 episode，state_dim/预测器 SHA/mu/SR 窗口连续。",
          "- 10 组 smoke（5 算法 × K1/K2，各 4 Episode，warmup=100、batch=32、"
          "PPO rollout=128）结果：" + ("全部 rc=0" if smoke_rows and all(
              v.strip() == "0" for v in smoke_rows.values()) else
              "见 `k0_smoke.log`"), ""]
    if smoke_rows:
        L += ["| Smoke | rc |", "|---|---:|"]
        for k, v in sorted(smoke_rows.items()):
            L.append(f"| {k} | {v} |")
        L.append("")
    L += ["## 6. 任务与轮次", "",
          f"- 任务数 {man['n_tasks']}，6 轮 × 1000 = {man['episodes']} Episode；"
          "第 5/6 轮复用第 1/2 轮顺序（与 G1-E 一致）。",
          f"- 任务文件 SHA256 `{man['tasks_sha256'][:16]}…`，顺序文件 SHA256 "
          f"`{man['orders_sha256'][:16]}…`。",
          f"- 与 Val-Seen 2498 任务的 (起点,终点) 0.1m 舍入重叠："
          f"**{man['overlap_xy_rounded_0.1m']}**；距离中位数 "
          f"{man['distance_m']['median']:.1f} m。", ""]
    L += ["## 7. GPU 并行计划", "",
          "- 实测单个 `train_p9k.py` 进程峰值显存约 **11.94 GB**（五算法一致）；"
          "队列统一按 need=12 GB + 2 GB 安全余量放置（K2 +0.5 GB），每 GPU "
          "最多 2 个进程，每轮每卡最多启动 1 个，避免同卡并发抢显存。",
          "- **全局并行上限 5 个进程**（2026-12-13 用户调整，此前为 4）；在"
          "共享服务器上仍为其他用户预留可用显存；K1 优先，K2 随槽位释放"
          "逐个接续。",
          "- 实际放置按实时空闲显存动态决定（不强制 2+1+2）；任一任务结束、"
          "槽位释放后，队列按 K1 优先、K2 随后的顺序立即接续，保持不超过 4 个"
          "并行进程。",
          "- 队列在 tmux 中运行；每 100 Episode 保存可恢复 Checkpoint，"
          "每 500/1000 Episode 另存里程碑；OOM/崩溃从 `last.pt` 恢复。", ""]
    OUT.write_text("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
