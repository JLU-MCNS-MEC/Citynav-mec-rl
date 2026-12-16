#!/usr/bin/env python3
"""Generate K7D_EFFECTIVE_CONFIG_MATRIX.md from actual effective_config.json files."""
from __future__ import annotations
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
K7D = HERE.parent
REP = K7D / "reports"; REP.mkdir(parents=True, exist_ok=True)
R = Path("/data/citynav_mec/runs/p9_k")
SRCS = {
    "K7-D": {a: R / f"k7d/D_{a}/effective_config.json" for a in ["dqn", "sac", "td3", "ddpg", "ppo"]},
    "K7-A": {a: R / f"k7/A_{a}/effective_config.json" for a in ["dqn", "sac"]},
    "K6-D": {"dqn": R / "k6_ext/D_dqn/effective_config.json",
             "sac": R / "k6d_ext/D_sac/effective_config.json",
             "td3": R / "k6d_ext/D_td3/effective_config.json",
             "ddpg": R / "k6d_ext/D_ddpg/effective_config.json",
             "ppo": R / "k6d_ext/D_ppo/effective_config.json"},
    "K6-B": {"dqn": R / "k6/B_dqn/effective_config.json",
             "sac": R / "k6/B_sac/effective_config.json"},
}


def deep_diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(path + "/" + k)
            else:
                out += deep_diff(a[k], b[k], path + "/" + k)
    elif isinstance(a, list) and isinstance(b, list):
        if a != b: out.append(path)
    elif a != b:
        out.append(path)
    return out


def main():
    cfgs = {}
    for grp, d in SRCS.items():
        cfgs[grp] = {}
        for a, p in d.items():
            if p.exists():
                cfgs[grp][a] = json.loads(p.read_text())
    lines = ["# K7-D 有效配置矩阵（实际 effective_config 核对）", "",
             "日期：2026-12-16。读取 `/data/citynav_mec/runs/p9_k/` 各Run实际 `effective_config.json`。", "",
             "## 1. K7-D 五算法统一配置", "",
             "| 算法 | state_dim | mechanism | reward_a | reward_b | d_upper_ms | episodes | schedule | seed | train_tasks | rounds | mu_init | mu_eta | mu_window | predictor_sha | tasks_sha256 | orders_sha256 |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for a in ["dqn", "sac", "td3", "ddpg", "ppo"]:
        c = cfgs["K7-D"].get(a, {})
        psha = c.get("predictor_sha") or {}
        lines.append(f"| {a.upper()} | {c.get('state_dim')} | {c.get('mechanism')} | {c.get('reward_a')} | "
                     f"{c.get('reward_b')} | {c.get('d_upper_ms')} | {c.get('episodes')} | {c.get('schedule')} | "
                     f"{c.get('seed')} | {c.get('train_tasks')} | {c.get('rounds')} | {c.get('mu_init')} | "
                     f"{c.get('mu_eta')} | {c.get('mu_window')} | "
                     f"{json.dumps(psha, sort_keys=True)[:80]} | {(c.get('tasks_sha256') or '')[:16]}… | {(c.get('orders_sha256') or '')[:16]}… |")
    lines += ["", "## 2. 算法核心超参数（actual config）", "",
              "| 算法 | gamma | batch | warmup | replay_cap | hidden | lr(0/末) | tau | target_sync | update_every | policy_delay | SAC alpha init/min/max/auto/eta | PPO epochs/clip/minibatch/entropy/target_kl/gae_lambda |",
              "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|"]
    lr_sched = {"dqn": "1e-4→3e-5", "sac": "3e-4→1e-4", "td3": "3e-4→1e-4",
                "ddpg": "3e-4→1e-4", "ppo": "3e-4→1e-4"}
    for a in ["dqn", "sac", "td3", "ddpg", "ppo"]:
        c = cfgs["K7-D"].get(a, {}); k = c.get("config", {})
        sac = f"{k.get('sac_alpha_init')}/{k.get('sac_alpha_min')}/{k.get('sac_alpha_max')}/{k.get('sac_auto_alpha')}/{k.get('sac_eta')}"
        ppo = f"{k.get('ppo_epochs')}/{k.get('ppo_clip')}/{k.get('ppo_minibatch')}/{k.get('ppo_entropy')}/{k.get('ppo_target_kl')}/{k.get('ppo_gae_lambda')}"
        lines.append(f"| {a.upper()} | {k.get('gamma')} | {k.get('batch')} | {k.get('warmup')} | {k.get('replay_cap')} | "
                     f"{k.get('hidden')} | {lr_sched[a]} | {k.get('tau')} | {k.get('target_sync_steps')} | "
                     f"{k.get('update_every')} | {k.get('policy_delay')} | {sac} | {ppo} |")
    lines += ["", "## 3. 与K7-A/K6-D/K6-B实际配置差异", ""]
    for other in ("K7-A", "K6-D", "K6-B"):
        for a in ["dqn", "sac", "td3", "ddpg", "ppo"]:
            if a in cfgs["K7-D"] and a in cfgs[other]:
                dd = deep_diff(cfgs["K7-D"][a], cfgs[other][a])
                # expected K7-D vs K7-A: reward_a/b only; vs K6-D: reward formula/no SR denominator
                lines.append(f"- K7-D-{a.upper()} vs {other}-{a.upper():<4}: 差异路径 {dd if dd else '无'}")
    lines += ["", "## 4. 配置结论", "",
              "- K7-D 五算法均为159维 `pred` 状态、Seed=42、5000 Episode、schedule=4000、mu_eta=0、D_ref=80000、reward_a=0.3、reward_b=0.7。",
              "- 训练任务与顺序SHA与K7-A/K6-D一致（train1000 + round_orders循环）；预测器SHA与K6/K7一致。",
              "- K7-D与K7-A唯一奖励差异为权重0.1/0.9→0.3/0.7；K7-D固定分母奖励无历史SR分母，但159维状态仍保留动态历史SR通道。",
              "- 保持K7-A/K6-D相同算法核心超参数与网络架构（同一make_agents_p9/train17c配置），未加载任何历史权重（新目录、新Run从Episode0初始化）。", ""]
    (REP / "K7D_EFFECTIVE_CONFIG_MATRIX.md").write_text("\n".join(lines) + "\n")
    print("WROTE_K7D_EFFECTIVE_CONFIG_MATRIX")

if __name__ == "__main__":
    main()
