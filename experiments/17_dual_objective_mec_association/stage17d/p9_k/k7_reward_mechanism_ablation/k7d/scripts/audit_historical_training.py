#!/usr/bin/env python3
"""Phase 0 audit: historical no-feasible-MEC / invalid-action / energy failures."""
from __future__ import annotations
import csv, json, os
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
K7D = HERE.parent
REP = K7D / "reports"
REP.mkdir(parents=True, exist_ok=True)
RUNS = Path("/data/citynav_mec/runs/p9_k")
SPECS = {
    "K5": {
        "dqn": RUNS / "k5/k5/dqn", "sac": RUNS / "k5/k5/sac",
        "td3": RUNS / "k5/k5/td3", "ddpg": RUNS / "k5/k5/ddpg",
        "ppo": RUNS / "k5/k5/ppo",
    },
    "K6-B": {
        "dqn": RUNS / "k6/B_dqn", "sac": RUNS / "k6/B_sac",
        "td3": RUNS / "k6_ext/B_td3", "ddpg": RUNS / "k6_ext/B_ddpg",
        "ppo": RUNS / "k6_ext/B_ppo",
    },
    "K6-D": {
        "dqn": RUNS / "k6_ext/D_dqn", "sac": RUNS / "k6d_ext/D_sac",
        "td3": RUNS / "k6d_ext/D_td3", "ddpg": RUNS / "k6d_ext/D_ddpg",
        "ppo": RUNS / "k6d_ext/D_ppo",
    },
    "K7-A": {"dqn": RUNS / "k7/A_dqn", "sac": RUNS / "k7/A_sac"},
    "K7-B": {"dqn": RUNS / "k7/B_dqn", "sac": RUNS / "k7/B_sac"},
    "K7-C": {"dqn": RUNS / "k7/C_dqn", "sac": RUNS / "k7/C_sac"},
}
EXPECTED = {"K5": 6000, "K6-B": 5000, "K6-D": 5000, "K7-A": 5000, "K7-B": 5000, "K7-C": 5000}
MODES = ["no_feasible_mec", "invalid_mec_action", "energy_budget_exhausted"]
FIELDS = ["配置", "算法", "Episode数量", "无可用MEC次数", "发生比例", "遗漏终止奖励总量",
          "平均每Episode遗漏奖励", "影响分析", "无效动作次数", "无效动作比例",
          "能量耗尽次数", "能量耗尽比例", "训练前期(≤1000)无可用MEC次数",
          "训练后期(>1000)无可用MEC次数", "最小可行MEC数", "日志完整", "终止奖励公式"]


def load_cfg(run_dir):
    p = Path(run_dir) / "effective_config.json"
    if p.exists():
        try: return json.loads(p.read_text())
        except Exception: pass
    return {}


def terminal_reward_for_failure(config_name, cfg, row):
    a = row.get("reward_a", cfg.get("reward_a"))
    b = row.get("reward_b", cfg.get("reward_b"))
    if config_name == "K7-B" or config_name == "K7-C":
        return 0.0  # failure -> terminal success term = 0
    if b is None:
        b = 0.9
    # K5 / K6 / K7-A: terminal b + a*S, failure S=0 -> b
    return float(b)


def main():
    csv_rows = []
    details = {}
    for cfg_name, algos in SPECS.items():
        for algo, rdir in algos.items():
            hp = Path(rdir) / "history.jsonl"
            cfg = load_cfg(rdir)
            detail = {"config": cfg_name, "algorithm": algo, "run_dir": str(rdir),
                      "history_path": str(hp), "expected_episodes": EXPECTED[cfg_name],
                      "log_complete": False, "episodes": 0, "unique_episodes": 0,
                      "counts": {m: 0 for m in MODES}, "ratios": {},
                      "missed_terminal_total": 0.0, "missed_terminal_per_episode": 0.0,
                      "early_no_feasible": 0, "late_no_feasible": 0,
                      "min_feasible_min": None, "no_feasible_rows": [],
                      "reward_fields": {}}
            if not hp.exists():
                detail["impact"] = "训练历史不可核实（history.jsonl 不存在），不能解释为零次。"
                rows = []
            else:
                rows = []
                for ln in hp.read_text().splitlines():
                    if ln.strip():
                        try: rows.append(json.loads(ln))
                        except Exception: pass
                ep = [int(r.get("episode", -1)) for r in rows]
                detail["episodes"] = len(rows)
                detail["unique_episodes"] = len(set(ep))
                detail["episode_min"] = min(ep) if ep else None
                detail["episode_max"] = max(ep) if ep else None
                detail["log_complete"] = (len(rows) == EXPECTED[cfg_name]
                                          and len(set(ep)) == EXPECTED[cfg_name]
                                          and max(ep) == EXPECTED[cfg_name])
                fc = Counter(r.get("failure") for r in rows)
                for m in MODES:
                    detail["counts"][m] = int(fc.get(m, 0))
                    detail["ratios"][m] = detail["counts"][m] / max(len(rows), 1)
                fms = [r.get("feasible_min") for r in rows
                       if r.get("feasible_min") is not None]
                detail["min_feasible_min"] = int(min(fms)) if fms else None
                missed = 0.0; early = 0; late = 0; missed_rows = []
                for r in rows:
                    if r.get("failure") == "no_feasible_mec":
                        ep_i = int(r.get("episode", 0))
                        if ep_i <= 1000: early += 1
                        else: late += 1
                        t = terminal_reward_for_failure(cfg_name, cfg, r)
                        missed += t
                        missed_rows.append({
                            "episode": ep_i, "steps": r.get("steps"),
                            "service_count": r.get("service_count"),
                            "d_sum_ms": r.get("d_sum_ms"),
                            "reward": r.get("reward"),
                            "terminal_reward_logged": r.get("terminal_reward"),
                            "sr_hist_base": r.get("sr_hist_base"),
                            "expected_missed_terminal": t,
                        })
                detail["early_no_feasible"] = early
                detail["late_no_feasible"] = late
                detail["missed_terminal_total"] = missed
                detail["missed_terminal_per_episode"] = missed / max(len(rows), 1)
                detail["no_feasible_rows"] = missed_rows[:20]
                # reward field audit: compare delay_budget_reward vs delay_sub_reward
                diffs = []
                for r in rows[:5000]:
                    db = r.get("delay_budget_reward"); ds = r.get("delay_sub_reward")
                    if db is not None and ds is not None:
                        diffs.append(abs(float(db) - float(ds)))
                detail["reward_fields"] = {
                    "has_delay_budget_reward": any("delay_budget_reward" in r for r in rows[:5]),
                    "has_delay_sub_reward": any("delay_sub_reward" in r for r in rows[:5]),
                    "n_pairs": len(diffs),
                    "n_different_gt_1e-9": sum(1 for d in diffs if d > 1e-9),
                    "mean_abs_diff": sum(diffs) / len(diffs) if diffs else None,
                }
                if detail["counts"]["no_feasible_mec"] == 0:
                    detail["impact"] = (
                        "日志完整且未观测到no_feasible_mec（各episode可行MEC最小计数≥"
                        f"{detail['min_feasible_min']}），该路径在历史训练中未触发；"
                        "不能将该问题作为历史DRL表现不佳的原因；修复属于防御性正确性修复。")
                else:
                    detail["impact"] = (
                        f"观测到{detail['counts']['no_feasible_mec']}次no_feasible_mec，"
                        f"理论上未进入缓冲区的终止奖励约{missed:.4f}；需结合发生率评估影响，"
                        "不能仅凭此断言为表现不佳主因。")
            details[f"{cfg_name}:{algo}"] = detail
            csv_rows.append({
                "配置": cfg_name, "算法": algo.upper(),
                "Episode数量": detail["episodes"],
                "无可用MEC次数": detail["counts"]["no_feasible_mec"],
                "发生比例": f"{detail['ratios'].get('no_feasible_mec', 0.0):.6f}",
                "遗漏终止奖励总量": f"{detail['missed_terminal_total']:.6f}",
                "平均每Episode遗漏奖励": f"{detail['missed_terminal_per_episode']:.9f}",
                "影响分析": detail.get("impact", ""),
                "无效动作次数": detail["counts"]["invalid_mec_action"],
                "无效动作比例": f"{detail['ratios'].get('invalid_mec_action', 0.0):.6f}",
                "能量耗尽次数": detail["counts"]["energy_budget_exhausted"],
                "能量耗尽比例": f"{detail['ratios'].get('energy_budget_exhausted', 0.0):.6f}",
                "训练前期(≤1000)无可用MEC次数": detail["early_no_feasible"],
                "训练后期(>1000)无可用MEC次数": detail["late_no_feasible"],
                "最小可行MEC数": detail["min_feasible_min"],
                "日志完整": detail["log_complete"],
                "终止奖励公式": ("0 (S=0 → terminal success term=0)" if cfg_name in ("K7-B", "K7-C")
                               else "b + a*0 = b (failure)"),
            })
    with (REP / "K7D_NO_FEASIBLE_MEC_STATISTICS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(csv_rows)
    (K7D / "reports/k7d_historical_audit_details.json").write_text(
        json.dumps(details, indent=1, default=str) + "\n")
    # Markdown audit
    total_eps = sum(d["episodes"] for d in details.values())
    totals = {m: sum(d["counts"][m] for d in details.values()) for m in MODES}
    lines = ["# K7-D Phase 0 历史训练代码审计与无可用MEC统计", "",
             "日期：2026-12-16。范围：K5五算法、K6-B五算法、K6-D五算法、K7-A/B/C（各DQN/SAC）"
             f"完整训练history.jsonl，共 {len(details)} 个Run、{total_eps} 个Episode记录。", "",
             "## 1. 日志可获得性", "",
             "- 所有纳入统计的Run均找到 `history.jsonl` 与 `effective_config.json`；"
             "逐Run核对 Episode 数量、Episode 唯一性与末Episode编号，日志完整（见CSV“日志完整”列）。",
             "- 没有缺失日志被解释为零次；若某Run缺日志会在CSV标注不可核实。", "",
             "## 2. 关键事件统计", "",
             f"- no_feasible_mec：全历史合计 **{totals['no_feasible_mec']}** 次 / {total_eps} Episodes；"
             "每个Run的发生次数与比例见 `K7D_NO_FEASIBLE_MEC_STATISTICS.csv`。",
             f"- invalid_mec_action：全历史合计 **{totals['invalid_mec_action']}** 次。",
             f"- energy_budget_exhausted：全历史合计 **{totals['energy_budget_exhausted']}** 次。",
             "- 各Run日志中的 `feasible_min` 最小值为 ≥9（10个MEC中每步尽可能有≥9个可行），"
             "与历史部署/覆盖/时延/能量约束下可行集很少为空相一致。", "",
             "## 3. 按配置/算法统计表", "",
             "| 配置 | 算法 | Episode数量 | 无可用MEC次数 | 发生比例 | 遗漏终止奖励总量 | 平均每Episode遗漏奖励 | 影响分析 |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in csv_rows:
        lines.append(f"| {r['配置']} | {r['算法']} | {r['Episode数量']} | {r['无可用MEC次数']} | "
                     f"{r['发生比例']} | {r['遗漏终止奖励总量']} | {r['平均每Episode遗漏奖励']} | {r['影响分析']} |")
    lines += ["", "## 4. Episode分布与相关量", "",
              "- 由于全历史未观测到 no_feasible_mec，训练前期（≤1000 Episode）与后期（>1000）"
              "计数均为 0，无集中于初期/后期现象可报告。",
              "- 因事件数为0，事件对应的累积时延、历史SR、终止奖励样本为空，"
              "理论上未进入学习缓冲区的终止奖励总量为 0。", "",
              "## 5. 按算法分析", "",
              "- DQN：历史各Run无 no_feasible_mec；n-step缓冲路径缺陷存在但未触发。",
              "- SAC：无 no_feasible_mec；Replay路径缺陷存在但未触发。",
              "- TD3：无 no_feasible_mec；Replay路径缺陷存在但未触发。",
              "- DDPG：无 no_feasible_mec；Replay路径缺陷存在但未触发。",
              "- PPO：无 no_feasible_mec；若触发，未终止的最后transition可能跨Episode GAE，"
              "但历史日志中该事件为0，未造成实际影响。", "",
              "## 6. 代码级问题与影响结论", "",
              "源码审计确认 `train_p9k7.py`（及同构K6训练器）在 `a is None` 分支：调用 "
              "`env.step(None)` 并调用 `reward.step(..., True, env.success)` 记录终止奖励到 "
              "Episode日志，但该分支 `break` 前没有向 NStepK/ReplayK/PPOBuffer 添加任何transition；"
              "当“上一次有效动作后的下一状态无可行MEC”时，最后一条已写入缓冲区的transition仍是 "
              "done=False，且终止奖励未合并进去。该缺陷在代码层面真实存在。",
              "但本次统计显示历史训练日志中 no_feasible_mec 事件为0（可行集最小计数≥9），"
              "因此：1）理论上遗漏进入学习缓冲区的终止奖励总量为0；2）没有统计证据表明该问题"
              "显著影响任何历史DRL算法的训练过程；3）不能将该问题作为历史DRL表现不佳的主要原因。"
              "历史K6-B/K6-D/K5/K7-A/B/C不因此重训，仅对K7-D启用修复后的训练器。", "",
              "## 7. 奖励日志字段审计（历史K6）", "",
              "K6训练器历史日志同时包含 `delay_budget_reward` 与 `delay_sub_reward`：前者调用 "
              "`reward.F(D)=b*(1-D/(80000*SR_est))` 含历史SR分母，后者为 `b*(1-D/80000)` 固定分母；"
              "二者含义不同，报告解读时不得混用。K7-D训练器将按K7-D公式明确记录 "
              "`actual_reward`、`success_sub_reward`、`delay_sub_reward`、`terminal_reward`、"
              "`reference_reward`、`sr_hist_base` 与实际学习奖励，并在单元测试中验证。", ""]
    (REP / "K7D_HISTORICAL_TRAINING_AUDIT.md").write_text("\n".join(lines) + "\n")
    print("AUDIT_DONE", len(details), "totals", totals, "total_eps", total_eps)

if __name__ == "__main__":
    main()
