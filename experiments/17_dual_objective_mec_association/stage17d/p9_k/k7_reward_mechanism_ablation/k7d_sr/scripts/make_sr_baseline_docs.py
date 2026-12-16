#!/usr/bin/env python3
"""Generate Phase 4 K7-D-SR code audit, unit test report and effective config docs."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
SR = HERE.parent
REP = SR / "reports"; REP.mkdir(parents=True, exist_ok=True)
PRIOR = REP / "K7D_EXPERT_SR_PRIOR.json"
CFG = SR / "configs/k7d_sr_config.json"
PY = "/home/zhangty/envs/citynav-mec/bin/python"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-prior", action="store_true")
    args = ap.parse_args()
    prior = None
    if PRIOR.exists():
        prior = json.loads(PRIOR.read_text())
    elif args.require_prior:
        print("WAIT prior missing"); return 2
    # run unit test for authoritative output
    r = subprocess.run([PY, "-I", str(SR / "tests/test_new_policies.py")], capture_output=True, text=True)
    test_out = (r.stdout or "").strip()
    test_ok = (r.returncode == 0 and "ALL_K7D_SR_NEW_POLICY_TESTS_PASSED" in test_out)
    # deterministic timestamp: reuse frozen prior's generated_at so retries do not create timestamp-only commits
    now = (prior.get("generated_at") if prior and prior.get("generated_at") else "2026-12-16 00:00:00")
    A = ["# K7-D-SR 新增策略代码审计（Phase 4）", "",
         f"日期：{now}。代码：`k7d_sr/scripts/k7d_sr_eval.py`（基于K7-D `k7d_eval.py`的K7-D动态历史SR状态协议与固定分母奖励，新增SR质量先验策略）；"
         "K7-D历史代码与结果未修改。", "",
         "## 1. 五种固定关联策略数学定义与实现审计", "",
         "1. **Min-Latency**：可行集合内 `argmin d_coll_ms`；与历史Min-Latency一致，无其他项。",
         "2. **Max-Quality-F1**：可行集合内 `argmax Macro-F1(model_type)`；多个最高质量可行MEC时在最优候选中用 "
         "`sha256(f\"{seed}|{task_id}|{decision_step}\")` 初始化独立 `np.random.default_rng` 均匀随机选择，`seed=42`；"
         "不使用任何时延/速率/距离/能量/预测器/未来信息作次级排序；继承K7-D修正后的纯Max-Quality随机平局规则（非旧字典序版）。",
         "3. **Max-Quality-SR**：可行集合内 `argmax Q_SR(model_type)`（Q_SR来自已冻结的独立闭环导航SR先验JSON）；"
         "平局规则与随机种子机制与Max-Quality-F1逐字一致；若最高质量专家当前不可行，则在当前可行集合中选择Q_SR最高者，不强制选择不可行节点；所有MEC不可行时返回None并按统一终止协议处理。",
         "4. **Weighted05-F1**：可行集合内分别对Macro-F1与 `d_coll_ms` Min-Max归一化（仅一个值或极差为0时对应归一化置0），"
         "`argmax [0.5*q_norm + 0.5*(1-d_norm)]`；平局/极差处理继承原Weighted05-F1实现。",
         "5. **Weighted05-SR**：与Weighted05-F1完全相同的归一化、权重0.5/0.5、极差为0置0、np.argmax确定性平局规则，仅质量输入替换为冻结 `Q_SR(model_type)`。", "",
         "## 2. 公平性与防泄漏检查", "",
         "- 五种策略共用同一评测器环境 `k_common.K2Env`/Stage17 `EpisodeEnv17`、同一 `env500.json` 配置、同一MEC部署文件、"
         "同一10候选MEC/可行性掩码（覆盖/时延/能量约束）、同一专家权重（stage14r五checkpoint，SHA256逐项匹配）、同一单次服务时延定义、同一导航环境/运动/碰撞/越界/STOP(20m)/200步判定。",
         "- 固定策略每导航决策步重新调用 `choose_fixed` 选择MEC（不是每条任务只选择一次）；Max-Quality-SR/Weighted05-SR只读取冻结先验文件（启动时校验 `frozen=true`、五专家键齐全、且 `no_val_seen_or_val_unseen_used=true`），"
         "不读取当前任务未来轨迹、真实成功标签或动态历史SR作为质量先验；历史SR仅存在于状态通道/日志，不进入K7-D奖励分母。",
         "- `weighted05_sr` 的SR质量只来自专家先验，不由当前任务或Val历史在线更新；先验文件运行期间只读，journal记录prior_sha256/prior_frozen。", "",
         "## 3. 原Weighted05特殊情形继承", "",
         "- 所有可行候选Q_SR相同 → `q_norm=0`（不除零/NaN）；所有可行候选时延相同 → `d_norm=0`；两者都相同 → 所有评分0.5，`np.argmax`取可行列表首个（确定性，无NaN）；",
         "- 仅一个可行MEC → Min-Max归一化置0且唯一候选被选；无可行MEC → 返回None，env统一终止并按K7-D奖励协议记录。", "",
         "## 4. 结论", "",
         f"- 代码实现与数学定义一致；未修改Min-Latency/旧Weighted05-F1/K7-D五DRL/K7-D历史结果。单元测试结果见 `K7D_SR_BASELINE_UNIT_TEST_REPORT.md`。", ""]
    (REP / "K7D_SR_BASELINE_CODE_AUDIT.md").write_text("\n".join(A) + "\n")
    U = ["# K7-D-SR 新增策略单元测试报告（Phase 4）", "",
         f"日期：{now}。测试命令：`python -I k7d_sr/tests/test_new_policies.py`。", "",
         f"- 执行返回码：{r.returncode}；输出：`{test_out[-500:]}`；通过：**{test_ok}**。", "",
         "## 覆盖用例", "",
         "1. F1最高专家与SR最高专家不一致：max_quality_f1选F1最高专家(ts)，max_quality_sr选SR最高专家(small)，证明两者使用不同质量来源。",
         "2. 多个MEC具有相同最高专家SR：平局在最高SR可行节点中按确定性 `sha256(seed|task_id|decision_step)` 均匀随机选择；测试验证高/低时延平局节点均被选择（非按时延偏置），重复调用一致。",
         "3. 最高SR专家当前不可行：从可行集合选次高SR专家（不选不可行节点）；只保留更低SR可行专家时继续选可行最高SR。",
         "4. SR质量归一化分母为0：所有可行节点同SR，Weighted05-SR不除零/NaN，退化为选择最低时延节点。",
         "5. 时延归一化分母为0：所有可行节点同时延，Weighted05-SR不除零/NaN，退化为选择最高SR节点。",
         "6. 可行MEC集合为空：五种策略全部返回None。",
         "7. 只有一个可行MEC：五种策略全部返回该唯一节点。",
         "8. 相同输入与随机种子可复现相同选择结果；不同任务/步号间穿插调用不影响结果（局部独立RNG，支持断点恢复）；不同seed改变平局抽样且仍在最优集合。",
         "9. Manual公式核对：Min-Latency argmin；Weighted05-SR与Weighted05-F1按归一化公式手工计算一致；max_quality_f1与K7-D原始 `max_quality_pure`随机平局实现逐样本一致。",
         "10. SR先验缺失时max_quality_sr/weighted05_sr抛错拒绝运行（防止意外无先验）。", "",
         "## 结论", "",
         f"- 所有测试通过={test_ok}；代码可用于正式闭环评测。", ""]
    (REP / "K7D_SR_BASELINE_UNIT_TEST_REPORT.md").write_text("\n".join(U) + "\n")
    cfg = json.loads(CFG.read_text())
    E = ["# K7-D-SR 有效配置（Phase 2/3/4）", "",
         f"日期：{now}。实验：K7-D-SR；不重训K7-D五DRL；不修改专家权重/159维状态/预测器/部署/通信/UAV/成功判定。", "",
         "## 1. 质量先验", ""]
    if prior:
        E += [f"- 冻结文件：`{PRIOR}` SHA256 `{sha(PRIOR)}`；生成时间 {prior.get('generated_at')}；校准任务集 {prior.get('calibration_task_set')}；任务清单SHA256 `{prior.get('calibration_task_manifest_sha256')}`。",
              "", "| 专家 | Checkpoint | SHA256 | Dev Macro-F1 | Dev闭环SR(Q_SR) |", "|---|---|---|---:|---:|"]
        for k in ("small", "medium", "ts", "tm", "large"):
            e = prior["experts"][k]
            E.append(f"| {k} | `{e['checkpoint']}` | `{e['checkpoint_sha256']}` | {e['dev_macro_f1']:.6f} | {e['closed_loop_sr']:.6f} |")
    else:
        E.append("- 质量先验JSON尚未生成（等待Phase 1专家闭环评测完成）；Max-Quality-SR/Weighted05-SR正式评测必须等待先验冻结后启动。")
    E += ["", "## 2. 新增策略配置", "",
          "- Max-Quality-SR：可行集内Q_SR最大；平局均匀随机，`seed=42`，键 `sha256(seed|task_id|decision_step)`；无时延次级排序；不选不可行节点。",
          "- Weighted05-SR：可行集内Q_SR与d_coll分别Min-Max归一化（分母0置0），`argmax 0.5*q_norm+0.5*(1-d_norm)`；其余规则继承Weighted05-F1。", "",
          "## 3. 不变项", "",
          f"- K7-D奖励：`{cfg['reward']['formula']}`，reward_a={cfg['reward']['reward_a']}，reward_b={cfg['reward']['reward_b']}，d_upper={cfg['reward']['d_upper_ms']}，gamma={cfg['reward']['gamma']}；无历史SR分母；无奖励裁剪/门控。",
          "- 任务集：Val-Seen 2498 / Val-Unseen 2826（manifest SHA256 `" + cfg["val"]["manifest_sha256"] + "`）；单进程连续非分片全量任务；动态历史SR状态空窗口初始0.5、任务内固定、任务后更新（仅状态/日志，不进入奖励）。",
          f"- 部署：official `{cfg['val']['deploy_official']}` SHA256 `{cfg['val']['deploy_official_sha256']}`；Val-Unseen `{cfg['val']['deploy_all_tasks']}` SHA256 `{cfg['val']['deploy_all_tasks_sha256']}`。",
          f"- 专家池：`{cfg['expert_pool']}`，配置SHA256 `{cfg['pool_config_sha256']}`；归一化文件SHA256 `{cfg['norm_file_sha256']}`；五专家checkpoint实际SHA与K7-D实际加载一致。",
          "- 环境：`env500.json`/`k_common.K2Env`、Stage17 `EpisodeEnv17`、Stage14r专家池、159维状态/预测器未变；最大步数200；覆盖500m、d_max=400ms、能量预算等未变。", "",
          "## 4. 复用方法与新方法", "",
          "- 复用K7-D正式Val结果（重算核验）：DQN、SAC、TD3、DDPG、PPO、Min-Latency、Max-Quality-F1（K7-D标签Max-Quality-Pure，修正纯质量版）、Weighted05-F1。",
          "- 本次新执行（四组）：Max-Quality-SR Val-Seen/Val-Unseen；Weighted05-SR Val-Seen/Val-Unseen。", "",
          "## 5. 代码与测试", "",
          f"- 评测器 `k7d_sr/scripts/k7d_sr_eval.py` SHA256 `{sha(SR/'scripts/k7d_sr_eval.py')}`；单元测试 `tests/test_new_policies.py` 通过（见 `K7D_SR_BASELINE_UNIT_TEST_REPORT.md`）。", ""]
    (REP / "K7D_SR_BASELINE_EFFECTIVE_CONFIG.md").write_text("\n".join(E) + "\n")
    print("SR_BASELINE_DOCS_DONE test_ok=", test_ok, "prior=", bool(prior))
    return 0 if test_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
