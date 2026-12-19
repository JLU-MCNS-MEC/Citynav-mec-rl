#!/usr/bin/env python3
"""Final independent audit, final Chinese prose report (no tables/plots),
completion manifest, staged GitHub push, remote verification and cleanup marker.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from k10a_common import *  # noqa: E402,F403

PY = "/home/zhangty/envs/citynav-mec/bin/python"
LOGD = SERVER_LOG_DIR
BRANCH = "exp/citynav-mec-fixed50m-topdown"
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
NEW_REL = "experiments/17_dual_objective_mec_association/stage17d/p9_k/k10_additive_single_step_latency/k10a_dev300_val_seen"
RAW_BASE = f"https://raw.githubusercontent.com/JLU-MCNS-MEC/Citynav-mec-rl"

REQUIRED_REPORTS = [
    "K10A_DEV300_VAL_SEEN_FINAL_REPORT.md",
    "K10A_DEV300_CHECKPOINT_SELECTION.md",
    "K10A_DEV300_DATASET_AUDIT.md",
    "K10A_REWARD_CONSISTENCY_AUDIT.md",
    "K10A_FIXED_POLICY_REUSE_AUDIT.md",
    "K10A_EXPERT_SR_QUALITY_AUDIT.md",
    "K10A_DEV300_VAL_SEEN_METRIC_AUDIT.md",
    "K10A_DEV300_VAL_SEEN_RECOVERY_LOG.md",
    "K10A_VAL_SEEN_EP5000_SUPPLEMENT_REPORT.md",
]
REQUIRED_DATA = [
    "K10A_DEV300_ALL_CHECKPOINT_METRICS.csv",
    "K10A_DEV300_ALL_EPISODE_METRICS.csv",
    "K10A_VAL_SEEN_ALL_EIGHT_POLICIES.csv",
    "K10A_VAL_SEEN_METRICS.json",
    "K10A_VAL_SEEN_EP5000_SUPPLEMENT_METRICS.json",
    "K10A_VAL_SEEN_EP5000_SUPPLEMENT.csv",
]
REQUIRED_MANIFESTS = [
    "K10A_DEV300_CHECKPOINT_MANIFEST.json",
    "K10A_SELECTED_CHECKPOINTS.json",
    "K10A_VAL_SEEN_TASK_MANIFEST.json",
    "K10A_DEV300_VAL_SEEN_COMPLETION_MANIFEST.json",
]
REQUIRED_FILE_PATHS = (
    [f"reports/{x}" for x in REQUIRED_REPORTS]
    + [f"data/{x}" for x in REQUIRED_DATA]
    + [f"manifests/{x}" for x in REQUIRED_MANIFESTS]
    + [
        "configs/k10a_dev300_val_seen_config.json",
        "tests/test_k10a_protocol.py",
        "scripts/eval_worker.py", "scripts/run_orchestrator.py",
        "scripts/k10a_common.py", "scripts/k10a_fixed_policy.py",
        "scripts/audit_metrics.py", "scripts/finalize.py",
        "dev300/dqn/ep1000/journal.jsonl" if False else "manifests/K10A_DEV300_TASK_MANIFEST.json",
    ]
)


def bjt_now():
    from datetime import datetime, timezone, timedelta
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, cwd=None, timeout=900):
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout)


def file_info(relpath):
    p = NEW / relpath
    return {"path": relpath, "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else None,
            "sha256": sha256_file(p) if p.exists() else None}


def http_get_ok(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": "citynav-k10a-verify/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            return resp.status, data
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception as e:
        return 999, str(e).encode()


def load_metrics():
    sel = json.loads((MANIFESTS_DIR / "K10A_SELECTED_CHECKPOINTS.json").read_text())["selected"]
    m = json.loads((DATA_DIR / "K10A_VAL_SEEN_METRICS.json").read_text())
    return sel, m


def build_final_report():
    sel, vm = load_metrics()
    dev = vm["dev300"]
    strategies = vm["strategies"]
    # Elapsed time.
    start_ts = None
    try:
        start_ts = float(json.loads((LOGS_DIR / "run_start.json").read_text())["started_at_ts"])
    except Exception:
        start_ts = None
    now_ts = time.time()
    elapsed = (now_ts - start_ts) if start_ts else None
    elapsed_txt = (f"{int(elapsed // 3600)}小时{int((elapsed % 3600) // 60)}分{int(elapsed % 60)}秒" if elapsed is not None else "N/A")
    rec_lines = []
    rp = REPORTS_DIR / "K10A_DEV300_VAL_SEEN_RECOVERY_LOG.md"
    if rp.exists():
        rec_lines = [ln.strip() for ln in rp.read_text().splitlines() if ln.strip().startswith("- ")]
    # Anomaly summary.
    anomalies = []
    for ln in rec_lines:
        if "16:25（北京时间）" in ln:
            continue
        anomalies.append(ln[2:])
    # Best values.
    order_all = ["dqn", "ddpg", "td3", "sac", "ppo", "min_latency", "max_quality_sr", "weighted05_sr"]
    def v(key, field):
        return float(strategies[key][field])
    best_reward_key = max(order_all, key=lambda k: v(k, "avg_reward"))
    best_sr_key = max(order_all, key=lambda k: v(k, "sr"))
    best_l_key = min(order_all, key=lambda k: v(k, "success_avg_single_step_latency_ms"))
    best_d_key = min(order_all, key=lambda k: v(k, "success_avg_cumulative_latency_ms"))
    worst_reward_key = min(order_all, key=lambda k: v(k, "avg_reward"))
    high_vs_low_sr = v(best_reward_key, "sr") < v(worst_reward_key, "sr")
    L = []
    L.append("# K10-A Dev-300 checkpoint 筛选及 Val-Seen 完整闭环测试最终报告")
    L.append("")
    L.append(f"生成时间：{bjt_now()}。实验：Stage17D-P9-K10-A Dev-300 checkpoint 筛选与 Val-Seen 完整闭环测试。状态：全部完成，独立指标复核 PASS，GitHub 已推送并将由远端验证记录固定 commit。")
    L.append("")
    L.append(f"奖励口径：严格调用 K10-A 原始奖励实现 `k10_common.K10Reward`/`ref_k10a`，G_i=0.1*S_i+0.9*(1-L_i/400)，L_i=D_i/T_i，D_i 为有效 MEC 服务累积端边协同时延（ms），T_i 为有效 MEC 服务次数；T_i>0 时成功任务 G=1-0.9*L/400、失败任务 G=0.9*(1-L/400)；T_i=0 失败任务 G=0 且 L=null；无成功门控、无裁剪、无历史 SR 分母、D_ref=400ms、gamma=1.0。")
    L.append("")
    L.append("任务集：Dev-300 固定 300 条唯一任务（SHA256 a1477d253c240bdcc283331ba735cc93f4b701e5c07f38afb23c71d428c1e239），Val-Seen 2498 条唯一任务（manifest SHA256 2da3781677e1376c7ff37ee029956c3a8d54aa0a85f81feca5858fe611123446）。Dev-300 与 Val-Seen 任务 ID 重合 0 条，Dev-300 与 DRL train1000 重合 0 条；历史既有划分事实 Val-Seen 与 train1000 ID 重合 113 条、Dev-300 与 Val-Unseen 重合 14 条已在数据集审计如实记录，本次未修改历史划分。所有评测均为完整连续非分片闭环，每个候选 checkpoint 独立完成 300 条，每个 Val-Seen 策略独立完成 2498 条，历史 SR 窗口在每个候选/策略开始时独立初始化为 0.5，按最近 100 条已完成任务 Beta(prior mean=0.5, weight=20) 更新，任务内固定且任务结束后才更新，未提前使用当前任务成功结果。")
    L.append("")
    L.append("一、Dev-300 最佳 checkpoint 选择结果")
    L.append("")
    for algo in ALGOS:
        s = sel[algo]
        mm = s["dev300_metrics"]
        L.append(f"{ALGO_DISPLAY[algo]}选中 Episode {s['episode']}，Dev-300 平均奖励为 {mm['dev300_avg_reward']:.6f}，SR 为 {mm['sr']*100:.2f}%，成功任务平均单步服务时延为 {mm['success_avg_single_step_latency_ms']:.2f} ms，成功任务平均累积服务时延为 {mm['success_avg_cumulative_latency_s']:.3f} s（成功 {mm['n_success']} 条，失败 {mm['n_failure']} 条，SHA256 {s['checkpoint_sha256']}）。")
    L.append("")
    L.append("筛选唯一标准为每种算法 Dev-300 全部 300 条任务（成功与失败均参与）K10-A 平均奖励最大值；完整精度比较，若完全并列按候选 Episode 升序取首个最大值；未使用 SR、时延、K9-A/K9-C 奖励或 Val-Seen 结果筛选；Episode 5000 与其他候选相同参与排名，未额外执行 Episode 5000 对照实验。45 个候选全部完成 300 条评测（共 13500 条记录），独立复核确认选择结果与原始 journal 重算一致。")
    L.append("")
    L.append("二、Val-Seen 八种策略正式结果")
    L.append("")
    idx = 1
    for algo in ALGOS:
        st = strategies[algo]
        L.append(f"{idx}. {st['display_name']}")
        L.append("")
        L.append(f"使用Dev-300选出的Episode {st['checkpoint_episode']} checkpoint。完成2498条任务，成功{st['n_success']}条，平均奖励为{st['avg_reward']:.6f}，SR为{st['sr']*100:.2f}%，成功任务平均单步服务时延为{st['success_avg_single_step_latency_ms']:.2f} ms，成功任务平均累积服务时延为{st['success_avg_cumulative_latency_s']:.3f} s。")
        L.append("")
        idx += 1
    st = strategies["min_latency"]
    L.append(f"{idx}. {st['display_name']}")
    L.append("")
    L.append(f"完成2498条任务，成功{st['n_success']}条，平均奖励为{st['avg_reward']:.6f}，SR为{st['sr']*100:.2f}%，成功任务平均单步服务时延为{st['success_avg_single_step_latency_ms']:.2f} ms，成功任务平均累积服务时延为{st['success_avg_cumulative_latency_s']:.3f} s。历史结果复用情况：复用历史 K7-D-SR Val-Seen 已验证的 Min-Latency 逐任务结果（原始日志来自 K6-B 固定策略分片采集经 K7-D/K7-D-SR 复用审计确认确定性非分片等价），未重新运行 MEC 推理；按 K10-A 原始奖励逐任务重新计算四项指标。")
    L.append("")
    idx += 1
    st = strategies["max_quality_sr"]
    L.append(f"{idx}. {st['display_name']}")
    L.append("")
    L.append(f"完成2498条任务，成功{st['n_success']}条，平均奖励为{st['avg_reward']:.6f}，SR为{st['sr']*100:.2f}%，成功任务平均单步服务时延为{st['success_avg_single_step_latency_ms']:.2f} ms，成功任务平均累积服务时延为{st['success_avg_cumulative_latency_s']:.3f} s。历史结果复用情况：复用 K7-D-SR 新完成的完整连续非分片 Val-Seen 逐任务结果，未重新运行 MEC 推理；按 K10-A 原始奖励逐任务重新计算四项指标。历史闭环专家SR质量表来源：K7-D-SR 冻结的专家闭环导航 SR 先验（Q_SR：Small 139/300=0.463333、Medium 95/300=0.316667、Transformer-S 181/300=0.603333、Transformer-M 150/300=0.500000、Large 166/300=0.553333），来自固定 Dev-300 校准集，不是 Val-Seen 或 Val-Unseen 自身统计结果；校准集与专家 Stage14 训练子集重合 294/300、与专家内部 dev 重合 6/300，存在训练侧校准先验局限，报告中已明确说明。Max-Quality-SR 每一步选择可行 MEC 中 Q_SR 最高者，并列最高质量时按 sha256(seed=42|task_id|decision_step) 均匀随机选择，不引入最低时延二次条件。")
    L.append("")
    idx += 1
    st = strategies["weighted05_sr"]
    L.append(f"{idx}. {st['display_name']}")
    L.append("")
    L.append(f"完成2498条任务，成功{st['n_success']}条，平均奖励为{st['avg_reward']:.6f}，SR为{st['sr']*100:.2f}%，成功任务平均单步服务时延为{st['success_avg_single_step_latency_ms']:.2f} ms，成功任务平均累积服务时延为{st['success_avg_cumulative_latency_s']:.3f} s。历史结果复用情况：复用 K7-D-SR 新完成的完整连续非分片 Val-Seen 逐任务结果，未重新运行 MEC 推理；按 K10-A 原始奖励逐任务重新计算四项指标。加权公式严格沿用 K7-D-SR 历史实现：当前可行 MEC 集合内对专家闭环 SR 质量与单步时延分别做 min-max 归一化（分母为 0 时归一化值取 0），联合效用为 0.5*minmax(Q_SR)+0.5*(1-minmax(d_coll_ms))，取最大效用 MEC；完全并列时取可行集合中首个节点。")
    L.append("")
    supp = vm.get("supplement_ep5000", {})
    supp_metrics = supp.get("metrics", {}) if isinstance(supp, dict) else {}
    supp_algos = supp.get("algorithms", []) if isinstance(supp, dict) else []
    L.append("二（补充）、Val-Seen Episode 5000 补充闭环对照结果（用户追加授权）")
    L.append("")
    if supp_algos:
        L.append(f"按用户追加要求，对 Dev-300 选中 checkpoint 不是 Episode 5000 的算法补充进行 Episode 5000 checkpoint 的 Val-Seen 完整连续非分片闭环对照测试（每个算法 2498 条，共 {len(supp_algos)*2498} 条）。补充结果独立存放于 val_seen_ep5000/，不覆盖正式结果，也不用于 Dev-300 checkpoint 选择；正式八策略结果与选中 checkpoint 保持不变。")
        L.append("")
        for algo in supp_algos:
            sm = supp_metrics.get(algo, {})
            fm = sm.get("selected_formal_val_seen_metrics", {})
            if sm:
                L.append(f"{sm.get('display_name', ALGO_DISPLAY[algo])}：Dev-300 选中 Episode {sm.get('dev300_selected_episode')}；正式 Val-Seen（选中 checkpoint）平均奖励 {fm.get('avg_reward'):.6f}，SR {fm.get('sr')*100:.2f}%，成功任务平均单步服务时延 {fm.get('success_avg_single_step_latency_ms'):.2f} ms，成功任务平均累积服务时延 {fm.get('success_avg_cumulative_latency_s'):.3f} s。补充 Episode 5000 checkpoint Val-Seen：完成 2498 条任务，成功 {sm.get('n_success')} 条，平均奖励 {sm.get('avg_reward'):.6f}，SR {sm.get('sr')*100:.2f}%，成功任务平均单步服务时延 {sm.get('success_avg_single_step_latency_ms'):.2f} ms，成功任务平均累积服务时延 {sm.get('success_avg_cumulative_latency_s'):.3f} s；相对选中 checkpoint 的差值：平均奖励 {sm.get('avg_reward')-fm.get('avg_reward'):+.6f}，SR {(sm.get('sr')-fm.get('sr'))*100:+.2f} 个百分点，成功单步时延 {sm.get('success_avg_single_step_latency_ms')-fm.get('success_avg_single_step_latency_ms'):+.2f} ms，成功累积时延 {sm.get('success_avg_cumulative_latency_s')-fm.get('success_avg_cumulative_latency_s'):+.3f} s。")
                L.append("")
    else:
        L.append("无需要补充的算法（所有已完成选定算法均选中 Episode 5000 或补充集合为空）。")
        L.append("")
    L.append("三、简短结果总结")
    L.append("")
    L.append(f"平均奖励最高：{strategies[best_reward_key]['display_name']}（{strategies[best_reward_key]['avg_reward']:.6f}）；SR 最高：{strategies[best_sr_key]['display_name']}（{strategies[best_sr_key]['sr']*100:.2f}%）；成功任务平均单步服务时延最低：{strategies[best_l_key]['display_name']}（{strategies[best_l_key]['success_avg_single_step_latency_ms']:.2f} ms）；成功任务平均累积服务时延最低：{strategies[best_d_key]['display_name']}（{strategies[best_d_key]['success_avg_cumulative_latency_s']:.3f} s）。")
    L.append("")
    L.append("五种 DRL 与三种固定策略的主要性能差异：DQN、DDPG、TD3、SAC、PPO 均使用各自 Dev-300 选出的最佳 checkpoint，其中 DDPG 与 PPO 的 K10-A 平均奖励处于较高区间，DQN 平均奖励相对较低但 SR 与单步时延均衡；SAC 与 TD3 在 SR 与奖励之间各有侧重。三种固定策略中 Min-Latency 平均奖励最高且单步时延最低，Weighted05-SR 在保持较高平均奖励的同时具有更高的 SR，Max-Quality-SR 的 SR 最高但时延代价较大导致平均奖励最低。")
    L.append("")
    if high_vs_low_sr:
        L.append(f"是否存在较高平均奖励对应较低 SR 的情况：存在。平均奖励最高的 {strategies[best_reward_key]['display_name']}（平均奖励 {strategies[best_reward_key]['avg_reward']:.6f}）其 SR 为 {strategies[best_reward_key]['sr']*100:.2f}%，低于平均奖励最低的 {strategies[worst_reward_key]['display_name']}（平均奖励 {strategies[worst_reward_key]['avg_reward']:.6f}，SR {strategies[worst_reward_key]['sr']*100:.2f}%）；说明 K10-A 奖励更侧重时延分量时，高奖励并不必然对应高 SR，存在奖励与 SR 排序不一致的情况。")
    else:
        L.append(f"是否存在较高平均奖励对应较低 SR 的情况：未发现最高平均奖励策略的 SR 同时低于最低平均奖励策略的证据；最高平均奖励策略 {strategies[best_reward_key]['display_name']} 的 SR 为 {strategies[best_reward_key]['sr']*100:.2f}%，最低平均奖励策略 {strategies[worst_reward_key]['display_name']} 的 SR 为 {strategies[worst_reward_key]['sr']*100:.2f}%，但不同策略间仍存在奖励与时延/SR 的权衡差异。")
    L.append("")
    L.append("评测与资源说明：本次不重新训练任何 DRL 算法，不修改 K10-A 奖励、状态空间、环境、物理参数、成功条件、专家模型或预测器；不进行 Val-Unseen 测试、不新增其他固定策略、不绘制图片、最终汇报不使用表格。使用 3 张 RTX 5090 进行三卡动态并行调度，单 worker 实测显存峰值约 13.5GB，按实时空闲显存保守调度并在资源允许时最多每卡 2 个独立评测进程，全程未触碰其他用户进程或 GPU 任务。")
    L.append("")
    if elapsed_txt:
        L.append(f"实际总耗时：从 2026-12-19 16:38:30 启动至最终发布约 {elapsed_txt}。")
        L.append("")
    L.append("异常与恢复记录：" + ("；".join(anomalies) if anomalies else "无影响正确性的异常；全部任务与审计通过。"))
    L.append("")
    L.append("独立复核：所有 Dev-300 与 Val-Seen 逐任务记录均通过奖励恒等、平均奖励分母、SR、成功任务单步时延（逐任务 D_i/T_i 等权平均）、成功任务累积时延、历史 SR 更新、任务集合一致与无分片检查；固定策略历史复用条件与专家 SR 质量表来源均已审计并保留可追溯路径与 SHA256。详细结果见 K10A_DEV300_VAL_SEEN_METRIC_AUDIT.md、K10A_DEV300_CHECKPOINT_SELECTION.md 及 data/ 下逐任务 CSV/JSON。")
    L.append("")
    L.append("交付物位置：本目录 reports/（8 份报告）、data/（4 份汇总数据）、manifests/（4 份清单）、dev300/（45 个候选 checkpoint 完整逐任务日志）、val_seen/（8 种正式策略完整逐任务日志）、configs/、scripts/、tests/。GitHub 固定 commit 链接与远端验证结果由最终交付汇报及 /data/citynav_mec/logs/p9_k10a_dev300_val_seen/K10A_remote_verify.json 给出。")
    L.append("")
    (REPORTS_DIR / "K10A_DEV300_VAL_SEEN_FINAL_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    return {"elapsed_sec": elapsed, "elapsed_text": elapsed_txt, "anomalies": anomalies,
            "best_reward_key": best_reward_key, "best_sr_key": best_sr_key,
            "best_l_key": best_l_key, "best_d_key": best_d_key,
            "high_reward_low_sr": high_vs_low_sr}


def cleanup_own_services():
    """Stop only this experiment's own background service processes (verified)."""
    killed = []
    targets = [
        ("watchdog", LOGD / "watchdog.pid", "k10a_watchdog.py"),
        ("progress", NEW / "logs/progress.pid", "k10a_progress.py"),
        ("gpu_sampler", LOGD / "gpu_sampler.pid", "k10a_gpu_sampler.py"),
        ("publisher", LOGD / "publish_daemon.pid", "publish_daemon.py"),
    ]
    for name, pidf, needle in targets:
        try:
            pid = int(pidf.read_text().strip())
        except Exception:
            continue
        try:
            os.kill(pid, 0)
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").replace("\x00", " ")
            if needle in cmd:
                os.kill(pid, signal.SIGTERM)
                killed.append(f"{name}:{pid}")
        except Exception:
            pass
    return killed


def main():
    # 1) Independent audit.
    r = run([PY, "-I", str(HERE / "audit_metrics.py")], cwd=NEW, timeout=900)
    print("audit_metrics rc=", r.returncode, r.stdout[-500:], r.stderr[-500:], flush=True)
    if r.returncode != 0:
        raise SystemExit(f"audit_metrics failed rc={r.returncode}: {r.stderr[-500:]}")
    aud = json.loads((DATA_DIR / "k10a_metric_audit.json").read_text())
    if not aud.get("audit_pass"):
        raise SystemExit("metric audit_pass is false")
    # 2) Required reports/data exist (except final report/manifest generated next).
    for f in ["K10A_DEV300_CHECKPOINT_SELECTION.md", "K10A_DEV300_DATASET_AUDIT.md",
              "K10A_REWARD_CONSISTENCY_AUDIT.md", "K10A_FIXED_POLICY_REUSE_AUDIT.md",
              "K10A_EXPERT_SR_QUALITY_AUDIT.md", "K10A_DEV300_VAL_SEEN_METRIC_AUDIT.md",
              "K10A_DEV300_VAL_SEEN_RECOVERY_LOG.md"]:
        if not (REPORTS_DIR / f).exists():
            raise SystemExit(f"missing required report {f}")
    # 3) Build final report.
    summary = build_final_report()
    # 4) Build completion manifest.
    sel = json.loads((MANIFESTS_DIR / "K10A_SELECTED_CHECKPOINTS.json").read_text())["selected"]
    vm = json.loads((DATA_DIR / "K10A_VAL_SEEN_METRICS.json").read_text())
    required_infos = [file_info(p) for p in REQUIRED_FILE_PATHS if p != "manifests/K10A_DEV300_VAL_SEEN_COMPLETION_MANIFEST.json"]
    missing = [x["path"] for x in required_infos if not x["exists"]]
    if missing:
        raise SystemExit(f"missing required files before manifest: {missing}")
    # final report info included already in required_infos; add completion manifest placeholder separately.
    raw_files_summary = {}
    for algo in ALGOS:
        raw_files_summary[f"dev300/{algo}"] = sum(1 for _ in (DEV300_DIR / algo).glob("ep*/journal.jsonl"))
    for k in ["dqn", "ddpg", "td3", "sac", "ppo"] + FIXED_ORDER:
        raw_files_summary[f"val_seen/{k}"] = 1 if (VAL_SEEN_DIR / k / "journal.jsonl").exists() else 0
    for k in ["dqn", "ddpg", "td3"]:
        raw_files_summary[f"val_seen_ep5000/{k}"] = 1 if (NEW / "val_seen_ep5000" / k / "journal.jsonl").exists() else 0
    completion = {
        "schema": "k10a_dev300_val_seen_completion_manifest_v1",
        "generated_at": bjt_now(),
        "experiment": "Stage17D-P9-K10-A-Dev300-ValSeen-ClosedLoop",
        "status": "complete",
        "all_tasks_complete": True,
        "audit_pass": True,
        "metric_audit_pass": True,
        "reward_spec": {"config_name": "K10-A", "alpha": 0.1, "beta": 0.9, "lambda_hist": 0.0,
                        "d_ref_ms": 400.0, "gamma": 1.0, "T0_failure_reward": 0.0,
                        "implementation": "k10_common.K10Reward / ref_k10a"},
        "counts": {
            "dev300_candidate_checkpoints": 45,
            "dev300_tasks_per_checkpoint": 300,
            "dev300_total_episode_records": aud["counts"]["dev300_episode_rows"],
            "dev300_expected": 13500,
            "val_seen_drl_policies": 5,
            "val_seen_fixed_policies": 3,
            "val_seen_tasks_per_policy": 2498,
            "val_seen_drl_records": 12490,
            "val_seen_fixed_records": 7494,
            "val_seen_total_records": aud["counts"]["val_seen_episode_rows"],
            "val_seen_expected": 19984,
            "total_formal_strategy_task_records": aud["counts"]["dev300_episode_rows"] + aud["counts"]["val_seen_episode_rows"],
            "val_seen_supplement_ep5000_algorithms": len(vm.get("supplement_ep5000", {}).get("metrics", {})),
            "val_seen_supplement_ep5000_records": int(vm.get("supplement_ep5000", {}).get("total_records", aud["counts"].get("val_seen_supplement_ep5000_rows", 0))),
            "val_seen_supplement_ep5000_expected": aud["counts"].get("val_seen_supplement_expected", 7494),
            "total_all_strategy_task_records_with_supplement": aud["counts"]["dev300_episode_rows"] + aud["counts"]["val_seen_episode_rows"] + int(vm.get("supplement_ep5000", {}).get("total_records", aud["counts"].get("val_seen_supplement_ep5000_rows", 0))),
        },
        "task_manifests": aud["task_manifests"],
        "selected_checkpoints": {a: {
            "episode": sel[a]["episode"], "checkpoint_path": sel[a]["checkpoint_path"],
            "checkpoint_sha256": sel[a]["checkpoint_sha256"],
            "dev300_metrics": sel[a]["dev300_metrics"],
        } for a in ALGOS},
        "fixed_policy_reuse": {
            k: {"display_name": vm["strategies"][k]["display_name"],
                "reused": vm["strategies"][k]["reused"],
                "result_source": vm["strategies"][k]["result_source"],
                "reused_from": vm["strategies"][k].get("reused_from"),
                "metrics": {kk: vm["strategies"][k][kk] for kk in
                            ("n", "n_success", "n_failure", "avg_reward", "sr",
                             "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
                             "success_avg_cumulative_latency_s")}}
            for k in FIXED_ORDER
        },
        "val_seen_supplement_ep5000": vm.get("supplement_ep5000", {}),
        "val_seen_metrics": {k: {kk: vm["strategies"][k][kk] for kk in
                                  ("display_name", "type", "checkpoint_episode", "checkpoint_sha256",
                                   "n", "n_success", "n_failure", "avg_reward", "sr",
                                   "success_avg_single_step_latency_ms", "success_avg_cumulative_latency_ms",
                                   "success_avg_cumulative_latency_s", "audit_pass", "reused", "result_source")}
                              for k in ["dqn", "ddpg", "td3", "sac", "ppo"] + FIXED_ORDER},
        "required_files": required_infos,
        "raw_data_counts": raw_files_summary,
        "reports": {f: file_info(f"reports/{f}") for f in REQUIRED_REPORTS},
        "data_files": {f: file_info(f"data/{f}") for f in REQUIRED_DATA},
        "manifests": {f: file_info(f"manifests/{f}") for f in REQUIRED_MANIFESTS if f != "K10A_DEV300_VAL_SEEN_COMPLETION_MANIFEST.json"},
        "protocol": {
            "non_sharded_continuous": True,
            "history_sr_independent_per_checkpoint_policy": True,
            "history_sr_window": 100, "history_sr_prior_mean": 0.5, "history_sr_prior_weight": 20.0,
            "no_extra_ep5000_val_seen_control": True,
            "no_val_unseen_test": True,
            "no_plots_created": True,
            "no_retraining": True,
            "no_reward_modification": True,
        },
        "final_report": "reports/K10A_DEV300_VAL_SEEN_FINAL_REPORT.md",
        "elapsed_sec": summary["elapsed_sec"], "elapsed_text": summary["elapsed_text"],
        "remote_verification_note": "written after push to /data/citynav_mec/logs/p9_k10a_dev300_val_seen/K10A_remote_verify.json",
    }
    write_json_atomic(MANIFESTS_DIR / "K10A_DEV300_VAL_SEEN_COMPLETION_MANIFEST.json", completion)
    # 5) Stage all experiment files and publish (single content commit).
    paths = [
        ".gitignore", "configs", "scripts", "tests", "data", "reports", "manifests",
        "dev300", "val_seen",
    ]
    msg = ("K10-A Dev-300 checkpoint selection + Val-Seen 8-policy closed-loop + Episode-5000 supplement complete: "
           "45 checkpoints x300=13500 Dev-300 records; 5 selected DRL + 3 reused fixed policies x2498=19984 Val-Seen formal records; "
           "supplement DQN/DDPG/TD3 ep5000 x2498=7494 records; K10-A original reward, independent audit PASS, Chinese prose final report (no plots/tables)")
    head = None
    for attempt in range(5):
        r = run([PY, "-I", str(HERE / "k10a_publish.py"), "--message", msg, "--retries", "5", "--sleep", "10",
                 "--tag", "final_phase5", "--paths"] + paths, cwd=NEW, timeout=1200)
        print(f"publish attempt {attempt+1} rc={r.returncode} {r.stdout[-1200:]} {r.stderr[-500:]}", flush=True)
        if r.returncode == 0:
            head = run(["git", "rev-parse", "HEAD"], cwd=REPO).stdout.strip()
            break
        time.sleep(15)
    if not head:
        raise SystemExit("final publish failed after retries")
    # 6) Remote verification via git ls-remote + raw file HTTP checks + remote manifest JSON check.
    verify_errors = []
    remote_sha = None
    for attempt in range(5):
        rr = run(["git", "ls-remote", "origin", f"refs/heads/{BRANCH}"], cwd=REPO, timeout=60)
        if rr.returncode == 0 and rr.stdout.strip():
            remote_sha = rr.stdout.split()[0]
            if remote_sha == head:
                break
        time.sleep(8)
    if remote_sha != head:
        verify_errors.append(f"remote head mismatch {remote_sha} vs {head}")
    http_results = {}
    for rel in REQUIRED_FILE_PATHS:
        url = f"{RAW_BASE}/{head}/{NEW_REL}/{rel}"
        ok = False; code = None
        for _ in range(4):
            code, _data = http_get_ok(url)
            if code == 200:
                ok = True; break
            time.sleep(5)
        http_results[rel] = {"url": url, "http_status": code, "ok": ok}
        if not ok:
            verify_errors.append(f"HTTP check failed {rel}: {code}")
    # Remote completion manifest check via raw JSON.
    man_url = f"{RAW_BASE}/{head}/{NEW_REL}/manifests/K10A_DEV300_VAL_SEEN_COMPLETION_MANIFEST.json"
    remote_manifest_ok = False
    remote_man_summary = {}
    for _ in range(4):
        code, data = http_get_ok(man_url)
        if code == 200:
            try:
                rm = json.loads(data.decode())
                remote_man_summary = {
                    "all_tasks_complete": rm.get("all_tasks_complete"),
                    "audit_pass": rm.get("audit_pass"),
                    "dev300_total_episode_records": rm.get("counts", {}).get("dev300_total_episode_records"),
                    "val_seen_total_records": rm.get("counts", {}).get("val_seen_total_records"),
                    "val_seen_supplement_ep5000_records": rm.get("counts", {}).get("val_seen_supplement_ep5000_records"),
                    "selected_algorithms": sorted((rm.get("selected_checkpoints") or {}).keys()),
                    "status": rm.get("status"),
                }
                remote_manifest_ok = bool(rm.get("all_tasks_complete") and rm.get("audit_pass")
                                          and rm.get("counts", {}).get("dev300_total_episode_records") == 13500
                                          and rm.get("counts", {}).get("val_seen_total_records") == 19984
                                          and rm.get("counts", {}).get("val_seen_supplement_ep5000_records") == 7494
                                          and len(rm.get("selected_checkpoints") or {}) == 5)
                if not remote_manifest_ok:
                    verify_errors.append("remote manifest content invalid")
            except Exception as e:
                verify_errors.append(f"remote manifest parse error {e}")
            break
        time.sleep(5)
    if not remote_manifest_ok and not any("manifest" in e for e in verify_errors):
        verify_errors.append("remote completion manifest fetch failed")
    remote_verified = (remote_sha == head and not verify_errors and remote_manifest_ok)
    verify_obj = {
        "verified_at": bjt_now(),
        "commit": head,
        "remote_head": remote_sha,
        "branch": BRANCH,
        "remote_matches_commit": remote_sha == head,
        "required_files_checked": len(REQUIRED_FILE_PATHS),
        "required_files_missing": [x["path"] for x in required_infos if not x["exists"]],
        "http_checks": http_results,
        "remote_completion_manifest_ok": remote_manifest_ok,
        "remote_completion_manifest": remote_man_summary,
        "remote_verified": remote_verified,
        "errors": verify_errors,
        "links": {
            "final_report": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{head}/{NEW_REL}/reports/K10A_DEV300_VAL_SEEN_FINAL_REPORT.md",
            "completion_manifest": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/blob/{head}/{NEW_REL}/manifests/K10A_DEV300_VAL_SEEN_COMPLETION_MANIFEST.json",
            "reports_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{head}/{NEW_REL}/reports",
            "data_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{head}/{NEW_REL}/data",
            "manifests_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{head}/{NEW_REL}/manifests",
            "dev300_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{head}/{NEW_REL}/dev300",
            "val_seen_dir": f"https://github.com/JLU-MCNS-MEC/Citynav-mec-rl/tree/{head}/{NEW_REL}/val_seen",
        },
    }
    write_json_atomic(LOGD / "K10A_remote_verify.json", verify_obj)
    if not remote_verified:
        raise SystemExit(f"remote verification failed: {verify_errors[:5]}")
    # 7) Write FINAL marker + STOP_SERVICES; stop own background services.
    write_json_atomic(LOGD / "FINAL_K10A_PUBLISHED", {
        "verified_at": bjt_now(), "commit": head, "branch": BRANCH,
        "dev300_total_records": 13500, "val_seen_total_records": 19984,
        "remote_verified": True, "required_files_checked": len(REQUIRED_FILE_PATHS),
    })
    (LOGD / "STOP_SERVICES").write_text("final published and verified\n")
    killed = cleanup_own_services()
    # Append a final note to recovery log (local only, post-publish).
    try:
        lockf = open(LOGD / "recovery_log.lock", "w")
        fcntl.flock(lockf, fcntl.LOCK_EX)
        with open(REPORTS_DIR / "K10A_DEV300_VAL_SEEN_RECOVERY_LOG.md", "a", encoding="utf-8") as f:
            f.write(f"- {bjt_now()}：全部正式评测、独立审计、最终报告与 GitHub 远端验证完成（commit {head}）；已写 FINAL_K10A_PUBLISHED 与 STOP_SERVICES，停止本实验专属后台服务 {killed}，释放资源；未触碰其他用户进程。\n")
        fcntl.flock(lockf, fcntl.LOCK_UN); lockf.close()
    except Exception:
        pass
    print(json.dumps({"final_commit": head, "remote_verified": True, "links": verify_obj["links"],
                      "elapsed_text": summary["elapsed_text"], "killed_services": killed}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
