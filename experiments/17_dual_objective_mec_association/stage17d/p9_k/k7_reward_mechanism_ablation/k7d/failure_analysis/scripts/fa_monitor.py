#!/usr/bin/env python3
"""Persistent progress monitor for K7-D-Failure-Analysis (CPU-only analysis)."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

FA = Path("/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/"
          "stage17d/p9_k/k7_reward_mechanism_ablation/k7d/failure_analysis")
LOGD = Path("/data/citynav_mec/logs/p9_k7d_fa")
LOGD.mkdir(parents=True, exist_ok=True)
STATE = LOGD / "pipeline_state.json"
LATEST = LOGD / "latest_report.md"
MONSTATE = LOGD / "monitor_state.json"
FINAL = LOGD / "FINAL_FA_PUBLISHED"


def nowstr():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def gpu_snapshot():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def main():
    while True:
        st = load_json(STATE, {}) or {}
        stages = st.get("stages", {})
        done = [k for k, v in stages.items() if v.get("done")]
        total = 4
        pct = min(100.0, len(done) / total * 100.0)
        lines = [f"【K7-D-Failure-Analysis 自动进展｜{nowstr()}】", ""]
        lines.append(f"分析模式：CPU 离线分析（不需要补充闭环测评；未占用 GPU）。")
        lines.append(f"阶段进度：{len(done)}/{total} 阶段完成（{pct:.1f}%）；已完成阶段：{', '.join(done) if done else '无'}。")
        if FINAL.exists():
            lines.append("最终状态：全部阶段完成，最终报告/清单已推送并完成远程验证（FINAL_FA_PUBLISHED）。")
        else:
            lines.append("当前阶段：分析/绘图/分阶段推送流水线运行中。")
        # output presence
        req = ["K7D_TRAIN_SUCCESS_FAILURE_STATISTICS.csv", "K7D_LATENCY_DECOMPOSITION.csv",
               "K7D_VAL_SEEN_SUCCESS_FAILURE.csv", "K7D_VAL_UNSEEN_SUCCESS_FAILURE.csv",
               "K7D_PAIRED_TASK_COMPARISON.csv", "K7D_FAILURE_TYPE_ANALYSIS.csv",
               "K7D_DATA_INTEGRITY_AUDIT.md", "K7D_FAILURE_ANALYSIS_FINAL_REPORT.md",
               "K7D_FAILURE_ANALYSIS_COMPLETION_MANIFEST.json"]
        present = [f for f in req if (FA / f).exists()]
        lines.append(f"交付文件：{len(present)}/{len(req)} 已生成。")
        plots = sorted((FA / "plots").glob("*.png"))
        lines.append(f"图：{len(plots)}/6 PNG 已生成（同时保存 PDF 与源数据）。")
        # key stage results if available
        try:
            d = list(csv.DictReader(open(FA / "K7D_LATENCY_DECOMPOSITION.csv")))
            if d:
                lines.append("阶段性结论（分解，前500 vs 后500）：")
                for r in d:
                    lines.append(f"- {r['algo']}: ΔD_all={float(r['delta_D_all_ms']):+.1f} ms；成功时延贡献 {float(r['contrib_3f_success_latency_ms']):+.1f}，"
                                 f"失败时延贡献 {float(r['contrib_3f_failure_latency_ms']):+.1f}，SR 组成贡献 {float(r['contrib_3f_SR_ms']):+.1f} ms；"
                                 f"恒等式误差 {float(r['identity_diff_3f_ms']):.2e} ms。")
        except Exception:
            pass
        try:
            vs = list(csv.DictReader(open(FA / "K7D_VAL_SEEN_SUCCESS_FAILURE.csv")))
            if vs:
                by = {r["method"]: r for r in vs}
                if "SAC" in by and "TD3" in by:
                    lines.append("Val-Seen 关键点：SAC SR " + f"{float(by['SAC']['sr'])*100:.2f}% 失败累积时延 {float(by['SAC']['D_failure_ms']):.0f} ms；"
                                 f"TD3 SR {float(by['TD3']['sr'])*100:.2f}% 失败累积时延 {float(by['TD3']['D_failure_ms']):.0f} ms。")
        except Exception:
            pass
        # pipeline / push status
        pstat = load_json(LOGD / "git_push_status.json", {}) or {}
        lines.append(f"GitHub：{pstat.get('last_success_commit','无')}（最近成功 {pstat.get('last_success_time','—')}；last_success={pstat.get('last_success')}）。")
        lines.append("GPU（只读快照）：" + " | ".join(gpu_snapshot().splitlines()))
        # pipeline log tail
        try:
            tail = (LOGD / "pipeline.log").read_text().splitlines()[-5:]
            lines.append("最近流水线日志：")
            lines.extend("  " + x for x in tail)
        except Exception:
            pass
        lines.append(f"heartbeat={time.time():.0f}")
        LATEST.write_text("\n".join(lines) + "\n")
        ms = load_json(MONSTATE, {}) or {}
        ms.update({"heartbeat": time.time(), "heartbeat_iso": nowstr(),
                   "last_report_time": time.time(), "last_report_iso": nowstr(),
                   "pipeline_stages_done": len(done)})
        MONSTATE.write_text(json.dumps(ms, indent=1))
        time.sleep(60)


if __name__ == "__main__":
    main()
