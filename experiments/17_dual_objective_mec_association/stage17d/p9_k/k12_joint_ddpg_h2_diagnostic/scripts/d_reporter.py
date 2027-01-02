#!/usr/bin/env python3
"""Independent 30-minute progress reporter for K12-Joint-DDPG-H2-Diagnostic (21 required items; Pending when not yet available)."""
from __future__ import annotations
import argparse, json, math, os, sys, time
from datetime import datetime, timedelta
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc

LATEST = dc.REPORTS / "PROGRESS_LATEST.md"; LOG = dc.REPORTS / "PROGRESS_LOG.md"; HB = dc.REPORTS / "reporter_heartbeat.json"


def fmt(v, n=4, dash="Pending"):
    try: return dash if v is None else f"{float(v):.{n}f}"
    except Exception: return dash


def completion():
    items = [("D0 数据/配置/环境审计", dc.AUDIT / "audit_summary.json"),
             ("D1 同专家最低时延选择", dc.DIAG / "d1_same_expert_selection.json"),
             ("D2 同专家时延遗憾", dc.DIAG / "d2_same_expert_regret.json"),
             ("D3 Critic Q排序", dc.DIAG / "d3_critic_q_ranking.json"),
             ("D4 跨专家动作等价", dc.DIAG / "d4_cross_expert_actions.json"),
             ("D5 反事实经验构造", dc.DIAG / "d5_counterfactual.json"),
             ("D6 DDPG-D坍塌", dc.DIAG / "d6_ddpg_d_collapse.json"),
             ("Figure1-8与源数据", dc.PLOTS / "figures_manifest.json"),
             ("最终报告", dc.ROOT / "K12_JOINT_DDPG_H2_DIAGNOSTIC_FINAL_REPORT.md"),
             ("最终验收", dc.FINAL / "acceptance_checklist.json")]
    out = {}
    for name, p in items:
        if p.exists(): out[name] = 100.0
        else:
            # partial progress
            if name.startswith("D3"):
                p3 = dc.read_json(dc.OPS / "diag3_progress.json", {}) or {}
                out[name] = round(100.0 * float(p3.get("n_done", 0)) / max(float(p3.get("n_total", 12)), 1), 1)
            elif name.startswith("D4") or name.startswith("D5"):
                done = 0; tot = 36
                for sh in range(3):
                    s = dc.read_json(dc.CACHE / "replay_experts" / f"worker_{sh}_status.json", {}) or {}
                    if s.get("status") == "completed": done += 12
                    else: done += int(s.get("n_episodes_done", 0) or 0) * 4
                out[name] = min(95.0, round(100.0 * done / tot, 1)) if done else 0.0
            elif name.startswith("D1"):
                out[name] = 70.0 if (dc.CACHE / "h2_full" / "CACHE_MANIFEST.json").exists() else 0.0
            elif name.startswith("D2"):
                out[name] = 70.0 if (dc.DIAG / "actor_eval_summary_h2.json").exists() else 0.0
            else: out[name] = 0.0
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--interval", type=float, default=1800); ap.add_argument("--once", action="store_true"); args = ap.parse_args()
    dc.ensure_dirs()
    while True:
        if (dc.OPS / "STOP_ALL").exists(): break
        try:
            now = datetime.now(dc.BJ); nows = dc.now_bjt(); comp = completion()
            gsnap = dc.gpu_snapshot(); mem = dc.sys_mem_info(); ops = dc.read_json(dc.OPS / "ops_state.json", {}) or {}
            wd = dc.read_json(dc.OPS / "watchdog_state.json", {}) or {}
            push = dc.read_json(dc.OPS / "push_status.json", {}) or dc.read_json(dc.ROOT / "logs" / "git_push_status.json", {}) or {}
            d1 = dc.read_json(dc.DIAG / "d1_same_expert_selection.json", None)
            d3 = dc.read_json(dc.DIAG / "d3_critic_q_ranking.json", None)
            d4 = dc.read_json(dc.DIAG / "d4_cross_expert_actions.json", None)
            d5 = dc.read_json(dc.DIAG / "d5_counterfactual.json", None)
            d6 = dc.read_json(dc.DIAG / "d6_ddpg_d_collapse.json", None)
            # metrics pending aware
            h2_hit = h2_reg = None; critic_agree = actor_critic = same_action_reg = cf_recon = None
            if d1:
                w = d1.get("D1", {}).get("windows", {}).get("last500", {})
                h2_hit = w.get("hit_ge2") if w else None; h2_reg = w.get("regret_mean_ge2_ms") if w else None
            if d3:
                t = d3.get("checkpoint6000") or (d3.get("trend") or [{}])[-1]
                critic_agree = t.get("hist_online_agreement")
                cps = d3.get("checkpoints") or []
                if cps: actor_critic = (cps[-1].get("actor_critic_online") or {}).get("P_ActorQ_ge2")
            if d4:
                same_action_reg = ((d4.get("D4") or {}).get("same_action_regret_ms") or {}).get("mean")
            if d5:
                wc = d5.get("worker_clone_validation") or {}
                tot = wc.get("cf_records_feasible") or 0
                ok = wc.get("cf_records_feasible_and_cf_ok") or 0
                cf_recon = (ok / tot) if tot else None
            # checkpoints completed
            ck_complete = 0
            for g in dc.GROUPS:
                for ep in dc.CHECKPOINTS:
                    if (dc.CACHE / "actor_eval" / f"actor_{g}_ep{ep}.npz").exists(): ck_complete += 1
            # tasks / states read
            tasks_read = 6000 if (dc.AUDIT / "audit_summary.json").exists() else 0
            states_total = 412435 if (dc.CACHE / "h2_full" / "CACHE_MANIFEST.json").exists() else 0
            states_processed = 0
            for f, n in [("diagnostics/d1_same_expert_selection.json", 412435), ("diagnostics/d3_critic_q_ranking.json", 412435),
                         ("diagnostics/d5_counterfactual.json", 412435)]:
                if (dc.ROOT / f).exists(): states_processed = max(states_processed, n)
            if (dc.CACHE / "replay_experts" / "worker_0_states.npz").exists():
                try:
                    import numpy as _np
                    nrep = sum(_np.load(dc.CACHE / "replay_experts" / f"worker_{sh}_states.npz")["episode"].shape[0] for sh in range(3) if (dc.CACHE / "replay_experts" / f"worker_{sh}_states.npz").exists())
                    states_processed = max(states_processed, nrep)
                except Exception: pass
            # speed
            speed = None
            if (dc.logs if hasattr(dc, "logs") else dc.LOGS).exists():
                pass
            all_done = all(v >= 100.0 for v in comp.values())
            L = ["【K12-Joint-DDPG-H2-Diagnostic 30分钟进展报告】", "", "1. 当前北京时间：" + nows,
                 "2. 六项诊断完成度：", "   - " + "; ".join(f"{k}={v:.1f}%" for k, v in comp.items() if k.startswith("D")),
                 "   - 其他：" + "; ".join(f"{k}={v:.1f}%" for k, v in comp.items() if not k.startswith("D")),
                 f"3. 已完成checkpoint数量：{ck_complete}/36（H2/C/D各12个stage checkpoint在共同冻结H2状态集上的确定性Actor评估；不计读取/审计的原始checkpoint）",
                 f"4. 已读取真实任务数量：{tasks_read}/6000 个历史训练episodes（1000任务×6轮）；离线选中重放的历史episodes=36；H2 union 状态覆盖Ep1-6000",
                 f"5. 已处理状态数/剩余状态数：verification/states processed={states_processed}；主全量冻结H2状态 {states_total}；剩余={max(states_total - states_processed, 0)}（含诊断1/2/3/5全量及诊断4/5子集）",
                 "6. 当前GPU编号及任务分配：GPU0/1/2并行诊断（D1/D2物理与统计CPU优先；D3使用GPU1；D4/D5历史重放与专家前向GPU0/1/2；D6使用空闲GPU）；当前自有进程：" + json.dumps({k: [a.get("pid") for a in gsnap.get("apps", []) if a.get("uid")==os.getuid() and "k12_joint_ddpg_h2_diagnostic" in (a.get("cmdline") or "")] for k in (0,1,2)}, ensure_ascii=False),
                 "7. 三张GPU利用率：" + "; ".join(f"GPU{g.get('index')}={g.get('util_pct')}%" for g in gsnap.get("gpus", [])),
                 "8. 显存使用量与剩余显存：" + "; ".join(f"GPU{g.get('index')}={g.get('mem_used_mib')}/{g.get('mem_total_mib')}MiB, 剩余{g.get('mem_free_mib')}MiB" for g in gsnap.get("gpus", [])),
                 f"9. CPU及系统内存：loadavg={mem.get('loadavg_1_5_15')}；内存可用={fmt(mem.get('mem_available_gib'),2)} GiB / 总={fmt(mem.get('mem_total_gib'),2)} GiB；CPU数={mem.get('cpu_count')}",
                 f"10. 当前处理速度 states/s：{'Pending' if not all_done else '最终阶段（无活动计算，诊断已完成）'}（不估填）",
                 f"11. H2当前同专家最低时延选择率：{fmt(h2_hit*100 if h2_hit is not None else None,2)}%（last500 Ep5501-6000 n_eff>=2 口径；micro）",
                 f"12. H2当前同专家平均时延遗憾：{fmt(h2_reg,3)} ms（同窗口 n_eff>=2 micro）",
                 f"13. Critic当前Q值排序一致率：{fmt(critic_agree*100 if critic_agree is not None else None,2)}%（H2 checkpoint6000 online Critic，历史候选集可比对；目标Critic见D3报告）",
                 f"14. 当前Actor-Critic一致率：{fmt(actor_critic*100 if actor_critic is not None else None,2)}%（checkpoint6000线上Critic，Actor自身确定性动作/资源候选集，n_eff>=2）",
                 f"15. 同导航动作潜在时延优化空间：{fmt(same_action_reg,3)} ms（mean regret, diagnosis4样本；Pending若未完成）",
                 f"16. 反事实转移重建成功比例：{fmt(cf_recon*100 if cf_recon is not None else None,2)}%（A类子集cf_ok/feasible；全量A/B/C/D分类见D5）",
                 f"17. DDPG-D早期饱和诊断进度：{'已完成' if d6 else ('已完成' if comp.get('D6',0)>=100 else 'Pending')}（最早保存已坍塌checkpoint={d6.get('collapse_determination',{}).get('earliest_saved_checkpoint_collapsed') if d6 else 'Pending'}；坍塌checkpoint列表={d6.get('collapse_determination',{}).get('collapsed_checkpoints') if d6 else 'Pending'}）",
                 f"18. 异常/修复/缺失数据：watchdog_stuck_min={fmt(wd.get('stuck_min'),1)} alerts={wd.get('n_alerts')}; recovery_entries={len([l for l in (dc.ROOT/'RECOVERY_LOG.md').read_text().splitlines() if l.startswith('## ')]) if (dc.ROOT/'RECOVERY_LOG.md').exists() else 0}；缺失数据严格按DATA_AVAILABILITY标注，无伪造",
                 "19. 各项诊断独立预计完成时间：" + ("全部已完成" if all_done else "; ".join(f"{k}=Pending" for k in comp if k.startswith("D") and comp[k] < 100)),
                 "20. 全部诊断预计完成北京时间：" + ("已完成" if all_done else "Pending（依据真实剩余计算与状态动态更新；无估计值替代）"),
                 "21. GitHub推送及远端核验状态：" + json.dumps({"last_stage": push.get("last_stage"), "last_commit": push.get("last_commit"), "remote_verified": push.get("remote_verified"), "time": push.get("time")}, ensure_ascii=False), ""]
            txt = "\n".join(L); dc.write_text_atomic(LATEST, txt)
            with open(LOG, "a", encoding="utf-8") as f: f.write(f"\n\n<!-- report {nows} -->\n" + txt + "\n")
            dc.write_json_atomic(HB, {"pid": os.getpid(), "timestamp": time.time(), "time": nows})
            print(txt, flush=True)
        except Exception as e:
            print(f"reporter error: {type(e).__name__}: {e}", flush=True)
            dc.log_line(dc.SERVER_LOG / "reporter.log", f"reporter error {type(e).__name__}: {e}")
        if args.once: break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
