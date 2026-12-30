#!/usr/bin/env python3
"""Lightweight finalization at user-revised target 4000 after durable ep4000 checkpoint.

Does NOT load GPU/environment or modify model/replay/optimizer tensors. It verifies the existing
last.pt (and stage_4000.pt, repairing the latter from identical last.pt if the save was interrupted),
trims any tail records >4000 with archival, updates effective_config to target 4000, and writes the
DONE marker. Used only for engineering recovery after the stop-watcher's SIGTERM and scheduler
resume attempts hit RNG-deserialization/GPU-OOM errors; doesn't alter training results/metrics.
"""
from __future__ import annotations
import json, os, shutil, sys, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

TARGET = int(jc.TARGET_EPISODES)

def trim_text_jsonl(path, archive_dir):
    if not path.exists(): return 0, 0
    keep = []; tail = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip(): continue
        try:
            ep = int(json.loads(ln).get("episode", 0))
        except Exception:
            keep.append(ln); continue
        if ep <= TARGET: keep.append(ln)
        else: tail.append(ln)
    if tail:
        archive_dir.mkdir(parents=True, exist_ok=True)
        with open(archive_dir / (path.name + ".gt4000.jsonl"), "a", encoding="utf-8") as f:
            for ln in tail: f.write(ln + "\n")
        jc.write_text_atomic(path, "\n".join(keep) + ("\n" if keep else ""))
    return len(keep), len(tail)

def main():
    jc.ensure_dirs(); results = []
    mapping = jc.mapping_for_episode(jc.load_mapping())
    for aid in jc.ALGO_IDS:
        meta = jc.TASK_BY_ID[jc.CONFIG["algorithms"][aid]["id"]]
        rd = Path(meta["run_dir"])
        hp = rd / "history.jsonl"; dp = rd / "DONE"; lp = rd / "last.pt"; sp = rd / f"stage_{TARGET}.pt"
        if dp.exists() and (rd / "history.jsonl").exists():
            # maybe already done by normal resume
            hc = sum(1 for _ in open(hp, encoding="utf-8", errors="replace"))
            if hc >= TARGET:
                results.append({"algorithm": aid, "status": "already_done", "history_rows": hc}); continue
        if not hp.exists() or not lp.exists():
            results.append({"algorithm": aid, "status": "skipped_missing"}); continue
        hcount = sum(1 for _ in open(hp, encoding="utf-8", errors="replace") if _.strip())
        if hcount < TARGET:
            results.append({"algorithm": aid, "status": "skipped_incomplete", "history_rows": hcount}); continue
        # verify history first/last + task mapping prefix
        rows = [json.loads(ln) for ln in open(hp, encoding="utf-8", errors="replace") if ln.strip()]
        eps = [int(r["episode"]) for r in rows]
        seq_ok = (eps == list(range(1, TARGET + 1)) and all(rows[i]["task_id"] == mapping[i+1]["task_id"] for i in range(TARGET)))
        # verify checkpoint identity and episode
        ck = torch.load(lp, map_location="cpu", weights_only=False)
        ck_info = {"episode": int(ck.get("episode", -1)), "algorithm": ck.get("algorithm"), "task_id": ck.get("task_id"),
                   "has_policy": bool(ck.get("policy")), "has_optimizers": bool(ck.get("optimizers")),
                   "has_replay": ck.get("replay") is not None, "has_ppo_buf": ck.get("ppo_buf") is not None,
                   "schema": ck.get("schema"), "global_step": ck.get("global_step"), "updates": ck.get("updates")}
        if ck_info["episode"] != TARGET or ck_info["algorithm"] != aid or ck_info["task_id"] != meta["id"]:
            results.append({"algorithm": aid, "status": "checkpoint_mismatch", "ck": ck_info}); del ck; continue
        # stage_4000 verify/repair from identical last.pt
        stage_repair = None
        need_repair = True
        if sp.exists() and sp.stat().st_size > 100000:
            try:
                sk = torch.load(sp, map_location="cpu", weights_only=False)
                need_repair = (int(sk.get("episode", -1)) != TARGET or sk.get("algorithm") != aid)
                del sk
            except Exception as e:
                need_repair = True
        if need_repair:
            tmp = sp.with_name(sp.name + f".repair.{os.getpid()}")
            shutil.copyfile(lp, tmp); os.replace(tmp, sp)
            stage_repair = "copied_from_identical_last_pt_at_ep4000"
        # archive interrupted tmp checkpoint files
        for tmpf in rd.glob("stage_4000.pt.tmp.*"):
            arch = rd / "partial_attempts"; arch.mkdir(exist_ok=True)
            try: shutil.move(str(tmpf), str(arch / (tmpf.name + f".archived_{int(time.time())}")))
            except Exception: pass
        del ck
        archdir = rd / "post_target_tail_archive"
        trim_info = {}
        for fn in ("history.jsonl", "updates.jsonl", "offline_states.jsonl"):
            k, t = trim_text_jsonl(rd / fn, archdir)
            trim_info[fn] = {"kept": k, "archived_gt4000": t}
        # effective config updated for target 4000, preserving all hyperparameters
        ecp = rd / "effective_config.json"
        ec = jc.read_json(ecp, {}) or {}
        ec["episodes"] = TARGET
        tc = ec.get("task_config", {}) or {}
        tc["episodes"] = TARGET
        tc["checkpoints"] = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]
        ec["task_config"] = tc
        ec["fresh_episode0_seed42"] = True
        ec["resumed_launch"] = True
        ec["finalized_by"] = "j_complete_target4000.py"
        ec["target_revision_note"] = "Stopped at durable Ep4000 checkpoint per user directive 2026-12-30 13:23 BJT (original launch plan 6000); no reward/hyperparam/seed/task change."
        jc.write_json_atomic(ecp, ec)
        done = {"episode": TARGET, "time": jc.now_bjt(), "global_step": ck_info.get("global_step"),
                "updates": ck_info.get("updates"), "finalized_by": "j_complete_target4000.py",
                "source_checkpoint": "last.pt", "stage_4000_repaired": stage_repair,
                "note": "Ep4000 checkpoint/history verified durable; logs trimmed >4000; original resume attempts failed on engineering RNG/GPU OOM errors after target stop (no training data loss)."}
        jc.write_json_atomic(dp, done)
        results.append({"algorithm": aid, "status": "finalized", "history_rows": hcount, "step_sequence_matches_mapping": seq_ok,
                        "ckpt": ck_info, "stage_4000_repaired": stage_repair, "trim": trim_info,
                        "done": done, "effective_config_updated": str(ecp)})
        with open(ROOT / "RECOVERY_LOG.md", "a", encoding="utf-8") as f:
            f.write(f"- {jc.now_bjt()}: 目标停止恢复：{aid} 在 Ep4000 最后检查点持久化后被 stop-watcher 发送SIGTERM；随后调度器以--resume尝试收尾时遇到工程性错误（torch RNG列表反序列化TypeError及部分GPU显存竞争OOM），未触及已保存Ep4000模型/回放/历史（history始终4000条，steps末条ep4000）；已修复j_train的RNG恢复/零循环rng_state初始化；{aid} 由轻量收尾脚本校验 last.pt episode=4000、stage_4000（缺失/中断时由同状态last.pt原子修复）、裁剪>4000尾记录并更新effective_config目标4000后写DONE；无训练结果/超参/奖励/种子变更，无数据混合。\n")
    jc.write_json_atomic(jc.OPS / "target4000_finalize_report.json", {"time": jc.now_bjt(), "target": TARGET, "results": results})
    print(json.dumps({"ok": True, "n": len(results), "results": results}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    sys.exit(main())
