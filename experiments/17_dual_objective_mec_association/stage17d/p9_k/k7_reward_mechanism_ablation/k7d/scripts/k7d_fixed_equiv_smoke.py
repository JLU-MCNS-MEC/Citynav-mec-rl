#!/usr/bin/env python3
"""Re-run first 5 tasks of val_seen/val_unseen for Min-Latency and Weighted05 with K7-D protocol
and compare per-task trajectories with the reused old K6-B fixed journals (exact equivalence check)."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k7d_analysis as A  # noqa: E402
K7D = HERE.parent
REP = K7D / "reports"
PY = "/home/zhangty/envs/citynav-mec/bin/python"
EVAL = HERE / "k7d_eval.py"
OUT = Path("/data/citynav_mec/runs/p9_k/k7d_equiv_smoke")
LIMIT = 5
LOGD = Path("/data/citynav_mec/logs/p9_k7d")


def gpu_free():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
        vals = [(i, int(x.strip())) for i, x in enumerate(o.strip().splitlines()) if x.strip()]
        vals.sort(key=lambda x: -x[1])
        return vals
    except Exception:
        return []


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=2)
    args = ap.parse_args()
    LOGD.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("S17C_THREADS", "6")
    results = {}
    all_ok = True
    tasks_by_split = {sp: A.manifest_tasks(sp)[:LIMIT] for sp in ("val_seen", "val_unseen")}
    for sp in ("val_seen", "val_unseen"):
        for pol in ("min_latency", "weighted05"):
            method = f"smoke_{pol}_{sp}"
            od = OUT / sp / method
            od.mkdir(parents=True, exist_ok=True)
            jp = od / "journal.jsonl"
            if jp.exists():
                jp.unlink()
            cmd = [PY, "-I", str(EVAL), "--split", sp, "--method", method,
                   "--policy", pol, "--reward-a", "0.3", "--reward-b", "0.7",
                   "--limit", str(LIMIT), "--device", f"cuda:{args.gpu}",
                   "--out-root", str(OUT)]
            env = dict(os.environ); env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            if sp == "val_unseen":
                env["MEC_POSITIONS_FILE"] = str(A.DEPLOY_ALL)
            logp = LOGD / f"equiv_smoke_{sp}_{pol}.log"
            with open(logp, "a") as lf:
                r = subprocess.run(cmd, stdout=lf, stderr=lf, env=env, timeout=1800)
            rows_new = []
            if jp.exists():
                rows_new = [json.loads(ln) for ln in jp.read_text().splitlines() if ln.strip()]
            old_rows, info = A.old_fixed_rows(sp, pol)
            old_by = {r["episode_id"]: r for r in old_rows}
            checks = []
            for i, t in enumerate(tasks_by_split[sp]):
                tid = t["episode_id"]
                old = old_by.get(tid, {})
                new = rows_new[i] if i < len(rows_new) else {}
                ok = bool(new) and all(
                    new.get(k) == old.get(k) for k in ("episode_id", "index", "success", "failure", "steps", "d_sum_ms")
                ) and (new.get("expert_selection") == old.get("expert_selection")) and (new.get("model_selection") == old.get("model_selection"))
                val = A.validate_k7d_rewards(rows_new)
                checks.append({"task_id": tid, "exact_match": ok,
                               "old": {k: old.get(k) for k in ("success", "failure", "steps", "d_sum_ms", "expert_selection", "model_selection")},
                               "new": {k: new.get(k) for k in ("success", "failure", "steps", "d_sum_ms", "expert_selection", "model_selection")},
                               "new_reward_online": new.get("reward_online"),
                               "new_reward_offline": new.get("reward_offline"),
                               "new_reward_diff": new.get("reward_diff")})
            res = {"split": sp, "policy": pol, "returncode": r.returncode, "n_new": len(rows_new),
                   "n_old_expected": LIMIT, "tasks": checks,
                   "all_exact_match": len(checks) == LIMIT and all(c["exact_match"] for c in checks) and r.returncode == 0,
                   "max_online_offline_diff": max([abs(c["new_reward_diff"] or 0.0) for c in checks], default=None)}
            results[f"{sp}/{pol}"] = res
            all_ok = all_ok and res["all_exact_match"]
            print("EQUIV", sp, pol, res["all_exact_match"], res["n_new"], res["max_online_offline_diff"], flush=True)
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "protocol": "k7d_dynamic_sr_v1", "limit": LIMIT,
           "purpose": "Reused Min-Latency/Weighted05 old full journals equivalence smoke",
           "all_exact_match": all_ok, "results": results}
    (REP / "K7D_FIXED_EQUIVALENCE_SMOKE.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = ["# K7-D Min-Latency/Weighted05 复用等价性复跑Smoke", "",
             f"日期：{out['generated_at']}。用K7-D新评测器（动态SR状态、K7-D固定奖励公式）重新执行每个split前{LIMIT}个任务，"
             "与旧K6-B完整固定策略journal逐任务比较 success/failure/steps/d_sum_ms/expert_selection/model_selection；"
             "固定策略不读取159维状态/历史SR，因此轨迹应完全一致。", "",
             "| 任务集 | 策略 | 新任务数 | 完全一致 | 最大在线-离线奖励差 |", "|---|---|---:|---|---:|"]
    for k, v in results.items():
        sp, pol = k.split("/")
        lines.append(f"| {sp} | {pol} | {v['n_new']} | {v['all_exact_match']} | {v['max_online_offline_diff']:.3e} |")
    lines += ["", f"结论：全部等价={all_ok}。明细：`K7D_FIXED_EQUIVALENCE_SMOKE.json`；smoke journal在 `/data/citynav_mec/runs/p9_k/k7d_equiv_smoke/`。", ""]
    (REP / "K7D_FIXED_EQUIVALENCE_SMOKE.md").write_text("\n".join(lines) + "\n")
    print("EQUIV_DONE", all_ok)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
