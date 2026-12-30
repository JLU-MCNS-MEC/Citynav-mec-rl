#!/usr/bin/env python3
"""Short 5-episode continuation smoke for Route B (Ep4001-4005) in isolated smoke dir; verifies full-state resume and prefix byte-identity."""
from __future__ import annotations
import json, os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

def main():
    jc.ensure_dirs(); out = {"time": jc.now_bjt(), "algos": {}, "all_pass": True}
    mapping = jc.mapping_for_episode(jc.load_mapping())
    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = "0"; env.setdefault("S17C_THREADS", "4")
    src_hashes_before = {a: jc.sha256_file(jc.CONFIG["algorithms"][a]["source_checkpoint"]) for a in ("ppo", "ddpg", "td3")}
    for aid in ("ppo", "ddpg", "td3"):
        tc = jc.CONFIG["algorithms"][aid]
        od = jc.SMOKE_ROOT / f"val_routeB_{aid}"
        if od.exists(): shutil.rmtree(od)
        cmd = [jc.PY, "-I", str(ROOT / "scripts" / "j_train.py"), "--algorithm", aid, "--smoke", "--episodes", "4005",
               "--smoke-warmup", "0", "--smoke-rollout", "128", "--save-every", "100", "--seed", "42", "--device", "cuda",
               "--out", str(od), "--resume", tc["source_checkpoint"]]
        r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=900)
        hp = od / "history.jsonl"; rows = jc.read_jsonl(hp) if hp.exists() else []
        # prefix bytes identical to source history
        src_bytes = Path(tc["source_history"]).read_bytes(); new_bytes = hp.read_bytes() if hp.exists() else b""
        prefix_ok = new_bytes[:len(src_bytes)] == src_bytes
        src_sha_after = jc.sha256_file(tc["source_checkpoint"])
        new_rows = [x for x in rows if int(x.get("episode", 0)) >= 4001]
        eps_ok = [int(x["episode"]) for x in new_rows] == [4001, 4002, 4003, 4004, 4005]
        task_ok = all(x["task_id"] == mapping[int(x["episode"])]["task_id"] for x in new_rows) if rows else False
        lr_vals = sorted(set(round(float(x.get("learning_rate")), 12) for x in new_rows))
        want_lr = {"ppo": 1e-4, "ddpg": 5e-5, "td3": 1e-4}[aid]
        lr_ok = len(lr_vals) > 0 and all(abs(float(x.get("learning_rate")) - want_lr) < 1e-12 for x in new_rows)
        eps_eps = [x.get("epsilon") for x in new_rows if x.get("epsilon") is not None]
        eps_ok2 = all(abs(float(e) - 0.05) < 1e-12 for e in eps_eps) if aid in ("ddpg", "td3") else True
        ro = jc.read_json(od / "resume_origin.json", {}) or {}
        upd = jc.read_jsonl(od / "updates.jsonl") if (od / "updates.jsonl").exists() else []
        checks = {"rc0": r.returncode == 0, "history_rows_4005": len(rows) == 4005,
                  "prefix_bytes_identical_to_source": bool(prefix_ok), "new_episodes_4001_4005": bool(eps_ok),
                  "new_tasks_match_mapping": bool(task_ok), "lr_continuity_exact": bool(lr_ok),
                  "epsilon_floor_0p05": bool(eps_ok2), "updates_ge1": len(upd) >= 1,
                  "resume_origin_present": bool(ro), "resume_origin_ckpt_sha_match": ro.get("source_checkpoint_sha256") == src_hashes_before[aid],
                  "source_checkpoint_unchanged": src_sha_after == src_hashes_before[aid],
                  "no_formal_dir_pollution": not str(od).startswith(str(jc.RUNS_ROOT))}
        ok = all(checks.values()); out["all_pass"] &= ok
        out["algos"][aid] = {"checks": checks, "lr_values": lr_vals, "epsilon_values": sorted(set(eps_eps)),
                             "updates": len(upd), "history_rows": len(rows), "rc": r.returncode,
                             "stderr_tail": (r.stderr or "")[-400:], "dir": str(od)}
        del src_bytes
    jc.write_json_atomic(ROOT / "audit" / "route_b_continuation_smoke_results.json", out)
    md = ["# ROUTE_B_CONTINUATION_SMOKE_REPORT", "", f"- Time: {out['time']}", f"- all_pass: **{out['all_pass']}**", ""]
    for a, v in out["algos"].items(): md.append(f"- {a}: checks={v['checks']}, lr={v['lr_values']}, epsilon={v['epsilon_values']}, updates={v['updates']}, rc={v['rc']}")
    jc.write_text_atomic(ROOT / "audit" / "ROUTE_B_CONTINUATION_SMOKE_REPORT.md", "\n".join(md) + "\n")
    print(json.dumps({"ok": out["all_pass"], "algos": {a: v["checks"] for a, v in out["algos"].items()}}, ensure_ascii=False))
    return 0 if out["all_pass"] else 1

if __name__ == "__main__":
    sys.exit(main())
