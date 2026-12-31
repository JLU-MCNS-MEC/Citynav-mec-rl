#!/usr/bin/env python3
"""Run independent smoke resume checks (Ep10 checkpoint -> Ep12) for all four E algorithms.

Uses only smoke/<algo>_full directories (never formal run dirs). Writes smoke/smoke_resume_evidence.json.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); import j_common as jc
PRIORITY = ["sac_hybrid", "ddqn_branch", "ddpg_a", "ddpg_b"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--algos", nargs="*", default=PRIORITY); args = ap.parse_args()
    out = {}
    evp = jc.SMOKE_ROOT / "smoke_resume_evidence.json"
    if evp.exists():
        try: out = json.loads(evp.read_text())
        except Exception: out = {}
    for a in args.algos:
        d = jc.SMOKE_ROOT / f"{a}_full"; ck = d / "smoke_ep10.pt"; hist = d / "history.jsonl"
        rec = {"smoke_dir": str(d), "checkpoint": str(ck), "time": jc.now_bjt(), "passed": False}
        if not ck.exists() or not hist.exists():
            rec["error"] = "missing smoke checkpoint/history"; out[a] = rec; continue
        before_lines = hist.read_text(encoding="utf-8").splitlines()
        prefix = before_lines[:10]
        pre_rows = len(before_lines)
        if pre_rows != 10:
            rec["note_pre_history_rows"] = pre_rows
        logp = jc.SMOKE_ROOT / f"{a}_resume.log"
        cmd = [jc.PY, "-I", str(HERE / "e_train.py"), "--algorithm", a, "--episodes", "12", "--seed", "42",
               "--device", args.device, "--smoke", "--smoke-warmup", "1", "--resume", str(ck), "--out", str(d)]
        env = os.environ.copy(); env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"); env.setdefault("S17C_THREADS", "4")
        t0 = time.time()
        with open(logp, "wb") as f:
            p = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, timeout=900, env=env)
        rec["elapsed_sec"] = time.time() - t0; rec["returncode"] = p.returncode; rec["log"] = str(logp)
        after_lines = hist.read_text(encoding="utf-8").splitlines() if hist.exists() else []
        rec["history_rows_after"] = len(after_lines)
        rows = []
        for ln in after_lines:
            try: rows.append(json.loads(ln))
            except Exception: pass
        rec["episodes_after"] = [int(r.get("episode", -1)) for r in rows]
        rec["prefix_1_10_byte_identical"] = bool(len(after_lines) >= 10 and after_lines[:10] == prefix)
        rec["episodes_1_10_preserved"] = bool(rec["episodes_after"][:10] == list(range(1, 11)))
        rec["new_episodes_11_12"] = bool(rec["episodes_after"] == list(range(1, 13)))
        try:
            ck_obj = __import__("torch").load(str(ck), map_location="cpu", weights_only=False)
            rec["checkpoint_episode"] = int(ck_obj.get("episode")); rec["checkpoint_updates"] = int(ck_obj.get("updates")); rec["checkpoint_global_step"] = int(ck_obj.get("global_step"))
            if rows:
                rec["final_updates"] = int(rows[-1].get("updates", 0)); rec["final_global_step"] = int(rows[-1].get("global_step", 0))
                rec["updates_increased"] = bool(rec["final_updates"] > rec["checkpoint_updates"])
                rec["global_step_increased"] = bool(rec["final_global_step"] > rec["checkpoint_global_step"])
                mapping = jc.load_mapping()
                rec["task_ids_match_mapping_ep11_12"] = bool(int(rows[10].get("episode")) == 11 and str(rows[10].get("task_id")) == str(mapping[10]["task_id"]) and int(rows[11].get("episode")) == 12 and str(rows[11].get("task_id")) == str(mapping[11]["task_id"]))
            logtxt = logp.read_text(encoding="utf-8", errors="replace") if logp.exists() else ""
            rec["log_no_traceback"] = ("Traceback (most recent call last)" not in logtxt)
        except Exception as e:
            rec["inspect_error"] = f"{type(e).__name__}: {e}"
        rec["passed"] = bool(rec.get("returncode") == 0 and rec.get("prefix_1_10_byte_identical") and rec.get("new_episodes_11_12") and rec.get("updates_increased") and rec.get("global_step_increased") and rec.get("task_ids_match_mapping_ep11_12") and rec.get("log_no_traceback"))
        out[a] = rec
        jc.write_json_atomic(evp, out)
        print(json.dumps({a: rec}, ensure_ascii=False), flush=True)
    jc.write_json_atomic(evp, out)
    print(json.dumps({"all_passed": all(out.get(a, {}).get("passed") for a in PRIORITY), "evidence": str(evp)}, ensure_ascii=False))
    return 0 if all(out.get(a, {}).get("passed") for a in PRIORITY) else 2

if __name__ == "__main__":
    sys.exit(main())
