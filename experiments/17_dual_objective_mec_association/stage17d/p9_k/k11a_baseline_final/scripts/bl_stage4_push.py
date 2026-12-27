#!/usr/bin/env python3
"""Stage 4 per-algorithm Val-Seen result export + GitHub push (completed one by one)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as bl
import bl_metrics as bm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", choices=bl.ALGO_ORDER, required=True)
    args = ap.parse_args()
    algo = args.algorithm
    sel = bl.read_json(bl.ROOT / "checkpoint_selection_manifest.json", {}) or {}
    ss = {s["algorithm_key"]: s for s in sel.get("selected", [])}
    if algo not in ss:
        raise SystemExit(f"no selected checkpoint for {algo}")
    s = ss[algo]
    out = bl.VAL_SEEN_ROOT / algo
    if not (out / "DONE").exists() or not (out / "complete.json").exists():
        raise SystemExit(f"Val-Seen not complete for {algo}")
    comp = bl.read_json(out / "complete.json", {}) or {}
    rows = bl.read_history(out / "journal.jsonl")
    if len(rows) != 2498 or not comp.get("audit_pass"):
        raise SystemExit(f"Val-Seen incomplete/audit fail {algo}: rows={len(rows)}")
    # independent metrics
    parsed = [bm.parse_row(r) for r in rows]
    m = bm.compute_metrics(rows)
    ep = int(s["selected_episode"]); ck = s["checkpoint_path"]; sha = s["checkpoint_sha256"]
    # strict check checkpoint identity on rows
    bad_sha = sum(1 for r in rows if r.get("checkpoint_sha256") != sha or int(r.get("checkpoint_episode", -1)) != ep)
    if bad_sha:
        raise SystemExit(f"Val-Seen rows checkpoint mismatch for {algo}: {bad_sha}")
    d = bl.VAL_SEEN / algo; d.mkdir(parents=True, exist_ok=True)
    md = [f"# K11-A-Baseline-Final Stage 4 — Val-Seen Result: {bm.LABEL[algo]}-NetDepth-FixedLR-C1", "",
          f"- Generated (Beijing): {bl.now_bjt()}",
          f"- Algorithm: {bm.LABEL[algo]}; C1-selected checkpoint: Episode {ep}; `{ck}` SHA256 `{sha}`",
          f"- Val-Seen tasks: {len(rows)}/2498 continuous (no sharding), deterministic closed-loop, original K11-A 159-d state, frozen experts/predictors, original K10-A reward.",
          f"- AvgReward = {m['avg_reward']:.10f}; SR = {m['sr_pct']:.4f}% ({m['n_success']}/{m['n']}); "
          f"L_success = {m['L_success_ms']:.4f} ms; C_success = {m['C_success_ms']:.2f} ms; SLE = {m['sle_primary']:.6f}",
          f"- Success+failure={m['n_success']+m['n_failure']}; zero-service={m['n_zero_service']}; reward formula max abs err={m['reward_formula_max_abs_error']:.3e}; SLE two-formula abs diff={m['sle_formula_abs_diff']:.3e}.",
          f"- Action distribution: max node share={m['max_node_share']:.4f}, high-concentration task share={m['single_node_high_concentration_task_share']:.4f}, expert frequencies={json.dumps(m['expert_frequencies'], ensure_ascii=False)}",
          "- Detailed metrics JSON: `val_seen/{algo}/stage4_metrics.json`; per-task log: `val_seen/per_task/{algo}.csv.gz`; server raw journal: `" + str(out / "journal.jsonl") + "`.",
          ""]
    bl.write_text_atomic(d / "STAGE4_RESULT.md", "\n".join(md))
    bl.write_json_atomic(d / "stage4_metrics.json", {"time": bl.now_bjt(), "algorithm": algo,
                                                      "model_name": f"{bm.LABEL[algo]}-NetDepth-FixedLR-C1",
                                                      "selected_episode": ep, "checkpoint_path": ck,
                                                      "checkpoint_sha256": sha, "n_rows": len(rows),
                                                      "metrics": m, "complete_audit_pass": comp.get("audit_pass")})
    # export per-task log for this algorithm
    r = subprocess.run([bl.PY, "-I", str(HERE / "bl_export_per_task.py"), "--val-seen-only",
                        "--algorithm", algo], cwd=str(bl.ROOT), capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise SystemExit(f"per-task export failed {algo}: {(r.stderr or r.stdout)[-1000:]}")
    # push stage 4_<algo>
    rel = str(bl.ROOT.relative_to(bl.REPO))
    keys = [f"{rel}/val_seen/{algo}", f"{rel}/val_seen/per_task/{algo}.csv.gz",
            f"{rel}/val_seen/per_task/manifest_{algo}.csv", f"{rel}/val_seen/per_task/manifest_{algo}.json",
            f"{rel}/checkpoint_selection_manifest.json"]
    keys = [k for k in keys if (bl.REPO / k).exists()]
    cmd = [bl.PY, "-I", str(HERE / "bl_git_push.py"), "--stage", f"4_{algo}",
           "--message", f"stage4_{algo}: K11-A-Baseline-Final Val-Seen closed-loop result for {bm.LABEL[algo]}-NetDepth-FixedLR-C1 (2498 tasks, C1 ep{ep})",
           "--verify-key", f"{rel}/val_seen/{algo}/STAGE4_RESULT.md"]
    for k in keys:
        cmd += ["--key", k]
    r = subprocess.run(cmd, cwd=str(bl.ROOT), capture_output=True, text=True, timeout=1200)
    print(r.stdout[-4000:])
    if r.returncode != 0:
        raise SystemExit(f"stage4 push failed {algo}: {(r.stderr or r.stdout)[-1000:]}")
    res = json.loads(r.stdout[r.stdout.find("{"):])
    if not res.get("remote_verified"):
        raise SystemExit("stage4 push not remote verified")
    bl.write_json_atomic(bl.OPS / f"stage4_{algo}_push.json", {"time": bl.now_bjt(), "algorithm": algo,
                                                               "commit": res.get("commit"), "remote_verified": True,
                                                               "metrics": {"avg_reward": m["avg_reward"], "sr_pct": m["sr_pct"],
                                                                           "L_success_ms": m["L_success_ms"], "sle": m["sle_primary"]}})
    print(json.dumps({"algorithm": algo, "stage4_pushed": True, "commit": res.get("commit")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
