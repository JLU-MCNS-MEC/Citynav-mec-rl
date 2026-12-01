#!/usr/bin/env python3
"""Merge the two Large-R4 Val-Seen eval shards into one summary.

Reuses the evaluator's own `load_journal` / `write_summaries` /
`load_teacher_refs` so SR/OSR/SPL/NE/stop statistics and failure taxonomy
are computed exactly as a single 2,498-task run would compute them.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent            # .../14_mec_expert_retraining/large_r4_lr_continuation
ROOT = EXP.parent                                # .../14_mec_expert_retraining
REPO = ROOT.parents[1]

sys.path.insert(0, str(ROOT / "stability_revision"))
sys.path.insert(0, str(ROOT))

import eval_val_seen_norm as ev  # noqa: E402

SHARDS = [EXP / "evaluation_shard_a", EXP / "evaluation_shard_b"]
FINAL = EXP / "evaluation"
MANIFEST = (REPO / "experiments/06_closed_loop_success_rate"
            "/results/seed42/manifest.json")
TASKS = Path("/home/jlu-mcns/Workspace/zhangty/task_status/val_seen_ids.txt")
CKPT = EXP / "runs/large/seed42/checkpoints/best.pt"
NORM = ROOT / "stability_revision/normalization_statistics.json"
STEP_CAP = 200


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    wanted = {x.strip() for x in TASKS.read_text(encoding="utf-8").splitlines()
              if x.strip() and not x.startswith("#")}
    tasks = [t for t in manifest["tasks"] if t["episode_id"] in wanted]

    merged: dict[str, dict] = {}
    per_shard = {}
    for s in SHARDS:
        recs = ev.load_journal(s)
        per_shard[s.name] = len(recs)
        merged.update(recs)

    if FINAL.exists():
        shutil.rmtree(FINAL)
    FINAL.mkdir(parents=True)
    epdir = FINAL / "episodes"
    epdir.mkdir()
    for s in SHARDS:
        for p in (s / "episodes").glob("*.json"):
            dst = epdir / p.name
            if not dst.exists():
                os.symlink(p.resolve(), dst)

    tmp = FINAL / "journal.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        for eid in sorted(merged):
            fh.write(json.dumps(merged[eid]) + "\n")
    os.replace(tmp, FINAL / "journal.jsonl")

    sha_path = MANIFEST.with_name(MANIFEST.name + ".sha256")
    if not sha_path.exists():
        sha_path = MANIFEST.with_name(MANIFEST.stem + ".sha256")
    manifest_sha = sha_path.read_text(encoding="utf-8").strip()
    ckpt_sha = ev.sha256(CKPT)

    (FINAL / "eval_config.json").write_text(json.dumps({
        "ckpt": str(CKPT.resolve()), "ckpt_sha": ckpt_sha,
        "manifest_sha": manifest_sha, "step_cap": STEP_CAP,
        "model": "large", "protocol": "corrected-history-pose-emptycand",
        "norm_file": str(NORM.resolve()),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "shards": [str(s) for s in SHARDS],
        "per_shard_episodes": per_shard,
    }, indent=2) + "\n")

    refs = ev.load_teacher_refs()
    summary = ev.write_summaries(FINAL, merged, len(tasks), refs, tasks,
                                 str(CKPT), manifest_sha, ckpt_sha, STEP_CAP)
    result = {
        "per_shard_episodes": per_shard,
        "merged_episodes": len(merged),
        "expected_episodes": len(tasks),
        "complete": len(merged) == len(tasks),
        "missing": sorted(set(t["episode_id"] for t in tasks)
                          - set(merged))[:20],
        "summary": summary,
    }
    print(json.dumps(result, indent=1))
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
