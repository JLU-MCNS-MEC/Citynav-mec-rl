#!/usr/bin/env python3
"""Merge two P4 Val-Seen eval shards into one complete 2,498-task result."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate_p4_val_seen import summarize_rows, write_method  # noqa: E402


def read_journal(path: Path):
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-a", required=True)
    ap.add_argument("--shard-b", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--expected", type=int, default=2498)
    args = ap.parse_args()
    a, b = Path(args.shard_a), Path(args.shard_b)
    ja = a / "journal.jsonl"
    jb = b / "journal.jsonl"
    if not ja.exists() or not jb.exists():
        raise SystemExit("missing shard journal.jsonl")
    rows = read_journal(ja) + read_journal(jb)
    ids = [r["episode_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate episode_ids across shards")
    prov = {"method": args.method, "shards": [str(a), str(b)],
            "shard_sizes": [len(read_journal(ja)), len(read_journal(jb))],
            "complete": len(rows) == args.expected,
            "expected": args.expected}
    cfg_a = a / "eval_config.json"
    if cfg_a.exists():
        prov["eval_config"] = json.loads(cfg_a.read_text())
    write_method(Path(args.out_dir), rows, summarize_rows(rows), prov)
    print(json.dumps({"method": args.method, "n": len(rows),
                      "complete": len(rows) == args.expected,
                      "summary": summarize_rows(rows)}, indent=1))
    return 0 if len(rows) == args.expected else 2


if __name__ == "__main__":
    raise SystemExit(main())
