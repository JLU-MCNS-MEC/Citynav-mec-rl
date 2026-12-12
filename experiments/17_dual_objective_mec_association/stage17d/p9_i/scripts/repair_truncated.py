#!/usr/bin/env python3
"""Repair journals / step gzip files truncated by a hard process stop."""
from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

RUNS = Path("/data/citynav_mec/runs/p9_i")


def repair_journal(p: Path):
    if not p.exists():
        return None
    kept, bad = [], 0
    for line in p.read_text().splitlines():
        try:
            json.loads(line)
            kept.append(line)
        except json.JSONDecodeError:
            bad += 1
    if bad:
        shutil.copy2(p, p.with_suffix(p.suffix + ".bak"))
        p.write_text("\n".join(kept) + ("\n" if kept else ""))
    return {"file": str(p), "kept": len(kept), "dropped": bad}


def repair_steps(p: Path):
    if not p.exists():
        return None
    lines, err = [], None
    try:
        with gzip.open(p, "rt") as f:
            for line in f:
                lines.append(line.rstrip("\n"))
    except (EOFError, OSError) as e:
        err = repr(e)
    kept, bad = [], 0
    for line in lines:
        try:
            json.loads(line)
            kept.append(line)
        except json.JSONDecodeError:
            bad += 1
    if err is not None or bad:
        shutil.copy2(p, p.with_suffix(p.suffix + ".bak"))
        with gzip.open(p, "wt") as f:
            for line in kept:
                f.write(line + "\n")
    return {"file": str(p), "kept": len(kept), "bad_lines": bad,
            "truncation": err}


def main():
    out = []
    for j in sorted(RUNS.glob("*/*/shard*/journal.jsonl")):
        out.append(repair_journal(j))
    for s in sorted(RUNS.glob("*/*/shard*/steps.jsonl.gz")):
        out.append(repair_steps(s))
    for r in out:
        print(json.dumps(r))


if __name__ == "__main__":
    sys.exit(main())
