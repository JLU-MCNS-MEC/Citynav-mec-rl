#!/usr/bin/env python3
"""Wait for a Stage 14 monitor report newer than --after-ts, then print it.

Run as a background task; its exit wakes the assistant to relay the report.
Exits 0 with the report, or 2 on timeout.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

REPORTS = Path("/data/citynav_mec/logs/monitor/reports.jsonl")


def latest_after(after_ts: float) -> dict | None:
    if not REPORTS.exists():
        return None
    latest = None
    try:
        with REPORTS.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if float(rec.get("ts", 0)) > after_ts:
                    latest = rec
    except Exception:
        return None
    return latest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--after-ts", type=float, required=True)
    ap.add_argument("--timeout", type=float, default=2100)
    ap.add_argument("--interval", type=float, default=15)
    args = ap.parse_args()
    deadline = time.time() + args.timeout
    while True:
        rec = latest_after(args.after_ts)
        if rec is not None:
            print(json.dumps(rec, ensure_ascii=False))
            return 0
        if time.time() >= deadline:
            print(json.dumps({"kind": "timeout", "after_ts": args.after_ts,
                              "timeout_s": args.timeout}))
            return 2
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
