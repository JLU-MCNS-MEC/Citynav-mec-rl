#!/usr/bin/env python3
"""Metrics helpers for K11-A Extension; reuses K11 metric definitions exactly."""
from __future__ import annotations
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import ext_common as ec  # noqa: E402
from k11_metrics import (read_journal, compute_metrics, lcsr_curve, audit_journal,
                         sha256_file, TAUS_DEFAULT)  # noqa: F401,E402
