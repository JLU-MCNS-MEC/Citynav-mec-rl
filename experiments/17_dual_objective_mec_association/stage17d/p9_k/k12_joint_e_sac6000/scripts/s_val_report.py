#!/usr/bin/env python3
"""Wrapper: Val-Seen report is produced by s_val_analysis.py (Stage4/Stage5)."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
import s_val_analysis as sva
if __name__=="__main__": sys.exit(sva.main())
