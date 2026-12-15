#!/usr/bin/env python3
import json, subprocess, time
from pathlib import Path
LOGD = Path("/data/citynav_mec/logs/p9_k6unseen")
EVAL = Path("/data/citynav_mec/logs/p9_k6ext/eval_state.json")
HERE = Path(__file__).resolve().parent
PY = "/home/zhangty/envs/citynav-mec/bin/python"
DONE = Path("/data/citynav_mec/logs/p9_k6ext/VAL_UNSEEN_DONE")


def log(m):
    with open(LOGD / "finalize.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {m}\n")


def main():
    LOGD.mkdir(parents=True, exist_ok=True)
    while True:
        ok = False
        if EVAL.exists():
            try:
                s = json.loads(EVAL.read_text())
                vu = {k: v for k, v in s.items() if v["split"] == "val_unseen"}
                ok = len(vu) == 16 and all(v["complete"] for v in vu.values())
            except Exception:
                ok = False
        if ok:
            for script, args in (("val_unseen_report.py", []), ("plot_val_unseen.py", [])):
                r = subprocess.run([PY, "-I", str(HERE / script)],
                                   capture_output=True, text=True)
                log(f"{script} rc={r.returncode} {(r.stdout or '').strip()[-200:]} {(r.stderr or '').strip()[-200:]}")
                if r.returncode != 0:
                    time.sleep(60)
                    return
            DONE.touch()
            log("VAL_UNSEEN_DONE")
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
