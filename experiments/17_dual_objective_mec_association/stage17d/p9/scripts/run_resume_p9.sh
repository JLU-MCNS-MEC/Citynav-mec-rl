#!/bin/bash
set -u
cd "$(dirname "$0")/.."
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=/home/20261024_1/Workspace/DATA S17C_THREADS=4
test_one() {
  a=$1; base="runs/resume_test/$a"; rm -rf "$base"; mkdir -p "$base"
  $PY -I scripts/train_p9.py --algorithm "$a" --episodes 20 --save-every 20 --eval-every 1000 --out "$base/save" > "$base/save.log" 2>&1 || return 1
  $PY -I scripts/train_p9.py --algorithm "$a" --episodes 35 --save-every 20 --eval-every 1000 --out "$base/full" > "$base/full.log" 2>&1 || return 1
  $PY -I scripts/train_p9.py --algorithm "$a" --episodes 35 --save-every 20 --eval-every 1000 --out "$base/resume" --resume "$base/save/last.pt" > "$base/resume.log" 2>&1 || return 1
  $PY -I - "$a" "$base" <<'PY2'
import json,sys
from pathlib import Path
a,base=sys.argv[1],Path(sys.argv[2])
f=[x for x in map(json.loads,open(base/'full/history.jsonl')) if x.get('episode',0)>20 and not x.get('final_residual_update')]
r=[x for x in map(json.loads,open(base/'resume/history.jsonl')) if x.get('episode',0)>20 and not x.get('final_residual_update')]
ok=len(f)==len(r) and all(abs(x['reward']-y['reward'])<1e-9 and x['steps']==y['steps'] for x,y in zip(f,r))
(base/'RESULT').write_text(json.dumps({'ok':ok,'full':len(f),'resume':len(r)}))
print(a,'RESUME_TEST',ok,len(f),len(r))
raise SystemExit(0 if ok else 1)
PY2
}
for a in dqn ppo; do test_one "$a" & done
wait
for a in dqn ppo; do [ -f "runs/resume_test/$a/RESULT" ] && grep -q '"ok": true' "runs/resume_test/$a/RESULT" || { echo "$a resume failed"; exit 1; }; done
test_one sac || exit 1
grep -q '"ok": true' runs/resume_test/sac/RESULT || exit 1
echo "ALL P9 RESUME TESTS PASS"
