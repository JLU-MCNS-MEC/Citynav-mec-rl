#!/usr/bin/env bash
# Stage 14-R4 resume after a crash/reboot.
#
# Resume point is always the run's last.pt, which is saved at an epoch
# boundary. The cosine continuation is 5e-6 -> 5e-7 over 176472 updates; the
# schedule offset is the REAL number of R4 optimizer updates recorded in
# training_history.jsonl, so the LR never restarts and no warmup is added.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR/.." || exit 1
PY=/home/jlu-mcns/miniconda3/envs/citynav-mec/bin/python
export CITYNAV_DATA=${CITYNAV_DATA:-/home/20261024_1/Workspace/DATA}
R4=large_r4_lr_continuation
RUN="$R4/runs/large/seed42"
CKPT="$RUN/checkpoints/last.pt"
HIST="$RUN/training_history.jsonl"
LOG="$R4/train_resume.log"

echo "=== RESUME START $(date -Is) ===" >> "$LOG"

# 0) Protect the checkpoint we are about to consume (hardlink: the atomic
#    tmp-replace used by the trainer will not touch the backup inode).
LAST_EPOCH=$($PY -I -c "import json,sys;print(json.loads([l for l in open(sys.argv[1]) if l.strip()][-1])['epoch'])" "$HIST")
OFFSET=$($PY -I -c "import json,sys;print(sum(int(json.loads(l)['optimizer_steps']) for l in open(sys.argv[1]) if l.strip()))" "$HIST")
PROT="$RUN/checkpoints/last_epoch${LAST_EPOCH}.pt"
[ -e "$PROT" ] || ln "$CKPT" "$PROT"
echo "RESUME checkpoint_epoch=$LAST_EPOCH next_epoch=$((LAST_EPOCH+1)) offset=$OFFSET" | tee -a "$LOG"

# 1) Read-only audit of last.pt + LR continuity (mmap; no checkpoint writes).
$PY -I "$R4/verify_resume.py" > "$R4/resume_audit.json" 2> "$R4/resume_audit.err"
if [ $? -ne 0 ]; then
  echo "RESUME_AUDIT_FAILED $(date -Is) — refusing to train" >> "$LOG"
  exit 1
fi
echo "RESUME_AUDIT_PASS $(date -Is)" >> "$LOG"

# 2) Continue to epoch 19 from the saved epoch boundary. Architecture, batch
#    64 x accum 2, BF16 autocast, grad checkpointing, wd/clip all unchanged.
$PY stability_revision/train_stable.py --model large --epochs 20 \
  --scheduler cosine_cont --lr 5e-6 --lr-end 5e-7 \
  --sched-total-steps 176472 --sched-offset-steps "$OFFSET" \
  --patience 0 --min-epochs 0 --grad-checkpoint \
  --resume "$CKPT" --out-dir "$R4/runs" >> "$LOG" 2>&1
rc=$?
echo "LARGE_R4_RESUME_EXIT $rc $(date -Is)" >> "$LOG"
exit $rc
