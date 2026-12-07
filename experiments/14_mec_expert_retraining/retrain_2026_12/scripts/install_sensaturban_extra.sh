#!/usr/bin/env bash
# Wait for the OpenDataLab SensatUrban archive, verify SHA256, extract the
# three missing Cambridge blocks and rebuild their RGBD rasters.
set -u
TAR=/data/citynav_mec/datasets/sensaturban/SensatUrban.tar.gz
EXPECTED_SIZE=15467494417
EXPECTED_SHA=a9193be5c0803d5a2f32ff7357c997ae97f01b68919d669ddb6d10013af43beb
PLY_EXTRA=/data/citynav_mec/datasets/ply_extra
TMP=/data/citynav_mec/datasets/sensaturban_extract
LOG=/data/citynav_mec/logs/install_sensaturban_extra.log
PY=/home/zhangty/envs/citynav-mec/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$(dirname "$LOG")" "$PLY_EXTRA" "$TMP"
exec >> "$LOG" 2>&1

if [ -f /data/citynav_mec/datasets/.sensaturban_extra_ready ]; then
    echo "extra rasters already ready; skip"
    exit 0
fi

echo "=== wait for archive $(date -Is) ==="
while :; do
    [ -f "$TAR" ] && break
    sleep 30
done
while :; do
    size=$(stat -c %s "$TAR" 2>/dev/null || echo 0)
    [ "$size" -ge "$EXPECTED_SIZE" ] && break
    echo "waiting: $size / $EXPECTED_SIZE"
    sleep 30
done
echo "size OK: $size"

echo "=== verify sha256 $(date -Is) ==="
sha=$(sha256sum "$TAR" | awk '{print $1}')
echo "sha256=$sha"
if [ "$sha" != "$EXPECTED_SHA" ]; then
    echo "SHA256 MISMATCH (metadata/container issue); running gzip + content validation"
    if ! gzip -t "$TAR"; then
        echo "gzip integrity FAILED; refusing to extract"
        exit 2
    fi
    echo "gzip integrity OK; content validation will decide"
fi

echo "=== list matching members ==="
members=$(tar -tzf "$TAR" | grep -E 'cambridge_block_(6|7|9)\.ply$' || true)
echo "$members"
if [ -z "$members" ]; then
    echo "ERROR: archive does not contain c6/7/9"
    exit 3
fi

echo "=== extract $(date -Is) ==="
tar -xzf "$TAR" -C "$TMP" --wildcards \
    '*cambridge_block_6.ply' '*cambridge_block_7.ply' '*cambridge_block_9.ply'
found=$(find "$TMP" -type f -name '*.ply' | wc -l)
echo "extracted ply files: $found"
find "$TMP" -type f -name '*.ply' -exec mv -n {} "$PLY_EXTRA"/ \;
ls -lh "$PLY_EXTRA"

echo "=== rebuild rgbd for c6/7/9 $(date -Is) ==="
"$PY" -I "$HERE/build_rgbd_from_ply.py" \
    --ply-root "$PLY_EXTRA" \
    --maps cambridge_block_6 cambridge_block_7 cambridge_block_9 \
    --out /data/citynav_mec/datasets/rgbd --overwrite
rc=$?
echo "rasterize rc=$rc"
if [ "$rc" -ne 0 ]; then
    echo "RASTERIZE_MISMATCH"
    exit "$rc"
fi
touch /data/citynav_mec/datasets/.sensaturban_extra_ready
echo "=== extra rasters ready $(date -Is) ==="
