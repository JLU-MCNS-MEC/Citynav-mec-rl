#!/usr/bin/env bash
# Build the CITYNAV_DATA root expected by the Stage 04/05/11B/14 code:
#   $CITYNAV_DATA/rgbd/                       rebuilt north-up RGB PNG + Z TIF
#   $CITYNAV_DATA/sbfnav-data/original_citynav/  shared CityNav split JSONs
# Also expose the large derived caches on /data through the repo paths that
# the historical scripts hard-code, without touching tracked files.
set -eu
ROOT=/data/citynav_mec/datasets/citynav_data
mkdir -p "$ROOT/sbfnav-data"
ln -sfn /data/datasets/CityNav/data/citynav "$ROOT/sbfnav-data/original_citynav"
ln -sfn /data/citynav_mec/datasets/rgbd "$ROOT/rgbd"
ln -sfn /data/datasets/CityNav/data/cityrefer "$ROOT/cityrefer"
ln -sfn /data/datasets/CityNav/data/gsam "$ROOT/gsam"

REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
RESULTS="$REPO/experiments/11_teacher_geometry_ablation/11B_transformer_m_v4/results"
mkdir -p /data/citynav_mec/features/11b_data /data/citynav_mec/features/11b_cache
[ -e "$RESULTS/data" ] || ln -s /data/citynav_mec/features/11b_data "$RESULTS/data"
[ -e "$RESULTS/cache" ] || ln -s /data/citynav_mec/features/11b_cache "$RESULTS/cache"
echo "CITYNAV_DATA=$ROOT"
ls -l "$ROOT" "$RESULTS/data" "$RESULTS/cache"
