#!/bin/bash
# Headless PlanarSLAM demo: TUM RGB-D fr3 sequence -> Planar_SLAM (inside Xvfb) -> ATE vs ground truth.
set -u
ROOT=/PlanarSLAM
SEQUENCE=${SEQUENCE:-structure_texture_far}
SETTINGS=${SETTINGS:-$ROOT/Examples/RGB-D/TUM3.yaml}
MAX_FRAMES=${MAX_FRAMES:-0}
ATE_MAX=${ATE_MAX:-0.10}
DATA_DIR=${DATA_DIR:-/data}
OUTPUT_DIR=${OUTPUT_DIR:-/out}
if ! { mkdir -p "$OUTPUT_DIR" && [ -w "$OUTPUT_DIR" ]; }; then
    OUTPUT_DIR=$(mktemp -d)
fi
NAME=rgbd_dataset_freiburg3_${SEQUENCE}
SEQ_DIR=$DATA_DIR/$NAME
URL=https://cvg.cit.tum.de/rgbd/dataset/freiburg3/$NAME.tgz

fail() { echo "[demo] $*"; echo "[demo] RESULT: FAIL"; exit 1; }

if [ ! -f "$SEQ_DIR/rgb.txt" ]; then
    echo "[demo] downloading $URL"
    mkdir -p "$DATA_DIR" || fail "cannot create $DATA_DIR"
    curl -fsSL "$URL" | tar -xz -C "$DATA_DIR" || fail "download of $NAME failed"
fi
python3 "$ROOT/docker/associate.py" "$SEQ_DIR/rgb.txt" "$SEQ_DIR/depth.txt" --max_frames "$MAX_FRAMES" \
    > "$OUTPUT_DIR/associations.txt" || fail "association failed"
NFRAMES=$(wc -l < "$OUTPUT_DIR/associations.txt")
echo "[demo] sequence $NAME: $NFRAMES associated RGB-D frames; output in $OUTPUT_DIR"

cd "$OUTPUT_DIR" || fail "cannot cd to $OUTPUT_DIR"
rm -rf CameraTrajectory.txt KeyFrameTrajectory.txt MeshMap.ply mesh
# the PCL mesh viewer saves a screenshot per update to ./mesh/ (upstream expects the folder to exist;
# offscreen they stay blank because the viewer camera is never reset, cf. the README's 'press R' note)
mkdir -p mesh
START=$(date +%s)
# MIT-SHM is disabled: with it, the two X clients (Pangolin and the PCL/VTK mesh viewer) crashed
# intermittently at start-up (BadShmSeg in X_ShmDetach, then exit code 139)
xvfb-run -a -s "-screen 0 1280x1024x24 -extension MIT-SHM" \
    "$ROOT/Examples/RGB-D/Planar_SLAM" "$ROOT/Vocabulary/ORBvoc.txt" "$SETTINGS" "$SEQ_DIR" \
    "$OUTPUT_DIR/associations.txt" > slam.log 2>&1
RC=$?
echo "[demo] Planar_SLAM exit code $RC after $(( $(date +%s) - START )) s (full log: $OUTPUT_DIR/slam.log)"
grep -E "tracking time" slam.log
echo "[demo] map planes at last keyframe: $(grep -o 'created with [0-9]* planes' slam.log | tail -1 | grep -o '[0-9]*')"
[ -s CameraTrajectory.txt ] || fail "no CameraTrajectory.txt written"
NPOSES=$(wc -l < CameraTrajectory.txt)
NKF=$(wc -l < KeyFrameTrajectory.txt 2>/dev/null || echo 0)
echo "[demo] trajectory: $NPOSES frame poses, $NKF keyframes; mesh: $(grep -a -m2 -E "element (vertex|face)" MeshMap.ply 2>/dev/null | tr "\n" " " || echo none)"
python3 "$ROOT/docker/evaluate_ate.py" "$SEQ_DIR/groundtruth.txt" CameraTrajectory.txt --json ate.json \
    || fail "ATE evaluation failed"
python3 - "$ATE_MAX" "$NFRAMES" <<'PY' || fail "check failed"
import json
import sys

ate_max, nframes = float(sys.argv[1]), int(sys.argv[2])
res = json.load(open('ate.json'))
ok = res['ate_rmse_m'] <= ate_max and res['poses_estimated'] >= 0.9 * nframes
print('[demo] ATE RMSE %.4f m over %d/%d frames (threshold %.3f m)'
      % (res['ate_rmse_m'], res['poses_matched'], nframes, ate_max))
sys.exit(0 if ok else 1)
PY
echo "[demo] RESULT: PASS"
