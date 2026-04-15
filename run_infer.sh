#!/bin/bash
set -e

# Usage: ./run_infer.sh [sequence_rgb_dir]
# e.g.   ./run_infer.sh "/media/s/Crucial X10/data/segmentation/cear/sidewalk2_day_trot/rgb"
SEQ_PATH="${1:-/media/s/Crucial X10/data/segmentation/cear/mocap-2-well-lit-trot/rgb}"
SEQ_NAME="$(basename "$(dirname "$SEQ_PATH")")"

FRAMES_DIR="./results/$SEQ_NAME"
VIDEO_OUT="./results/$SEQ_NAME.mp4"

if [ "${SKIP_INFER:-0}" != "1" ]; then
    if [ -d "$FRAMES_DIR" ] && [ "$(ls -A "$FRAMES_DIR")" ]; then
        echo "Frames already exist in $FRAMES_DIR, skipping inference."
    else
        python infer_dir.py \
            "$SEQ_PATH" \
            "$FRAMES_DIR" \
            ${MAX_IMAGES:+--max-images "$MAX_IMAGES"}
    fi
fi

echo "Generating video..."
python make_video.py "$FRAMES_DIR" "$SEQ_PATH" "$VIDEO_OUT" --fps 30
echo "Done: $VIDEO_OUT"
