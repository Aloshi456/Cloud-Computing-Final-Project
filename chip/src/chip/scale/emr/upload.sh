#!/bin/bash
# Package the code and push code + one data size to S3.   ./upload.sh s3://your-bucket/chip 100000
set -euo pipefail
BUCKET="$1"; SIZE="${2:-100000}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../../.." && pwd)"           # .../CLM
CHIP="$REPO/chip"
tar --exclude='*/data_scale' --exclude='*/.venv*' --exclude='*/tools' --exclude='*/__pycache__' \
    --exclude='*/.git' -czf /tmp/chip_code.tar.gz -C "$(dirname "$REPO")" "$(basename "$REPO")"
aws s3 cp /tmp/chip_code.tar.gz "$BUCKET/code/chip_code.tar.gz"
aws s3 cp "$HERE/bootstrap.sh" "$BUCKET/code/bootstrap.sh"
aws s3 cp "$HERE/run_step.sh" "$BUCKET/code/run_step.sh"
aws s3 cp "$CHIP/data/chip_head.pt" "$BUCKET/code/chip_head.pt"
for f in mapper.py combiner.py reducer.py _common.py; do
  aws s3 cp "$CHIP/src/chip/scale/streaming/$f" "$BUCKET/code/streaming/$f"
done
aws s3 cp "$CHIP/src/chip/scale/stats_local.py" "$BUCKET/code/streaming/stats_local.py"
aws s3 sync "$CHIP/data_scale/$SIZE/export" "$BUCKET/data/$SIZE" --exclude "*.json" --include "export.json"
aws s3 cp "$CHIP/data_scale/$SIZE/export/taxonomy.json" "$BUCKET/data/$SIZE/taxonomy.json"
echo "uploaded code and data size $SIZE to $BUCKET"
