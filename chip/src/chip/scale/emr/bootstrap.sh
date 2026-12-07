#!/bin/bash
# EMR bootstrap action: runs on every node before Spark/YARN start.
# Python 3.11 (AL2023 package) + the jobs' dependencies + the chip/clm code + bge-base weights.
set -euxo pipefail
BUCKET="$1"                                   # s3://your-bucket/chip
sudo dnf install -y python3.11 python3.11-pip
sudo python3.11 -m pip install --quiet "numpy<3" pyarrow requests transformers \
    torch --extra-index-url https://download.pytorch.org/whl/cpu
aws s3 cp "$BUCKET/code/chip_code.tar.gz" /tmp/chip_code.tar.gz
sudo mkdir -p /opt/chip && sudo tar -xzf /tmp/chip_code.tar.gz -C /opt/chip
sudo python3.11 -m pip install --quiet --no-deps -e /opt/chip/CLM -e /opt/chip/CLM/chip
# pre-pull the encoder so tasks never download it mid-run (and model load = disk load only)
sudo -E HF_HOME=/opt/hf python3.11 -c "from transformers import AutoModel, AutoTokenizer; \
m='BAAI/bge-base-en-v1.5'; AutoTokenizer.from_pretrained(m); AutoModel.from_pretrained(m)"
sudo chmod -R a+rX /opt/hf /opt/chip
