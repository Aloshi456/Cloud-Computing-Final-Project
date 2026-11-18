# CHIP service: REST API on :8710 with the MCP server mounted at /mcp/.
#
#   docker build -t chip .
#   docker run --rm -p 8710:8710 -v chip-data:/data chip
#
# CPU-only. The committed head (chip/data/chip_head.pt) was trained against
# BAAI/bge-base-en-v1.5, so that encoder is baked into the image and the container
# needs no route to the Hugging Face Hub at runtime.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf

WORKDIR /app

# CPU torch first, from the PyTorch index (the default wheel bundles CUDA, ~5 GB).
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1"

# CHIP's runtime dependencies, minus contrastive-lm: that package pulls in vLLM,
# and CHIP only needs its head definitions (clm.heads), installed below with --no-deps.
RUN pip install "numpy>=1.24" "requests>=2.28" "transformers>=4.40" \
    "fastapi>=0.100" "uvicorn>=0.23" "mcp>=2.0"

ARG ENCODER_MODEL=BAAI/bge-base-en-v1.5
RUN python -c "from transformers import AutoModel, AutoTokenizer as T; \
m='${ENCODER_MODEL}'; T.from_pretrained(m); AutoModel.from_pretrained(m)"

COPY pyproject.toml README.md ./
COPY src ./src
COPY chip/pyproject.toml chip/README.md ./chip/
COPY chip/src ./chip/src
RUN pip install --no-deps . ./chip

# Seed data (case store, head, calibration). Copied into the /data volume on first start.
COPY chip/data /opt/chip-seed
COPY docker/entrypoint.sh /usr/local/bin/chip-entrypoint
RUN chmod +x /usr/local/bin/chip-entrypoint \
    && useradd --system --uid 10001 --home-dir /data chip \
    && mkdir -p /data && chown chip /data

USER chip
ENV CHIP_DATA_DIR=/data \
    CHIP_ENCODER=local \
    CHIP_ENCODER_MODEL=${ENCODER_MODEL} \
    HF_HUB_OFFLINE=1
VOLUME /data
EXPOSE 8710

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8710/health', timeout=4)"

ENTRYPOINT ["chip-entrypoint"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8710"]
