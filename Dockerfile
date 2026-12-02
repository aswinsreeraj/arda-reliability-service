# syntax=docker/dockerfile:1.7

FROM ghcr.io/astral-sh/uv:0.13.10 AS uv-bin

FROM python:3.15.2-slim AS builder
WORKDIR /app

COPY --from=uv-bin /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/app/.cache/huggingface

RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv venv /app/.venv && \
    uv pip install --python /app/.venv/bin/python --torch-backend=cpu .

# Pre-cache embedding model into the image so cold-start pods do not require HuggingFace network access
RUN /app/.venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')"

FROM python:3.15.2-slim AS runtime
WORKDIR /app

RUN groupadd -g 65532 arda && \
    useradd -u 65532 -g arda -m -s /sbin/nologin arda

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    EMBEDDING_DEVICE=cpu

COPY --from=builder --chown=65532:65532 /app/.venv /app/.venv
COPY --from=builder --chown=65532:65532 /app/.cache/huggingface /app/.cache/huggingface
COPY --chown=65532:65532 pyproject.toml alembic.ini ./
COPY --chown=65532:65532 src ./src
COPY --chown=65532:65532 alembic ./alembic
COPY --chown=65532:65532 scripts/ingest_seed_examples.py ./scripts/ingest_seed_examples.py
COPY --chown=65532:65532 research/datasets/synthetic_seed_examples.json ./research/datasets/synthetic_seed_examples.json

USER 65532:65532
EXPOSE 50053 8081

ENTRYPOINT ["/app/.venv/bin/python", "-m", "arda_reliability_service"]
