# Multi-stage production Dockerfile optimized for Render Free Tier (512 MB RAM / 0.1 CPU)
FROM --platform=linux/amd64 python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-prod.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-prod.txt


FROM --platform=linux/amd64 python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=10000 \
    LOG_LEVEL=INFO \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

WORKDIR /app

# Create non-root user
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

# Copy isolated production virtualenv
COPY --from=builder /opt/venv /opt/venv

# Copy strictly required inference code, UI, config, and read-only artifacts
COPY configs/config.yaml ./configs/config.yaml
COPY src/__init__.py src/config.py src/features.py src/predict.py src/schema_constants.py ./src/
COPY api/ ./api/
COPY models/churn_pipeline.joblib models/threshold_config.json models/model_metadata.json models/explainer_baseline.json ./models/
COPY reports/analytics_bundle.json ./reports/analytics_bundle.json

RUN chown -R appuser:appgroup /app
USER appuser

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"10000\")}/health')" || exit 1

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
