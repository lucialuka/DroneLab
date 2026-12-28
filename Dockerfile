# Build the studio UI first so Railway can serve it from the same origin as the API.
FROM node:22-alpine AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
# Same-origin API: leave VITE_API_BASE_URL empty so the browser talks to this host.
ENV VITE_API_BASE_URL=
RUN npm run build

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DRONELAB_HOME=/data/dronelab \
    DRONELAB_PUBLIC_MODE=1 \
    DRONELAB_UI_DIR=/app/ui \
    BACKEND_HOST=0.0.0.0 \
    PORT=8420

# Minimal runtime system deps (curl for healthcheck, libgomp1 for numpy/torch/onnx)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first to keep the container image small and fast
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu 'torch<2.16'

COPY backend/requirements-prod.txt /app/backend/requirements-prod.txt
RUN pip install -r /app/backend/requirements-prod.txt

COPY backend /app/backend
COPY --from=ui /ui/dist /app/ui

# Create non-root runtime user and writable workspace directory
RUN useradd --create-home --shell /bin/bash dronelab && \
    mkdir -p /data/dronelab && \
    chown -R dronelab:dronelab /app /data/dronelab

USER dronelab

EXPOSE 8420

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/api/health" || exit 1

CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8420} --proxy-headers --forwarded-allow-ips='*'"]
