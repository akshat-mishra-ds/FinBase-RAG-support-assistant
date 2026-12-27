# Stage 1: build the React interface
FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python API that also serves the built interface
FROM python:3.12-slim
WORKDIR /app/backend
# Keep the downloaded embedding model inside the image
ENV FASTEMBED_CACHE_PATH=/app/model_cache
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ ./
COPY --from=ui /ui/dist /app/frontend/dist
# Build the index now, so it survives restarts on hosts with temporary disks
RUN python -m app.ingest
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
