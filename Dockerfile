# syntax=docker/dockerfile:1
FROM node:24-bookworm-slim AS frontend
WORKDIR /build
COPY smart-soft-saas-frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY smart-soft-saas-frontend/ ./
ENV VITE_SMARTSOFT_MODE=production
RUN npm run build -- --configLoader runner

FROM python:3.13-slim-bookworm AS runtime
ENV SMARTSOFT_ENV=production SMARTSOFT_LOW_MEMORY=1 PORT=10000 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
WORKDIR /app
COPY requirements-production.txt requirements-production-lock.txt ./
RUN pip install --no-cache-dir -r requirements-production.txt -c requirements-production-lock.txt \
    && pip install --no-cache-dir torch==2.15.0 -c requirements-production-lock.txt --index-url https://download.pytorch.org/whl/cpu
COPY smart-soft-saas-backend/app_environment.py smart-soft-saas-backend/model_bridge.py smart-soft-saas-backend/web_api.py smart-soft-saas-backend/production_server.py ./smart-soft-saas-backend/
COPY smart-soft-saas-backend/utils/ ./smart-soft-saas-backend/utils/
COPY configs/ ./configs/
COPY smart-soft-saas-backend/smart-sensors-models/ ./smart-soft-saas-backend/smart-sensors-models/
COPY smart-soft-saas-backend/thermal_monitoring/__init__.py smart-soft-saas-backend/thermal_monitoring/pipeline.py smart-soft-saas-backend/thermal_monitoring/runtime.py smart-soft-saas-backend/thermal_monitoring/service.py smart-soft-saas-backend/thermal_monitoring/storage.py smart-soft-saas-backend/thermal_monitoring/sensor_mapping.py smart-soft-saas-backend/thermal_monitoring/data_validator.py ./smart-soft-saas-backend/thermal_monitoring/
COPY deployment/unpack_bundle.py /tmp/unpack_bundle.py
COPY deployment/validate_models.py deployment/golden-model-parity.json ./deployment/
# Bundle data is read from the build context without retaining a second compressed copy.
RUN --mount=type=bind,source=deployment/bundle,target=/bundle,readonly \
    python /tmp/unpack_bundle.py /bundle /app
COPY --from=frontend /build/dist/ ./smart-soft-saas-frontend/dist/
RUN useradd --uid 10001 --create-home appuser \
    && python -c "import importlib.util; assert importlib.util.find_spec('paho') is None; assert importlib.util.find_spec('psutil') is None"
USER appuser
EXPOSE 10000
# Exec form prevents orphaned probe children; allow interpreter startup at 0.1 CPU.
HEALTHCHECK --interval=60s --timeout=20s --start-period=90s CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/api/health',timeout=4)"]
CMD ["python","smart-soft-saas-backend/production_server.py"]
