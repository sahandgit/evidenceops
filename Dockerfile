FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src src
RUN pip install --no-cache-dir . && useradd -m appuser
USER appuser
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 EVIDENCEOPS_TELEMETRY=/tmp/telemetry.db
EXPOSE 8000
CMD ["uvicorn","evidenceops.api:production_app","--factory","--host","0.0.0.0","--port","8000"]
