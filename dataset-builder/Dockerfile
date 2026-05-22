# Dataset Builder — Phase 7
# CLI tool: python main.py [status|build|validate]
#
# Build:
#   docker build -t dataset-builder .
#
# Run (requires ClickHouse accessible):
#   docker run --rm --network host dataset-builder status
#   docker run --rm --network host \
#     -e CLICKHOUSE_HOST=clickhouse \
#     -v $(pwd)/data:/app/data \
#     dataset-builder build --timeframe 5m --output-dir /app/data/datasets

FROM python:3.12-slim

WORKDIR /app

# Install system deps (needed for pyarrow native build if no wheel is available)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer-cached unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY src/ src/
COPY config.yaml .
COPY main.py .

# Output directory — mount a host volume here to persist built datasets
RUN mkdir -p /app/data/datasets
VOLUME ["/app/data"]

# Default: show data availability
ENTRYPOINT ["python", "main.py"]
CMD ["status"]
