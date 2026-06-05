FROM python:3.12-slim

WORKDIR /app

# Install system ca-certificates to resolve SSL verification issues
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Start the execution agent
CMD ["python", "main.py"]
