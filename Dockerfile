# Order-Sense-AI Dockerfile
# Multi-stage build for minimal image size

# ========================================================================
# Build stage: install dependencies and build wheels
# ========================================================================
FROM python:3.11-slim-bookworm AS builder

# Install system dependencies and latest security updates
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install pip, setuptools, wheel
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch CPU first (from PyTorch index)
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1

# Install other dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ========================================================================
# Runtime stage: minimal image
# ========================================================================
FROM python:3.11-slim AS runtime

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Set working directory
WORKDIR /app

# Copy application code
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY prompts/ ./prompts/
COPY guardrails/ ./guardrails/
COPY mlops/ ./mlops/
COPY data/generate_data.py ./data/
COPY data/help_center.json ./data/
COPY data/golden_set.json ./data/
COPY data/anomaly_truth.json ./data/
COPY data/oos_questions.json ./data/
COPY prompts/ ./prompts/
COPY guardrails/ ./guardrails/
COPY mlops/ ./mlops/
COPY app/ ./app/

# Create necessary directories
RUN mkdir -p models logs chroma_store reports docs

# Copy trained models (they're small, < 25 MB each)
COPY models/eta_pipeline.joblib ./models/
COPY models/cancel_pipeline.joblib ./models/
COPY models/cancel_threshold.json ./models/
COPY models/cancel_mlp.pt ./models/

# Rebuild ChromaDB index (since chroma_store/ is gitignored)
# This runs at build time so the index is available at runtime
RUN PYTHONPATH=. python scripts/partD_build_index.py

# Set environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]