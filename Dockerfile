FROM python:3.11-slim

# System dependencies (minimal runtime libraries; no compiler left in final image)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root runtime user
RUN groupadd -r invexa && useradd -r -g invexa -m -d /app invexa

WORKDIR /app

# Install Python dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files with least-privilege ownership
COPY --chown=invexa:invexa . .

# Create writable runtime directories
RUN mkdir -p data/uploads data/sample_invoices data/faiss_index models logs \
    && chown -R invexa:invexa /app

ENV TESSERACT_CMD=/usr/bin/tesseract
ENV DATABASE_URL=sqlite:///./data/invoices.db
ENV PYTHONUNBUFFERED=1
ENV API_HOST=0.0.0.0
ENV API_PORT=8000
ENV STREAMLIT_PORT=8501
ENV HF_HUB_OFFLINE=0

USER invexa

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${API_PORT}/api/health || exit 1

COPY --chown=invexa:invexa docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

CMD ["/docker-entrypoint.sh"]
