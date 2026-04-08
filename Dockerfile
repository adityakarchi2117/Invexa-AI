FROM python:3.11-slim

# System dependencies for OpenCV, Tesseract, and general build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create required directories
RUN mkdir -p data/uploads data/sample_invoices data/faiss_index models logs

# Set environment variables
ENV TESSERACT_CMD=/usr/bin/tesseract
ENV DATABASE_URL=sqlite:///./data/invoices.db
ENV PYTHONUNBUFFERED=1
ENV API_HOST=0.0.0.0
ENV API_PORT=8000
ENV STREAMLIT_PORT=8501

# Expose ports for FastAPI and Streamlit
EXPOSE 8000 8501

# Default: start both API and Streamlit via a shell script
COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

CMD ["/docker-entrypoint.sh"]
