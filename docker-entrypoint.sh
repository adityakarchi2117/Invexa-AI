#!/bin/bash
set -e

echo "🚀 Starting Invexa-AI System..."

# Generate sample data if not present
if [ ! -f "data/sample_invoices/metadata.csv" ]; then
    echo "📊 Generating sample data..."
    python scripts/generate_sample_data.py
fi

# Train models if not present
if [ ! -f "models/expense_classifier.pkl" ]; then
    echo "🧠 Training ML models..."
    python scripts/train_models.py
fi

# Start FastAPI in background
echo "🔧 Starting API server on port ${API_PORT:-8000}..."
uvicorn backend.api.main:app --host 0.0.0.0 --port ${API_PORT:-8000} &

# Wait for API to be ready
sleep 3

# Start Streamlit
echo "🎨 Starting Streamlit dashboard on port ${STREAMLIT_PORT:-8501}..."
streamlit run frontend/streamlit_app.py \
    --server.port ${STREAMLIT_PORT:-8501} \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false
