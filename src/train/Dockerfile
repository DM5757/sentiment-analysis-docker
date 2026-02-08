FROM python:3.11-slim

WORKDIR /app

# Install system dependencies if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK stopwords (if using nltk)
RUN python -c "import nltk; nltk.download('stopwords', quiet=True)" || true

# Copy the entire repository
COPY . .

# Create necessary directories
RUN mkdir -p /app/data/raw /app/outputs/models /app/outputs/metrics

# Default command: run training
CMD ["python", "-m", "src.train.train"]

