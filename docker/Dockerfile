# RapidRAG - Local RAG as a Service
# Usage: docker run -v ./data:/data -p 8000:8000 jtmeent/rapid-rag

FROM python:3.12-slim

LABEL maintainer="Humotica <info@humotica.com>"
LABEL description="RapidRAG - Fast local RAG with semantic search"
LABEL version="0.2.0"

WORKDIR /app

# System deps for sentence-transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install rapid-rag with API dependencies
RUN pip install --no-cache-dir rapid-rag[api] sentence-transformers

# Copy the server
COPY server.py /app/server.py

# Environment defaults
ENV OLLAMA_URL=http://localhost:11434
ENV DEFAULT_COLLECTION=default
ENV PERSIST_DIR=/data
ENV PORT=8000

# Data volume for persistence
VOLUME ["/data"]

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
