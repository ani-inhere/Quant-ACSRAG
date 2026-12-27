FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QUANTRAG_MODEL_DIR=/opt/models \
    QUANTRAG_DATA_DIR=/app/data \
    QUANTRAG_STORAGE_DIR=/app/storage

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[models,stats]"

RUN python -c "\
from fastembed import TextEmbedding, SparseTextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('BAAI/bge-base-en-v1.5', cache_dir='/opt/models'); \
SparseTextEmbedding('Qdrant/bm25', cache_dir='/opt/models'); \
TextCrossEncoder('BAAI/bge-reranker-base', cache_dir='/opt/models')"

COPY data ./data
RUN useradd --create-home quantrag && mkdir -p /app/storage && chown -R quantrag /app /opt/models
USER quantrag

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["quantrag", "serve", "--host", "0.0.0.0", "--port", "8000"]
