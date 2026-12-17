FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
# One pip run for everything, so every package is resolved once. Installing torch
# in a separate step first pulled in newer transitive packages (filelock) that a
# later downgrade to the pinned version left half-replaced, crashing at import.
# The extra index serves CPU-only torch wheels; the default wheel ships GPU libraries.
RUN pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu \
    && pip check \
    && python -c "import filelock, huggingface_hub.file_download, transformers"

COPY app ./app

RUN useradd --create-home appuser
USER appuser

# Download the reranker model now, so the first question is not slow
# and nothing is fetched at runtime. Keep the name in sync with config.py.
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# Railway sets PORT; 8000 is the fallback for running it locally.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
