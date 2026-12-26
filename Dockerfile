FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY sql ./sql
COPY src ./src
COPY docs ./docs

RUN pip install --no-deps -e .

EXPOSE 8000

CMD ["rag-corpus", "serve", "--host", "0.0.0.0", "--port", "8000"]
