FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN python -m pip install --no-cache-dir fastapi==0.136.3 uvicorn==0.49.0 \
    && useradd --system --user-group --create-home rag

COPY app/ ./app/
COPY datos/corpus.json ./datos/corpus.json

USER rag
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
