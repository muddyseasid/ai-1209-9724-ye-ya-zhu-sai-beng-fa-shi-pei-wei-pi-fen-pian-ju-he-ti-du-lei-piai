FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PISTON_PUMP_DB=/data/piston_pump_wal.db

COPY pyproject.toml requirements.txt README.md ./
COPY config ./config
COPY src ./src
COPY tests ./tests
COPY docs ./docs

RUN mkdir -p /data

EXPOSE 8000

CMD ["python3", "-m", "piston_pump_rank.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
