FROM python:3.10.17-slim

WORKDIR /app

COPY requirements.txt .

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -r requirements.txt

COPY ../../app /app

ENV DEVICE="cuda"
ENV ENV="staging"
ENV CONFIDENCE_THRESHOLD=0.71


EXPOSE 5060

CMD ["gunicorn", "-k", "uvicorn.workers.UvicornWorker", "app:app", "--workers", "4", "--bind", "0.0.0.0:5060", "--timeout", "120", "--max-requests", "1000", "--max-requests-jitter", "100"]
