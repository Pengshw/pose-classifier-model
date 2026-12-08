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
ENV ENV="prod"

EXPOSE 8000

CMD ["gunicorn", "-k", "uvicorn.workers.UvicornWorker", "app:app", "--workers", "8", "--bind", "0.0.0.0:8000", "--timeout", "30"]
