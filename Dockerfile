# SentinelPay scoring API.
# Build:  docker build -t sentinelpay-api .
# Run:    docker run -p 8000:8000 sentinelpay-api   ->  http://localhost:8000/docs
# Contains code + the 4 serving artifacts only: no dataset, no secrets, no dashboard.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# XGBoost needs the OpenMP runtime, which the slim image does not include.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY src/ src/
COPY app/main.py app/main.py
COPY models/xgb_behaviour.json models/calibrator_behaviour.json models/policy.json models/rules_thresholds.json models/

# Do not run as root.
RUN useradd --create-home --uid 10001 appuser
USER appuser

# Render (and most hosts) pass the port in $PORT.
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
