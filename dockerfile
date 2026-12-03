# Python lightweight image
FROM python:3.11-slim

# set WD
WORKDIR /app

# Install dependencies
COPY requirements.txt .

# Install python dependencies
RUN pip install --upgrade pip \
    && pip install -r requirements.txt\
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Copy Entire project
COPY . .

# Explicitly copy the model in case docker ignore mlruns
COPY src/serving/model /app/src/serving/model

# make serving and app importable without the src prefix
# ensures logs are showin in real-time
# lets you import from modules using from app
ENV PYTHONBUFFERED=1 \
    PYTHONPATH=/app/src

EXPOSE 8000

CMD = ["python", "-m", "uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

