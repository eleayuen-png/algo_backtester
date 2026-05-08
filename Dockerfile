FROM python:3.10-slim

# --- SYSTEM ENVIRONMENT VARIABLES ---
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

# --- SENIOR QUANT FIX: PYTHON PATH ---
# This tells Docker that the /app folder is the "root" of your Python package.
# It makes absolute imports like `from core.database import load_optimization_results` work perfectly!
ENV PYTHONPATH="/app"

# Install system dependencies (required for PostgreSQL connection)
RUN apt-get update && apt-get install -y \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install first (to leverage Docker caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. 將專案的所有程式碼複製到容器內
COPY . /app/