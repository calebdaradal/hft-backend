# syntax=docker/dockerfile:1
# Python runtime for the API, recorder and paper/research jobs (same image, different commands).
FROM python:3.11-slim AS runtime
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 HFT_HOME=/data
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY config ./config
# Editable install keeps PKG_ROOT=/app, so config/ and var/ resolve the same as on a dev machine.
RUN pip install -e ".[api]"
VOLUME ["/data"]
EXPOSE 8000
CMD ["python", "-m", "hft", "api", "--host", "0.0.0.0", "--port", "8000"]
