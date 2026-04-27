FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Ставим зависимости из готовых wheels, чтобы не тянуть сборочные пакеты.
COPY pyproject.toml ./
RUN pip install --upgrade pip \
 && pip install --only-binary=:all: \
      "google-adk==1.31.1" \
      "pydantic>=2.7" \
      "requests>=2.31" \
      "beautifulsoup4>=4.12" \
      "lxml>=5.1"

COPY src ./src

EXPOSE 8080

ENV HOST=0.0.0.0 PORT=8080 LOG_LEVEL=INFO
CMD ["python", "-m", "src.server"]
