FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

FROM python:3.12.16-slim-bookworm AS dependencies
WORKDIR /app

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --python /usr/local/bin/python

FROM python:3.12.16-slim-bookworm
RUN groupadd --system --gid 10001 service \
    && useradd --system --uid 10001 --gid service --create-home --home-dir /home/service service

ENV HOME=/home/service \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

COPY --from=dependencies /app/.venv .venv/
COPY app/ app/
COPY src/ src/

USER 10001:10001
EXPOSE 8000
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "from http.client import HTTPConnection; connection = HTTPConnection('127.0.0.1', 8000, timeout=3); connection.request('GET', '/health'); raise SystemExit(0 if connection.getresponse().status == 200 else 1)"]

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
