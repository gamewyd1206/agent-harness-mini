FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY agent_harness ./agent_harness
COPY examples ./examples

RUN pip install --no-cache-dir --no-deps . \
    && useradd --create-home --shell /usr/sbin/nologin harness \
    && mkdir -p /app/runtime_data /app/outputs /app/traces /app/demo_workspace \
    && chown -R harness:harness /app

USER harness

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"

CMD ["agent-harness", "--config", "/app/examples/enterprise_config.json", "--serve", "0.0.0.0:8080"]
