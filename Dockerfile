FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EAI_DATA_DIR=/var/lib/eai \
    HF_HOME=/opt/model-cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PORT=8000

WORKDIR /app

RUN groupadd --gid 10001 eai \
    && useradd --uid 10001 --gid eai --create-home eai \
    && install -d -o eai -g eai /var/lib/eai /opt/model-cache

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY evaluation ./evaluation
COPY demo ./demo

# Install the CPU wheel before dependency resolution to avoid CUDA libraries.
RUN chmod -R a+rX /app \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.8,<3' \
    && python -m pip install --no-cache-dir .

USER eai
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request as http; http.build_opener(http.ProxyHandler({})).open('http://127.0.0.1:' + os.environ['PORT'] + '/api/health', timeout=3).close()"

CMD ["sh", "-c", "exec uvicorn src.api:app --host 0.0.0.0 --port \"${PORT}\""]
