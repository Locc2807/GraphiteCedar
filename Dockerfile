FROM python:3.12-slim AS builder

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN pip install --no-cache-dir uv \
    && uv sync --no-install-project --no-dev

COPY src ./src
COPY schemas ./schemas
COPY prompts ./prompts
COPY langflow ./langflow
COPY examinations ./examinations

RUN uv sync --no-dev

FROM python:3.12-slim AS runtime

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv

# Application source
COPY src ./src
COPY schemas ./schemas
COPY prompts ./prompts
COPY langflow ./langflow
COPY examinations ./examinations

# Strip __pycache__ and .pyc
RUN find /app/.venv -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; \
    find /app/.venv -name '*.pyc' -delete 2>/dev/null; \
    true

# venv python
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH=/app/src

CMD ["python", "-m", "uvicorn", "src.app.api:app", "--host", "0.0.0.0", "--port", "8000"]
