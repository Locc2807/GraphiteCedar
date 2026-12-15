FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
# BGE-M3 sparse encoding needs torch (multi-GB); opt in with --build-arg INSTALL_SPARSE=true.
ARG INSTALL_SPARSE=false
RUN if [ "$INSTALL_SPARSE" = "true" ]; then pip install --no-cache-dir ".[sparse]"; else pip install --no-cache-dir .; fi
COPY schemas ./schemas
COPY prompts ./prompts
COPY langflow ./langflow
COPY examinations ./examinations

ENV PYTHONPATH=/app/src
CMD ["uvicorn", "src.app.api:app", "--host", "0.0.0.0", "--port", "8000"]
