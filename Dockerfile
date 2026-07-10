FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
RUN pip install --no-cache-dir .

COPY src ./src
COPY schemas ./schemas
COPY prompts ./prompts
COPY langflow ./langflow
COPY examinations ./examinations

ENV PYTHONPATH=/app/src
CMD ["uvicorn", "src.app.api:app", "--host", "0.0.0.0", "--port", "8000"]
