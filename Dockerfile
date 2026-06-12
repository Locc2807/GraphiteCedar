FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY schemas ./schemas
COPY prompts ./prompts
COPY langflow ./langflow
COPY examinations ./examinations
RUN pip install --no-cache-dir -e .

ENV PYTHONPATH=/app/src
CMD ["uvicorn", "clinical_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
