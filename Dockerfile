FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY models ./models
COPY data ./data
COPY alembic ./alembic
COPY alembic.ini . 2>/dev/null || true

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
