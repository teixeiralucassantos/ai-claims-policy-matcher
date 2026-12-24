FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY pyproject.toml .

ENV PYTHONPATH=/app/src
ENV CLAIMS_DB_PATH=/app/data/claims.db

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "claims_matcher.api:app", "--host", "0.0.0.0", "--port", "8000"]
