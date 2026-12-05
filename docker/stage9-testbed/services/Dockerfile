FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir psycopg2-binary prometheus-client
COPY api_gateway.py worker_service.py /app/

EXPOSE 8080 8081
