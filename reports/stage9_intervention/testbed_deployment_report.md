# Stage 9 — Testbed Deployment Report

- Compose file: `docker/stage9-testbed/docker-compose.yml`
- Services healthy: `postgres-db`, `worker-service`, `api-gateway`, `prometheus`
- Gateway `/work` -> Worker -> Postgres verified (`200 OK`, `db_ms` reported).
- Prometheus targets `api-gateway` and `worker-service` verified `health=up`.
