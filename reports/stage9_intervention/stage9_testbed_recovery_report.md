# CausalTwin AI — Stage 9 Testbed Recovery Report

**Date:** 2026-12-04  
**Compose File:** `docker/stage9-testbed/docker-compose.yml`  
**Final Status:** **TESTBED RECOVERED**

---

## 1. Docker Environment

- **Active Context:** `desktop-linux`
- **Docker Engine:** `29.10.1` (`Docker Desktop`, `NCPU=12`)
- **Recovery Command:** `docker compose -f docker/stage9-testbed/docker-compose.yml up -d --no-build --wait --wait-timeout 60` (no images rebuilt, no volumes or containers deleted)

---

## 2. Recovered Containers & Health Status

| Container ID | Name | Service | State | Health |
|---|---|---|---|---|
| `ad55d544aa2e` | `stage9-testbed-api-gateway-1` | `api-gateway` | `running` | `healthy` |
| `b7ed8074b6ab` | `stage9-testbed-postgres-db-1` | `postgres-db` | `running` | `healthy` |
| `f3b525b85454` | `stage9-testbed-prometheus-1` | `prometheus` | `running` | `healthy` (per Compose wait) |
| `ef9d578b52ec` | `stage9-testbed-worker-service-1` | `worker-service` | `running` | `healthy` |

---

## 3. Worker Replica, Resource Limits & Stability

- **Worker Replicas:** `1` (`ef9d578b52ec51366d381257d63c95d03a5efbd3ed9970c5bee454f2c6dbf2f5`)
- **Worker CPU Limit:** `0.5` core (`limit_mismatch: false`)
- **Worker Memory Limit:** `256.0` MB (`limit_mismatch: false`)
- **Container Health Check (`check_containers_healthy`):** `(True, "all_healthy")`
- **OOM Events:** `0`
- **Restart Count:** `0`

---

## 4. Endpoint & Prometheus Verification

- **`http://127.0.0.1:8090/work`:** `HTTP 200` (`{"status": "ok", "db_ms": 14.52, "acc": 1453534038}`)
- **`http://127.0.0.1:9090/api/v1/targets`:** `api-gateway: up`, `worker-service: up`

---

## 5. Conclusion

**TESTBED RECOVERED**
