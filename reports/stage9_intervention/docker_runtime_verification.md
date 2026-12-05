# Stage 9 — Docker Runtime Verification Report

*Docker Desktop & WSL2 verified operational. Stage 8 checkpoints, datasets, and reports remain untouched.*

## 1. WSL2 Status (`Step 1`)
- **`wsl --status`:** `Default Distribution: docker-desktop`, `Default Version: 2`
- **`wsl --list --verbose`:** `docker-desktop | Running | 2`

## 2. Docker & Compose Versions (`Step 3`)
- **`docker --version`:** `Docker version 29.10.1, build c48360f`
- **`docker compose version`:** `Docker Compose version v5.8.1`
- **`docker info`:** `ServerVersion=29.10.1 | OS=Docker Desktop | CPUs=12 | MemTotal=16580878336` (~15.44 GiB RAM)

## 3. Test Container Verification (`Step 4`)
- Ran `docker run --rm hello-world` $\rightarrow$ **`Hello from Docker!`** exited with code `0`.
- Verified `docker ps -a --filter "ancestor=hello-world"` $\rightarrow$ `0` leftover containers.

## 4. Proposed Lightweight Stage 9 Docker Compose Environment (`Step 5`)
Created [docker-compose.yml](file:///C:/Users/DELL/Desktop/projects/CausalTwin/docker/stage9-testbed/docker-compose.yml) (validated with `docker compose config --quiet`, not yet deployed):

| Service | Image / Build | CPU Limit | Memory Limit | Port (Localhost Only) |
| :--- | :--- | :---: | :---: | :--- |
| **`postgres-db`** | `postgres:16-alpine` | `1.0` | `512M` | Internal `5432` |
| **`worker-service`** | `./services/Dockerfile` (`worker_service.py`) | `0.5` | `256M` | Internal `8081` (`/health`, `/process`, `/metrics`) |
| **`api-gateway`** | `./services/Dockerfile` (`api_gateway.py`) | `0.5` | `256M` | `127.0.0.1:8090:8080` (`/health`, `/work`, `/metrics`) |
| **`prometheus`** | `prom/prometheus:v2.53.0` | `0.5` | `256M` | `127.0.0.1:9090:9090` |

- **Total Resource Budget:** `2.5` vCPUs / `1,280 MB` RAM out of `12` CPUs / `15.44 GiB` RAM available (`8.1%` RAM, leaving ample headroom for replica scaling `1..4` and CausalTwin orchestration).

## 5. Remaining Blockers
- **None** for Docker runtime! Ready to deploy `docker/stage9-testbed/` and begin controlled baseline & intervention experiments when you direct.
