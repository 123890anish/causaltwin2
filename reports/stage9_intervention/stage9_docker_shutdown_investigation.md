# CausalTwin AI — Stage 9 Docker Testbed Shutdown Investigation

**Date:** 2026-12-04  
**Mode:** Read-only diagnosis (no containers started, restarted, or modified)  
**Testbed Recovery Assessment:** **SAFE TO RECOVER** via `docker compose -f docker/stage9-testbed/docker-compose.yml up -d`

---

## 1. Evidence Collected

### Docker Engine & WSL2 Status
- **Active Context:** `desktop-linux`
- **Client / Server Version:** Docker Engine `29.10.1` (`Docker Desktop 4.101.0 (247714)`, API `1.57`), `containerd v2.4.2`, `runc 1.5.3`
- **WSL2 Kernel / Host:** `6.18.58.1-microsoft-standard-WSL2`, `NCPU=12`, `MemTotal=16580882432` (~15.44 GiB)
- **WSL Status:** Default distribution `docker-desktop`, Default version `2`, State `Running`

### Container Inspection (`docker inspect`)

| Container | ExitCode | OOMKilled | State.Error | StartedAt (UTC) | FinishedAt (UTC) | RestartCount |
|---|---:|---|---|---|---|---:|
| `stage9-testbed-api-gateway-1` | `255` | `false` | *(empty)* | `2026-12-04T07:21:27.183675704Z` | `2026-12-04T09:52:03.8586234Z` | `0` |
| `stage9-testbed-postgres-db-1` | `255` | `false` | *(empty)* | `2026-12-04T07:21:13.637292004Z` | `2026-12-04T09:52:03.8586385Z` | `0` |
| `stage9-testbed-prometheus-1` | `255` | `false` | *(empty)* | `2026-12-04T07:21:28.036304384Z` | `2026-12-04T09:52:03.8586525Z` | `0` |
| `stage9-testbed-worker-service-1` | `255` | `false` | *(empty)* | `2026-12-04T07:21:19.847145573Z` | `2026-12-04T09:52:03.8586153Z` | `0` |

- **Simultaneous Exit:** All four containers exited with `ExitCode=255` at the exact same millisecond (`2026-12-04T09:52:03.8586xxxZ`, i.e. `15:22:03.8586 IST`).
- **Application Logs:** `api-gateway` and `worker-service` had no crash tracebacks; `postgres-db` and `prometheus` had no graceful shutdown entries after their `07:21 UTC` startup/recovery logs.

### Docker Events & Host Logs
- `docker events --since 24h --until 0s` returned **no events** because `dockerd`'s in-memory event buffer was reset when the Docker Engine restarted around `09:52 UTC`.
- Docker Desktop host/VM logs (`com.docker.backend.exe.log`, `vm/init.log`, `Docker Desktop.exe.log`) stopped writing at `1:24:12 PM IST` (`07:54:12 UTC`).
- Windows System Event Log (`Microsoft-Windows-Kernel-Power` / `Power-Troubleshooter` / `Kernel-General`):
  - `1:24:15 PM IST` (`07:54:15 UTC`): Event ID `187` & `42` — `The system is entering sleep. Sleep Reason: Application API`.
  - `3:03:26 PM IST` (`09:33:26 UTC`): Event ID `1` — `Time Delta: 5945061 ms` (~99 minutes in sleep/hibernation).
  - `3:03:29 PM IST` (`09:33:29 UTC`): Event ID `507` — `The system is exiting Modern Standby. Reason: Resume from Hibernate.`
  - `3:21:08 PM IST` (`09:51:08 UTC`): `//./pipe/dockerDesktopLinuxEngine` was unavailable (`The system cannot find the file specified`).
  - `3:22:03.8586 PM IST` (`09:52:03.8586 UTC`): Upon Docker Desktop startup/reconnection, containerd reconciled the dead WSL2 container shims and marked all four containers `Exited (255)`.

---

## 2. Timeline of Events

1. **07:21:13 – 07:21:28 UTC (`12:51 PM IST`):** All 4 Stage 9 containers started and passed health checks.
2. **07:54:12 – 07:54:15 UTC (`1:24 PM IST`):** Windows entered Sleep/Hibernate (`Kernel-Power` ID `42`/`187`); Docker Desktop backend and VM logs ceased.
3. **09:33:29 UTC (`3:03 PM IST`):** Windows resumed from Hibernate (`Kernel-Power` ID `507`).
4. **09:51:08 UTC (`3:21 PM IST`):** Docker Desktop Linux engine pipe (`//./pipe/dockerDesktopLinuxEngine`) was not running.
5. **09:52:03.8586 UTC (`3:22 PM IST`):** Docker Desktop / `dockerd` came back online and recorded simultaneous `ExitCode=255` (`FinishedAt=09:52:03.8586xxxZ`) across all 4 containers with `RestartCount=0`.

---

## 3. Root-Cause Evaluation

### Most Likely Cause
- **Windows Sleep/Hibernation + Docker Desktop / WSL2 VM interruption:** Windows entered sleep/hibernation at `07:54:15 UTC` for ~99 minutes (`Resume from Hibernate` at `09:33:29 UTC`). During or after the sleep/hibernate transition, the Docker Desktop Linux engine (`dockerDesktopLinuxEngine`) and its WSL2 container processes were terminated/disconnected. When Docker Desktop started again at `09:52 UTC`, `containerd` marked all four previously running containers as `Exited (255)` simultaneously, and because `docker-compose.yml` does not configure `restart: unless-stopped`, they remained stopped.

### Ruled-Out / Unlikely Causes
- **Resource exhaustion / OOM:** Ruled out (`OOMKilled=false` on all 4 containers; host has `15.44 GiB` in Docker and `~19.7 GB` available).
- **Application process crash:** Ruled out (all 4 independent images—`postgres`, `prometheus`, `api-gateway`, `worker-service`—stopped within `37 microseconds` of each other, with no application error logs).
- **Manual container termination (`docker stop`/`kill`):** Unlikely (`docker stop` sends SIGTERM sequentially with graceful shutdown logs in Postgres/Prometheus; here `09:52:03.8586xxxZ` is sub-millisecond simultaneous reconciliation upon daemon restart).

---

## 4. Recommended Corrective Actions

1. **Prevent Windows sleep/hibernation during the ~41-minute Stage 9C pilot:** Keep the machine plugged into AC power and temporarily disable sleep/hibernate (or set `High Performance` / `powercfg` AC sleep timeout to `Never`) before starting the pilot.
2. **Recover the existing testbed cleanly:** Run:
   ```powershell
   docker compose -f docker/stage9-testbed/docker-compose.yml up -d
   ```
3. **Verify health & limits before executing Stage 9C:** Confirm all 4 services are healthy, 1 worker replica (`0.5` CPU, `256 MB` memory), `/work` returns `HTTP 200`, and Prometheus targets are `up`.

---

## 5. Recovery Safety

**SAFE TO RECOVER.** No data volumes were deleted, `OOMKilled` is `false`, and the existing PostgreSQL and Prometheus volumes are intact.
