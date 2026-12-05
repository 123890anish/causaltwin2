# CausalTwin AI — Stage 9 Docker Shutdown Root-Cause Reinvestigation

**Date:** 2026-12-04  
**Mode:** Read-only reinvestigation (no Docker, WSL2, power-setting, container, or volume changes)

---

## 1. Confirmed Facts (Direct Log & Event Evidence)

### A. Kernel-Power & User32 Event XML Details

| Event ID | Provider | Time (UTC) | Time (IST) | Key XML / Event Fields |
|---|---|---|---|---|
| **1074** | `User32` | `2026-12-04T07:54:11.7085883Z` | `13:24:11.708 IST` | `Explorer.EXE` initiated `power off` on behalf of `DESKTOP-6V5V470\DELL` (`Reason: Other (Unplanned)`, `Reason Code: 0x0`, `Shutdown Type: power off`). |
| **187** | `Kernel-Power` | `2026-12-04T07:54:15.2417660Z` | `13:24:15.241 IST` | `ApiCallerName=\Device\HarddiskVolume3\Windows\System32\winlogon.exe`, `SystemAction=3`, `LightestSystemState=2`, `ProcessID=22816`. |
| **42** | `Kernel-Power` | `2026-12-04T07:54:15.3941267Z` | `13:24:15.394 IST` | `TargetState=6`, `EffectiveState=5`, `Reason=4` (Application API), `Flags=0`, `TransitionsToOn=5`. |
| **507** | `Kernel-Power` | `2026-12-04T09:33:29.5306326Z` | `15:03:29.530 IST` | `SleepEntered=false`, `SleepDurationInUs=0`, `SleepEnergyCapacityAtStart=0`, `SleepEnergyCapacityAtEnd=0`, `DurationInUs=637080`, `Reason=25`, `LidOpenState=true`, `PowerStateAc=false`, `BootId=61`. |

### B. Windows Uptime & Restart Checks
- `Win32_OperatingSystem.LastBootUpTime`: `2026-12-03 20:28:24 IST` (`BootId=61` remained unchanged across the `07:54 UTC`–`09:33 UTC` gap; no cold reboot or Event `41`/`6008` unexpected power-loss crash occurred).
- `VfpExt` virtual switch filter detached at `07:54:17.220Z` (`13:24:17 IST`) and reattached at `09:33:28.912Z` (`15:03:28 IST`).
- No `vmcompute` or `LxssManager` crash events were recorded in the System log.

### C. Docker Desktop Backend & Container Logs

| Timestamp (UTC) | Timestamp (IST) | Source | Observed Event |
|---|---|---|---|
| `2026-12-04T07:21:13–28Z` | `12:51:13–28 IST` | `docker inspect` | All 4 Stage 9 containers started (`StartedAt`). |
| `2026-12-04T07:54:12.415Z` | `13:24:12.415 IST` | `Docker Desktop.exe.log` | `[E] backend process exited: exit status 0x40010004` (`DBG_TERMINATE_PROCESS`). |
| `2026-12-04T09:51:08Z` | `15:21:08 IST` | Pre-exec check | `//./pipe/dockerDesktopLinuxEngine` not found (Docker Desktop was not running). |
| `2026-12-04T09:51:54.186Z` | `15:21:54.186 IST` | `Docker Desktop.exe.log` | `launching C:\Program Files\Docker\Docker\resources\com.docker.backend.exe`. |
| `2026-12-04T09:52:03.8586Z` | `15:22:03.8586 IST` | `docker inspect` | All 4 containers marked `ExitCode=255`, `OOMKilled=false`, `RestartCount=0` simultaneously (`FinishedAt`). |

---

## 2. Root-Cause Determination

1. **Did Windows actually enter sleep?**  
   **No.** Kernel-Power Event **507** explicitly records `SleepEntered=false`, `SleepDurationInUs=0`, and `DurationInUs=637080` (~0.64 s), with `LidOpenState=true` and `PowerStateAc=false`. Instead, `Explorer.EXE` initiated a `power off` (`Event 1074` at `13:24:11 IST`), followed by `winlogon.exe` (`Event 187`, `SystemAction=3`) and Kernel-Power `Event 42` (`TargetState=6`, `EffectiveState=5`), corresponding to a **hybrid shutdown / hibernate-style power-off transition** (preserving `BootId=61` and `LastBootUpTime=2026-12-03 20:28:24`), which resumed at `15:03:29 IST`.
2. **Did Docker Desktop backend crash or restart independently?**  
   **No.** `com.docker.backend.exe` did not crash on its own; it exited with `0x40010004` (`DBG_TERMINATE_PROCESS`) at `13:24:12.415 IST`—**0.7 seconds after** `Explorer.EXE` initiated `power off` (`13:24:11.708 IST`).
3. **Did WSL2 stop independently?**  
   **No.** No independent `LxssManager` or `vmcompute` crash/termination was logged; the `docker-desktop` WSL2 VM stopped when `com.docker.backend.exe` was terminated at `13:24:12 IST`.
4. **Why did the containers show `FinishedAt=15:22:03.8586 IST` (`ExitCode=255`)?**  
   Docker Desktop remained offline after Windows resumed at `15:03:29 IST`. When `Docker Desktop.exe` launched `com.docker.backend.exe` at `15:21:54.186 IST`, `containerd` reconciled the four previously running containers whose WSL2 shims had died at `13:24:12 IST`, recording `ExitCode=255` simultaneously at `15:22:03.8586 IST`. Because `docker/stage9-testbed/docker-compose.yml` has no `restart: unless-stopped` policy, `RestartCount=0` and they stayed exited.

---

## 3. Hypotheses & Missing Evidence

- **Most Likely Cause (Supported by Evidence):** The `13:24:11 IST` `Explorer.EXE` power-off event (`Event 1074`) terminated `com.docker.backend.exe` (`0x40010004` at `13:24:12 IST`) and shut down the WSL2 backend; Docker Desktop was not running again until `15:21:54 IST`, at which point `containerd` marked all 4 containers `Exited (255)`.
- **Missing Evidence:** Whether the `13:24:11 IST` `Explorer.EXE` `power off` (`Reason Code: 0x0`) was triggered by an accidental power-button press, low-battery/power-management action while on battery (`PowerStateAc=false`), or a user/shell action cannot be determined from `Event 1074` alone (`Comment` is empty).

---

## 4. Recommended Corrective Action

1. **Plug into AC power** before starting the ~41-minute Stage 9C pilot (logs show `PowerStateAc=false` during the interruption).
2. **Recover the Stage 9 testbed** (safe to recover; all volumes and images are intact):
   ```powershell
   docker compose -f docker/stage9-testbed/docker-compose.yml up -d
   ```
3. **Re-verify** all 4 containers are healthy, `/work` returns `HTTP 200`, and Prometheus targets are `up` before authorizing Stage 9C execution.
