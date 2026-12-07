# ComputeShare

ComputeShare is a backend-first LAN computing project. The initial goal is to split
independent inference inputs across local workers using a temporary job coordinator.
The current implementation includes the development environment and node lifecycle.

## Run locally on Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m app.main
```

With the server running, open [the health endpoint](http://127.0.0.1:8000/api/v1/health).
The response reports the configured node name and readiness. Uvicorn emits JSON
lifecycle events to the console. Environment variables take precedence over `.env`.

| Endpoint | Response |
| --- | --- |
| `GET /api/v1/health` | Readiness and configured node name |
| `GET /api/v1/node/info` | Persistent node UUID and configured name |
| `GET /api/v1/node/status` | Node UUID, status, startup timestamp, and uptime |
| `GET /api/v1/version` | Application and protocol versions |

The node UUID lives in SQLite under `COMPUTESHARE_DATA_DIR`. Give each instance a
separate directory and port. API errors use an `error.message` response.

## Test the backend

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The suite checks configuration and starts three actual Uvicorn processes to verify
independent HTTP responses and startup logs. The Docker tests run on demand.

Phase 0 verification on Windows with Python 3.11.16 passed six tests, including
both process-level tests. Dependency installation and `pip check` passed. Three
Compose checks are pending because Docker is unavailable on this host.

Phase 1 verification on Windows with Python 3.11.16 passed seven tests. The
process tests exercised all four endpoints, independent identities, persistence
across restart, port conflicts, invalid configuration, and graceful shutdown.

```powershell
docker compose up --build --wait
try {
    $env:COMPUTESHARE_TEST_COMPOSE = '1'
    .\.venv\Scripts\python.exe -m pytest tests/e2e/test_compose.py -v
} finally {
    Remove-Item Env:COMPUTESHARE_TEST_COMPOSE
    docker compose down
}
```

## Phase acceptance gates

Every feature needs a test through its normal application entry point, coverage of
relevant failure cases, and a passing regression suite before advancing. Record the
environment and results before marking a phase complete.

| Phase | Backend deliverable | End-to-end acceptance gate |
| --- | --- | --- |
| 0 | Development environment | Install pinned dependencies and exercise three processes and three Compose containers. |
| 1 | Node foundation | Verify independent persistent identities, status and version endpoints, port conflicts, and shutdown. |
| 2 | Peer discovery | Discover two physical LAN computers and verify rejoin, manual connect, and protocol rejection. |
| 3 | Peer communication | Exchange authenticated messages and verify deduplication, timeout, and reconnection. |
| 4 | Resource monitoring | Observe utilization and stale reports across CPU-only and GPU-equipped peers. |
| 5 | Local execution | Submit predefined tasks over HTTP and verify results, cancellation, timeouts, and limits. |
| 6 | Distributed execution | Run parallel, isolated jobs across physical nodes and exercise unavailable workers and cancellation. |
| 7 | Result integrity | Compare with a local reference and verify ordering and rejection of corrupt, duplicate, or stale results. |
| 8 | Image inference | Compare local and distributed ONNX predictions within tolerance and verify offline model reuse. |
| 9 | Hardware-aware scheduling | Verify compatibility and memory constraints and compare with equal allocation and round-robin. |
| 10 | Failure recovery | Interrupt workers and restart the coordinator during a job, then verify complete and unique results. |
| 11 | Predictive scheduling | Evaluate on held-out workloads and exercise deterministic fallback. |
| 12 | Adaptive resource management | Apply foreground load and verify throttling, pause, and resumption. |
| 13 | Security hardening | Verify TLS and reject unapproved devices, expired tokens, replay, oversized inputs, and unsupported workloads. |
| 14 | System evaluation | Record real LAN results for correctness, throughput, recovery time, utilization, and scalability. |

Phase 15, desktop UI and packaging, follows backend acceptance.
