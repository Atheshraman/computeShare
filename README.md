# ComputeShare

ComputeShare shares computing work across devices on a local network. It includes
a Python backend and a desktop frontend for managing a local coordinator. You
can run it on one computer or connect approved peers to share the work. For a
distributed job, the node receiving the request acts as the
coordinator. It assigns independent tasks to workers and returns their verified
results in the original input order. For image classification, each worker runs
its own copy of ResNet-18 on the images it receives.

## What it does

- Runs arithmetic, SHA-256 checksums, matrix multiplication, and summary
  statistics. It also classifies images offline once the verified model is cached.
- Discovers peers using mDNS and supports manual registration by IPv4 address.
  TLS and per-device pairing protect peer communication.
- Offers round-robin, equal, hardware-aware, and predictive scheduling. Workers
  report CPU, RAM, and available GPU telemetry and can pause or limit new work.
- Reassigns unfinished tasks when a worker goes offline and preserves accepted
  results so a restarted coordinator can resume an interrupted job.

## Technology stack

| Area | Technologies |
| --- | --- |
| Backend and schemas | Python 3.11, FastAPI, Uvicorn, Pydantic |
| Desktop frontend | Tkinter, ttk, and HTTPX |
| Discovery and communication | Zeroconf/mDNS, HTTPX, WebSockets, TLS, HMAC-SHA256 |
| Local state and execution | SQLite, asyncio, separate Python worker processes |
| Resource monitoring | psutil and NVIDIA NVML |
| Image classification | ONNX Runtime, ResNet-18, NumPy, and Pillow, with CPU, DirectML, and CUDA runtime options |
| Predictive scheduling | scikit-learn linear regression and random forest |
| Testing and development | pytest, Docker Compose, and GitHub Actions |

## Pick a starting point

| Goal | Where to start |
| --- | --- |
| Start one backend and run a task | [Run locally on Windows](#run-locally-on-windows), then [run a local task](#run-a-local-task) |
| Manage a coordinator through a desktop window | [Open the desktop frontend](#open-the-desktop-frontend) |
| Connect two or more devices | [Discover LAN peers](#discover-lan-peers), [set up TLS and approve devices](#set-up-tls-and-approve-devices), then [run a distributed job](#run-a-distributed-job) |
| Try offline AI inference | [Classify images with ResNet-18](#classify-images-with-resnet-18) |
| Run tests or review measured performance | [Test the backend](#test-the-backend) or see the [Phase 14 evaluation](docs/phase14-evaluation.md) |

## Run locally on Windows

Install Python 3.11, then open PowerShell in the repository root. Create a
virtual environment and install the dependencies. Copy the example configuration
when setting up the backend for the first time.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m app.main
```

With the server running, open [the health endpoint](http://127.0.0.1:8000/api/v1/health).
The response reports the configured node name and readiness. Uvicorn emits JSON
lifecycle events to the console. Environment variables take precedence over `.env`.
Keep that terminal running while you submit a task from a second PowerShell
window. The [local task example](#run-a-local-task) multiplies 6 by 7 and shows
how to retrieve the result. Press Ctrl+C in the server terminal to stop the backend.

| Endpoint | Response |
| --- | --- |
| `GET /api/v1/health` | Readiness and configured node name |
| `GET /api/v1/node/info` | Persistent node UUID and configured name |
| `GET /api/v1/node/status` | Node UUID, status, startup timestamp, and uptime |
| `GET /api/v1/version` | Application and protocol versions |

The node UUID lives in SQLite under `COMPUTESHARE_DATA_DIR`. Give each instance a
separate directory and port. API errors use an `error.message` response.

## Open the desktop frontend

Start the backend using the Windows instructions above. In a second PowerShell
window at the repository root, run:

```powershell
.\.venv\Scripts\python.exe -m app.desktop
```

The desktop app connects to the coordinator on the same computer at
`127.0.0.1:8000`. Use **Settings** or the `--port` option to select a different
local port. For an HTTPS coordinator, provide its trusted CA PEM with
`--ca-file certs/ca.pem` or select it in **Settings**. The coordinator's
certificate must cover `127.0.0.1`.

| Screen | What you can do |
| --- | --- |
| Overview | See coordinator health, CPU and memory utilization, GPU status, and peer telemetry |
| Devices | See discovered peers, connect to a peer by IPv4 address, and send a peer ping |
| Jobs | Submit job JSON, inspect progress and task details, cancel jobs, and export completed results |
| Models | Inspect inference model cache status and train the predictive scheduler |
| Benchmarks | Compare round-robin and hardware-aware scheduling against a single-node baseline and export the report |
| Settings | Connect to the local API, pause or resume the local worker, and change its concurrency limit |

For a first run, open **Jobs → Submit JSON** and select
[`docs/desktop-demo-job.json`](docs/desktop-demo-job.json). Select its row and
use **Progress** to check completion, then **Export result** to save the output.
The same file works in **Benchmarks → Run benchmark**. Set up TLS and device
pairing using the instructions below before trying authenticated peer operations.

## Run a custom ONNX model

Use a trusted, self-contained `.onnx` file up to 64 MiB with one float32 input
tensor and one float32 output tensor. CPU is the default. For GPU execution,
install the appropriate [ONNX Runtime build](#classify-images-with-resnet-18)
in a separate environment and set `COMPUTESHARE_INFERENCE_DEVICE` to `dml` or
`cuda` before starting the backend. The GPU worker advertises the model after
the requested provider loads it successfully. GPU execution requires the
provider to support the model without CPU fallback.
Each worker process keeps its most recently used ONNX session loaded for later
tasks. The first task includes model loading. Repeat the same benchmark to see
how a warm run compares, and keep the backend running between runs.
Install the same file on each participating laptop from the project folder.
Use the same environment settings as that laptop's backend so the command
writes to its model cache.

```powershell
.\.venv\Scripts\python.exe -m app.inference.custom C:\path\to\model.onnx
```

Copy the printed SHA-256 into each task in your job JSON. Each task supplies one
tensor as a shape and a flat, row-major list of values. Replace the sample
shape and values below with ones that match your model.

```json
{
  "mode": "cluster",
  "include_local": true,
  "tasks": [
    {
      "kind": "onnx_inference",
      "model_sha256": "<64-character SHA-256>",
      "input_shape": [1, 2],
      "values": [0.25, 0.75]
    }
  ]
}
```

Refresh **Models** to see the model hash, worker, execution device and verification
status. ComputeShare schedules custom tasks on workers with current telemetry
that confirms the requested hash. Update and restart all participating backends
to enable this check.

Use **Jobs → Submit ONNX batch** to pick a verified model and choose **This laptop**,
**Cluster**, or **Peers only**. Then select a JSON file containing an array of
1–256 input tensors. Each tensor needs its shape and flattened row-major values.
For a model that accepts shape `[1, 2]`, a two-task input file looks like this:

```json
[
  {"shape": [1, 2], "values": [0.25, 0.75]},
  {"shape": [1, 2], "values": [1.0, 2.0]}
]
```

Use **Jobs → Submit JSON** if you already have a complete job file.
Results contain the output shape and flattened values. To measure throughput,
include multiple independent tasks, keep both approved workers available, and
open **Benchmarks → Run benchmark** with the same job file. The report compares
local-only and cluster runs, checks output agreement, and lists task assignments
and tasks per second. Use the assignment counts to confirm that both laptops
participated in the cluster run.
Export the report to see execution provider counts per run. For a CPU baseline
and a GPU comparison, keep the coordinator on CPU, configure the peer for GPU,
and submit separate local-only and peer-only jobs with identical inputs. The
peer-only result identifies the GPU provider and worker for each task.

## Run training experiments

Open **Training** and enter comma-separated learning rates and the epoch count.
Choose where to run the experiments and select
[`docs/training-demo-dataset.json`](docs/training-demo-dataset.json) or your own
dataset. The built-in binary logistic regression template accepts JSON
`train` and `validation` arrays. Each row has a numeric `features` array and
an integer `label` of 0 or 1. Each split must contain both classes, with up to
256 rows per split and 16 features per row. Use separate examples for training
and validation. Workers receive the dataset with each experiment.

Each submitted learning rate runs as an independent CPU task. Update and
restart participating backends before submitting a training job. In **Training**,
click **Refresh** to see worker assignments, validation loss, and accuracy.
The app ranks runs by lowest validation loss, then highest validation accuracy.
You can reopen a completed experiment by its job ID.

To enable **Export best ONNX**, install the export dependency on the computer
running the desktop app:

```powershell
.\.venv\Scripts\python.exe -m pip install onnx==1.23.2
```

Export the selected experiment's best result, then install the exported file on
each inference worker using the [custom model commands](#run-a-custom-onnx-model).
Refresh **Models** to verify the hash. For inference, use shape
`[row_count, feature_count]` with the original feature values. The output shape
is `[row_count, 1]` with a probability for class 1 per row.

## Discover LAN peers

On each participating computer, set `COMPUTESHARE_HOST` and
`COMPUTESHARE_ADVERTISE_IP` to that computer's private IPv4 address and start the
backend. For manual registry changes on that same computer, also make the backend
reachable on loopback by setting `COMPUTESHARE_HOST=0.0.0.0`. Set
`COMPUTESHARE_ADVERTISE_IP` only when you want the backend to browse and advertise
through mDNS. The peer registry reports advertised peers as `discovered` and
marks them `offline` after Zeroconf removes the advertisement.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1/peers` | List known peers and their discovery status |
| `GET /api/v1/peers/{node_id}` | Read one peer by UUID |
| `POST /api/v1/peers/connect` | Register a private IPv4 peer after checking its protocol |
| `DELETE /api/v1/peers/{node_id}` | Remove a registry entry |

Send registry changes over loopback from the computer running that backend.
The connect request accepts JSON such as `{"host":"192.168.1.20","port":8000}`.
Manual connection verifies that the node responds at registration time.

To exercise real multicast across three local processes, set
`COMPUTESHARE_TEST_MDNS_IP` to the local IPv4 address of a multicast-capable
interface and run `python -m pytest tests/e2e/test_discovery.py -v`.
Phase 2 also requires a separate check on two physical computers on the same LAN.
Compare the UUID each computer reports under `/api/v1/node/info` with the entry
on the other computer under `/api/v1/peers`. Stop one backend and wait for its
peer entry to become `offline`. Restart it with the same data directory and
verify that the original UUID returns to `discovered`.

## Send authenticated peer messages

Configure TLS and approve the peer on both nodes using the setup below. Each
node probes its approved discovered or manually registered peers. The default
heartbeat interval is 5 seconds and the default timeout is 2 seconds per attempt.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1/network/peers` | Read heartbeat states for known peers |
| `POST /api/v1/network/peers/{node_id}/ping` | Send a ping and return the peer's acknowledgement |
| `POST /api/v1/network/messages` | Receive a signed peer message and return a signed acknowledgement |
| `WS /api/v1/network/events` | Stream incoming ping events and changes in heartbeat state |

Open the ping endpoint and event stream from loopback on the node running the
backend. The event stream emits `ready` on connection. Use the peer-state endpoint
to fetch a snapshot before following live state changes.

Messages and acknowledgements use HMAC-SHA256 with a separate credential for
each pair. Requests bind the sender, receiver, UUID, timestamp, and operation
to the signature. TLS mode records accepted UUIDs in SQLite and rejects replays
after a restart as well as during normal operation.
Two consecutive failed heartbeat cycles move a known peer through
`UNREACHABLE` to `OFFLINE`. A successful heartbeat returns it to `AVAILABLE`.

### Set up TLS and approve devices

1. Issue a TLS server certificate for each node from a trusted CA. Include the
   node's advertised IPv4 address and loopback address as IP subject alternative
   names. Configure `COMPUTESHARE_TLS_CERT_FILE`, `COMPUTESHARE_TLS_KEY_FILE`, and
   `COMPUTESHARE_TLS_CA_FILE` with the PEM paths. Start the nodes and use HTTPS
   with the CA trusted by your client.
2. Read each node's UUID from `GET /api/v1/node/info`. Generate a distinct random
   URL-safe token for each pair, for example with Python's
   `secrets.token_urlsafe(32)`. Share it with the two operators through a trusted
   channel.
3. From loopback on each node, call `PUT /api/v1/security/peers/{peer_id}` with
   the other node's UUID and JSON fields `token` and optional `ttl_seconds`.
   Use the same pair token on both nodes. Approvals expire after one day by
   default. Discover the peer or register its address with `POST /api/v1/peers/connect`.
4. Read approval status at `GET /api/v1/security/peers`. Revoke a credential with
   `DELETE /api/v1/security/peers/{peer_id}`. Loopback operators can inspect
   approval, revocation, replay, and request rejection events at
   `GET /api/v1/security/audit`.

TLS mode verifies peer certificates against the configured CA, checks pair
credentials on each request, and rate-limits source addresses with
`COMPUTESHARE_SECURITY_REQUESTS_PER_MINUTE`. The HTTPS setup supplies server
authentication. Pair credentials supply device authentication. Protect the
node data directory and private keys with the operating system's access controls.
Task execution uses a separate Python process and temporary working directory
under the backend account.

The backend starts in local mode by default. Existing shared-secret test
clusters require the explicit `COMPUTESHARE_ALLOW_LEGACY_PEER_SECRET=true`
development setting. For benchmarks against HTTPS, pass `--ca-file` with the
same CA PEM.

## Inspect hardware resources

Run these endpoints from the node's loopback interface. Approved peers
exchange resource readings in signed heartbeat acknowledgements.

| Endpoint | Response |
| --- | --- |
| `GET /api/v1/resources` | CPU, RAM, GPU inventory, sample time, and active task count |
| `GET /api/v1/resources/cpu` | CPU model, logical and physical core counts, and utilization |
| `GET /api/v1/resources/memory` | Total and available RAM in bytes, plus utilization |
| `GET /api/v1/resources/gpu` | NVIDIA GPU names, VRAM in bytes, and utilization when supported |
| `GET /api/v1/cluster/resources` | Local and peer readings, freshness, and peer heartbeat round-trip time |

The backend samples resources every second by default. Change the interval with
`COMPUTESHARE_RESOURCE_INTERVAL`. The cluster view marks readings stale when
heartbeat communication fails or the reading exceeds `COMPUTESHARE_RESOURCE_MAX_AGE`
(20 seconds by default). An entry with no received sample has `unavailable`
freshness. GPU status reports `unavailable` when NVML or a usable NVIDIA device
is unavailable, and `disabled` when `COMPUTESHARE_GPU_MONITORING=false`.
The active task count shows how many local worker slots are running. The resource
snapshot also reports worker availability, limits, and memory reservations. Peers
receive the same availability in signed heartbeats.

On an NVIDIA host with `nvidia-smi` on PATH, set `COMPUTESHARE_TEST_REAL_GPU=1`
to make the resource test compare the backend's GPU name and VRAM with the driver.

## Run a local task

The task API accepts requests from the backend's loopback interface. A
submission returns HTTP 202 and a task UUID. Tasks execute in separate Python
worker processes and move from `queued` to `running`, then to `completed`,
`failed`, `timed_out`, or `cancelled`.

```powershell
$base = 'http://127.0.0.1:8000/api/v1/tasks'
$body = @{ kind = 'math'; operation = 'multiply'; left = 6; right = 7 } | ConvertTo-Json
$task = Invoke-RestMethod -Uri $base -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod -Uri "$base/$($task.task_id)"
# After the task is completed:
Invoke-RestMethod -Uri "$base/$($task.task_id)/result"
```

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v1/tasks` | Submit a predefined task |
| `GET /api/v1/tasks?limit=100&offset=0` | List tasks, newest submissions first |
| `GET /api/v1/tasks/{task_id}` | Read task status and failure code |
| `GET /api/v1/tasks/{task_id}/result` | Read the completed result |
| `POST /api/v1/tasks/{task_id}/cancel` | Cancel queued or running work |

| Task kind | Input |
| --- | --- |
| `math` | `operation` of `add`, `subtract`, `multiply`, or `divide`, and finite `left` and `right` operands |
| `checksum` | `data_base64` containing up to 256 KiB of decoded file content |
| `matrix_multiply` | Compatible rectangular `left` and `right` matrices with up to 192 rows and columns each |
| `statistics` | `values` containing 1 to 8,192 finite numbers |
| `image_classification` | `images_base64` with 1 to 16 PNG or JPEG images and an optional `top_k` of 1 to 10 |

The default limits are 2 concurrent workers, 16 total queued or running tasks,
15 seconds per execution, and 32 retained terminal tasks. Configure these with
`COMPUTESHARE_TASK_CONCURRENCY`, `COMPUTESHARE_TASK_CAPACITY`,
`COMPUTESHARE_TASK_TIMEOUT`, and `COMPUTESHARE_TASK_HISTORY`. A request may set a
shorter `timeout_seconds`. Execution time includes worker startup. The API
returns HTTP 429 when the queue is full. Task records and results are held in
memory for the backend process lifetime.

## Run a distributed job

Start the participating backends with reciprocal approvals and confirm the
coordinator sees peers as `AVAILABLE` under `GET /api/v1/network/peers`.
Submit the job to a coordinator's loopback interface. Each entry in `tasks` is
an independent Phase 5 operation. The coordinator assigns the entries in input
order with round-robin scheduling by default. Different workers execute their
assigned tasks concurrently.

```powershell
$jobs = 'http://127.0.0.1:8000/api/v1/jobs'
$body = @{ tasks = @(1..12 | ForEach-Object {
    @{ kind = 'math'; operation = 'multiply'; left = $_; right = 2 }
}) } | ConvertTo-Json -Depth 5
$job = Invoke-RestMethod -Uri $jobs -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod -Uri "$jobs/$($job.id)/progress"
```

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v1/jobs` | Submit 1–256 tasks and return a job ID |
| `GET /api/v1/jobs` | List persisted jobs |
| `GET /api/v1/jobs/{job_id}` | Read ordered task assignments and statuses |
| `GET /api/v1/jobs/{job_id}/progress` | Count queued, running, completed, failed, and cancelled tasks |
| `GET /api/v1/jobs/{job_id}/tasks/{task_id}/result` | Fetch one accepted worker result |
| `GET /api/v1/jobs/{job_id}/tasks/{task_id}/attempts` | Read attempt IDs, leases, worker IDs, and failure reasons |
| `GET /api/v1/jobs/{job_id}/result` | Download the complete result set in input order |
| `POST /api/v1/jobs/{job_id}/cancel` | Cancel a job and request cancellation of running assignments |

Use `"mode": "local"` for a single-node job, or use `"include_local": false`
to dispatch to peers only. The API returns HTTP 503 when no requested worker is
available. Up to eight jobs may be active per coordinator. Each backend uses its
own data directory and persists jobs, assignments, and worker task results in
`jobs.sqlite3`.

The coordinator sends signed requests to `POST /api/v1/worker/tasks`, polls
`GET /api/v1/worker/tasks/{task_id}`, and uses
`POST /api/v1/worker/tasks/{task_id}/cancel` to stop worker tasks. Polling replies
carry the results. Use the same build on every node so the signed requests and
responses include the required attempt and lease fields. Retryable worker
failures trigger reassignment. Permanent errors are recorded on the task.

Set `COMPUTESHARE_TEST_100_TASKS=1` when running
`python -m pytest tests/e2e/test_jobs.py -v` to exercise 100-task jobs in
both single-node and three-node modes.

### Result verification

Each submitted task has a job UUID, task UUID, attempt UUID, and SHA-256 of its
validated task JSON. A completed worker reply includes the matching attempt
and SHA-256 of its UTF-8 result JSON. The coordinator checks both digests and the
output schema before accepting the result. An exact duplicate counts once.
The job completes only when every expected position has an accepted result.

The complete result endpoint streams a JSON document whose `results` array
includes the task, attempt, and worker IDs, input and output digests, and the
result itself. The array follows the original task order even when workers
finish out of order. The endpoint returns HTTP 409 for an incomplete or
corrupted result set. Existing Phase 6 results remain readable and have
`"integrity": "legacy"` in the aggregate response. New checked sets have
`"integrity": "verified"`. The digests check data integrity. The reference
workload tests check computation accuracy against independently calculated
expected outputs.

## Classify images with ResNet-18

Prepare the model cache once on each inference node. The installer downloads
the pinned ONNX Model Zoo ResNet-18 and ImageNet labels, verifies both SHA-256
digests, and moves verified files into the cache. A cache from another trusted
node can be copied to an offline node. Inference reads the verified local cache
and has no download step.

```powershell
.\.venv\Scripts\python.exe -m app.inference.registry
```

The default cache is the `models` subdirectory of `COMPUTESHARE_DATA_DIR`.
Pass `--directory` to the installer and set `COMPUTESHARE_MODEL_DIR` on the
backend to use a different cache. From loopback, `GET /api/v1/models` reports
cache integrity, the pinned model version, and the requested device.

```powershell
$image = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Resolve-Path 'sample.jpg').Path))
$body = @{
    kind = 'image_classification'
    model_id = 'resnet18'
    model_version = 'v1-7'
    images_base64 = @($image)
    top_k = 3
} | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/v1/tasks' -Method Post -ContentType 'application/json' -Body $body
```

Submit the same task objects inside a distributed job's `tasks` array. Inputs
are single-frame JPEG or PNG files up to 256 KiB decoded and 4,194,304 pixels
each, with an aspect ratio up to 32:1. Use smaller batches when necessary to
stay within the 1 MiB task body and 4 MiB job body limits. Outputs include the
model and label digests, execution provider, input image digests, ImageNet
class IDs, labels, and top-class probabilities, in input order.

CPU is the default device. For GPU inference, install one ONNX Runtime
distribution in a fresh environment and set the corresponding backend device.

| Setting | Install | Runtime requirement |
| --- | --- | --- |
| `COMPUTESHARE_INFERENCE_DEVICE=dml` | `pip install -r requirements-directml.txt` | Windows with a DirectX 12 GPU |
| `COMPUTESHARE_INFERENCE_DEVICE=cuda` | `pip install -r requirements-cuda.txt` | NVIDIA GPU and compatible CUDA 12 and cuDNN 9 libraries |

If the requested provider cannot initialize, the task reports
`inference_device_unavailable`. For CPU inference tests, set
`COMPUTESHARE_TEST_MODEL_DIR` to the verified cache and run
`python -m pytest tests/e2e/test_inference.py -v`. Set
`COMPUTESHARE_TEST_CLASSIFICATION_1000=1` for the 100-input local and 1,000-input
distributed tests. Set `COMPUTESHARE_TEST_GPU_DEVICE` to exercise a GPU runtime.
To also check a known photograph, set `COMPUTESHARE_TEST_SAMPLE_IMAGE` to a
local copy of the [PyTorch Hub Samoyed sample](https://github.com/pytorch/hub/blob/master/images/dog.jpg).

Model and runtime references are available from the [ResNet-18 model card](https://huggingface.co/onnxmodelzoo/resnet18-v1-7),
[ONNX Runtime DirectML documentation](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html),
and [ONNX Runtime CUDA documentation](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

## Choose and benchmark a scheduler

Set `scheduler` in the job request. All three policies preserve the input order
in the aggregate output.

| Policy | Allocation |
| --- | --- |
| `round_robin` | Cycle through eligible targets in a fixed order. This remains the default. |
| `equal` | Give each target an equal-sized contiguous block, with at most one extra task per target. |
| `hardware_aware` | Choose the compatible worker with the earliest estimated finish after accounting for queued work. |
| `predictive` | Use a trained estimate of worker execution time for compatible candidates, then account for transfer and queued work. |

The hardware-aware policy uses current signed telemetry. It filters out stale
readings, workers below the task's estimated RAM requirement, and image workers
without the exact verified model and an initialized execution provider. When
GPU memory measurements are available, it also screens image tasks against a
VRAM estimate. CUDA requires measurable VRAM. DirectML can use a host RAM
estimate when GPU telemetry is unavailable. These are scheduling estimates.
Each coordinator checks compatibility again before dispatching an assignment.

For a worker and workload with no timing history, the scheduler estimates cost
from the workload, utilization, CPU cores, inference device, and peer latency.
Once timings are available, it uses up to eight recent successful samples for
that worker and workload shape. Samples include dispatch, worker startup, and
result polling. Job details expose `estimated_seconds` and `elapsed_seconds`
per task. A job returns HTTP 503 if any task has no compatible worker at
submission time.

Save a job request as `job.json` and run the comparison against the coordinator
on the same computer. The command reports wall-clock time, worker assignments,
and median time per policy. It verifies that the result sets agree, with a
numerical tolerance for image probabilities.

```powershell
.\.venv\Scripts\python.exe -m app.distributed.benchmark job.json --port 8000 --rounds 3
```

A Windows benchmark ran 80 ResNet-18 inputs from repeated fixtures in ten batches using one CPU
backend and one DirectML backend on the same computer. The table reports
median end-to-end time over two runs per policy. The result sets matched
within tolerance. The hardware-aware policy assigned four batches to the
DirectML worker in each run.

| Policy | Median completion time |
| --- | ---: |
| `round_robin` | 11.57 s |
| `equal` | 11.56 s |
| `hardware_aware` | 9.57 s |

The physical multi-computer LAN benchmark remains open.

### Run the Phase 14 comparison

Use an approved TLS cluster and a job request with `"mode": "cluster"`.
Train the predictive scheduler before including it in the comparison.

```powershell
.\.venv\Scripts\python.exe -m app.distributed.benchmark job.json --port 8000 --ca-file certs/ca.pem --rounds 3 --single-node-baseline --system-metrics --policies round_robin hardware_aware predictive
```

The command runs the same inputs on the coordinator alone and under each
distributed policy, verifies output agreement, and reports speedup and
throughput. The optional resource samples include CPU, RAM, GPU, and peer
heartbeat round-trip time. Estimated remote payload bytes cover the accepted
remote tasks' JSON inputs and results. TLS framing, retries, and control
traffic are outside that estimate.

The recorded Windows measurements and remaining environment checks are in the
[Phase 14 evaluation report](docs/phase14-evaluation.md).

### Train and compare the predictive scheduler

Run calibration jobs on the workers and workloads you intend to schedule. The
coordinator stores each accepted task's actual worker execution time, including
worker startup and computation. End-to-end task time also includes queue wait,
transfer, and coordinator polling.

Training needs at least 20 samples from at least five completed jobs. On the
coordinator, post to `/api/v1/scheduler/train` to train linear regression and
random forest models with [scikit-learn](https://pypi.org/project/scikit-learn/1.8.0/).
Training reserves the newest complete job groups for
validation and selects the model with the lowest held-out mean absolute error.
The split needs at least eight training samples and two validation samples.
The selected model is then refitted on all available samples for scheduling.
Both MAE and RMSE are reported in seconds. Read the report at
`GET /api/v1/scheduler/model`.

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/v1/scheduler/train' -Method Post
.\.venv\Scripts\python.exe -m app.distributed.benchmark job.json --port 8000 --policies hardware_aware predictive
```

Predictive scheduling uses CPU and GPU type and utilization, CPU cores,
available RAM and VRAM, heartbeat latency, input size, batch size, workload
type, active tasks, and historical execution time. Historical values come from
jobs completed before the task's job was submitted. The scheduler keeps the
hardware compatibility checks, adds transfer cost and pending work to its
prediction, and records each task's `estimate_source`, `execution_seconds`, and
`elapsed_seconds`. Transfer estimates use
the payload size, peer round-trip time, and a 10 MiB/s throughput assumption.

An untrained coordinator, unknown worker/workload combination, or invalid
prediction uses the hardware-aware estimate. The training samples survive a
restart in SQLite. Train again to rebuild the in-memory predictor. The
benchmark checks output agreement and reports how many tasks used the model
or fell back to hardware-aware estimates.

In a Windows experiment with two worker processes on one computer, CPU and
DirectML workers completed six ResNet-18 calibration jobs with four batches
each. The newest job provided four held-out samples.

| Model | Held-out MAE | Held-out RMSE |
| --- | ---: | ---: |
| Linear regression | 0.144 s | 0.212 s |
| Random forest | 0.172 s | 0.194 s |

The comparison used 32 image inputs from repeated fixtures in eight batches,
with two runs per policy. Outputs matched within tolerance.

| Policy | Median completion time |
| --- | ---: |
| `hardware_aware` | 8.95 s |
| `predictive` | 7.71 s |

## Recover interrupted jobs

Each dispatch has a finite lease and a unique attempt ID. The coordinator and
worker enforce the lease, and the coordinator accepts results only for the
current attempt. A retry keeps the logical task ID and uses a new attempt ID.
Worker loss, an unreachable endpoint, a full worker queue, and execution or
lease timeout can be retried. Invalid inputs and integrity failures end the
affected task immediately. A retry prefers another compatible worker when one
is available.

| Setting | Default | Effect |
| --- | ---: | --- |
| `COMPUTESHARE_TASK_RETRIES` | 2 | Number of retries after the initial attempt |
| `COMPUTESHARE_TASK_LEASE_SECONDS` | 180 | Maximum time from dispatch to accepting a result |
| `COMPUTESHARE_RETRY_BACKOFF_SECONDS` | 0.25 | Initial delay, doubled on consecutive retries up to five seconds |
| `COMPUTESHARE_WORKER_WAIT_SECONDS` | 3 | How long a pending task looks for a compatible available worker before failing |

Restart the same coordinator with the same data directory and TLS configuration to
resume an interrupted job. It restores known worker endpoints, confirms them
through signed heartbeats, and resumes unfinished tasks within the remaining
retry budget. Previously accepted outputs remain available. A disconnected
worker can still finish its old attempt, and its result is rejected when that
attempt has expired or been replaced. Keep participating devices' clocks
synchronized for lease and request expiry. Older completed jobs remain
readable. Automatic takeover by a different coordinator is outside this phase.

## Control resource sharing

Run the worker-control endpoints from the worker computer's loopback interface.
Pause stops new work from starting and allows active tasks to finish. Local
submissions may wait in the bounded queue. Peers route new work to available
workers, and workers reject new peer submissions while paused or under pressure.
Resume clears the operator pause. Automatic throttling stays active until
resources recover.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1/worker/availability` | Read worker state, reasons, limits, and reservations |
| `POST /api/v1/worker/pause` | Stop starting new work |
| `POST /api/v1/worker/resume` | Resume admitting work as resources allow |
| `PATCH /api/v1/worker/limits` | Change one or more running worker limits |

```powershell
$worker = 'http://127.0.0.1:8000/api/v1/worker'
Invoke-RestMethod -Uri "$worker/limits" -Method Patch -ContentType 'application/json' -Body (
    @{ cpu_limit_percent = 75; concurrency = 1; min_free_ram_mib = 512; ram_budget_mib = 1024 } |
    ConvertTo-Json
)
```

| Live field | Startup environment setting | Default |
| --- | --- | --- |
| `concurrency` | `COMPUTESHARE_TASK_CONCURRENCY` | 2 |
| `cpu_limit_percent` | `COMPUTESHARE_WORKER_CPU_LIMIT_PERCENT` | 100, which disables the CPU threshold |
| `min_free_ram_mib` | `COMPUTESHARE_WORKER_MIN_FREE_RAM_MIB` | 128 |
| `ram_budget_mib` | `COMPUTESHARE_WORKER_RAM_BUDGET_MIB` | Unset |
| `min_free_vram_mib` | `COMPUTESHARE_WORKER_MIN_FREE_VRAM_MIB` | 0 |
| `vram_budget_mib` | `COMPUTESHARE_WORKER_VRAM_BUDGET_MIB` | Unset |

CPU throttling uses whole-system utilization and resumes below a lower threshold
to reduce repeated switching. RAM and VRAM budgets cap estimated reservations for
concurrent tasks. They use measured free memory to preserve headroom and operate
at task admission. Set a positive VRAM headroom requirement only when the worker
provides GPU memory telemetry. A task larger than its worker budget is rejected.
When limits are lowered while work is running, active tasks can drain and new
tasks use the new limits. Live changes and manual pause reset on restart.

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

Phase 2 regression with Wi-Fi multicast enabled passed nine tests on the same
Windows host. Three Compose checks and the two-computer LAN check remain pending.

Phase 3 regression with Wi-Fi multicast enabled passed 12 tests on Windows with
Python 3.11.16. The process tests covered bidirectional messaging, WebSocket
delivery, invalid signatures and payloads, duplicate delivery, response timeout
and retry, and heartbeat recovery after a peer restart. Three Compose checks
were skipped. The cross-device LAN check remains deferred.

Phase 4 regression passed 15 tests on the same Windows host with Wi-Fi multicast
enabled. The GPU test matched the RTX 3050 and its 6 GiB of VRAM against
`nvidia-smi`. Resource tests also covered CPU load, unavailable NVML, zero
available RAM, and stale peer readings followed by recovery. Three Compose checks
were skipped. Cross-device LAN validation remains deferred.

Phase 5 regression passed 19 tests on Windows with Wi-Fi multicast and the
live GPU comparison enabled. The local task API tests verified all four
workload results, overlapping worker execution, queue and input limits,
worker failures, timeouts, cancellation, and retained-history limits.
Three Compose checks were skipped.

Phase 6 regression passed 22 tests on Windows with Wi-Fi multicast, the live
GPU comparison, and 100-task jobs enabled. The single-node and three-node jobs
returned all expected results. Additional checks covered simultaneous jobs,
restart persistence, no available workers, worker rejection, and cancellation
on both local and remote workers. Three Compose checks were skipped.
Cross-device LAN validation remains deferred.

Phase 7 regression passed 26 tests on Windows with Wi-Fi multicast, the live GPU
comparison, and 100-task jobs enabled. Both single-node and three-node results
matched the reference values in input order. Integrity tests verified duplicate
handling, rejection of incorrect task and attempt IDs and bad checksums, incomplete
result handling, read-time corruption detection, and Phase 6 data migration.
Three Compose checks were skipped. Cross-device LAN validation remains deferred.

Phase 8 regression passed 29 tests on Windows. The CPU suite verified one real
photo, 100 local inputs and 1,000 distributed inputs drawn from eight repeated
test fixtures, and rejection of missing, corrupt, unsupported, and invalid
inputs. A separate DirectML test passed with a mixed CPU/GPU job and checked
probabilities within tolerance. The CPU suite skipped three Compose checks and
the GPU-specific test. CUDA and cross-device LAN validation remain pending.

Phase 9 regression passed 32 tests on Windows. Tests verified all three policy
layouts, compatibility and memory filtering, timing persistence, and weighted
assignment after a controlled worker delay. The regression suite skipped three
Compose checks and the optional GPU-provider test. The separate CPU/DirectML
benchmark verified matching results under all three policies.

Phase 10 regression passed 37 tests on Windows with Wi-Fi multicast and CPU
inference enabled. The suite exercised worker and coordinator process failure,
worker rejoin, retry exhaustion, lease expiry, and preservation of accepted
results. Two additional end-to-end checks passed for a delayed signed reply and
retry after a worker subprocess failure. The regression skipped three Compose
checks and the optional GPU-provider test. Cross-device LAN testing remains open.

Phase 11 regression passed 42 tests on Windows. It verified persisted execution
timings, chronological held-out validation, model-based dispatch, invalid
prediction and cold-worker fallbacks, and low-memory filtering. The suite
skipped three Compose checks and the optional GPU-provider test. The separate
CPU/DirectML experiment verified agreement with the hardware-aware baseline.
Cross-device LAN validation remains open.

Phase 12 regression passed 46 tests on Windows. It covered manual pause and
drain, concurrency and memory budgets, CPU-pressure routing during inference,
and shutdown with queued work. A separate live-load check reached 100% host CPU
utilization and verified that queued work resumed after load dropped below the
configured 72.5% threshold and its hysteresis band. The mixed CPU/DirectML
test passed separately. The regression skipped three Compose checks and the
optional GPU-provider test. Cross-device LAN validation remains open.

Phase 13 regression passed 47 tests on Windows with five optional checks skipped.
The TLS tests verified a paired remote job, certificate trust, credential expiry
and revocation, replay rejection across restart, rate limits, and request bounds.
Cross-device LAN validation remains open.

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

