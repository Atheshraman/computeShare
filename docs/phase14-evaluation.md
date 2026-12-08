# Phase 14 system evaluation

Measured on one Windows computer on 8 December 2026. Separate, TLS-paired
backend processes ran CPU and DirectML inference. The worker connections used
loopback. Wi-Fi multicast passed separately in the regression suite.

## Scheduler comparison

Two runs per policy used 100 inputs drawn from eight repeated ResNet-18 test
fixtures. The single-node runs used the CPU coordinator alone. The distributed
runs used the CPU coordinator and one DirectML worker. All outputs matched
the single-node reference within the classifier's numerical tolerance.

![Median job completion time](phase14-completion.svg)

| Policy | Median time | Speedup | Median inputs/s | Estimated remote JSON payload | Task estimate MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single node | 8.78 s | 1.00× | 11.39 | 0 KiB | — |
| Round-robin | 6.37 s | 1.38× | 15.71 | 50.41 KiB | — |
| Hardware-aware | 8.25 s | 1.06× | 12.13 | 54.73 KiB | 0.767 s |
| Predictive | 6.28 s | 1.40× | 15.92 | 37.92 KiB | 0.057 s |

Task estimate MAE compares the estimated duration with coordinator-observed
task elapsed time. Payload estimates cover accepted remote task inputs and
results. They exclude TLS framing, control traffic, and retries.

| Policy | Peak host CPU | Peak reported GPU | Minimum available RAM | Median peer heartbeat RTT |
| --- | ---: | ---: | ---: | ---: |
| Single node | 58.4% | 4% | 1.44 GiB | 15 ms |
| Round-robin | 72.2% | 25% | 1.28 GiB | 16 ms |
| Hardware-aware | 75.5% | 25% | 1.27 GiB | 15 ms |
| Predictive | 67.0% | 12% | 1.32 GiB | 15 ms |

Resource samples reflect the shared host. The GPU counter is from the reported
NVIDIA inventory. The peer heartbeat stayed active during single-node jobs.

## Scaling and correctness

| Inputs | Workers | Policy | Runs | Median time | Median inputs/s |
| ---: | ---: | --- | ---: | ---: | ---: |
| 100 | 2 | Round-robin | 2 | 6.37 s | 15.71 |
| 100 | 3 | Round-robin | 2 | 4.89 s | 20.59 |
| 100 | 2 | Hardware-aware | 2 | 8.25 s | 12.13 |
| 100 | 3 | Hardware-aware | 2 | 5.73 s | 17.74 |
| 500 | 3 | Round-robin | 1 | 27.63 s | 18.10 |
| 1,000 | 3 | Round-robin | 1 | 55.13 s | 18.14 |

The third worker used CPU inference on the same host. The 500- and 1,000-input
runs were checked image by image against the single-node reference. The
5,000-input case remains unmeasured. It would require splitting the workload
under the current limits of 256 tasks per job and 16 images per task.

## Prediction, reliability, and recovery

The predictor trained on 20 tasks from five earlier jobs and held out four
tasks from the newest job. Random forest had the lower validation MAE.

| Model | Held-out MAE | Held-out RMSE |
| --- | ---: | ---: |
| Linear regression | 0.259 s | 0.358 s |
| Random forest | 0.092 s | 0.108 s |

All 14 timed runs completed. In a separate fault-injection run, the coordinator
accepted a verified replacement result **5.64 seconds** after the original
worker process was killed. The task recorded one failed attempt and one
completed replacement.

## Verification and reproduction

Regression finished with **48 passed and 4 skipped**. The skipped cases were
three Docker Compose checks and the dedicated GPU-provider test. The TLS
evaluation exercised DirectML independently. Docker was unavailable on
this host. Physical multi-computer LAN validation, including performance on
an unstable physical link, remains open.

The local evaluation runner uses the repository's development environment,
the verified ResNet-18 cache, and the separate DirectML environment. It
writes per-run measurements to `.computeshare/phase14-local.json`.

```powershell
.\.venv\Scripts\python.exe tests/evaluate_local.py
```
