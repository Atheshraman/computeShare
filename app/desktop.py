"""Native operator console for a local ComputeShare coordinator."""

import argparse
import json
import ssl
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
from tkinter import filedialog, messagebox, simpledialog, ttk
from uuid import UUID

import httpx

from app.distributed.api import MAX_JOB_BYTES, JobInput
from app.distributed.benchmark import benchmark
from app.execution.operations import TrainingResult

JOB_TARGETS = {
    "This laptop": ("local", True),
    "Cluster": ("cluster", True),
    "Peers only": ("cluster", False),
}


def onnx_job_from_file(path: Path, digest: str, target: str) -> JobInput:
    with path.open("rb") as source:
        data = source.read(MAX_JOB_BYTES + 1)
    if len(data) > MAX_JOB_BYTES:
        raise ValueError("The tensor file exceeds the job size limit.")
    tensors = json.loads(data)
    if not isinstance(tensors, list) or not 1 <= len(tensors) <= 256:
        raise ValueError("The tensor file must contain a JSON array of 1–256 tensors.")
    tasks = []
    for index, tensor in enumerate(tensors, start=1):
        if not isinstance(tensor, dict) or tensor.keys() != {"shape", "values"}:
            raise ValueError(f"Tensor {index} needs exactly the shape and values fields.")
        tasks.append({
            "kind": "onnx_inference", "model_sha256": digest,
            "input_shape": tensor["shape"], "values": tensor["values"],
        })
    mode, include_local = JOB_TARGETS[target]
    return JobInput.model_validate({"tasks": tasks, "mode": mode, "include_local": include_local})


class OnnxJobDialog(simpledialog.Dialog):
    def __init__(self, parent, hashes):
        self.hashes = hashes
        super().__init__(parent, title="Submit ONNX batch")

    def body(self, master):
        ttk.Label(master, text="Verified model SHA-256").grid(row=0, column=0, sticky="w", padx=8, pady=5)
        self.model = ttk.Combobox(master, values=self.hashes, state="readonly", width=66)
        self.model.grid(row=0, column=1, padx=8, pady=5)
        self.model.current(0)
        ttk.Label(master, text="Run on").grid(row=1, column=0, sticky="w", padx=8, pady=5)
        self.target = ttk.Combobox(master, values=tuple(JOB_TARGETS), state="readonly", width=20)
        self.target.grid(row=1, column=1, sticky="w", padx=8, pady=5)
        self.target.current(1)
        return self.model

    def apply(self):
        self.result = self.model.get(), self.target.get()


class CoordinatorAPI:
    def __init__(self, port, ca_file):
        if not 1 <= port <= 65535:
            raise ValueError("Enter a port between 1 and 65535.")
        self.port = port
        self.ca_file = ca_file
        scheme = "https" if ca_file else "http"
        self.url = f"{scheme}://127.0.0.1:{port}/api/v1"
        self.tls = ssl.create_default_context(cafile=str(ca_file)) if ca_file else True

    def request(self, path, method="GET", payload=None):
        timeout = httpx.Timeout(20, connect=3)
        with httpx.Client(base_url=self.url, verify=self.tls, trust_env=False, timeout=timeout) as client:
            try:
                response = client.request(method, path, json=payload)
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                raise RuntimeError(
                    f"Could not connect to {self.url}. Start the backend with "
                    "'python -m app.main', then verify the port and CA certificate in Settings. "
                    f"Connection details: {error}"
                ) from error
            if response.is_error:
                message = response.reason_phrase
                if "application/json" in response.headers.get("content-type", ""):
                    message = response.json().get("error", {}).get("message", message)
                raise RuntimeError(f"HTTP {response.status_code}: {message}")
            return response.json() if response.content else None

    def submit_file(self, path):
        job = JobInput.model_validate_json(path.read_bytes())
        return self.request("/jobs", "POST", job.model_dump(mode="json"))

    def verified_onnx_models(self):
        return sorted({
            model["model_sha256"]
            for worker in self.request("/cluster/resources")
            if worker["freshness"] == "current" and worker["resources"] is not None
            for model in worker["resources"]["snapshot"]["models"]
            if model["model_version"] == "custom"
        })

    def submit_onnx_file(self, path, digest, target):
        job = onnx_job_from_file(path, digest, target)
        return self.request("/jobs", "POST", job.model_dump(mode="json"))

    def submit_training(self, path, rates, epochs, target):
        with path.open("rb") as file:
            data = file.read(MAX_JOB_BYTES + 1)
        if len(data) > MAX_JOB_BYTES:
            raise ValueError("The dataset exceeds the job size limit.")
        dataset = json.loads(data)
        if not isinstance(dataset, dict) or dataset.keys() != {"train", "validation"}:
            raise ValueError("The dataset needs exactly the train and validation arrays.")
        mode, include_local = JOB_TARGETS[target]
        job = JobInput.model_validate({
            "mode": mode, "include_local": include_local,
            "tasks": [{"kind": "train_logistic", "epochs": epochs, "learning_rate": rate, **dataset}
                      for rate in rates],
        })
        if len(job.model_dump_json().encode()) > MAX_JOB_BYTES:
            raise ValueError("The dataset and run settings exceed the job size limit.")
        return self.request("/jobs", "POST", job.model_dump(mode="json"))

    def training_report(self, job_id):
        job = self.request(f"/jobs/{job_id}")
        if job["status"] != "completed":
            return job, []
        result = self.request(f"/jobs/{job_id}/result")
        runs = result["results"]
        if result["integrity"] != "verified" or not runs or any(
            run["result"]["kind"] != "train_logistic" for run in runs
        ):
            raise ValueError("Select a completed training job with verified results.")
        return job, sorted(runs, key=lambda run: (
            run["result"]["validation_loss"], -run["result"]["validation_accuracy"], run["position"],
        ))

    def benchmark_file(self, path, rounds):
        job = JobInput.model_validate_json(path.read_bytes())
        if job.mode != "cluster":
            raise ValueError("Choose a job file with cluster mode for the scheduler comparison.")
        return benchmark(
            self.port, job.model_dump(mode="json"), rounds, 240,
            ("round_robin", "hardware_aware"), self.ca_file, single_node_baseline=True,
        )


SCREENS = {
    "Overview": "Coordinator health and the resources available on this computer.",
    "Devices": "Discovered peers and their latest network and resource status.",
    "Jobs": "Submit workloads, inspect progress, and export completed results.",
    "Models": "Installed inference models and the predictive scheduler state.",
    "Training": "Compare independent binary classification runs on a labeled dataset.",
    "Benchmarks": "Compare scheduler timings and check that their outputs agree.",
    "Settings": "Local API connection and worker resource limits.",
}
BACKGROUND = "#101722"
SURFACE = "#1b2636"
FOREGROUND = "#edf3fa"
MUTED = "#a9bad0"
ACCENT = "#6bd5b8"


class Desktop:
    def __init__(self, root, api):
        self.root = root
        self.api = api
        self.view = "Overview"
        self.generation = 0
        self.pending = False
        self.report = None
        self.training_job_id = None
        self.training_winner = None
        self.inflight = SimpleQueue()
        self.executor = ThreadPoolExecutor(max_workers=1)
        root.title("ComputeShare")
        root.geometry("1080x690")
        root.minsize(800, 570)
        root.configure(background=BACKGROUND)
        root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background=BACKGROUND, foreground=FOREGROUND, font=("Segoe UI", 10))
        style.configure("TButton", background=SURFACE, padding=(11, 6))
        style.map("TButton", background=[("active", "#33475d")])
        style.configure("Treeview", background=SURFACE, fieldbackground=SURFACE, rowheight=29)
        style.configure("Treeview.Heading", background="#25354a", padding=5)
        style.map("Treeview", background=[("selected", "#335472")])
        style.configure("TEntry", fieldbackground=SURFACE, insertcolor=FOREGROUND)

        sidebar = tk.Frame(root, bg=SURFACE, padx=16, pady=22)
        sidebar.pack(side="left", fill="y")
        tk.Label(sidebar, text="ComputeShare", bg=SURFACE, fg=ACCENT,
                 font=("Segoe UI", 17, "bold")).pack(anchor="w", pady=(0, 21))
        self.navigation = {}
        for name in SCREENS:
            button = tk.Button(sidebar, text=name, command=partial(self.show, name), anchor="w",
                               relief="flat", bd=0, padx=11, pady=8, bg=SURFACE, fg=FOREGROUND,
                               activebackground="#33475d", activeforeground=FOREGROUND,
                               font=("Segoe UI", 11))
            button.pack(fill="x", pady=2)
            self.navigation[name] = button

        self.main = tk.Frame(root, bg=BACKGROUND, padx=25, pady=20)
        self.main.pack(fill="both", expand=True)
        self.status = tk.StringVar()
        ttk.Label(self.main, textvariable=self.status, foreground=ACCENT, wraplength=620).pack(
            side="bottom", anchor="w", pady=(10, 0))
        self.page = tk.Frame(self.main, bg=BACKGROUND)
        self.page.pack(fill="both", expand=True)
        self.show("Overview")
        root.after(80, self.poll)

    def run(self, label, function, render, *, keep_result=None):
        if self.pending:
            self.status.set("Wait for the current request to finish.")
            return
        self.pending = True
        self.status.set(label)
        generation = self.generation
        future = self.executor.submit(function)
        future.add_done_callback(
            lambda completed: self.inflight.put((generation, render, keep_result, completed)))

    def poll(self):
        try:
            generation, render, keep_result, completed = self.inflight.get_nowait()
        except Empty:
            pass
        else:
            self.pending = False
            try:
                result = completed.result()
            except Exception as error:
                self.status.set(str(error)[:320])
            else:
                self.status.set("Ready")
                if keep_result is not None:
                    keep_result(result)
                if self.generation == generation:
                    render(result)
            if self.generation != generation:
                self.refresh()
        self.root.after(80, self.poll)

    def close(self):
        if self.pending:
            self.status.set("Wait for the current request to finish before closing.")
            return
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def show(self, name):
        self.generation += 1
        self.view = name
        for label, button in self.navigation.items():
            button.configure(bg="#33475d" if label == name else SURFACE)
        for child in self.page.winfo_children():
            child.destroy()
        ttk.Label(self.page, text=name, font=("Segoe UI", 25, "bold")).pack(anchor="w")
        ttk.Label(self.page, text=SCREENS[name], foreground=MUTED, wraplength=620).pack(
            anchor="w", pady=(2, 18))
        getattr(self, f"build_{name.lower()}")()
        if not self.pending:
            self.refresh()

    def toolbar(self, *actions):
        bar = ttk.Frame(self.page)
        bar.pack(fill="x", pady=(0, 10))
        for label, function in actions:
            ttk.Button(bar, text=label, command=function).pack(side="left", padx=(0, 6))

    def table(self, columns):
        frame = ttk.Frame(self.page)
        frame.pack(fill="both", expand=True)
        self.grid = ttk.Treeview(frame, columns=columns, show="headings", height=8)
        for column in columns:
            self.grid.heading(column, text=column)
            self.grid.column(column, minwidth=65, width=110)
        vertical = ttk.Scrollbar(frame, orient="vertical", command=self.grid.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=self.grid.xview)
        self.grid.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        vertical.pack(side="right", fill="y")
        horizontal.pack(side="bottom", fill="x")
        self.grid.pack(fill="both", expand=True)

    def rows(self, records):
        self.grid.delete(*self.grid.get_children())
        for key, values in records:
            self.grid.insert("", "end", iid=key, values=values)

    def details(self):
        frame = ttk.Frame(self.page)
        frame.pack(fill="both", expand=True, pady=(10, 0))
        self.detail = tk.Text(frame, height=9, bg=SURFACE, fg=FOREGROUND, relief="flat",
                              highlightthickness=0, padx=10, pady=8, wrap="word",
                              font=("Consolas", 10), state="disabled")
        scrollbar = ttk.Scrollbar(frame, command=self.detail.yview)
        self.detail.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.detail.pack(fill="both", expand=True)

    def display(self, payload):
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", json.dumps(payload, indent=2))
        self.detail.configure(state="disabled")

    def selected(self):
        selection = self.grid.selection()
        if not selection:
            self.status.set("Select a row first.")
            return None
        return selection[0]

    def refresh(self):
        actions = {
            "Overview": (self.overview_data, self.render_overview),
            "Devices": (self.device_data, self.render_devices),
            "Jobs": (partial(self.api.request, "/jobs?limit=100"), self.render_jobs),
            "Models": (self.model_data, self.render_models),
            "Settings": (partial(self.api.request, "/worker/availability"), self.display),
        }
        if self.view in actions:
            self.run("Loading…", *actions[self.view])
        elif self.view == "Training":
            if self.training_job_id:
                self.load_training_report()
            else:
                self.status.set("Choose a labeled dataset to start training.")
        elif self.report is not None:
            self.render_report(self.report)
        else:
            self.status.set("Select a cluster job JSON file to benchmark.")

    def build_overview(self):
        self.toolbar(("Refresh", self.refresh))
        self.table(("Metric", "Value"))
        self.details()

    def overview_data(self):
        return (self.api.request("/health"), self.api.request("/version"),
                self.api.request("/resources"), self.api.request("/cluster/resources"))

    def render_overview(self, data):
        health, version, resources, cluster = data
        metrics = {
            "Coordinator": health["node_name"], "Health": health["status"],
            "Version": version["app_version"],
            "Worker state": (resources["worker_availability"] or {}).get("state", "unknown"),
            "CPU": f'{resources["cpu"]["utilization_percent"]:.1f}%',
            "Memory": f'{resources["memory"]["utilization_percent"]:.1f}%',
            "GPU": resources["gpu"]["status"], "Active tasks": resources["active_tasks"],
            "Peers with current telemetry": sum(
                peer["freshness"] == "current" and peer["node_id"] != resources["node_id"]
                for peer in cluster),
        }
        self.rows((key, (key, value)) for key, value in metrics.items())
        self.display(resources)

    def build_devices(self):
        self.toolbar(("Refresh", self.refresh), ("Connect by IP", self.connect_peer),
                     ("Ping selected", self.ping_peer))
        self.table(("Device", "Address", "Discovery", "Connection", "Telemetry"))
        self.details()

    def device_data(self):
        return self.api.request("/peers"), self.api.request("/cluster/resources")

    def render_devices(self, data):
        peers, cluster = data
        telemetry = {row["node_id"]: row for row in cluster}
        self.rows((peer["node_id"], (
            peer["node_name"], f'{peer["host"]}:{peer["port"]}', peer["source"],
            telemetry.get(peer["node_id"], {}).get("connection_state", peer["status"]),
            telemetry.get(peer["node_id"], {}).get("freshness", "unavailable"),
        )) for peer in peers)
        self.display(cluster)

    def connect_peer(self):
        host = simpledialog.askstring("Connect device", "Peer IPv4 address", parent=self.root)
        if not host or not host.strip():
            return
        port = simpledialog.askinteger("Connect device", "Peer API port", initialvalue=8000,
                                       minvalue=1, maxvalue=65535, parent=self.root)
        if port is not None:
            self.run("Connecting to peer…",
                     partial(self.api.request, "/peers/connect", "POST", {"host": host.strip(), "port": port}),
                     lambda _: self.refresh())

    def ping_peer(self):
        peer = self.selected()
        if peer:
            self.run("Waiting for peer acknowledgement…",
                     partial(self.api.request, f"/network/peers/{peer}/ping", "POST"), self.display)

    def build_jobs(self):
        self.toolbar(("Refresh", self.refresh), ("Submit JSON", self.submit_job),
                     ("Submit ONNX batch", self.submit_onnx_batch))
        self.toolbar(("Progress", partial(self.job_action, "/progress")),
                     ("Cancel job", self.cancel_job), ("Export result", self.export_job))
        self.table(("Job ID", "Status", "Scheduler"))
        self.grid.column("Job ID", width=285)
        self.grid.bind("<Double-1>", lambda _: self.job_action(""))
        self.details()

    def render_jobs(self, jobs):
        self.rows((job["id"], (job["id"], job["status"], job.get("scheduler", ""))) for job in jobs)

    def select_job_file(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("Job JSON", "*.json")])
        return Path(path) if path else None

    def submit_job(self):
        path = self.select_job_file()
        if path:
            self.run("Submitting job…", partial(self.api.submit_file, path), self.job_changed)

    def submit_onnx_batch(self):
        self.run("Checking verified ONNX models…", self.api.verified_onnx_models, self.choose_onnx_batch)

    def choose_onnx_batch(self, hashes):
        if not hashes:
            self.status.set("No custom ONNX models are verified by an available worker. Check Models.")
            return
        selection = OnnxJobDialog(self.root, hashes).result
        if selection is None:
            return
        path = filedialog.askopenfilename(parent=self.root, title="Choose JSON input tensors",
                                          filetypes=[("Tensor JSON", "*.json")])
        if path:
            self.run("Submitting ONNX batch…", partial(self.api.submit_onnx_file, Path(path), *selection),
                     self.job_changed)

    def job_changed(self, job):
        self.display(job)

        def select_job(jobs):
            self.render_jobs(jobs)
            if self.grid.exists(job["id"]):
                self.grid.selection_set(job["id"])
                self.grid.see(job["id"])

        self.run("Refreshing jobs…", partial(self.api.request, "/jobs?limit=100"), select_job)

    def job_action(self, suffix):
        job = self.selected()
        if job:
            self.run("Reading job…", partial(self.api.request, f"/jobs/{job}{suffix}"), self.display)

    def cancel_job(self):
        job = self.selected()
        if job and messagebox.askyesno("Cancel job", f"Cancel job {job}?", parent=self.root):
            self.run("Cancelling job…", partial(self.api.request, f"/jobs/{job}/cancel", "POST"),
                     self.job_changed)

    def save_json(self, payload, name):
        path = filedialog.asksaveasfilename(parent=self.root, initialfile=name, defaultextension=".json",
                                          filetypes=[("JSON", "*.json")])
        if path:
            try:
                Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            except OSError as error:
                self.status.set(str(error))
            else:
                self.status.set(f"Saved {path}")

    def export_job(self):
        job = self.selected()
        if job:
            self.run("Fetching verified job results…", partial(self.api.request, f"/jobs/{job}/result"),
                     lambda payload: self.save_json(payload, f"{job}.json"))

    def build_models(self):
        self.toolbar(("Refresh", self.refresh), ("Train scheduler", self.train_scheduler))
        self.table(("Model", "Version", "Worker", "Device", "Status"))
        self.grid.column("Model", width=440)
        self.grid.column("Worker", width=170)
        self.details()

    def model_data(self):
        return (self.api.request("/models"), self.api.request("/scheduler/model"),
                self.api.request("/cluster/resources"))

    def render_models(self, data):
        models, predictor, cluster = data
        rows = [(model["model_id"], (
            model["model_id"], model["model_version"], "This laptop",
            model["requested_device"], model["cache_status"],
        )) for model in models if model["model_version"] != "custom"]
        hashes = {model["model_sha256"] for model in models if model["model_version"] == "custom"}
        worker_models = {}
        for worker in cluster:
            reading = worker["resources"]
            capabilities = reading["snapshot"]["models"] if reading else []
            ready = {model["model_sha256"]: model["device"] for model in capabilities
                     if model["model_version"] == "custom"}
            hashes.update(ready)
            worker_models[worker["node_id"]] = ready
        for worker in cluster:
            node = worker["node_id"]
            available = worker_models[node]
            label = f"{worker['node_name']} ({node[:8]})"
            for digest in sorted(hashes):
                state = worker["freshness"]
                if state == "current":
                    state = "Verified" if digest in available else "Not verified"
                rows.append((f"{node}:{digest}", (
                    digest, "custom", label, available.get(digest, ""), state,
                )))
        self.rows(rows)
        self.display({"inference_models": models, "custom_models_by_worker": worker_models,
                      "predictive_scheduler": predictor})

    def train_scheduler(self):
        self.run("Training predictive scheduler…", partial(self.api.request, "/scheduler/train", "POST"),
                 lambda _: self.refresh())

    def build_training(self):
        form = ttk.Frame(self.page)
        form.pack(fill="x", pady=(0, 10))
        self.training_rates = tk.StringVar(value="0.01, 0.1, 0.5")
        self.training_epochs = tk.StringVar(value="100")
        self.training_target = tk.StringVar(value="Cluster")
        fields = (("Learning rates", self.training_rates), ("Epochs", self.training_epochs))
        ttk.Label(form, text="Template").grid(row=0, column=0, sticky="w", padx=(0, 10))
        ttk.Label(form, text="Binary logistic regression").grid(row=0, column=1, sticky="w")
        for row, (label, value) in enumerate(fields, start=1):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(form, textvariable=value, width=30).grid(row=row, column=1, sticky="w")
        ttk.Label(form, text="Run on").grid(row=3, column=0, sticky="w")
        ttk.Combobox(form, textvariable=self.training_target, values=tuple(JOB_TARGETS),
                     state="readonly").grid(row=3, column=1, sticky="w")
        self.toolbar(("Choose dataset and train", self.submit_training),
                     ("Refresh", self.load_training_report), ("Open job ID", self.open_training_job),
                     ("Export best ONNX", self.export_training))
        self.table(("Learning rate", "Epochs", "Validation loss", "Accuracy", "Worker"))
        self.details()

    def submit_training(self):
        try:
            rates = [float(value) for value in self.training_rates.get().split(",")]
            epochs = int(self.training_epochs.get())
            if not 1 <= len(rates) <= 16 or not all(0.0001 <= r <= 2 for r in rates):
                raise ValueError("Enter 1–16 comma-separated rates from 0.0001 to 2.")
            if not 1 <= epochs <= 500:
                raise ValueError("Enter 1–500 epochs.")
        except ValueError as error:
            self.status.set(str(error))
            return
        path = filedialog.askopenfilename(parent=self.root, title="Choose labeled dataset",
                                          filetypes=[("Dataset JSON", "*.json")])
        if path:
            self.run("Submitting training runs…", partial(
                self.api.submit_training, Path(path), rates, epochs, self.training_target.get(),
            ), lambda job: self.show_training_job(job["id"]))

    def open_training_job(self):
        job_id = simpledialog.askstring("Open training job", "Job ID", parent=self.root)
        if job_id:
            try:
                self.show_training_job(str(UUID(job_id.strip())))
            except ValueError:
                self.status.set("Enter a valid job UUID.")

    def show_training_job(self, job_id):
        self.training_job_id = job_id
        self.training_winner = None
        self.rows([])
        self.load_training_report()

    def load_training_report(self):
        if self.training_job_id is None:
            self.status.set("Submit a training job or open one by ID.")
            return
        self.run("Reading training runs…", partial(self.api.training_report, self.training_job_id),
                 self.render_training)

    def render_training(self, report):
        job, runs = report
        self.rows((run["task_id"], (
            run["result"]["learning_rate"], run["result"]["epochs"],
            f'{run["result"]["validation_loss"]:.5f}', f'{run["result"]["validation_accuracy"]:.1%}',
            run["worker_id"],
        )) for run in runs)
        self.training_winner = TrainingResult.model_validate(runs[0]["result"]) if runs else None
        if runs:
            self.grid.selection_set(runs[0]["task_id"])
            self.status.set("Best run selected by lowest validation loss.")
        self.display({"job_id": job["id"], "status": job["status"],
                      "runs": runs or job.get("tasks", [])})

    def save_training_model(self, path, winner):
        from app.training import export_onnx

        path.write_bytes(export_onnx(winner))
        return path

    def export_training(self):
        if self.training_winner is None:
            self.status.set("Load a completed training job to export its best model.")
            return
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".onnx",
                                          initialfile="logistic.onnx", filetypes=[("ONNX", "*.onnx")])
        if path:
            self.run("Exporting the best model…",
                     partial(self.save_training_model, Path(path), self.training_winner),
                     lambda saved: self.status.set(f"Saved {saved}"))

    def build_benchmarks(self):
        self.toolbar(("Run benchmark", self.run_benchmark), ("Export report", self.export_report))
        self.table(("Policy", "Median seconds", "Tasks/sec", "Speedup", "Runs"))
        self.details()

    def run_benchmark(self):
        path = self.select_job_file()
        if path:
            rounds = simpledialog.askinteger("Benchmark", "Rounds per scheduler", parent=self.root,
                                             initialvalue=1, minvalue=1, maxvalue=10)
            if rounds is not None:
                self.run("Running the benchmark. Large workloads may take several minutes.",
                         partial(self.api.benchmark_file, path, rounds), self.render_report,
                         keep_result=self.store_report)

    def store_report(self, report):
        self.report = report

    def render_report(self, report):
        self.rows((name, (name, f'{record["median_seconds"]:.3f}', f'{record["tasks_per_second"]:.2f}',
                          f'{record["speedup_vs_single_node"]:.2f}×', len(record["runs"])))
                  for name, record in report.items())
        self.display(report)

    def export_report(self):
        if self.report is None:
            self.status.set("Run a benchmark first.")
        else:
            self.save_json(self.report, "computeshare-benchmark.json")

    def build_settings(self):
        form = ttk.Frame(self.page)
        form.pack(fill="x", pady=(0, 12))
        form.columnconfigure(1, weight=1)
        self.port = tk.StringVar(value=str(self.api.port))
        self.ca = tk.StringVar(value=str(self.api.ca_file) if self.api.ca_file else "")
        for row, (label, variable) in enumerate((("Local API port", self.port), ("CA certificate", self.ca))):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=5)
            ttk.Entry(form, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=5)
        ttk.Button(form, text="Browse", command=self.select_ca).grid(row=1, column=2, padx=6)
        self.toolbar(("Connect", self.apply_connection), ("Refresh", self.refresh),
                     ("Pause worker", partial(self.worker_action, "/pause")),
                     ("Resume worker", partial(self.worker_action, "/resume")),
                     ("Set concurrency", self.set_concurrency))
        self.details()

    def select_ca(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("PEM certificate", "*.pem"), ("All files", "*")])
        if path:
            self.ca.set(path)

    def apply_connection(self):
        try:
            api = CoordinatorAPI(int(self.port.get()), Path(self.ca.get().strip()) if self.ca.get().strip() else None)
        except (OSError, ValueError) as error:
            self.status.set(str(error))
            return
        self.run("Checking connection…", partial(api.request, "/worker/availability"),
                 partial(self.use_connection, api))

    def use_connection(self, api, availability):
        self.api = api
        self.report = None
        self.training_job_id = None
        self.training_winner = None
        self.display(availability)
        self.status.set(f"Connected to {api.url}")

    def worker_action(self, route):
        self.run("Updating worker…", partial(self.api.request, "/worker" + route, "POST"), self.display)

    def set_concurrency(self):
        count = simpledialog.askinteger("Worker concurrency", "Maximum simultaneous tasks",
                                        minvalue=1, maxvalue=16, parent=self.root)
        if count is not None:
            self.run("Updating worker limits…",
                     partial(self.api.request, "/worker/limits", "PATCH", {"concurrency": count}),
                     self.display)


def main():
    parser = argparse.ArgumentParser(description="Open the ComputeShare desktop operator console.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ca-file", type=Path, help="Trust this PEM certificate authority for HTTPS")
    args = parser.parse_args()
    try:
        api = CoordinatorAPI(args.port, args.ca_file)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    root = tk.Tk()
    Desktop(root, api)
    root.mainloop()


if __name__ == "__main__":
    main()
