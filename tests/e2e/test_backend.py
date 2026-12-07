import json
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from urllib.error import URLError
from urllib.request import urlopen


def test_invalid_configuration_prevents_startup():
    process = subprocess.run(
        [sys.executable, "-m", "app.main"],
        env=os.environ | {"COMPUTESHARE_PORT": "65536"},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert process.returncode != 0
    assert "65535" in process.stderr
    assert "node_started" not in process.stderr


def test_three_backend_processes(tmp_path):
    with ExitStack() as processes:
        nodes = []
        for name in ("node-a", "node-b", "node-c"):
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            env = os.environ | {
                "COMPUTESHARE_HOST": "127.0.0.1",
                "COMPUTESHARE_PORT": str(port),
                "COMPUTESHARE_NODE_NAME": name,
            }
            log_path = tmp_path / f"{name}.log"
            with log_path.open("w") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "app.main"],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            processes.callback(stop, process)
            nodes.append((name, port, process, log_path))

        for name, port, process, log_path in nodes:
            deadline = time.monotonic() + 15
            url = f"http://127.0.0.1:{port}/api/v1/health"
            while True:
                try:
                    with urlopen(url, timeout=1) as response:
                        assert json.load(response) == {"status": "ok", "node_name": name}
                    break
                except (URLError, TimeoutError):
                    assert process.poll() is None, log_path.read_text()
                    assert time.monotonic() < deadline, log_path.read_text()
                    time.sleep(0.1)
            log_line = next(
                line for line in log_path.read_text().splitlines() if '"node_started"' in line
            )
            event = json.loads(log_line[log_line.index("{"):])
            assert event["node_name"] == name


def stop(process):
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
