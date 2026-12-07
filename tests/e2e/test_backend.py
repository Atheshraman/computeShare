import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from uuid import UUID

import pytest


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
                "COMPUTESHARE_DATA_DIR": str(tmp_path / name),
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

        node_ids = set()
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
            node = get_json(port, "node/info")
            node_ids.add(UUID(node["node_id"]))
            assert node["node_name"] == name
            status = get_json(port, "node/status")
            assert status["node_id"] == node["node_id"]
            assert status["status"] == "available"
            assert status["uptime_seconds"] >= 0
            assert get_json(port, "version") == {
                "app_version": "0.1.0", "protocol_version": "1.0",
            }
        assert len(node_ids) == len(nodes)


def get_json(port, endpoint):
    with urlopen(f"http://127.0.0.1:{port}/api/v1/{endpoint}", timeout=2) as response:
        return json.load(response)


def test_restart_conflict_and_graceful_shutdown(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = os.environ | {
        "COMPUTESHARE_HOST": "127.0.0.1",
        "COMPUTESHARE_PORT": str(port),
        "COMPUTESHARE_NODE_NAME": "restart",
        "COMPUTESHARE_DATA_DIR": str(tmp_path / "node"),
    }
    command = [sys.executable, "-m", "app.main"]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    previous_id = None
    for _ in range(2):
        with subprocess.Popen(
            command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, creationflags=flags,
        ) as process:
            try:
                deadline = time.monotonic() + 15
                while True:
                    try:
                        node = get_json(port, "node/info")
                        break
                    except (URLError, TimeoutError):
                        assert process.poll() is None
                        assert time.monotonic() < deadline
                        time.sleep(0.1)
                if previous_id is None:
                    conflict_env = env | {"COMPUTESHARE_DATA_DIR": str(tmp_path / "conflict")}
                    conflict = subprocess.run(command, env=conflict_env, capture_output=True,
                                              text=True, timeout=15)
                    assert conflict.returncode != 0
                    assert str(port) in conflict.stderr
                    assert get_json(port, "node/info") == node
                    with pytest.raises(HTTPError) as missing:
                        get_json(port, "missing")
                    with missing.value as response:
                        assert response.code == 404
                        assert json.load(response) == {"error": {"message": "Not Found"}}
                else:
                    assert node["node_id"] == previous_id
                previous_id = node["node_id"]
                process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                _, logs = process.communicate(timeout=10)
                assert '"node_stopped"' in logs
            finally:
                stop(process)


def stop(process):
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
