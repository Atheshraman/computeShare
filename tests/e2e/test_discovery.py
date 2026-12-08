import json
import os
import signal
import socket
import ssl
import subprocess
import sys
import time
from contextlib import contextmanager
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest


def request(port, path, *, method="GET", payload=None, tls=None):
    body = json.dumps(payload).encode() if payload is not None else None
    message = Request(
        f"{'https' if tls else 'http'}://127.0.0.1:{port}/api/v1/{path}", data=body, method=method,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(message, timeout=3, context=tls) as response:
        return json.load(response) if response.status != 204 else None


def wait_for(read, ready):
    deadline = time.monotonic() + 15
    value = None
    while time.monotonic() < deadline:
        try:
            value = read()
            if ready(value):
                return value
        except (URLError, TimeoutError):
            pass
        time.sleep(0.1)
    pytest.fail(f"Timed out waiting for node state. Last response: {value!r}")


@contextmanager
def run_node(tmp_path, name, *, mdns=False, incompatible=False, port=None, settings=None,
             bootstrap=None, on_process=None, python_executable=None):
    if port is None:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
    env = os.environ | {
        "COMPUTESHARE_HOST": "127.0.0.1",
        "COMPUTESHARE_PORT": str(port),
        "COMPUTESHARE_NODE_NAME": name,
        "COMPUTESHARE_DATA_DIR": str(tmp_path / name),
    }
    env.pop("COMPUTESHARE_ADVERTISE_IP", None)
    if mdns:
        env["COMPUTESHARE_ADVERTISE_IP"] = os.environ["COMPUTESHARE_TEST_MDNS_IP"]
    if settings:
        env.update(settings)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    command = ["-m", "app.main"]
    if incompatible:
        command = ["-c", "from app import main; main.PROTOCOL_VERSION = '99'; main.main()"]
    if bootstrap is not None:
        command = ["-c", bootstrap]
    log_path = tmp_path / f"{name}.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [python_executable or sys.executable, *command], env=env, stdout=log,
            stderr=subprocess.STDOUT, creationflags=flags,
        )
    try:
        tls = ssl.create_default_context(cafile=env["COMPUTESHARE_TLS_CA_FILE"]) if "COMPUTESHARE_TLS_CA_FILE" in env else None
        node = wait_for(lambda: request(port, "node/info", tls=tls), bool)
        if on_process is not None:
            on_process(process)
        yield port, node["node_id"]
    finally:
        if process.poll() is None:
            process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
                raise


def test_manual_discovery_and_protocol_validation(tmp_path):
    with (
        run_node(tmp_path, "a") as (a, _),
        run_node(tmp_path, "b") as (b, b_id),
        run_node(tmp_path, "old", incompatible=True) as (old, _),
    ):
        assert request(a, "peers") == []
        target = {"host": "127.0.0.1", "port": b}
        peer = request(a, "peers/connect", method="POST", payload=target)
        assert (peer["node_id"], peer["source"], peer["status"]) == (b_id, "manual", "connected")
        assert request(a, "peers/connect", method="POST", payload=target) == peer
        assert request(a, "peers") == [peer]
        assert request(a, f"peers/{b_id}") == peer
        with pytest.raises(HTTPError) as error:
            request(a, "peers/connect", method="POST", payload=target | {"port": old})
        assert error.value.code == 409
        assert request(a, f"peers/{b_id}", method="DELETE") is None
        assert request(a, "peers") == []


@pytest.mark.skipif(
    not os.getenv("COMPUTESHARE_TEST_MDNS_IP"),
    reason="requires a multicast-capable IPv4 interface",
)
def test_mdns_join_leave_and_persistent_rejoin(tmp_path):
    with run_node(tmp_path, "a", mdns=True) as (a, a_id):
        with run_node(tmp_path, "b", mdns=True) as (b, b_id):
            wait_for(lambda: request(a, "peers"), lambda peers: [p["node_id"] for p in peers] == [b_id])
            wait_for(lambda: request(b, "peers"), lambda peers: [p["node_id"] for p in peers] == [a_id])
            with run_node(tmp_path, "c", mdns=True) as (_, c_id):
                wait_for(lambda: request(a, "peers"),
                         lambda peers: len(peers) == 2 and {p["node_id"] for p in peers} == {b_id, c_id})
        wait_for(lambda: request(a, f"peers/{b_id}"), lambda peer: peer["status"] == "offline")
        with run_node(tmp_path, "b", mdns=True) as (port, restarted_id):
            assert restarted_id == b_id
            wait_for(lambda: request(a, f"peers/{b_id}"),
                     lambda peer: peer["status"] == "discovered" and peer["port"] == port)
