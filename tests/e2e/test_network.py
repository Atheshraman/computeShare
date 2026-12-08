import hmac
import json
import time
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from uuid import uuid4

import httpx
import pytest
from websockets.sync.client import connect

from .test_discovery import request, run_node, wait_for

SECRET = "isolated-test-cluster-secret-for-phase-three"
SIGNATURE = "X-ComputeShare-Signature"
SETTINGS = {
    "COMPUTESHARE_PEER_SECRET": SECRET,
    "COMPUTESHARE_ALLOW_LEGACY_PEER_SECRET": "true",
    "COMPUTESHARE_HEARTBEAT_INTERVAL": "0.25",
    "COMPUTESHARE_PEER_TIMEOUT": "0.3",
}


def sign(direction, body):
    return hmac.digest(SECRET.encode(), direction + body, "sha256").hex()


def add_peer(port, peer_port):
    return request(
        port, "peers/connect", method="POST",
        payload={"host": "127.0.0.1", "port": peer_port},
    )


def wait_for_state(port, peer_id, state):
    wait_for(
        lambda: request(port, "network/peers"),
        lambda peers: {"node_id": peer_id, "state": state} in peers,
    )


def next_event(socket, event_type):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        event = json.loads(socket.recv(timeout=max(0, deadline - time.monotonic())))
        if event["type"] == event_type:
            return event
    pytest.fail(f"No {event_type} event received")


def test_bidirectional_messages_and_reconnection(tmp_path):
    with run_node(tmp_path, "a", settings=SETTINGS) as (a_port, a_id):
        with run_node(tmp_path, "b", settings=SETTINGS) as (b_port, b_id):
            add_peer(a_port, b_port)
            add_peer(b_port, a_port)
            wait_for_state(a_port, b_id, "AVAILABLE")
            wait_for_state(b_port, a_id, "AVAILABLE")
            with (
                connect(f"ws://127.0.0.1:{a_port}/api/v1/network/events", proxy=None) as a_socket,
                connect(f"ws://127.0.0.1:{b_port}/api/v1/network/events", proxy=None) as b_socket,
            ):
                for source, target, socket in ((a_port, b_id, b_socket), (b_port, a_id, a_socket)):
                    assert json.loads(socket.recv(timeout=3)) == {"type": "ready"}
                    ack = request(source, f"network/peers/{target}/ping", method="POST")
                    message = next_event(socket, "message")["message"]
                    assert message["message_id"] == ack["message_id"]
                    assert message["receiver_id"] == target == ack["sender_id"]

        wait_for_state(a_port, b_id, "OFFLINE")
        with run_node(tmp_path, "b", settings=SETTINGS, port=b_port) as (_, restarted_id):
            assert restarted_id == b_id
            wait_for_state(a_port, b_id, "AVAILABLE")
            ack = request(a_port, f"network/peers/{b_id}/ping", method="POST")
            assert ack["sender_id"] == b_id


def test_signed_message_validation_and_deduplication(tmp_path):
    with run_node(tmp_path, "receiver", settings=SETTINGS) as (port, node_id):
        url = f"http://127.0.0.1:{port}/api/v1/network/messages"
        with connect(f"ws://127.0.0.1:{port}/api/v1/network/events", proxy=None) as socket:
            assert json.loads(socket.recv(timeout=3)) == {"type": "ready"}
            message = {
                "protocol_version": "1.0", "message_id": str(uuid4()),
                "sender_id": str(uuid4()), "receiver_id": node_id, "message_type": "PING",
                "timestamp": datetime.now(UTC).isoformat(), "payload": {},
            }

            def post(value, authenticated=True):
                body = json.dumps(value).encode()
                headers = {SIGNATURE: sign(b"request:", body)} if authenticated else {}
                return httpx.post(url, content=body, headers=headers, trust_env=False)

            assert post(message, authenticated=False).status_code == 401
            assert httpx.post(url, content=b"{}", headers={SIGNATURE: "0" * 64},
                              trust_env=False).status_code == 401
            assert post(message | {"payload": {"unexpected": "field"}}).status_code == 422
            assert post(message | {"protocol_version": "99"}).status_code == 409
            stale = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
            assert post(message | {"timestamp": stale}).status_code == 409
            first = post(message)
            duplicate = post(message)
            assert first.status_code == duplicate.status_code == 200
            assert first.content == duplicate.content
            assert first.headers[SIGNATURE] == sign(b"response:", first.content)
            assert post(message | {"message_type": "HEARTBEAT"}).status_code == 409
            assert next_event(socket, "message")["message"]["message_id"] == message["message_id"]
            with pytest.raises(TimeoutError):
                socket.recv(timeout=0.4)


def test_delayed_http_response_is_retried_with_same_id(tmp_path):
    peer_id = str(uuid4())
    attempts = []

    class DelayedPeer(BaseHTTPRequestHandler):
        def send_json(self, value, *, signed=False):
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if signed:
                self.send_header(SIGNATURE, sign(b"response:", body))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.endswith("/version"):
                self.send_json({"protocol_version": "1.0"})
            else:
                self.send_json({"node_id": peer_id, "node_name": "delayed-peer"})

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            assert self.headers[SIGNATURE] == sign(b"request:", body)
            message = json.loads(body)
            if message["message_type"] == "PING":
                attempts.append(body)
                if len(attempts) == 1:
                    time.sleep(1)
                    return
            self.send_json({
                "message_id": message["message_id"], "sender_id": peer_id,
                "receiver_id": message["sender_id"],
            }, signed=True)

    with ThreadingHTTPServer(("127.0.0.1", 0), DelayedPeer) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with run_node(tmp_path, "sender", settings=SETTINGS) as (port, _):
                add_peer(port, server.server_port)
                ack = request(port, f"network/peers/{peer_id}/ping", method="POST")
                assert len(attempts) == 2 and attempts[0] == attempts[1]
                assert ack["message_id"] == json.loads(attempts[0])["message_id"]
        finally:
            server.shutdown()
            thread.join(timeout=5)
