import json
import secrets
import ssl
from datetime import UTC, datetime, timedelta
from ipaddress import ip_address
from time import sleep, time
from uuid import uuid4

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from app.network import SIGNATURE
from app.distributed.worker import ENVELOPE_HEADER, WorkerRequest, signed_request
from app.security import PEER_HEADER, sign

from .test_discovery import run_node, wait_for


@pytest.fixture
def certificates(tmp_path):
    now = datetime.now(UTC)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ComputeShare test CA")])

    def certificate(subject, public_key):
        return (x509.CertificateBuilder().subject_name(subject).issuer_name(ca_name)
                .public_key(public_key).serial_number(x509.random_serial_number())
                .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=1)))

    ca = certificate(ca_name, ca_key.public_key()).add_extension(
        x509.BasicConstraints(ca=True, path_length=0), critical=True,
    ).sign(ca_key, SHA256())
    ca_file = tmp_path / "ca.pem"
    ca_file.write_bytes(ca.public_bytes(Encoding.PEM))

    def settings(name, **extra):
        key = ec.generate_private_key(ec.SECP256R1())
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
        leaf = (certificate(subject, key.public_key())
                .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip_address("127.0.0.1"))]), critical=False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .sign(ca_key, SHA256()))
        cert_file, key_file = tmp_path / f"{name}.pem", tmp_path / f"{name}.key"
        cert_file.write_bytes(leaf.public_bytes(Encoding.PEM))
        key_file.write_bytes(key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
        return {
            "COMPUTESHARE_TLS_CERT_FILE": str(cert_file), "COMPUTESHARE_TLS_KEY_FILE": str(key_file),
            "COMPUTESHARE_TLS_CA_FILE": str(ca_file), "COMPUTESHARE_HEARTBEAT_INTERVAL": "0.25", **extra,
        }

    return ssl.create_default_context(cafile=str(ca_file)), settings


def client(port, tls):
    return httpx.Client(base_url=f"https://127.0.0.1:{port}/api/v1", verify=tls, trust_env=False, timeout=5)


def ping(sender, receiver, token):
    body = json.dumps({
        "protocol_version": "1.0", "message_id": str(uuid4()), "sender_id": sender,
        "receiver_id": receiver, "message_type": "PING",
        "timestamp": datetime.now(UTC).isoformat(), "payload": {},
    }).encode()
    return {"content": body, "headers": {PEER_HEADER: sender, SIGNATURE: sign(token.encode(), b"request:", body)}}


def test_tls_pairing_job_revocation_and_persistent_replay_protection(tmp_path, certificates):
    tls, settings = certificates
    a_settings, b_settings = settings("a"), settings("b")
    token = secrets.token_urlsafe(32)
    with run_node(tmp_path, "secure-a", settings=a_settings) as (a, a_id), client(a, tls) as coordinator:
        with run_node(tmp_path, "secure-b", settings=b_settings) as (b, b_id), client(b, tls) as worker:
            with httpx.Client(verify=True, trust_env=False, timeout=3) as untrusted:
                with pytest.raises(httpx.ConnectError):
                    untrusted.get(f"https://127.0.0.1:{b}/api/v1/health")
            packet = ping(a_id, b_id, token)
            assert worker.post("/network/messages", **packet).status_code == 403
            for operator, peer in ((coordinator, b_id), (worker, a_id)):
                approval = operator.put(f"/security/peers/{peer}", json={"token": token})
                assert approval.status_code == 200
                assert token not in approval.text
            assert worker.post("/network/messages", **ping(a_id, b_id, secrets.token_urlsafe(32))).status_code == 401
            assert worker.post("/network/messages", **packet).status_code == 200
            assert worker.post("/network/messages", **packet).status_code == 409
            assert worker.post("/network/messages", content=b"x" * 4097, headers=packet["headers"]).status_code == 413
            assert worker.put(
                f"/security/peers/{a_id}", content=iter((b"x" * 4096, b"x" * 4097)),
            ).status_code == 413
            assert worker.post("/jobs", headers={"Origin": "https://unauthorized.example"}, json={}).status_code == 403
            assert worker.post("/jobs", headers={"Host": "unauthorized.example"}, json={}).status_code == 403
            assert worker.post("/tasks", json={"kind": "command", "command": "unsupported"}).status_code == 422
            unsupported = b'{"kind":"command"}'
            envelope = WorkerRequest(
                request_id=str(uuid4()), sender_id=a_id, receiver_id=b_id, operation="submit",
                timestamp=datetime.now(UTC), lease_until=time() + 30, attempt={
                    "job_id": str(uuid4()), "task_id": str(uuid4()), "attempt_id": str(uuid4()),
                    "input_sha256": "0" * 64,
                },
            ).model_dump_json()
            assert worker.post("/worker/tasks", content=unsupported, headers={
                PEER_HEADER: a_id, ENVELOPE_HEADER: envelope,
                SIGNATURE: sign(token.encode(), b"worker:request:", signed_request(envelope, unsupported)),
            }).status_code == 422

            assert coordinator.post("/peers/connect", json={"host": "127.0.0.1", "port": b}).status_code == 200
            wait_for(lambda: coordinator.get("/network/peers").json(),
                     lambda peers: {"node_id": b_id, "state": "AVAILABLE"} in peers)
            job = coordinator.post("/jobs", json={
                "include_local": False, "tasks": [{"kind": "math", "operation": "multiply", "left": 6, "right": 7}],
            })
            assert job.status_code == 202, job.text
            job_id = job.json()["id"]
            wait_for(lambda: coordinator.get(f"/jobs/{job_id}").json(), lambda row: row["status"] == "completed")
            assert coordinator.get(f"/jobs/{job_id}/result").json()["results"][0]["result"]["value"] == 42

        with run_node(tmp_path, "secure-b", port=b, settings=b_settings) as (_, restarted), client(b, tls) as worker:
            assert restarted == b_id
            assert worker.post("/network/messages", **packet).status_code == 409
            assert worker.delete(f"/security/peers/{a_id}").status_code == 200
            assert worker.post("/network/messages", **ping(a_id, b_id, token)).status_code == 403
            assert worker.put(f"/security/peers/{a_id}", json={"token": token, "ttl_seconds": 1}).status_code == 200
            sleep(1.1)
            assert worker.post("/network/messages", **ping(a_id, b_id, token)).status_code == 403
            audit = worker.get("/security/audit").json()
            assert {"peer_approved", "peer_revoked", "replay_rejected", "http_403", "http_413"} <= {
                event["action"] for event in audit
            }
            assert token not in json.dumps(audit)


def test_tls_rate_limit(tmp_path, certificates):
    tls, settings = certificates
    with run_node(tmp_path, "limited", settings=settings(
        "limited", COMPUTESHARE_SECURITY_REQUESTS_PER_MINUTE="4",
    )) as (port, _), client(port, tls) as operator:
        statuses = [operator.get("/health").status_code for _ in range(5)]
        assert statuses == [200, 200, 200, 429, 429]
