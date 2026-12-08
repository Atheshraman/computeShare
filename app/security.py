import hashlib
import hmac
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, time
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field, SecretStr
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

PEER_HEADER = "X-ComputeShare-Peer"
WINDOW = 60
MAX_NONCES = 32768
MAX_AUDIT = 4096
MIB = 1024 * 1024
router = APIRouter(prefix="/api/v1/security")


def sign(key: bytes, purpose: bytes, body: bytes) -> str:
    return hmac.new(key, purpose + body, hashlib.sha256).hexdigest()


def matches(key: bytes, purpose: bytes, body: bytes, signature: str) -> bool:
    return hmac.compare_digest(sign(key, purpose, body).encode(), signature.encode())


def local_operator(connection) -> bool:
    return (
        connection.client is not None
        and connection.client.host in ("127.0.0.1", "::1")
        and connection.url.hostname in ("127.0.0.1", "::1", "localhost")
    )


class Approval(BaseModel):
    token: SecretStr = Field(min_length=43, max_length=128)
    ttl_seconds: int = Field(default=86400, ge=1, le=2_592_000)


class SecurityStore:
    def __init__(self, data_dir: Path, limit: int):
        directory = data_dir / "security"
        directory.mkdir(mode=0o700, exist_ok=True)
        path = directory / "credentials.sqlite3"
        self.db = sqlite3.connect(path)
        if os.name != "nt":
            path.chmod(0o600)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS approvals (
                peer_id TEXT PRIMARY KEY, key BLOB NOT NULL, expires_at REAL NOT NULL, revoked INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS nonces (
                scope TEXT NOT NULL, peer_id TEXT NOT NULL, nonce TEXT NOT NULL, expires_at REAL NOT NULL,
                PRIMARY KEY(scope, peer_id, nonce)
            );
            CREATE INDEX IF NOT EXISTS nonce_expiry ON nonces(expires_at);
            CREATE TABLE IF NOT EXISTS audit (
                id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, action TEXT NOT NULL,
                source TEXT, detail TEXT
            );
        """)
        self.limit = limit
        self.window_started = monotonic()
        self.requests: dict[str, int] = {}

    def key_for(self, peer_id: UUID) -> bytes | None:
        row = self.db.execute(
            "SELECT key FROM approvals WHERE peer_id=? AND revoked=0 AND expires_at>?",
            (str(peer_id), time()),
        ).fetchone()
        return row["key"] if row is not None else None

    def approve(self, peer_id: UUID, key: bytes, ttl: int) -> None:
        with self.db:
            if self.db.execute("SELECT 1 FROM approvals WHERE key=? AND peer_id!=?", (key, str(peer_id))).fetchone():
                raise HTTPException(409, "Use a different credential for each pairing")
            self.db.execute(
                "INSERT INTO approvals (peer_id, key, expires_at, revoked) VALUES (?, ?, ?, 0) "
                "ON CONFLICT(peer_id) DO UPDATE SET key=excluded.key, expires_at=excluded.expires_at, revoked=0",
                (str(peer_id), key, time() + ttl),
            )
        self.audit("peer_approved", detail=str(peer_id))

    def revoke(self, peer_id: UUID) -> bool:
        with self.db:
            changed = self.db.execute(
                "UPDATE approvals SET revoked=1, key=x'' WHERE peer_id=? AND revoked=0", (str(peer_id),)
            ).rowcount
        if changed:
            self.audit("peer_revoked", detail=str(peer_id))
        return bool(changed)

    def approvals(self) -> list[dict]:
        return [
            {
                "peer_id": row["peer_id"],
                "expires_at": datetime.fromtimestamp(row["expires_at"], UTC),
                "status": "revoked" if row["revoked"] else ("expired" if row["expires_at"] <= time() else "approved"),
            }
            for row in self.db.execute("SELECT peer_id, expires_at, revoked FROM approvals ORDER BY peer_id")
        ]

    def nonce(self, scope: str, peer: UUID, nonce: UUID) -> None:
        now = time()
        args = (scope, str(peer), str(nonce))
        with self.db:
            self.db.execute("DELETE FROM nonces WHERE expires_at <= ?", (now,))
            if self.db.execute(
                "SELECT 1 FROM nonces WHERE scope=? AND peer_id=? AND nonce=?", args,
            ).fetchone():
                replay = True
            else:
                replay = False
                if self.db.execute("SELECT count(*) FROM nonces").fetchone()[0] >= MAX_NONCES:
                    raise HTTPException(503, "Replay protection capacity reached")
                self.db.execute("INSERT INTO nonces VALUES (?, ?, ?, ?)", (*args, now + 2 * WINDOW))
        if replay:
            self.audit("replay_rejected", detail=str(peer))
            raise HTTPException(409, "Replay rejected")

    def allowed(self, source: str) -> bool:
        now = monotonic()
        if now - self.window_started >= WINDOW:
            self.window_started = now
            self.requests.clear()
        if source not in self.requests and len(self.requests) >= 4096:
            return False
        count = self.requests.get(source, 0)
        if count >= self.limit:
            return False
        self.requests[source] = count + 1
        return True

    def audit(self, action: str, source: str | None = None, detail: str | None = None) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO audit (timestamp, action, source, detail) VALUES (?, ?, ?, ?)",
                (datetime.now(UTC).isoformat(), action, source, detail),
            )
            self.db.execute("DELETE FROM audit WHERE id <= (SELECT max(id) FROM audit) - ?", (MAX_AUDIT,))

    def close(self) -> None:
        self.db.close()


def body_limit(path: str) -> int:
    if path.rstrip("/") == "/api/v1/jobs":
        return 4 * MIB
    if path.rstrip("/") in ("/api/v1/tasks", "/api/v1/worker/tasks"):
        return MIB
    if path.rstrip("/") == "/api/v1/network/messages":
        return 4096
    return 8192


class SecurityMiddleware:
    def __init__(self, app, hardened: bool):
        self.app = app
        self.hardened = hardened

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        store = scope["app"].state.security
        path = scope["path"]
        source = scope["client"][0] if scope.get("client") else "unknown"
        limit = body_limit(path)
        received = 0
        audited = False

        async def deny(status, reason, headers=None):
            store.audit(f"http_{status}", source, path[:200])
            await JSONResponse({"error": {"message": reason}}, status_code=status, headers=headers)(
                scope, receive, send,
            )

        # An exhausted client cannot fill or churn the audit log with repeated 429s.
        if self.hardened and not store.allowed(source):
            if store.requests.get(source) == store.limit:
                store.requests[source] += 1
                await deny(429, "Request rate limit exceeded", {"Retry-After": str(WINDOW)})
            else:
                await JSONResponse(
                    {"error": {"message": "Request rate limit exceeded"}}, status_code=429,
                    headers={"Retry-After": str(WINDOW)},
                )(scope, receive, send)
            return
        declared = Headers(scope=scope).get("content-length")
        if declared is not None and (not declared.isascii() or not declared.isdecimal() or len(declared) > 10):
            await deny(400, "Invalid Content-Length")
            return
        if declared and int(declared) > limit:
            await deny(413, "Request body too large")
            return

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "Request body too large")
            return message

        async def audited_send(message):
            nonlocal audited
            if message["type"] == "http.response.start" and message["status"] in (401, 403, 413, 429):
                if not audited:
                    store.audit(f"http_{message['status']}", source, path[:200])
                    audited = True
            await send(message)

        await self.app(scope, limited_receive, audited_send)


def admin(request: Request) -> SecurityStore:
    if not local_operator(request) or request.headers.get("origin"):
        raise HTTPException(403, "Local operator request required")
    if not request.app.state.network.hardened:
        raise HTTPException(409, "Pairing requires TLS mode")
    return request.app.state.security


@router.get("/peers")
async def approved_peers(request: Request) -> list[dict]:
    return admin(request).approvals()


@router.put("/peers/{peer_id}")
async def approve_peer(peer_id: UUID, approval: Approval, request: Request) -> dict:
    store = admin(request)
    network = request.app.state.network
    if peer_id == network.discovery.node.node_id:
        raise HTTPException(422, "Cannot pair a node with itself")
    token = approval.token.get_secret_value()
    if not token.isascii() or not token.isprintable() or not token.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(422, "Pairing token must use URL-safe characters")
    store.approve(peer_id, token.encode(), approval.ttl_seconds)
    network.reset_peer(peer_id)
    return {"peer_id": peer_id, "status": "approved"}


@router.delete("/peers/{peer_id}")
async def revoke_peer(peer_id: UUID, request: Request) -> dict:
    if not admin(request).revoke(peer_id):
        raise HTTPException(404, "Approval not found")
    request.app.state.network.reset_peer(peer_id)
    return {"peer_id": peer_id, "status": "revoked"}


@router.get("/audit")
async def audit_log(request: Request, limit: int = Query(50, ge=1, le=100)) -> list[dict]:
    store = admin(request)
    return [dict(row) for row in store.db.execute(
        "SELECT timestamp, action, source, detail FROM audit ORDER BY id DESC LIMIT ?", (limit,),
    )]
