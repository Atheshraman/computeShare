import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID, uuid4


def load_node_id(data_dir: Path) -> str:
    data_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(data_dir / "node.sqlite3")) as connection:
        with connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS identity ("
                "slot INTEGER PRIMARY KEY CHECK (slot = 1), node_id TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT INTO identity VALUES (1, ?) ON CONFLICT(slot) DO NOTHING",
                (str(uuid4()),),
            )
            row = connection.execute(
                "SELECT node_id FROM identity WHERE slot = 1"
            ).fetchone()
            return str(UUID(row[0]))
