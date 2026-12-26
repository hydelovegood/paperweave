from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from paperlab.storage.schema import INDEX_STATEMENTS, create_all_tables, ensure_task_runs_columns

BUSY_TIMEOUT_MS = 5000

_indexed_paths: set[Path] = set()
_indexed_paths_lock = threading.Lock()


def _ensure_indexes(conn: sqlite3.Connection) -> bool:
    # Once per process per path: upgrades databases created before indexes or
    # task_runs.error_message existed. Skipped silently for databases that
    # predate init (no tables yet).
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if not tables:
            return False
        ensure_task_runs_columns(conn)
        conn.commit()
    except sqlite3.OperationalError:
        conn.rollback()
        return False

    try:
        for statement in INDEX_STATEMENTS:
            conn.execute(statement)
        conn.commit()
    except sqlite3.OperationalError:
        conn.rollback()
    return True


@contextmanager
def db_connection(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Open a connection that is always closed and commits on success.

    `with sqlite3.connect(...) as conn` alone commits/rolls back but never
    closes the connection; use this helper everywhere instead.
    """
    path = Path(db_path).expanduser().resolve()
    conn = sqlite3.connect(path)
    try:
        with _indexed_paths_lock:
            if path not in _indexed_paths and _ensure_indexes(conn):
                _indexed_paths.add(path)
        # journal_mode is persistent, so this also upgrades pre-WAL databases.
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            yield conn
    finally:
        conn.close()


def initialize_database(db_path: Path | str) -> Path:
    path = Path(db_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:
            create_all_tables(conn)
    finally:
        conn.close()

    return path
