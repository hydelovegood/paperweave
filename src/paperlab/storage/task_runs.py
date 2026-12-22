from __future__ import annotations

from pathlib import Path

from paperlab.storage.db import db_connection


def is_task_completed(db_path: Path | str, task_name: str, target_id: str, input_hash: str) -> bool:
    db = Path(db_path).expanduser().resolve()
    with db_connection(db) as conn:
        row = conn.execute(
            "SELECT id FROM task_runs WHERE task_name = ? AND target_id = ? AND input_hash = ? AND status = 'done'",
            (task_name, target_id, input_hash),
        ).fetchone()
    return row is not None


def format_task_error(exc: BaseException) -> str:
    message = str(exc).strip()
    if message:
        return f"{type(exc).__name__}: {message}"
    return type(exc).__name__


def record_task_run(
    db_path: Path | str,
    task_name: str,
    target_type: str,
    target_id: str,
    model_name: str | None,
    status: str,
    input_hash: str | None,
    started_at: str,
    ended_at: str,
    log_path: str | None = None,
    error_message: str | None = None,
) -> int:
    db = Path(db_path).expanduser().resolve()
    with db_connection(db) as conn:
        cursor = conn.execute(
            """
            INSERT INTO task_runs (task_name, target_type, target_id, model_name, status, input_hash, started_at, ended_at, log_path, error_message)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task_name,
                target_type,
                target_id,
                model_name,
                status,
                input_hash,
                started_at,
                ended_at,
                log_path,
                error_message,
            ),
        )
        conn.commit()
    return cursor.lastrowid
