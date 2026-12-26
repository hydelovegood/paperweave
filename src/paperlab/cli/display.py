from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import click

from paperlab.storage.db import db_connection

_ECHO_LOCK = threading.Lock()
_SQLITE_CHUNK_SIZE = 500


def truncate_label(text: str, max_len: int = 60) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    if max_len < 4:
        return cleaned[:max_len]
    return f"{cleaned[: max_len - 3].rstrip()}..."


def resolve_paper_labels(
    db_path: Path | str,
    paper_ids: Sequence[int],
    *,
    max_len: int = 60,
) -> dict[int, str]:
    unique_ids = list(dict.fromkeys(paper_ids))
    if not unique_ids:
        return {}

    labels: dict[int, str] = {pid: f"paper #{pid}" for pid in unique_ids}
    db = Path(db_path).expanduser().resolve()
    if not db.exists():
        return labels

    with db_connection(db) as conn:
        for offset in range(0, len(unique_ids), _SQLITE_CHUNK_SIZE):
            chunk = unique_ids[offset : offset + _SQLITE_CHUNK_SIZE]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"""
                SELECT
                    p.id,
                    p.canonical_title,
                    (
                        SELECT f.filename
                        FROM paper_files pf
                        JOIN files f ON f.id = pf.file_id
                        WHERE pf.paper_id = p.id
                        ORDER BY pf.is_primary DESC, f.id ASC
                        LIMIT 1
                    ) AS primary_filename
                FROM papers p
                WHERE p.id IN ({placeholders})
                """,
                tuple(chunk),
            ).fetchall()
            for paper_id, canonical_title, primary_filename in rows:
                title = (canonical_title or "").strip()
                filename = (primary_filename or "").strip()
                if title:
                    labels[paper_id] = truncate_label(title, max_len=max_len)
                elif filename:
                    labels[paper_id] = truncate_label(filename, max_len=max_len)

    return labels


def resolve_paper_label(
    db_path: Path | str,
    paper_id: int,
    *,
    max_len: int = 60,
) -> str:
    return resolve_paper_labels(db_path, [paper_id], max_len=max_len)[paper_id]


def format_paper_ref(paper_id: int, label: str) -> str:
    if label == f"paper #{paper_id}":
        return label
    return f"#{paper_id} {label}"


def echo_stderr(message: str) -> None:
    with _ECHO_LOCK:
        click.echo(message, err=True)


def echo_stage(stage_index: int, total_stages: int, name: str) -> None:
    echo_stderr(f"[{stage_index}/{total_stages}] {name}")


def echo_stage_count(action: str, count: int) -> None:
    echo_stderr(f"{action} {count} paper(s)...")


def echo_progress(
    index: int,
    total: int,
    paper_id: int,
    label: str,
    *,
    elapsed: float,
    status: str = "OK",
    detail: str | None = None,
) -> None:
    ref = format_paper_ref(paper_id, label)
    badge = f"{status:<4}"
    if status == "OK":
        suffix = f" - {detail}" if detail else ""
        line = f"  [{index}/{total}] {badge} {ref}{suffix} ({elapsed:.1f}s)"
    else:
        reason = f": {detail}" if detail else ""
        line = f"  [{index}/{total}] {badge} {ref} ({elapsed:.1f}s){reason}"
    echo_stderr(line)
