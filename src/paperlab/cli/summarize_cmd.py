from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests
from openai import APIConnectionError, APIError, APITimeoutError

from paperlab.cli.display import (
    echo_progress,
    echo_stage_count,
    echo_stderr,
    resolve_paper_labels,
)
from paperlab.config import load_settings
from paperlab.llm.summary import select_papers_for_summary, summarize_paper
from paperlab.storage.db import db_connection

log = logging.getLogger(__name__)

_WORKER_ERRORS = (
    FileNotFoundError,
    ValueError,
    json.JSONDecodeError,
    APIError,
    APIConnectionError,
    APITimeoutError,
    requests.RequestException,
)


def summarize_path(
    project_root: Path | str,
    paper_ids: list[int] | None = None,
    *,
    changed: bool = True,
    all_: bool = False,
    force: bool = False,
    fail_fast: bool = False,
    concurrency: int = 1,
) -> list[int]:
    root = Path(project_root).expanduser().resolve()
    settings = load_settings(root)
    db_path = (root / settings.database.path).resolve()

    if paper_ids:
        target_ids = paper_ids
    elif all_:
        target_ids = _select_all_parsed(db_path)
    elif changed:
        target_ids = select_papers_for_summary(db_path)
    else:
        target_ids = []
    if force and target_ids:
        _mark_pending(db_path, target_ids)
    if not target_ids:
        echo_stderr("No papers to summarize.")
        return []

    total = len(target_ids)
    labels = resolve_paper_labels(db_path, target_ids)
    echo_stage_count("Summarizing", total)

    completed: list[int] = []
    if concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            future_to_pid = {
                pool.submit(_run_summarize_worker, root, pid): pid
                for pid in target_ids
            }
            for done_count, future in enumerate(as_completed(future_to_pid), start=1):
                pid = future_to_pid[future]
                label = labels.get(pid, f"paper #{pid}")
                elapsed, exc = future.result()
                if exc is None:
                    completed.append(pid)
                    echo_progress(done_count, total, pid, label, elapsed=elapsed, status="OK")
                else:
                    echo_progress(
                        done_count,
                        total,
                        pid,
                        label,
                        elapsed=elapsed,
                        status="WARN",
                        detail=str(exc),
                    )
                    log.debug("Failed to summarize paper %d", pid, exc_info=exc)
                    if fail_fast:
                        for pending in future_to_pid:
                            pending.cancel()
                        raise exc
        return completed

    for index, pid in enumerate(target_ids, start=1):
        label = labels.get(pid, f"paper #{pid}")
        elapsed, exc = _run_summarize_worker(root, pid)
        if exc is None:
            completed.append(pid)
            echo_progress(index, total, pid, label, elapsed=elapsed, status="OK")
        else:
            echo_progress(
                index,
                total,
                pid,
                label,
                elapsed=elapsed,
                status="WARN",
                detail=str(exc),
            )
            log.debug("Failed to summarize paper %d", pid, exc_info=exc)
            if fail_fast:
                raise exc
    return completed


def _run_summarize_worker(root: Path, pid: int) -> tuple[float, Exception | None]:
    start = time.monotonic()
    try:
        summarize_paper(root, pid)
        return time.monotonic() - start, None
    except _WORKER_ERRORS as exc:
        return time.monotonic() - start, exc


def _mark_pending(db_path: Path, paper_ids: list[int]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with db_connection(db_path) as conn:
        for paper_id in paper_ids:
            conn.execute(
                "UPDATE papers SET summary_status = 'stale', updated_at = ? WHERE id = ?",
                (now, paper_id),
            )
        conn.commit()


def _select_all_parsed(db_path: Path) -> list[int]:
    with db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id FROM papers
            WHERE parse_status = 'done'
              AND EXISTS (SELECT 1 FROM paper_files pf WHERE pf.paper_id = papers.id)
            ORDER BY id
            """
        ).fetchall()
    return [row[0] for row in rows]
