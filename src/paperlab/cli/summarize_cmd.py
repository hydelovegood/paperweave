from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests
from openai import APIConnectionError, APIError, APITimeoutError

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


def prepare_summary_targets(
    db_path: Path,
    paper_ids: list[int] | None = None,
    *,
    changed: bool = True,
    all_: bool = False,
    force: bool = False,
) -> list[int]:
    if paper_ids:
        target_ids = list(paper_ids)
    elif all_:
        target_ids = _select_all_parsed(db_path)
    elif changed:
        target_ids = select_papers_for_summary(db_path)
    else:
        target_ids = []
    if force and target_ids:
        _mark_pending(db_path, target_ids)
    if not target_ids:
        log.info("No papers to summarize.")
    return target_ids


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

    target_ids = prepare_summary_targets(
        db_path,
        paper_ids=paper_ids,
        changed=changed,
        all_=all_,
        force=force,
    )
    if not target_ids:
        return []

    if concurrency > 1:
        pool = ThreadPoolExecutor(max_workers=concurrency)
        cancel_pending = False
        completed_indices: set[int] = set()
        try:
            future_to_index = {
                pool.submit(_try_summarize, root, pid, fail_fast): idx
                for idx, pid in enumerate(target_ids)
            }
            for future in as_completed(future_to_index):
                done = future.result()
                if done is not None:
                    completed_indices.add(future_to_index[future])
        except BaseException:
            cancel_pending = True
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=cancel_pending)
        return [pid for idx, pid in enumerate(target_ids) if idx in completed_indices]

    completed = []
    for pid in target_ids:
        done = _try_summarize(root, pid, fail_fast)
        if done is not None:
            completed.append(done)
    return completed


def _try_summarize(root: Path, pid: int, fail_fast: bool) -> int | None:
    try:
        summarize_paper(root, pid)
        log.info("Summarized paper %d", pid)
        return pid
    except _WORKER_ERRORS as exc:
        log.warning("Failed to summarize paper %d: %s", pid, exc)
        if fail_fast:
            raise
        return None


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
