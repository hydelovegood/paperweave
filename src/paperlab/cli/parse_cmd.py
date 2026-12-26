from __future__ import annotations

import json
import logging
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from paperlab.config import PaperLabSettings, load_settings
from paperlab.parsing.pipeline import parse_and_persist
from paperlab.storage.db import db_connection
from paperlab.storage.task_runs import format_task_error, record_task_run

log = logging.getLogger(__name__)

_DEFAULT_PARSE_AND_PERSIST = parse_and_persist
_SQLITE_IN_CHUNK_SIZE = 500


@dataclass(frozen=True, slots=True)
class ParseResult:
    completed: list[int] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _PaperParseInput:
    primary_file_path: Path | None
    initial_metadata: dict


def parse_path(
    project_root: Path | str,
    paper_ids: list[int] | None = None,
    *,
    changed: bool = True,
    all_: bool = False,
    force: bool = False,
    fail_fast: bool = False,
    concurrency: int = 1,
    force_pubmed_arxiv: bool = False,
) -> ParseResult:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")

    root = Path(project_root).expanduser().resolve()
    settings = load_settings(root, require_prompts=False)
    db_path = (root / settings.database.path).resolve()

    target_ids, paper_inputs = _prepare_parse_batch(
        db_path,
        paper_ids=paper_ids,
        changed=changed,
        all_=all_,
        force=force,
    )

    if not target_ids:
        log.info("No papers to parse.")
        return ParseResult(completed=[], failed=[])

    if concurrency > 1:
        if fail_fast:
            return _parse_parallel_fail_fast(
                root=root,
                db_path=db_path,
                settings=settings,
                target_ids=target_ids,
                paper_inputs=paper_inputs,
                concurrency=concurrency,
                force_pubmed_arxiv=force_pubmed_arxiv,
            )
        return _parse_parallel_collect(
            root=root,
            db_path=db_path,
            settings=settings,
            target_ids=target_ids,
            paper_inputs=paper_inputs,
            concurrency=concurrency,
            force_pubmed_arxiv=force_pubmed_arxiv,
        )

    completed: list[int] = []
    failed: list[int] = []

    for paper_id in target_ids:
        ok = _parse_one_paper(
            root=root,
            db_path=db_path,
            settings=settings,
            paper_id=paper_id,
            paper_input=paper_inputs.get(paper_id),
            fail_fast=fail_fast,
            force_pubmed_arxiv=force_pubmed_arxiv,
        )
        if ok:
            completed.append(paper_id)
        else:
            failed.append(paper_id)

    return ParseResult(completed=completed, failed=failed)


def _parse_parallel_collect(
    *,
    root: Path,
    db_path: Path,
    settings: PaperLabSettings,
    target_ids: list[int],
    paper_inputs: dict[int, _PaperParseInput],
    concurrency: int,
    force_pubmed_arxiv: bool,
) -> ParseResult:
    completed: list[int] = []
    failed: list[int] = []

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures: list[tuple[int, Future[bool]]] = [
            (
                paper_id,
                pool.submit(
                    _parse_one_paper,
                    root=root,
                    db_path=db_path,
                    settings=settings,
                    paper_id=paper_id,
                    paper_input=paper_inputs.get(paper_id),
                    fail_fast=False,
                    force_pubmed_arxiv=force_pubmed_arxiv,
                ),
            )
            for paper_id in target_ids
        ]
        for paper_id, future in futures:
            if future.result():
                completed.append(paper_id)
            else:
                failed.append(paper_id)

    return ParseResult(completed=completed, failed=failed)


def _parse_parallel_fail_fast(
    *,
    root: Path,
    db_path: Path,
    settings: PaperLabSettings,
    target_ids: list[int],
    paper_inputs: dict[int, _PaperParseInput],
    concurrency: int,
    force_pubmed_arxiv: bool,
) -> ParseResult:
    pending_iter = iter(target_ids)
    in_flight: dict[Future[bool], int] = {}

    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        for _ in range(min(concurrency, len(target_ids))):
            paper_id = next(pending_iter)
            fut = pool.submit(
                _parse_one_paper,
                root=root,
                db_path=db_path,
                settings=settings,
                paper_id=paper_id,
                paper_input=paper_inputs.get(paper_id),
                fail_fast=True,
                force_pubmed_arxiv=force_pubmed_arxiv,
            )
            in_flight[fut] = paper_id

        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                in_flight.pop(fut)
                fut.result()
                next_id = next(pending_iter, None)
                if next_id is not None:
                    new_fut = pool.submit(
                        _parse_one_paper,
                        root=root,
                        db_path=db_path,
                        settings=settings,
                        paper_id=next_id,
                        paper_input=paper_inputs.get(next_id),
                        fail_fast=True,
                        force_pubmed_arxiv=force_pubmed_arxiv,
                    )
                    in_flight[new_fut] = next_id
    except Exception:
        for fut in in_flight:
            fut.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

    return ParseResult(completed=list(target_ids), failed=[])


def _parse_one_paper(
    *,
    root: Path,
    db_path: Path,
    settings: PaperLabSettings,
    paper_id: int,
    paper_input: _PaperParseInput | None,
    fail_fast: bool,
    force_pubmed_arxiv: bool,
) -> bool:
    started_at = datetime.now(timezone.utc).isoformat()
    try:
        input_path = paper_input.primary_file_path if paper_input is not None else None
        if input_path is None:
            raise FileNotFoundError(f"No primary file for paper {paper_id}")
        if parse_and_persist is _DEFAULT_PARSE_AND_PERSIST:
            parse_and_persist(
                root,
                paper_id,
                input_path,
                deepxiv_token=settings.secrets.deepxiv_token,
                settings=settings,
                initial_metadata=paper_input.initial_metadata if paper_input is not None else None,
                force_pubmed_arxiv=force_pubmed_arxiv,
                started_at=started_at,
            )
        else:
            parse_and_persist(
                root,
                paper_id,
                input_path,
                deepxiv_token=settings.secrets.deepxiv_token,
            )
            ended_at = datetime.now(timezone.utc).isoformat()
            record_task_run(
                db_path,
                "parse",
                "paper",
                str(paper_id),
                None,
                "done",
                None,
                started_at,
                ended_at,
            )
        log.info("Parsed paper %d", paper_id)
        return True
    except Exception as exc:
        _mark_parse_failed(
            db_path,
            paper_id,
            started_at=started_at,
            error_message=format_task_error(exc),
        )
        log.warning("Failed to parse paper %d: %s", paper_id, exc)
        if fail_fast:
            raise
        return False


def _prepare_parse_batch(
    db_path: Path,
    *,
    paper_ids: list[int] | None,
    changed: bool,
    all_: bool,
    force: bool,
) -> tuple[list[int], dict[int, _PaperParseInput]]:
    with db_connection(db_path) as conn:
        if paper_ids:
            target_ids = list(paper_ids)
        elif all_:
            rows = conn.execute(
                """
                SELECT DISTINCT p.id
                FROM papers p
                JOIN paper_files pf ON pf.paper_id = p.id
                ORDER BY p.id
                """
            ).fetchall()
            target_ids = [row[0] for row in rows]
        elif changed:
            rows = conn.execute(
                """
                SELECT DISTINCT p.id
                FROM papers p
                JOIN paper_files pf ON pf.paper_id = p.id
                WHERE p.parse_status IN ('pending', 'stale', 'failed')
                ORDER BY p.id
                """
            ).fetchall()
            target_ids = [row[0] for row in rows]
        else:
            return [], {}

        if not target_ids:
            return [], {}

        if force:
            now = datetime.now(timezone.utc).isoformat()
            for paper_id in target_ids:
                conn.execute(
                    "UPDATE papers SET parse_status = 'stale', updated_at = ? WHERE id = ?",
                    (now, paper_id),
                )
            conn.commit()

        unique_ids = list(dict.fromkeys(target_ids))
        metadata_by_id: dict[int, dict] = {}
        primary_path_by_id: dict[int, Path] = {}

        for start in range(0, len(unique_ids), _SQLITE_IN_CHUNK_SIZE):
            chunk = unique_ids[start : start + _SQLITE_IN_CHUNK_SIZE]
            placeholders = ",".join("?" for _ in chunk)

            meta_rows = conn.execute(
                f"""
                SELECT id, pmid, pmcid, journal, mesh_terms, publication_type, doi, canonical_title
                FROM papers
                WHERE id IN ({placeholders})
                """,
                chunk,
            ).fetchall()
            for row in meta_rows:
                metadata_by_id[row[0]] = {
                    "pmid": row[1],
                    "pmcid": row[2],
                    "journal": row[3],
                    "mesh_terms": json.loads(row[4]) if row[4] else None,
                    "publication_type": row[5],
                    "doi": row[6],
                    "title": row[7],
                }

            file_rows = conn.execute(
                f"""
                SELECT pf.paper_id, f.path
                FROM files f
                JOIN paper_files pf ON pf.file_id = f.id
                WHERE pf.paper_id IN ({placeholders})
                ORDER BY pf.paper_id ASC, pf.is_primary DESC, f.id ASC
                """,
                chunk,
            ).fetchall()
            for paper_id, path_str in file_rows:
                if paper_id not in primary_path_by_id:
                    primary_path_by_id[paper_id] = Path(path_str)

    inputs = {
        pid: _PaperParseInput(
            primary_file_path=primary_path_by_id.get(pid),
            initial_metadata=metadata_by_id.get(pid, {}),
        )
        for pid in unique_ids
    }
    return target_ids, inputs


def select_papers_for_parse(db_path: Path | str) -> list[int]:
    db = Path(db_path).expanduser().resolve()
    with db_connection(db) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT p.id
            FROM papers p
            JOIN paper_files pf ON pf.paper_id = p.id
            WHERE p.parse_status IN ('pending', 'stale', 'failed')
            ORDER BY p.id
            """
        ).fetchall()
    return [row[0] for row in rows]


def _mark_parse_failed(
    db_path: Path,
    paper_id: int,
    *,
    started_at: str | None = None,
    error_message: str | None = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with db_connection(db_path) as conn:
        conn.execute(
            "UPDATE papers SET parse_status = 'failed', updated_at = ? WHERE id = ?",
            (now, paper_id),
        )
        conn.execute(
            """
            INSERT INTO task_runs (task_name, target_type, target_id, model_name, status, input_hash, started_at, ended_at, log_path, error_message)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "parse",
                "paper",
                str(paper_id),
                None,
                "failed",
                None,
                started_at or now,
                now,
                None,
                error_message,
            ),
        )
        conn.commit()
