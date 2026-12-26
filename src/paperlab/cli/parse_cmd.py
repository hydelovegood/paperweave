from __future__ import annotations

import json
import logging
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from paperlab.cli.display import (
    echo_progress,
    echo_stage_count,
    echo_stderr,
    truncate_label,
)
from paperlab.config import PaperLabSettings, load_settings
from paperlab.parsing.pipeline import parse_and_persist
from paperlab.storage.db import db_connection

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
    display_label: str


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
        echo_stderr("No papers to parse.")
        return ParseResult(completed=[], failed=[])

    total = len(target_ids)
    echo_stage_count("Parsing", total)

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

    for index, paper_id in enumerate(target_ids, start=1):
        paper_input = paper_inputs.get(paper_id)
        fallback_label = paper_input.display_label if paper_input is not None else f"paper #{paper_id}"
        display_label, elapsed, exc = _parse_one_paper(
            root=root,
            db_path=db_path,
            settings=settings,
            paper_id=paper_id,
            paper_input=paper_input,
            fallback_label=fallback_label,
            force_pubmed_arxiv=force_pubmed_arxiv,
        )
        if exc is None:
            completed.append(paper_id)
            echo_progress(
                index,
                total,
                paper_id,
                display_label,
                elapsed=elapsed,
                status="OK",
            )
        else:
            failed.append(paper_id)
            echo_progress(
                index,
                total,
                paper_id,
                display_label,
                elapsed=elapsed,
                status="WARN",
                detail=str(exc),
            )
            log.debug("Failed to parse paper %d", paper_id, exc_info=exc)
            if fail_fast:
                raise exc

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
    total = len(target_ids)
    ok_ids: set[int] = set()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_to_pid: dict[Future[tuple[str, float, Exception | None]], int] = {
            pool.submit(
                _parse_one_paper,
                root=root,
                db_path=db_path,
                settings=settings,
                paper_id=paper_id,
                paper_input=paper_inputs.get(paper_id),
                fallback_label=(
                    paper_inputs[paper_id].display_label
                    if paper_id in paper_inputs
                    else f"paper #{paper_id}"
                ),
                force_pubmed_arxiv=force_pubmed_arxiv,
            ): paper_id
            for paper_id in target_ids
        }
        for done_count, future in enumerate(as_completed(future_to_pid), start=1):
            paper_id = future_to_pid[future]
            display_label, elapsed, exc = future.result()
            if exc is None:
                ok_ids.add(paper_id)
                echo_progress(
                    done_count,
                    total,
                    paper_id,
                    display_label,
                    elapsed=elapsed,
                    status="OK",
                )
            else:
                echo_progress(
                    done_count,
                    total,
                    paper_id,
                    display_label,
                    elapsed=elapsed,
                    status="WARN",
                    detail=str(exc),
                )
                log.debug("Failed to parse paper %d", paper_id, exc_info=exc)

    completed = [paper_id for paper_id in target_ids if paper_id in ok_ids]
    failed = [paper_id for paper_id in target_ids if paper_id not in ok_ids]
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
    total = len(target_ids)
    pending_iter = iter(target_ids)
    in_flight: dict[Future[tuple[str, float, Exception | None]], int] = {}
    done_count = 0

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
                fallback_label=(
                    paper_inputs[paper_id].display_label
                    if paper_id in paper_inputs
                    else f"paper #{paper_id}"
                ),
                force_pubmed_arxiv=force_pubmed_arxiv,
            )
            in_flight[fut] = paper_id

        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                paper_id = in_flight.pop(fut)
                done_count += 1
                display_label, elapsed, exc = fut.result()
                if exc is not None:
                    echo_progress(
                        done_count,
                        total,
                        paper_id,
                        display_label,
                        elapsed=elapsed,
                        status="WARN",
                        detail=str(exc),
                    )
                    log.debug("Failed to parse paper %d", paper_id, exc_info=exc)
                    raise exc
                echo_progress(
                    done_count,
                    total,
                    paper_id,
                    display_label,
                    elapsed=elapsed,
                    status="OK",
                )
                next_id = next(pending_iter, None)
                if next_id is not None:
                    new_fut = pool.submit(
                        _parse_one_paper,
                        root=root,
                        db_path=db_path,
                        settings=settings,
                        paper_id=next_id,
                        paper_input=paper_inputs.get(next_id),
                        fallback_label=(
                            paper_inputs[next_id].display_label
                            if next_id in paper_inputs
                            else f"paper #{next_id}"
                        ),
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
    fallback_label: str,
    force_pubmed_arxiv: bool,
) -> tuple[str, float, Exception | None]:
    start = time.monotonic()
    try:
        input_path = paper_input.primary_file_path if paper_input is not None else None
        if input_path is None:
            raise FileNotFoundError(f"No primary file for paper {paper_id}")
        if parse_and_persist is _DEFAULT_PARSE_AND_PERSIST:
            parsed = parse_and_persist(
                root,
                paper_id,
                input_path,
                deepxiv_token=settings.secrets.deepxiv_token,
                settings=settings,
                initial_metadata=paper_input.initial_metadata if paper_input is not None else None,
                force_pubmed_arxiv=force_pubmed_arxiv,
            )
        else:
            parsed = parse_and_persist(
                root,
                paper_id,
                input_path,
                deepxiv_token=settings.secrets.deepxiv_token,
            )
        parsed_title = (getattr(parsed, "title", None) or "").strip()
        display_label = truncate_label(parsed_title) if parsed_title else fallback_label
        return display_label, time.monotonic() - start, None
    except Exception as exc:
        _mark_parse_failed(db_path, paper_id)
        return fallback_label, time.monotonic() - start, exc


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
        primary_filename_by_id: dict[int, str] = {}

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
                SELECT pf.paper_id, f.path, f.filename
                FROM files f
                JOIN paper_files pf ON pf.file_id = f.id
                WHERE pf.paper_id IN ({placeholders})
                ORDER BY pf.paper_id ASC, pf.is_primary DESC, f.id ASC
                """,
                chunk,
            ).fetchall()
            for paper_id, path_str, filename in file_rows:
                if paper_id not in primary_path_by_id:
                    primary_path_by_id[paper_id] = Path(path_str)
                    primary_filename_by_id[paper_id] = (filename or "").strip()

    inputs: dict[int, _PaperParseInput] = {}
    for pid in unique_ids:
        meta = metadata_by_id.get(pid, {})
        title = (meta.get("title") or "").strip()
        filename = primary_filename_by_id.get(pid, "")
        if title:
            label = truncate_label(title)
        elif filename:
            label = truncate_label(filename)
        else:
            label = f"paper #{pid}"
        inputs[pid] = _PaperParseInput(
            primary_file_path=primary_path_by_id.get(pid),
            initial_metadata=meta,
            display_label=label,
        )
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


def _mark_parse_failed(db_path: Path, paper_id: int) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with db_connection(db_path) as conn:
        conn.execute(
            "UPDATE papers SET parse_status = 'failed', updated_at = ? WHERE id = ?",
            (now, paper_id),
        )
        conn.commit()
