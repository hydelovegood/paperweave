from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from paperlab.config import load_settings
from paperlab.enrich.forward_citations import select_papers_for_citations, track_forward_citations
from paperlab.storage.db import db_connection

log = logging.getLogger(__name__)


def citations_forward_cmd(
    project_root: Path | str,
    paper_ids: list[int] | None = None,
    year_start: int | None = None,
    year_end: int | None = None,
    max_results: int | None = None,
    force: bool = False,
    concurrency: int = 1,
) -> list[int]:
    root = Path(project_root).expanduser().resolve()
    settings = load_settings(root, require_prompts=False)
    db_path = (root / settings.database.path).resolve()

    if paper_ids:
        target_ids = paper_ids
    elif force:
        target_ids = _select_all_parsed(db_path)
    else:
        target_ids = select_papers_for_citations(db_path)

    if not target_ids:
        log.info("No papers for citation tracking.")
        return []

    if concurrency > 1:
        worker_count = min(concurrency, len(target_ids))
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            results = pool.map(
                lambda pid: _track_one(root, pid, year_start, year_end, max_results, force),
                target_ids,
            )
            all_citing: list[int] = []
            for citing_ids in results:
                all_citing.extend(citing_ids)
            return all_citing

    all_citing = []
    for pid in target_ids:
        all_citing.extend(_track_one(root, pid, year_start, year_end, max_results, force))

    return all_citing


def _track_one(
    root: Path,
    pid: int,
    year_start: int | None,
    year_end: int | None,
    max_results: int | None,
    force: bool,
) -> list[int]:
    try:
        citing_ids = track_forward_citations(
            root,
            pid,
            year_start=year_start,
            year_end=year_end,
            max_results=max_results,
            force=force,
        )
        log.info("Paper %d: found %d forward citations", pid, len(citing_ids))
        return citing_ids
    except Exception as exc:
        log.warning("Failed to track citations for paper %d: %s", pid, exc)
        return []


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
