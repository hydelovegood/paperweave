from __future__ import annotations

import logging
import time
from pathlib import Path

from paperlab.cli.display import (
    echo_progress,
    echo_stage_count,
    echo_stderr,
    resolve_paper_labels,
)
from paperlab.config import load_settings
from paperlab.enrich.forward_citations import select_papers_for_citations, track_forward_citations

log = logging.getLogger(__name__)


def citations_forward_cmd(
    project_root: Path | str,
    paper_ids: list[int] | None = None,
    year_start: int | None = None,
    year_end: int | None = None,
    max_results: int | None = None,
) -> list[int]:
    root = Path(project_root).expanduser().resolve()
    settings = load_settings(root, require_prompts=False)
    db_path = (root / settings.database.path).resolve()

    target_ids = paper_ids or select_papers_for_citations(db_path)
    if not target_ids:
        echo_stderr("No papers for citation tracking.")
        return []

    total = len(target_ids)
    labels = resolve_paper_labels(db_path, target_ids)
    echo_stage_count("Tracking forward citations for", total)

    all_citing: list[int] = []
    for index, pid in enumerate(target_ids, start=1):
        label = labels.get(pid, f"paper #{pid}")
        start = time.monotonic()
        try:
            citing_ids = track_forward_citations(
                root, pid, year_start=year_start, year_end=year_end, max_results=max_results,
            )
            all_citing.extend(citing_ids)
            echo_progress(
                index,
                total,
                pid,
                label,
                elapsed=time.monotonic() - start,
                status="OK",
                detail=f"{len(citing_ids)} citing paper(s)",
            )
        except Exception as exc:
            echo_progress(
                index,
                total,
                pid,
                label,
                elapsed=time.monotonic() - start,
                status="WARN",
                detail=str(exc),
            )
            log.debug("Failed to track citations for paper %d", pid, exc_info=True)

    return all_citing
