from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from paperlab.config import load_settings
from paperlab.storage.db import db_connection

STAGE_NAMES = ("parse", "enrich", "summary", "qa", "graph", "citation")
STAGE_COLUMNS = {
    "parse": "parse_status",
    "enrich": "enrich_status",
    "summary": "summary_status",
    "qa": "qa_status",
    "graph": "graph_status",
    "citation": "citation_status",
}
STAGE_ALIASES = {"citations": "citation"}
STAGE_SHORT_LABELS = {
    "parse": "P",
    "enrich": "E",
    "summary": "S",
    "qa": "Q",
    "graph": "G",
    "citation": "C",
}
STATUS_NAMES = ("pending", "done", "failed", "stale")
STATUS_SHORT_LABELS = {
    "pending": "pend",
    "done": "done",
    "failed": "fail",
    "stale": "stale",
}
REQUIRED_TABLES = {"papers", "task_runs"}


class InspectError(RuntimeError):
    """User-facing error raised when inspecting an uninitialized project or missing paper."""


def normalize_stage(stage: str | None) -> str | None:
    if stage is None:
        return None
    normalized = stage.strip().lower()
    normalized = STAGE_ALIASES.get(normalized, normalized)
    if normalized not in STAGE_COLUMNS:
        valid = ", ".join(STAGE_NAMES)
        raise InspectError(f"Invalid stage {stage!r}. Expected one of: {valid}.")
    return normalized


def normalize_status(status: str | None) -> str | None:
    if status is None:
        return None
    normalized = status.strip().lower()
    if normalized not in STATUS_NAMES:
        valid = ", ".join(STATUS_NAMES)
        raise InspectError(f"Invalid status {status!r}. Expected one of: {valid}.")
    return normalized


def _resolve_initialized_db(project_root: Path | str) -> Path:
    root = Path(project_root).expanduser().resolve()
    config_path = root / "configs" / "app.yaml"
    if not config_path.exists():
        raise InspectError(
            f"Project is not initialized at {root} (missing configs/app.yaml). "
            f"Run `paperweave init {project_root}` first."
        )

    try:
        settings = load_settings(root, require_prompts=False)
    except Exception as exc:
        raise InspectError(f"Failed to load project configuration at {root}: {exc}") from exc

    db_path = (root / settings.database.path).resolve()
    if not db_path.exists():
        raise InspectError(
            f"Database not found at {db_path}. Run `paperweave init {project_root}` first."
        )

    try:
        with db_connection(db_path) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
    except sqlite3.DatabaseError as exc:
        raise InspectError(f"Failed to open database at {db_path}: {exc}") from exc

    missing = sorted(REQUIRED_TABLES - tables)
    if missing:
        raise InspectError(
            f"Database at {db_path} is not initialized (missing table(s): {', '.join(missing)}). "
            f"Run `paperweave init {project_root}` first."
        )

    return db_path


def list_papers(
    project_root: Path | str,
    *,
    status: str | None = None,
    stage: str | None = None,
    query: str | None = None,
) -> list[dict[str, Any]]:
    norm_stage = normalize_stage(stage)
    norm_status = normalize_status(status)
    norm_query = query.strip().lower() if query and query.strip() else None

    db_path = _resolve_initialized_db(project_root)

    with db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                p.id,
                p.paper_uid,
                p.canonical_title,
                p.year,
                p.parse_status,
                p.enrich_status,
                p.summary_status,
                p.qa_status,
                p.graph_status,
                p.citation_status,
                pf_primary.filename,
                pf_primary.path
            FROM papers p
            LEFT JOIN (
                SELECT
                    pf.paper_id,
                    f.filename,
                    f.path,
                    ROW_NUMBER() OVER (PARTITION BY pf.paper_id ORDER BY pf.is_primary DESC, f.id ASC) AS rn
                FROM paper_files pf
                JOIN files f ON f.id = pf.file_id
            ) pf_primary ON pf_primary.paper_id = p.id AND pf_primary.rn = 1
            ORDER BY p.id ASC
            """
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        title = row[2]
        filename = row[10]
        display_title = title or filename or row[1]
        statuses = {
            "parse": row[4] or "pending",
            "enrich": row[5] or "pending",
            "summary": row[6] or "pending",
            "qa": row[7] or "pending",
            "graph": row[8] or "pending",
            "citation": row[9] or "pending",
        }

        if norm_status is not None:
            if norm_stage is not None:
                if statuses[norm_stage] != norm_status:
                    continue
            elif norm_status not in statuses.values():
                continue

        if norm_query is not None:
            haystack_title = (title or "").lower()
            haystack_filename = (filename or "").lower()
            if norm_query not in haystack_title and norm_query not in haystack_filename:
                continue

        results.append(
            {
                "id": row[0],
                "paper_uid": row[1],
                "title": title,
                "display_title": display_title,
                "filename": filename,
                "file_path": row[11],
                "year": row[3],
                "statuses": statuses,
            }
        )

    return results


def show_paper(project_root: Path | str, paper_id: int, *, recent_runs_limit: int = 10) -> dict[str, Any]:
    db_path = _resolve_initialized_db(project_root)

    with db_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                id,
                paper_uid,
                canonical_title,
                year,
                venue,
                journal,
                abstract,
                doi,
                arxiv_id,
                openalex_id,
                s2_paper_id,
                pmid,
                pmcid,
                publication_type,
                language,
                parse_quality,
                parse_status,
                enrich_status,
                summary_status,
                qa_status,
                graph_status,
                citation_status,
                created_at,
                updated_at
            FROM papers
            WHERE id = ?
            """,
            (paper_id,),
        ).fetchone()

        if row is None:
            raise InspectError(f"Paper {paper_id} not found.")

        file_row = conn.execute(
            """
            SELECT f.filename, f.path
            FROM files f
            JOIN paper_files pf ON pf.file_id = f.id
            WHERE pf.paper_id = ?
            ORDER BY pf.is_primary DESC, f.id ASC
            LIMIT 1
            """,
            (paper_id,),
        ).fetchone()

        sections_count = conn.execute(
            "SELECT COUNT(*) FROM sections WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()[0]
        summaries_count = conn.execute(
            "SELECT COUNT(*) FROM summaries WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()[0]
        qa_count = conn.execute(
            "SELECT COUNT(*) FROM qa_items WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()[0]
        citations_count = conn.execute(
            "SELECT COUNT(*) FROM citation_edges WHERE cited_paper_id = ? OR citing_paper_id = ?",
            (paper_id, paper_id),
        ).fetchone()[0]

        run_rows = conn.execute(
            """
            SELECT id, task_name, status, model_name, started_at, ended_at, log_path, error_message
            FROM task_runs
            WHERE target_type = 'paper' AND target_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (str(paper_id), recent_runs_limit),
        ).fetchall()

    filename = file_row[0] if file_row else None
    file_path = file_row[1] if file_row else None
    title = row[2]

    return {
        "id": row[0],
        "paper_uid": row[1],
        "title": title,
        "display_title": title or filename or row[1],
        "year": row[3],
        "venue": row[4],
        "journal": row[5],
        "abstract": row[6],
        "doi": row[7],
        "arxiv_id": row[8],
        "openalex_id": row[9],
        "s2_paper_id": row[10],
        "pmid": row[11],
        "pmcid": row[12],
        "publication_type": row[13],
        "language": row[14],
        "parse_quality": row[15],
        "primary_filename": filename,
        "primary_file_path": file_path,
        "created_at": row[22],
        "updated_at": row[23],
        "statuses": {
            "parse": row[16] or "pending",
            "enrich": row[17] or "pending",
            "summary": row[18] or "pending",
            "qa": row[19] or "pending",
            "graph": row[20] or "pending",
            "citation": row[21] or "pending",
        },
        "artifacts": {
            "sections": sections_count,
            "summaries": summaries_count,
            "qa_items": qa_count,
            "citations": citations_count,
        },
        "task_runs": [
            {
                "id": r[0],
                "task_name": r[1],
                "status": r[2],
                "model_name": r[3],
                "started_at": r[4],
                "ended_at": r[5],
                "log_path": r[6],
                "error_message": r[7],
            }
            for r in run_rows
        ],
    }


def get_library_status(project_root: Path | str) -> dict[str, Any]:
    db_path = _resolve_initialized_db(project_root)

    with db_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                p.id,
                p.paper_uid,
                p.canonical_title,
                p.parse_status,
                p.enrich_status,
                p.summary_status,
                p.qa_status,
                p.graph_status,
                p.citation_status,
                pf_primary.filename
            FROM papers p
            LEFT JOIN (
                SELECT
                    pf.paper_id,
                    f.filename,
                    ROW_NUMBER() OVER (PARTITION BY pf.paper_id ORDER BY pf.is_primary DESC, f.id ASC) AS rn
                FROM paper_files pf
                JOIN files f ON f.id = pf.file_id
            ) pf_primary ON pf_primary.paper_id = p.id AND pf_primary.rn = 1
            ORDER BY p.id ASC
            """
        ).fetchall()

        stages: dict[str, dict[str, int]] = {
            stage: {status_name: 0 for status_name in STATUS_NAMES}
            for stage in STAGE_NAMES
        }

        failed_papers: list[dict[str, Any]] = []
        for row in rows:
            paper_id = row[0]
            paper_uid = row[1]
            title = row[2]
            filename = row[9]
            row_statuses = {
                "parse": row[3] or "pending",
                "enrich": row[4] or "pending",
                "summary": row[5] or "pending",
                "qa": row[6] or "pending",
                "graph": row[7] or "pending",
                "citation": row[8] or "pending",
            }

            failed_stages: list[str] = []
            for stage_name in STAGE_NAMES:
                st = row_statuses[stage_name]
                if st in stages[stage_name]:
                    stages[stage_name][st] += 1
                else:
                    stages[stage_name][st] = stages[stage_name].get(st, 0) + 1
                if st == "failed":
                    failed_stages.append(stage_name)

            if failed_stages:
                err_row = conn.execute(
                    """
                    SELECT task_name, error_message, log_path, ended_at
                    FROM task_runs
                    WHERE target_type = 'paper' AND target_id = ? AND status = 'failed'
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (str(paper_id),),
                ).fetchone()

                latest_error = (
                    {
                        "task_name": err_row[0],
                        "error_message": err_row[1],
                        "log_path": err_row[2],
                        "ended_at": err_row[3],
                    }
                    if err_row is not None
                    else None
                )
                failed_papers.append(
                    {
                        "id": paper_id,
                        "title": title,
                        "filename": filename,
                        "display_title": title or filename or paper_uid,
                        "failed_stages": failed_stages,
                        "latest_error": latest_error,
                    }
                )

    return {
        "total_papers": len(rows),
        "stages": stages,
        "failed_papers": failed_papers,
    }


def format_papers_table(papers: list[dict[str, Any]], *, max_title_len: int = 48) -> str:
    if not papers:
        return "No papers found."

    rendered_rows: list[tuple[str, str, str, str]] = []
    for paper in papers:
        paper_id = str(paper["id"])
        year = str(paper["year"]) if paper["year"] is not None else "-"
        title = _truncate(str(paper["display_title"]), max_title_len)
        stages = _format_compact_stages(paper["statuses"])
        rendered_rows.append((paper_id, year, title, stages))

    id_w = max(len("ID"), *(len(r[0]) for r in rendered_rows))
    year_w = max(len("YEAR"), *(len(r[1]) for r in rendered_rows))
    title_w = max(len("TITLE"), *(len(r[2]) for r in rendered_rows))

    lines = [
        f"{'ID':>{id_w}}  {'YEAR':<{year_w}}  {'TITLE':<{title_w}}  STAGES",
        f"{'-' * id_w}  {'-' * year_w}  {'-' * title_w}  {'-' * 43}",
    ]
    for paper_id, year, title, stages in rendered_rows:
        lines.append(f"{paper_id:>{id_w}}  {year:<{year_w}}  {title:<{title_w}}  {stages}")
    return "\n".join(lines)


def format_paper_detail(detail: dict[str, Any]) -> str:
    lines = [
        f"Paper #{detail['id']}",
        f"Title: {detail['display_title']}",
        f"Paper UID: {detail['paper_uid']}",
    ]
    if detail["year"] is not None:
        lines.append(f"Year: {detail['year']}")
    if detail["venue"]:
        lines.append(f"Venue: {detail['venue']}")
    if detail["journal"]:
        lines.append(f"Journal: {detail['journal']}")
    if detail["doi"]:
        lines.append(f"DOI: {detail['doi']}")
    if detail["arxiv_id"]:
        lines.append(f"arXiv: {detail['arxiv_id']}")
    if detail["pmid"]:
        lines.append(f"PMID: {detail['pmid']}")
    if detail["pmcid"]:
        lines.append(f"PMCID: {detail['pmcid']}")
    if detail["parse_quality"] is not None:
        lines.append(f"Parse quality: {detail['parse_quality']}")
    lines.append(f"Primary file: {detail['primary_file_path'] or '-'}")
    lines.append(f"Updated at: {detail['updated_at']}")

    lines.append("")
    lines.append("Stages:")
    for stage_name in STAGE_NAMES:
        lines.append(f"  {stage_name:<10} {detail['statuses'][stage_name]}")

    artifacts = detail["artifacts"]
    lines.append("")
    lines.append("Artifacts:")
    lines.append(f"  sections:  {artifacts['sections']}")
    lines.append(f"  summaries: {artifacts['summaries']}")
    lines.append(f"  qa_items:  {artifacts['qa_items']}")
    lines.append(f"  citations: {artifacts['citations']}")

    lines.append("")
    lines.append("Recent task runs:")
    task_runs = detail["task_runs"]
    if not task_runs:
        lines.append("  (none)")
    else:
        for run in task_runs:
            timestamp = run["ended_at"] or run["started_at"] or "-"
            model = f" model={run['model_name']}" if run["model_name"] else ""
            lines.append(f"  - [{run['status']}] {run['task_name']}{model} ({timestamp})")
            if run["error_message"]:
                lines.append(f"      error: {run['error_message']}")
            if run["log_path"]:
                lines.append(f"      log:   {run['log_path']}")

    return "\n".join(lines)


def format_library_status(
    report: dict[str, Any],
    *,
    max_title_len: int = 44,
    max_error_len: int = 80,
) -> str:
    lines = [
        f"Total papers: {report['total_papers']}",
        "",
        f"{'STAGE':<10}  {'DONE':>6}  {'PENDING':>7}  {'STALE':>6}  {'FAILED':>6}",
        f"{'-' * 10}  {'-' * 6}  {'-' * 7}  {'-' * 6}  {'-' * 6}",
    ]
    for stage_name in STAGE_NAMES:
        counts = report["stages"][stage_name]
        lines.append(
            f"{stage_name:<10}  "
            f"{counts.get('done', 0):>6}  "
            f"{counts.get('pending', 0):>7}  "
            f"{counts.get('stale', 0):>6}  "
            f"{counts.get('failed', 0):>6}"
        )

    failed_papers = report["failed_papers"]
    lines.append("")
    if not failed_papers:
        lines.append("Failed papers: 0")
    else:
        lines.append(f"Failed papers ({len(failed_papers)}):")
        for item in failed_papers:
            stages_str = ",".join(item["failed_stages"])
            title = _truncate(str(item["display_title"]), max_title_len)
            latest_error = item["latest_error"]
            if latest_error and latest_error.get("error_message"):
                reason = _truncate(str(latest_error["error_message"]), max_error_len)
            else:
                reason = "(no error message recorded)"
            lines.append(f"  #{item['id']} [{stages_str}] {title} — {reason}")

    return "\n".join(lines)


def _format_compact_stages(statuses: dict[str, str]) -> str:
    parts = []
    for stage_name in STAGE_NAMES:
        short_stage = STAGE_SHORT_LABELS[stage_name]
        raw_status = statuses.get(stage_name, "pending")
        short_status = STATUS_SHORT_LABELS.get(raw_status, raw_status)
        parts.append(f"{short_stage}:{short_status}")
    return " ".join(parts)


def _truncate(text: str, max_len: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    if max_len <= 3:
        return collapsed[:max_len]
    return collapsed[: max_len - 3] + "..."
