from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from paperlab.export.common import (
    OmittedPaper,
    PaperExportMeta,
    load_papers_metadata,
    paper_anchor,
    render_empty_state,
    render_metadata_block,
    render_omitted_footer,
    render_toc,
    resolve_relative_link,
    sort_papers,
    validate_sort_by,
)
from paperlab.storage.db import db_connection


def _split_heading_and_body(summary_md: str | None, fallback_title: str) -> tuple[str, str]:
    stripped = (summary_md or "").strip()
    if not stripped:
        return f"# {fallback_title}", ""
    lines = stripped.splitlines()
    if lines[0].startswith("# "):
        heading = lines[0]
        body = "\n".join(lines[1:]).lstrip("\n")
        return heading, body
    return f"# {fallback_title}", stripped


def export_summary(
    db_path: Path | str,
    output_path: Path | str,
    *,
    paper_ids: Sequence[int] | None = None,
    sort_by: str = "id",
    companion_path: Path | str | None = None,
) -> int:
    order = validate_sort_by(sort_by)
    db = Path(db_path).expanduser().resolve()
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    with db_connection(db) as conn:
        papers = load_papers_metadata(conn, paper_ids=paper_ids)
        scope_ids = [paper.paper_id for paper in papers]

        summaries_by_paper: dict[int, str] = {}
        qa_paper_ids: set[int] = set()
        if scope_ids:
            placeholders = ", ".join("?" for _ in scope_ids)
            summary_rows = conn.execute(
                f"""
                SELECT s.paper_id, s.summary_md
                FROM summaries s
                WHERE s.paper_id IN ({placeholders})
                  AND s.id = (
                      SELECT s2.id
                      FROM summaries s2
                      WHERE s2.paper_id = s.paper_id
                      ORDER BY s2.id DESC
                      LIMIT 1
                  )
                """,
                scope_ids,
            ).fetchall()
            summaries_by_paper = {row[0]: row[1] for row in summary_rows}

            qa_rows = conn.execute(
                f"SELECT DISTINCT paper_id FROM qa_items WHERE paper_id IN ({placeholders})",
                scope_ids,
            ).fetchall()
            qa_paper_ids = {row[0] for row in qa_rows}

    exported: list[PaperExportMeta] = []
    omitted: list[OmittedPaper] = []
    for paper in papers:
        if paper.summary_status == "done" and paper.paper_id in summaries_by_paper:
            exported.append(paper)
        else:
            status = (
                "done (no summary)"
                if paper.summary_status == "done"
                else paper.summary_status
            )
            omitted.append(
                OmittedPaper(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    status=status,
                )
            )

    if not exported:
        content = render_empty_state(
            "Paper Summaries",
            export_kind="summary",
            recovery_command="paperlab summarize",
            omitted=omitted,
        )
        out.write_text(content, encoding="utf-8")
        return 0

    exported = sort_papers(exported, sort_by=order)
    companion_rel = resolve_relative_link(out, companion_path, "QA.md")

    parts: list[str] = [
        render_toc("Paper Summaries", exported, omitted_count=len(omitted)),
    ]
    for paper in exported:
        heading, body = _split_heading_and_body(
            summaries_by_paper.get(paper.paper_id),
            paper.title,
        )
        has_companion = paper.qa_status == "done" and paper.paper_id in qa_paper_ids
        companion_link = (
            ("View Q&A", f"{companion_rel}#{paper_anchor(paper.paper_id)}")
            if has_companion
            else None
        )

        section_lines = [
            f'<a id="{paper_anchor(paper.paper_id)}"></a>',
            heading,
            "",
            render_metadata_block(paper, companion_link=companion_link),
        ]
        if body:
            section_lines.extend(["", body])
        section_lines.extend(["", "---", ""])
        parts.append("\n".join(section_lines))

    if omitted:
        parts.append(render_omitted_footer(omitted, recovery_command="paperlab summarize"))

    out.write_text("\n".join(parts), encoding="utf-8")
    return len(exported)

