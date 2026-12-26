from __future__ import annotations

import sqlite3
from pathlib import Path

from paperlab.storage.db import db_connection


def export_summary(db_path: Path | str, output_path: Path | str) -> int:
    """Export completed paper summaries to Markdown, embedding tracked forward citations.

    Known boundary: papers that have tracked forward citations in ``citation_edges``
    but no generated summary in ``summaries`` (or ``summary_status != 'done'``) will
    not appear in ``summary.md``.
    """
    db = Path(db_path).expanduser().resolve()
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    with db_connection(db) as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.canonical_title, s.summary_md
            FROM papers p
            JOIN summaries s ON s.id = (
                SELECT s2.id
                FROM summaries s2
                WHERE s2.paper_id = p.id
                ORDER BY s2.id DESC
                LIMIT 1
            )
            WHERE p.summary_status = 'done'
            ORDER BY p.id
            """
        ).fetchall()

        if not rows:
            out.write_text("", encoding="utf-8")
            return 0

        citations_by_paper = _load_forward_citations(conn, [paper_id for paper_id, _, _ in rows])

    parts: list[str] = []
    for paper_id, title, md in rows:
        body = md or f"# {title or 'Paper ' + str(paper_id)}"
        citations = citations_by_paper.get(paper_id)
        if citations:
            parts.append(f"{body.rstrip()}\n\n{_render_forward_citations(citations)}")
        else:
            parts.append(body)
        parts.append("\n---\n")

    out.write_text("\n".join(parts), encoding="utf-8")
    return len(rows)


def _load_forward_citations(
    conn: sqlite3.Connection,
    paper_ids: list[int],
) -> dict[int, list[dict]]:
    if not paper_ids:
        return {}

    placeholders = ", ".join("?" for _ in paper_ids)
    citation_rows = conn.execute(
        f"""
        SELECT DISTINCT
            ce.cited_paper_id,
            cp.id,
            cp.canonical_title,
            cp.year,
            cp.journal,
            cp.venue
        FROM citation_edges ce
        JOIN papers cp ON cp.id = ce.citing_paper_id
        WHERE ce.cited_paper_id IN ({placeholders})
        ORDER BY ce.cited_paper_id ASC, cp.year IS NULL ASC, cp.year DESC, cp.id ASC
        """,
        paper_ids,
    ).fetchall()

    if not citation_rows:
        return {}

    citing_ids = sorted({row[1] for row in citation_rows})
    link_placeholders = ", ".join("?" for _ in citing_ids)
    link_rows = conn.execute(
        f"""
        SELECT paper_id, link_type, url, is_open_access
        FROM external_links
        WHERE paper_id IN ({link_placeholders})
        ORDER BY
            paper_id ASC,
            is_open_access DESC,
            CASE WHEN link_type = 'oa_pdf' THEN 0 ELSE 1 END ASC,
            id ASC
        """,
        citing_ids,
    ).fetchall()

    best_link_by_paper: dict[int, tuple[str, str, int]] = {}
    for citing_id, link_type, url, is_open_access in link_rows:
        if citing_id not in best_link_by_paper and url:
            best_link_by_paper[citing_id] = (link_type, url, int(bool(is_open_access)))

    grouped: dict[int, list[dict]] = {}
    for cited_id, citing_id, title, year, journal, venue in citation_rows:
        link_info = best_link_by_paper.get(citing_id)
        grouped.setdefault(cited_id, []).append(
            {
                "id": citing_id,
                "title": title or f"Paper {citing_id}",
                "year": year,
                "venue": journal or venue,
                "link_type": link_info[0] if link_info else None,
                "url": link_info[1] if link_info else None,
                "is_open_access": bool(link_info[2]) if link_info else False,
            }
        )
    return grouped


def _render_forward_citations(citations: list[dict]) -> str:
    lines = ["## Forward Citations", ""]
    for item in citations:
        entry = f"- **{item['title']}**"
        if item["year"] is not None:
            entry += f" ({item['year']})"
        if item["venue"]:
            entry += f", *{item['venue']}*"
        url = item["url"]
        if url:
            if item["is_open_access"]:
                label = "OA PDF" if item["link_type"] == "oa_pdf" else "OA"
            elif "doi.org/" in url.lower():
                label = "DOI"
            else:
                label = "Link"
            entry += f" — [{label}]({url})"
        lines.append(entry)
    return "\n".join(lines)
