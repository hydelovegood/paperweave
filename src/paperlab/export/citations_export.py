from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from paperlab.storage.db import db_connection


def export_citations(db_path: Path | str, output_path: Path | str) -> int:
    db = Path(db_path).expanduser().resolve()
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    with db_connection(db) as conn:
        rows = conn.execute(
            """
            SELECT
                cited.id,
                cited.canonical_title,
                cited.year,
                cited.doi,
                citing.id,
                citing.canonical_title,
                citing.year,
                citing.journal,
                citing.venue,
                citing.doi,
                ce.edge_source
            FROM citation_edges ce
            JOIN papers cited ON cited.id = ce.cited_paper_id
            JOIN papers citing ON citing.id = ce.citing_paper_id
            ORDER BY
                cited.id ASC,
                (citing.year IS NULL) ASC,
                citing.year DESC,
                citing.id ASC,
                ce.edge_source ASC
            """
        ).fetchall()

        if not rows:
            out.write_text("", encoding="utf-8")
            return 0

        link_rows = conn.execute(
            """
            SELECT el.paper_id, el.link_type, el.url, el.is_open_access
            FROM external_links el
            WHERE el.paper_id IN (SELECT DISTINCT citing_paper_id FROM citation_edges)
            ORDER BY el.paper_id ASC, el.is_open_access DESC, el.id ASC
            """
        ).fetchall()

    links_by_paper: dict[int, list[tuple[str, str, int]]] = defaultdict(list)
    for paper_id, link_type, url, is_open_access in link_rows:
        links_by_paper[paper_id].append((link_type, url, int(bool(is_open_access))))

    grouped: dict[int, dict] = {}
    for (
        cited_id,
        cited_title,
        cited_year,
        cited_doi,
        citing_id,
        citing_title,
        citing_year,
        citing_journal,
        citing_venue,
        citing_doi,
        edge_source,
    ) in rows:
        cited_entry = grouped.setdefault(
            cited_id,
            {
                "id": cited_id,
                "title": cited_title,
                "year": cited_year,
                "doi": cited_doi,
                "citings": {},
            },
        )
        citing_entry = cited_entry["citings"].setdefault(
            citing_id,
            {
                "id": citing_id,
                "title": citing_title,
                "year": citing_year,
                "venue": citing_journal or citing_venue,
                "doi": citing_doi,
                "sources": [],
            },
        )
        if edge_source and edge_source not in citing_entry["sources"]:
            citing_entry["sources"].append(edge_source)

    parts: list[str] = []
    for cited_entry in grouped.values():
        cited_title = cited_entry["title"] or f"Paper {cited_entry['id']}"
        parts.append(f"# {cited_title}")

        cited_meta: list[str] = []
        if cited_entry["year"] is not None:
            cited_meta.append(f"Year: {cited_entry['year']}")
        if cited_entry["doi"]:
            cited_meta.append(f"DOI: {cited_entry['doi']}")
        if cited_meta:
            parts.append(f"> {' | '.join(cited_meta)}")

        parts.append("")

        for citing in cited_entry["citings"].values():
            citing_title = citing["title"] or f"Paper {citing['id']}"
            year_label = str(citing["year"]) if citing["year"] is not None else "n.d."
            header = f"**{citing_title}** ({year_label})"
            if citing["venue"]:
                header += f" — *{citing['venue']}*"

            links = links_by_paper.get(citing["id"], [])
            is_oa = any(link_oa for _, _, link_oa in links)

            meta_parts: list[str] = []
            if citing["sources"]:
                meta_parts.append(f"Source: {', '.join(citing['sources'])}")
            meta_parts.append("OA" if is_oa else "Non-OA")
            if links:
                formatted_links = [_format_link(link_type, url) for link_type, url, _ in links]
                meta_parts.append(", ".join(formatted_links))

            parts.append(f"- {header} | {' | '.join(meta_parts)}")

        parts.append("")
        parts.append("---")
        parts.append("")

    out.write_text("\n".join(parts), encoding="utf-8")
    return len(grouped)


def _format_link(link_type: str, url: str) -> str:
    if link_type == "oa_pdf":
        label = "OA PDF"
    elif "doi.org" in url.lower():
        label = "DOI"
    elif link_type == "landing_page":
        label = "Landing Page"
    else:
        label = link_type or "Link"
    return f"[{label}]({url})"
