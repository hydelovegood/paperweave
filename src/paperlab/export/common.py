from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

VALID_SORT_ORDERS = ("id", "year", "title")


@dataclass(frozen=True, slots=True)
class PaperExportMeta:
    paper_id: int
    title: str
    year: int | None
    venue: str | None
    journal: str | None
    doi: str | None
    arxiv_id: str | None
    pmid: str | None
    summary_status: str
    qa_status: str


@dataclass(frozen=True, slots=True)
class OmittedPaper:
    paper_id: int
    title: str
    status: str


def normalize_paper_ids(paper_ids: Sequence[int] | None) -> list[int] | None:
    if paper_ids is None:
        return None
    seen: set[int] = set()
    normalized: list[int] = []
    for raw_id in paper_ids:
        pid = int(raw_id)
        if pid not in seen:
            seen.add(pid)
            normalized.append(pid)
    return normalized


def validate_sort_by(sort_by: str) -> str:
    normalized = sort_by.strip().lower()
    if normalized not in VALID_SORT_ORDERS:
        choices = ", ".join(VALID_SORT_ORDERS)
        raise ValueError(f"Invalid sort order {sort_by!r}; expected one of: {choices}")
    return normalized


def load_papers_metadata(
    conn: sqlite3.Connection,
    paper_ids: Sequence[int] | None = None,
) -> list[PaperExportMeta]:
    ids = normalize_paper_ids(paper_ids)
    base_query = """
        SELECT
            id,
            canonical_title,
            year,
            venue,
            journal,
            doi,
            arxiv_id,
            pmid,
            summary_status,
            qa_status
        FROM papers
    """
    if ids is not None:
        if not ids:
            return []
        placeholders = ", ".join("?" for _ in ids)
        rows = conn.execute(
            f"{base_query} WHERE id IN ({placeholders}) ORDER BY id",
            ids,
        ).fetchall()
    else:
        rows = conn.execute(f"{base_query} ORDER BY id").fetchall()

    return [
        PaperExportMeta(
            paper_id=row[0],
            title=(row[1] or f"Paper {row[0]}").strip() or f"Paper {row[0]}",
            year=row[2],
            venue=row[3],
            journal=row[4],
            doi=row[5],
            arxiv_id=row[6],
            pmid=row[7],
            summary_status=row[8] or "pending",
            qa_status=row[9] or "pending",
        )
        for row in rows
    ]


def sort_papers(
    papers: Sequence[PaperExportMeta],
    sort_by: str = "id",
) -> list[PaperExportMeta]:
    order = validate_sort_by(sort_by)
    if order == "year":
        return sorted(
            papers,
            key=lambda p: (p.year is None, -(p.year or 0), p.paper_id),
        )
    if order == "title":
        return sorted(
            papers,
            key=lambda p: (p.title.casefold(), p.paper_id),
        )
    return sorted(papers, key=lambda p: p.paper_id)


def paper_anchor(paper_id: int) -> str:
    return f"paper-{paper_id}"


def resolve_relative_link(
    output_path: Path,
    companion_path: Path | str | None,
    default_name: str,
) -> str:
    if companion_path is None:
        return default_name
    companion = Path(companion_path).expanduser().resolve()
    rel = os.path.relpath(companion, output_path.parent)
    return Path(rel).as_posix()


def render_toc(
    title: str,
    papers: Sequence[PaperExportMeta],
    *,
    omitted_count: int = 0,
) -> str:
    count_line = f"Exported {len(papers)} paper(s)."
    if omitted_count > 0:
        count_line = f"Exported {len(papers)} paper(s) ({omitted_count} omitted)."

    lines = [
        f"# {title}",
        "",
        count_line,
        "",
        "## Table of Contents",
        "",
    ]
    for index, paper in enumerate(papers, start=1):
        suffix = f" ({paper.year})" if paper.year is not None else ""
        lines.append(f"{index}. [{paper.title}](#{paper_anchor(paper.paper_id)}){suffix}")
    lines.extend(["", "---", ""])
    return "\n".join(lines)


def render_metadata_block(
    paper: PaperExportMeta,
    *,
    companion_link: tuple[str, str] | None = None,
) -> str:
    fields: list[str] = [f"**Paper ID**: `{paper.paper_id}`"]
    if paper.year is not None:
        fields.append(f"**Year**: {paper.year}")
    if paper.venue:
        fields.append(f"**Venue**: {paper.venue}")
    if paper.journal and paper.journal != paper.venue:
        fields.append(f"**Journal**: {paper.journal}")
    if paper.doi:
        fields.append(f"**DOI**: `{paper.doi}`")
    if paper.arxiv_id:
        fields.append(f"**arXiv**: `{paper.arxiv_id}`")
    if paper.pmid:
        fields.append(f"**PMID**: `{paper.pmid}`")
    if companion_link is not None:
        label, target = companion_link
        fields.append(f"[{label}]({target})")
    return "> " + " | ".join(fields)


def render_omitted_footer(
    omitted: Sequence[OmittedPaper],
    *,
    recovery_command: str,
) -> str:
    if not omitted:
        return ""
    lines = [
        "## Omitted Papers",
        "",
        f"{len(omitted)} paper(s) in scope were not included in this export:",
        "",
    ]
    for item in omitted:
        lines.append(
            f"- **ID {item.paper_id}** — {item.title} (`{item.status}`) — "
            f"Recover with: `{recovery_command} <project_root> --paper-ids {item.paper_id}`"
        )
    lines.append("")
    return "\n".join(lines)


def render_empty_state(
    title: str,
    *,
    export_kind: str,
    recovery_command: str,
    omitted: Sequence[OmittedPaper] = (),
) -> str:
    lines = [
        f"# {title}",
        "",
        f"Exported 0 paper(s). No completed {export_kind} entries are ready to export yet.",
        "",
        "## Next Steps",
        "",
        "1. Ingest and parse papers if not already done: `paperlab ingest <project_root> <pdf_dir>` and `paperlab parse <project_root>`",
        f"2. Generate {export_kind} outputs: `{recovery_command} <project_root>`",
        "",
    ]
    if omitted:
        lines.append(render_omitted_footer(omitted, recovery_command=recovery_command))
    return "\n".join(lines)


def parse_evidence(raw: str | None) -> list[str]:
    if raw is None:
        return []
    text = str(raw).strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [text]

    if parsed is None:
        return []
    if isinstance(parsed, str):
        cleaned = parsed.strip()
        return [cleaned] if cleaned else []
    if isinstance(parsed, list):
        quotes: list[str] = []
        for entry in parsed:
            if entry is None:
                continue
            if isinstance(entry, str):
                cleaned = entry.strip()
            elif isinstance(entry, dict):
                candidate = entry.get("quote") or entry.get("text") or json.dumps(entry, ensure_ascii=False)
                cleaned = str(candidate).strip()
            else:
                cleaned = str(entry).strip()
            if cleaned:
                quotes.append(cleaned)
        return quotes
    if isinstance(parsed, dict):
        candidate = parsed.get("quote") or parsed.get("text") or json.dumps(parsed, ensure_ascii=False)
        cleaned = str(candidate).strip()
        return [cleaned] if cleaned else []

    cleaned = str(parsed).strip()
    return [cleaned] if cleaned else []


def render_evidence_blockquotes(quotes: Sequence[str]) -> list[str]:
    if not quotes:
        return []
    lines = ["**Evidence:**", ""]
    for quote in quotes:
        for quote_line in quote.splitlines():
            stripped = quote_line.strip()
            lines.append(f"> {stripped}" if stripped else ">")
        lines.append("")
    return lines
