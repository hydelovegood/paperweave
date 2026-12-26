from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from paperlab.config import PaperLabSettings, load_settings
from paperlab.enrich import biomed_pre_enrich
from paperlab.parsing.canonical import CanonicalPaper
from paperlab.parsing.deepxiv_parser import (
    DeepXivRecoverableError,
    parse_arxiv_paper,
    search_arxiv_paper,
)
from paperlab.parsing.pdf_utils import extract_arxiv_id, read_pdf_head_text, read_pdf_text
from paperlab.parsing.pymupdf_parser import extract_page_dict_content, parse_pdf
from paperlab.storage.db import db_connection


def _get_biomed_metadata(db_path: Path, paper_id: int) -> dict:
    with db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT pmid, pmcid, journal, mesh_terms, publication_type, doi, canonical_title FROM papers WHERE id = ?",
            (paper_id,),
        ).fetchone()
    if not row:
        return {}
    mesh_terms = json.loads(row[3]) if row[3] else None
    return {
        "pmid": row[0],
        "pmcid": row[1],
        "journal": row[2],
        "mesh_terms": mesh_terms,
        "publication_type": row[4],
        "doi": row[5],
        "title": row[6],
    }


def _apply_biomed_metadata(canonical: CanonicalPaper, metadata: dict) -> CanonicalPaper:
    return replace(
        canonical,
        title=canonical.title or metadata.get("title") or "",
        doi=canonical.doi or metadata.get("doi"),
        pmid=canonical.pmid or metadata.get("pmid"),
        pmcid=canonical.pmcid or metadata.get("pmcid"),
        journal=canonical.journal or metadata.get("journal"),
        mesh_terms=canonical.mesh_terms or metadata.get("mesh_terms"),
        publication_type=canonical.publication_type or metadata.get("publication_type"),
    )


def _parse_with_pmc_fallback(
    pmcid: str | None,
    input_path: Path | str,
    deepxiv_token: str | None = None,
    *,
    head_text: str | None = None,
    document: Any | None = None,
    prefetched_pages: dict[int, tuple[list[str], str]] | None = None,
) -> CanonicalPaper:
    if pmcid:
        from paperlab.enrich.pmc_client import fetch_fulltext_xml, parse_jats_xml
        xml_text = fetch_fulltext_xml(pmcid)
        if xml_text:
            canonical = parse_jats_xml(xml_text)
            if canonical:
                return replace(canonical, pmcid=pmcid)

    if (
        (head_text is not None or document is not None or prefetched_pages is not None)
        and parse_document is _DEFAULT_PARSE_DOCUMENT
    ):
        return parse_document(
            input_path=input_path,
            deepxiv_token=deepxiv_token,
            head_text=head_text,
            document=document,
            prefetched_pages=prefetched_pages,
        )
    return parse_document(
        input_path=input_path,
        deepxiv_token=deepxiv_token,
    )


def parse_document(
    input_path: Path | str,
    deepxiv_token: str | None = None,
    *,
    head_text: str | None = None,
    document: Any | None = None,
    prefetched_pages: dict[int, tuple[list[str], str]] | None = None,
) -> CanonicalPaper:
    candidate = str(input_path).strip()
    direct_id = _extract_direct_arxiv_id(candidate)
    if direct_id:
        return parse_arxiv_paper(direct_id, token=deepxiv_token)

    resolved_path = Path(candidate).expanduser()
    if resolved_path.suffix.lower() == ".pdf":
        resolved_path = resolved_path.resolve()
        text = head_text if head_text is not None else read_pdf_head_text(resolved_path)
        arxiv_id = extract_arxiv_id(text)

        def _parse_local_pdf() -> CanonicalPaper:
            if document is not None:
                return parse_pdf(
                    resolved_path,
                    document=document,
                    prefetched_pages=prefetched_pages,
                )
            return parse_pdf(resolved_path)

        if arxiv_id:
            try:
                return parse_arxiv_paper(arxiv_id, token=deepxiv_token)
            except DeepXivRecoverableError:
                return _parse_local_pdf()

        return _parse_local_pdf()

    if not resolved_path.exists():
        arxiv_id = search_arxiv_paper(candidate, token=deepxiv_token)
        if arxiv_id is None:
            raise FileNotFoundError(f"No local file or DeepXiv search result for: {candidate}")
        return parse_arxiv_paper(arxiv_id, token=deepxiv_token)

    resolved_path = resolved_path.resolve()
    text = read_pdf_text(resolved_path)
    arxiv_id = extract_arxiv_id(text)

    if arxiv_id:
        try:
            return parse_arxiv_paper(arxiv_id, token=deepxiv_token)
        except DeepXivRecoverableError:
            return parse_pdf(resolved_path)

    return parse_pdf(resolved_path)


_DEFAULT_PARSE_DOCUMENT = parse_document


def _extract_direct_arxiv_id(value: str) -> str | None:
    direct_match = re.fullmatch(r"\d{4}\.\d{4,5}", value)
    return direct_match.group(0) if direct_match else None


def _open_local_pdf_context(
    input_path: Path | str,
    max_head_pages: int = 2,
) -> tuple[Any | None, str | None, dict[int, tuple[list[str], str]] | None]:
    candidate = str(input_path).strip()
    if _extract_direct_arxiv_id(candidate):
        return None, None, None
    resolved_path = Path(candidate).expanduser()
    if resolved_path.suffix.lower() != ".pdf" or not resolved_path.is_file():
        return None, None, None
    try:
        import fitz

        document = fitz.open(resolved_path.resolve())
    except Exception:
        return None, None, None

    try:
        prefetched_pages: dict[int, tuple[list[str], str]] = {}
        head_texts: list[str] = []
        for index in range(min(max_head_pages, len(document))):
            page_elements, page_text = extract_page_dict_content(document[index])
            prefetched_pages[index] = (page_elements, page_text)
            head_texts.append(page_text)
        return document, "".join(head_texts), prefetched_pages
    except Exception:
        document.close()
        return None, None, None


def parse_and_persist(
    project_root: Path | str,
    paper_id: int,
    input_path: Path | str,
    deepxiv_token: str | None = None,
    *,
    settings: PaperLabSettings | None = None,
    initial_metadata: dict | None = None,
    force_pubmed_arxiv: bool = False,
) -> CanonicalPaper:
    root = Path(project_root).expanduser().resolve()
    resolved_settings = settings if settings is not None else load_settings(root, require_prompts=False)
    db_path = (root / resolved_settings.database.path).resolve()

    biomed_metadata = dict(initial_metadata) if initial_metadata is not None else _get_biomed_metadata(db_path, paper_id)

    document, head_text, prefetched_pages = _open_local_pdf_context(input_path)
    try:
        candidate = str(input_path).strip()
        is_pdf_candidate = not _extract_direct_arxiv_id(candidate) and candidate.lower().endswith(".pdf")
        if head_text is None and is_pdf_candidate and not (biomed_metadata.get("pmid") or biomed_metadata.get("pmcid")):
            try:
                head_text = biomed_pre_enrich.read_pdf_head_text(input_path, max_pages=2)
            except Exception:
                head_text = None

        enriched = biomed_pre_enrich.pre_enrich_biomed_metadata(
            db_path=db_path,
            paper_id=paper_id,
            input_path=input_path,
            ncbi_api_key=resolved_settings.secrets.ncbi_api_key,
            existing_metadata=biomed_metadata,
            head_text=head_text,
            force_pubmed_arxiv=force_pubmed_arxiv,
        )
        if isinstance(enriched, dict):
            biomed_metadata = enriched

        # Check if paper has PMCID (from prior resolve or pre-enrich) -> prefer PMC full text
        pmcid = biomed_metadata.get("pmcid") or None
        canonical = _parse_with_pmc_fallback(
            pmcid=pmcid,
            input_path=input_path,
            deepxiv_token=deepxiv_token or resolved_settings.secrets.deepxiv_token,
            head_text=head_text,
            document=document,
            prefetched_pages=prefetched_pages,
        )
    finally:
        if document is not None:
            document.close()
    canonical = _apply_biomed_metadata(canonical, biomed_metadata)

    parsed_dir = (root / resolved_settings.paths.parsed_dir).resolve()
    parsed_dir.mkdir(parents=True, exist_ok=True)
    parsed_json_path = parsed_dir / f"{paper_id}.json"
    parsed_json_path.write_text(
        json.dumps(canonical.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    now = datetime.now(timezone.utc).isoformat()
    with db_connection(db_path) as connection:
        connection.execute("DELETE FROM sections WHERE paper_id = ?", (paper_id,))
        for section in canonical.sections:
            connection.execute(
                """
                INSERT INTO sections (paper_id, section_order, section_name, section_type, text_content, token_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    paper_id,
                    section.order,
                    section.name,
                    None,
                    section.text,
                    None,
                ),
            )

        connection.execute(
            """
            UPDATE papers
            SET canonical_title = ?,
                abstract = ?,
                arxiv_id = ?,
                year = ?,
                venue = ?,
                doi = ?,
                parse_quality = ?,
                pmid = ?,
                pmcid = ?,
                journal = ?,
                mesh_terms = ?,
                publication_type = ?,
                parse_status = 'done',
                updated_at = ?
            WHERE id = ?
            """,
            (
                canonical.title,
                canonical.abstract,
                canonical.arxiv_id,
                canonical.year,
                canonical.venue,
                canonical.doi,
                canonical.parse_quality,
                canonical.pmid,
                canonical.pmcid,
                canonical.journal,
                json.dumps(canonical.mesh_terms, ensure_ascii=False) if canonical.mesh_terms else None,
                canonical.publication_type,
                now,
                paper_id,
            ),
        )
        connection.commit()

    return canonical
