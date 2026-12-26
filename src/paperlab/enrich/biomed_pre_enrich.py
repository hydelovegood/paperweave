from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from paperlab.parsing.pdf_utils import extract_arxiv_id, extract_doi, read_pdf_head_text
from paperlab.storage.db import db_connection

_ARXIV_DOI_PREFIX = "10.48550/arxiv"
_BIOMED_CUE_RE = re.compile(
    r"\b(?:PMID|PMCID)\s*:?\s*\d+"
    r"|\bPMC\d{5,}\b"
    r"|\bq-bio(?:\.[A-Z]{2})?\b"
    r"|\b(?:bioRxiv|medRxiv|PubMed|MEDLINE)\b"
    r"|\b(?:Nature Medicine|Nature Genetics|Nature Biotechnology|Nature Biomedical"
    r"|The Lancet|Lancet Oncology|New England Journal of Medicine|NEJM|JAMA|BMJ"
    r"|PLOS Medicine|PLOS Biology|PLOS Computational Biology|Nucleic Acids Research"
    r"|Bioinformatics|eLife|Journal of Clinical|Clinical Medicine|Biomedical)\b",
    re.IGNORECASE,
)


def _is_non_biomedical_arxiv_preprint(
    head_text: str,
    doi: str | None,
    existing: dict,
) -> bool:
    is_arxiv = bool(extract_arxiv_id(head_text)) or (
        bool(doi) and doi.lower().startswith(_ARXIV_DOI_PREFIX)
    )
    if not is_arxiv:
        return False

    existing_journal = (existing.get("journal") or "").strip()
    if existing_journal and existing_journal.lower() != "arxiv":
        return False

    return not _BIOMED_CUE_RE.search(head_text)


def pre_enrich_biomed_metadata(
    db_path: Path,
    paper_id: int,
    input_path: Path | str,
    ncbi_api_key: str = "",
    *,
    existing_metadata: dict | None = None,
    head_text: str | None = None,
    force_pubmed_arxiv: bool = False,
) -> dict:
    existing = dict(existing_metadata) if existing_metadata is not None else _get_biomed_metadata(db_path, paper_id)
    if existing.get("pmid") or existing.get("pmcid"):
        return existing

    from paperlab.enrich import pubmed_client

    if head_text is None:
        try:
            head_text = read_pdf_head_text(input_path, max_pages=2)
        except Exception:
            return existing
    doi = extract_doi(head_text)
    if not force_pubmed_arxiv and _is_non_biomedical_arxiv_preprint(head_text, doi, existing):
        return existing

    resolved = None
    try:
        if doi:
            resolved = pubmed_client.resolve_by_doi(doi, api_key=ncbi_api_key)
        if resolved is None:
            title_guess = _extract_title_guess(head_text)
            if title_guess:
                resolved = pubmed_client.resolve_by_title(title_guess, api_key=ncbi_api_key)
    except Exception:
        return existing

    if not resolved:
        return existing

    now = datetime.now(timezone.utc).isoformat()
    with db_connection(db_path) as connection:
        connection.execute(
            """
            UPDATE papers
            SET doi = COALESCE(doi, ?),
                pmid = COALESCE(pmid, ?),
                pmcid = COALESCE(pmcid, ?),
                journal = COALESCE(journal, ?),
                publication_type = COALESCE(publication_type, ?),
                mesh_terms = COALESCE(mesh_terms, ?),
                canonical_title = COALESCE(canonical_title, ?),
                updated_at = ?
            WHERE id = ?
            """,
            (
                resolved.get("doi"),
                resolved.get("pmid"),
                resolved.get("pmcid"),
                resolved.get("journal"),
                resolved.get("publication_type"),
                json.dumps(resolved.get("mesh_terms"), ensure_ascii=False) if resolved.get("mesh_terms") else None,
                resolved.get("title"),
                now,
                paper_id,
            ),
        )
        connection.commit()

    return {
        "pmid": existing.get("pmid") or resolved.get("pmid"),
        "pmcid": existing.get("pmcid") or resolved.get("pmcid"),
        "journal": existing.get("journal") or resolved.get("journal"),
        "mesh_terms": existing.get("mesh_terms") or resolved.get("mesh_terms"),
        "publication_type": existing.get("publication_type") or resolved.get("publication_type"),
        "doi": existing.get("doi") or resolved.get("doi"),
        "title": existing.get("title") or resolved.get("title"),
    }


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


def _extract_title_guess(head_text: str) -> str | None:
    for line in head_text.splitlines():
        text = line.strip()
        if not text:
            continue
        lowered = text.lower()
        if lowered.startswith("https://") or lowered.startswith("http://"):
            continue
        if lowered.startswith("nature ") or lowered.startswith("article"):
            continue
        if len(text) < 12:
            continue
        return text
    return None
