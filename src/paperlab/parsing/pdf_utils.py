from __future__ import annotations

import re
from pathlib import Path

from paperlab.enrich.identifiers import validate_doi

ARXIV_ID_RE = re.compile(r"arXiv:?\s*(\d{4}\.\d{4,5})", re.IGNORECASE)
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s<>\"']+)", re.IGNORECASE)


def extract_arxiv_id(text: str) -> str | None:
    match = ARXIV_ID_RE.search(text)
    return match.group(1) if match else None


def extract_doi(text: str) -> str | None:
    for match in DOI_RE.finditer(text):
        raw_candidate = match.group(1)
        if ".." in raw_candidate:
            continue
        candidate = raw_candidate.rstrip(".,);]")
        validated = validate_doi(candidate)
        if validated is not None:
            return validated
    return None


def read_pdf_text(pdf_path: Path | str) -> str:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is not installed") from exc

    document = fitz.open(Path(pdf_path).expanduser().resolve())
    text = "".join(page.get_text() for page in document)
    document.close()
    return text


def read_pdf_head_text(pdf_path: Path | str, max_pages: int = 2) -> str:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is not installed") from exc

    document = fitz.open(Path(pdf_path).expanduser().resolve())
    text = "".join(document[index].get_text() for index in range(min(max_pages, len(document))))
    document.close()
    return text
