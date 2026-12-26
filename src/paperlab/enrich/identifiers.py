from __future__ import annotations

import re
from urllib.parse import quote

_PMCID_RE = re.compile(r"PMC\d+")
_ARXIV_ID_RE = re.compile(r"\d{4}\.\d{4,5}(?:v\d+)?")
_DOI_RE = re.compile(r"10\.\d{4,9}/\S+")
_S2_PLAIN_RE = re.compile(r"[A-Za-z0-9_-]+")
_S2_ACL_RE = re.compile(r"[A-Za-z0-9._-]+")
_DIGITS_RE = re.compile(r"\d+")

_DOI_PREFIXES = (
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
    "doi:",
)


def encode_path_segment(value: str) -> str:
    """Percent-encode a validated identifier for safe inclusion in a single URL path segment."""
    return quote(value, safe="")


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def validate_pmcid(pmcid: str | None) -> str | None:
    """Return pmcid if it matches ^PMC\\d+$, otherwise None."""
    if not isinstance(pmcid, str) or not pmcid:
        return None
    if _PMCID_RE.fullmatch(pmcid) is None:
        return None
    return pmcid


def validate_arxiv_id(arxiv_id: str | None) -> str | None:
    """Return arxiv_id if it matches ^\\d{4}\\.\\d{4,5}(?:v\\d+)?$, otherwise None."""
    if not isinstance(arxiv_id, str) or not arxiv_id:
        return None
    if _ARXIV_ID_RE.fullmatch(arxiv_id) is None:
        return None
    return arxiv_id


def validate_s2_id(s2_id: str | None) -> str | None:
    """Validate a Semantic Scholar paper ID (alphanumeric/hyphen/underscore or known prefix)."""
    if not isinstance(s2_id, str) or not s2_id:
        return None
    if (
        _has_control_chars(s2_id)
        or any(ch.isspace() for ch in s2_id)
        or "/" in s2_id
        or "\\" in s2_id
        or ".." in s2_id
        or "?" in s2_id
        or "#" in s2_id
    ):
        return None

    if ":" not in s2_id:
        return s2_id if _S2_PLAIN_RE.fullmatch(s2_id) else None

    prefix, rest = s2_id.split(":", 1)
    if not rest or ":" in rest:
        return None

    lowered = prefix.lower()
    if lowered in {"corpusid", "pmid", "mag"}:
        return s2_id if _DIGITS_RE.fullmatch(rest) else None
    if lowered == "pmcid":
        return s2_id if validate_pmcid(rest) is not None else None
    if lowered == "arxiv":
        return s2_id if validate_arxiv_id(rest) is not None else None
    if lowered == "acl":
        return s2_id if _S2_ACL_RE.fullmatch(rest) and rest not in {".", ".."} else None
    return None


def encode_s2_id(s2_id: str) -> str:
    """Percent-encode a validated Semantic Scholar ID, preserving a validated known prefix colon."""
    if ":" in s2_id:
        prefix, rest = s2_id.split(":", 1)
        return f"{encode_path_segment(prefix)}:{encode_path_segment(rest)}"
    return encode_path_segment(s2_id)


def validate_doi(doi: str | None) -> str | None:
    """Validate a bare DOI (^10\\.\\d{4,9}/\\S+$) with no traversal, query, fragment, or control chars."""
    if not isinstance(doi, str) or not doi:
        return None
    if (
        _has_control_chars(doi)
        or any(ch.isspace() for ch in doi)
        or "?" in doi
        or "#" in doi
        or "\\" in doi
        or ".." in doi
    ):
        return None
    if _DOI_RE.fullmatch(doi) is None:
        return None
    if any(seg in {".", ".."} for seg in doi.split("/")):
        return None
    return doi


def normalize_doi(doi: str | None) -> str | None:
    """Strip outer whitespace and known DOI URL/scheme prefixes, then validate."""
    if not isinstance(doi, str) or not doi:
        return None
    normalized = doi.strip()
    lowered = normalized.lower()
    for prefix in _DOI_PREFIXES:
        if lowered.startswith(prefix):
            normalized = normalized[len(prefix):]
            break
    return validate_doi(normalized)
