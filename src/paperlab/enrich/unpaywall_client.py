from __future__ import annotations

from paperlab.enrich.http import get_json
from paperlab.enrich.identifiers import encode_path_segment, normalize_doi

_BASE = "https://api.unpaywall.org/v2"


def check_oa(doi: str, email: str) -> dict | None:
    valid_doi = normalize_doi(doi)
    if not valid_doi:
        return None
    resp = get_json(f"{_BASE}/{encode_path_segment(valid_doi)}", params={"email": email}, timeout=30)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    data = resp.json()
    best = data.get("best_oa_location") or {}
    return {
        "is_oa": data.get("is_oa", False),
        "oa_url": best.get("url_for_pdf") or best.get("url"),
        "landing_url": best.get("url_for_landing_page") or data.get("doi_url"),
    }
