from __future__ import annotations

from paperlab.enrich import openalex_client

EXPECTED_SELECT = "id,doi,title,publication_year,open_access"


def _make_response(payload: dict, status_code: int = 200):
    return type("R", (), {
        "status_code": status_code,
        "json": lambda self: payload,
        "raise_for_status": lambda self: None,
    })()


def test_resolve_by_doi_sends_select_param(monkeypatch):
    captured = {}

    def fake_get_json(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _make_response({
            "id": "https://openalex.org/W123",
            "doi": "https://doi.org/10.1234/test",
            "title": "Test Work",
            "publication_year": 2024,
            "open_access": {"is_oa": True, "oa_url": "https://example.com/test.pdf"},
        })

    monkeypatch.setattr("paperlab.enrich.openalex_client.get_json", fake_get_json)

    result = openalex_client.resolve_by_doi("10.1234/test", mailto="user@example.com")

    assert captured["url"] == "https://api.openalex.org/works/doi:10.1234%2Ftest"
    assert captured["kwargs"]["params"] == {
        "select": EXPECTED_SELECT,
        "mailto": "user@example.com",
    }
    assert captured["kwargs"]["timeout"] == 30
    assert result == {
        "openalex_id": "https://openalex.org/W123",
        "doi": "https://doi.org/10.1234/test",
        "title": "Test Work",
        "year": 2024,
        "is_oa": True,
        "oa_url": "https://example.com/test.pdf",
    }


def test_resolve_by_doi_without_mailto_still_sends_select_and_handles_404(monkeypatch):
    captured = {}

    def fake_get_json(url, **kwargs):
        captured["params"] = kwargs["params"]
        return _make_response({}, status_code=404)

    monkeypatch.setattr("paperlab.enrich.openalex_client.get_json", fake_get_json)

    result = openalex_client.resolve_by_doi("10.1234/missing")

    assert result is None
    assert captured["params"] == {"select": EXPECTED_SELECT}


def test_resolve_by_title_sends_select_param(monkeypatch):
    captured = {}

    def fake_get_json(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _make_response({
            "results": [{
                "id": "https://openalex.org/W456",
                "doi": "https://doi.org/10.1234/title",
                "title": "Exact Title",
                "publication_year": 2025,
                "open_access": {"is_oa": False, "oa_url": None},
            }]
        })

    monkeypatch.setattr("paperlab.enrich.openalex_client.get_json", fake_get_json)

    result = openalex_client.resolve_by_title("Exact Title", mailto="user@example.com")

    assert captured["url"] == "https://api.openalex.org/works"
    assert captured["kwargs"]["params"] == {
        "search": "Exact Title",
        "per_page": 1,
        "select": EXPECTED_SELECT,
        "mailto": "user@example.com",
    }
    assert result == {
        "openalex_id": "https://openalex.org/W456",
        "doi": "https://doi.org/10.1234/title",
        "title": "Exact Title",
        "year": 2025,
        "is_oa": False,
        "oa_url": None,
    }


def test_get_forward_citations_sends_select_param(monkeypatch):
    captured = {}

    def fake_get_json(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _make_response({
            "results": [{
                "id": "https://openalex.org/W789",
                "doi": "https://doi.org/10.1234/citer",
                "title": "Citing Paper",
                "publication_year": 2025,
                "open_access": {"is_oa": True, "oa_url": "https://example.com/citer.pdf"},
            }]
        })

    monkeypatch.setattr("paperlab.enrich.openalex_client.get_json", fake_get_json)

    results = openalex_client.get_forward_citations(
        "https://openalex.org/W123", 2024, 2026, 30, mailto="user@example.com"
    )

    assert captured["url"] == "https://api.openalex.org/works"
    assert captured["kwargs"]["params"] == {
        "filter": "cites:https://openalex.org/W123,from_publication_date:2024-01-01,to_publication_date:2026-12-31",
        "per_page": 30,
        "select": EXPECTED_SELECT,
        "mailto": "user@example.com",
    }
    assert results == [{
        "openalex_id": "https://openalex.org/W789",
        "doi": "https://doi.org/10.1234/citer",
        "title": "Citing Paper",
        "year": 2025,
        "is_oa": True,
        "oa_url": "https://example.com/citer.pdf",
    }]
