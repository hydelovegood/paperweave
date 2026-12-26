from __future__ import annotations

from paperlab.enrich import crossref_client

EXPECTED_SELECT = "DOI,title,published-print,published-online,created"


def _make_response(payload: dict, status_code: int = 200):
    return type("R", (), {
        "status_code": status_code,
        "json": lambda self: payload,
        "raise_for_status": lambda self: None,
    })()


def test_resolve_by_title_sends_select_param(monkeypatch):
    captured = {}

    def fake_get_json(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _make_response({
            "message": {
                "items": [{
                    "DOI": "10.1000/test",
                    "title": ["Sample Crossref Title"],
                    "published-online": {"date-parts": [[2025, 3, 1]]},
                }]
            }
        })

    monkeypatch.setattr("paperlab.enrich.crossref_client.get_json", fake_get_json)

    result = crossref_client.resolve_by_title("Sample Crossref Title", mailto="user@example.com")

    assert captured["url"] == "https://api.crossref.org/works"
    assert captured["kwargs"]["params"] == {
        "query.title": "Sample Crossref Title",
        "rows": 1,
        "select": EXPECTED_SELECT,
    }
    assert captured["kwargs"]["headers"] == {"User-Agent": "PaperLab/0.1 (mailto:user@example.com)"}
    assert captured["kwargs"]["timeout"] == 30
    assert result == {
        "doi": "10.1000/test",
        "title": "Sample Crossref Title",
        "year": 2025,
    }


def test_resolve_by_title_returns_none_when_empty(monkeypatch):
    monkeypatch.setattr(
        "paperlab.enrich.crossref_client.get_json",
        lambda *a, **kw: _make_response({"message": {"items": []}}),
    )

    assert crossref_client.resolve_by_title("No Match") is None


def test_resolve_by_doi_omits_select_param(monkeypatch):
    captured = {}

    def fake_get_json(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _make_response({
            "message": {
                "DOI": "10.1000/single",
                "title": ["Single DOI Work"],
                "published-print": {"date-parts": [[2024]]},
            }
        })

    monkeypatch.setattr("paperlab.enrich.crossref_client.get_json", fake_get_json)

    result = crossref_client.resolve_by_doi("10.1000/single", mailto="user@example.com")

    assert captured["url"] == "https://api.crossref.org/works/10.1000%2Fsingle"
    assert "params" not in captured["kwargs"]
    assert captured["kwargs"]["headers"] == {"User-Agent": "PaperLab/0.1 (mailto:user@example.com)"}
    assert result == {
        "doi": "10.1000/single",
        "title": "Single DOI Work",
        "year": 2024,
    }


def test_resolve_by_doi_handles_404(monkeypatch):
    monkeypatch.setattr(
        "paperlab.enrich.crossref_client.get_json",
        lambda *a, **kw: _make_response({}, status_code=404),
    )

    assert crossref_client.resolve_by_doi("10.1000/missing") is None
