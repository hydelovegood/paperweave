from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from paperlab.enrich.http import _get_session, get_json


class _FakeResponse:
    def __init__(self, status_code: int, headers: dict[str, str] | None = None):
        self.status_code = status_code
        self.headers = headers or {}


def test_get_json_retries_on_429(monkeypatch):
    calls = []
    responses = [_FakeResponse(429), _FakeResponse(200)]

    monkeypatch.setattr("paperlab.enrich.http.time.sleep", lambda *_: None)

    def fake_get(*args, **kwargs):
        calls.append(1)
        return responses.pop(0)

    monkeypatch.setattr("paperlab.enrich.http.requests.Session.get", fake_get)

    response = get_json("https://example.com")

    assert response.status_code == 200
    assert len(calls) == 2


def test_get_json_retries_on_5xx(monkeypatch):
    calls = []
    responses = [_FakeResponse(503), _FakeResponse(200)]

    monkeypatch.setattr("paperlab.enrich.http.time.sleep", lambda *_: None)

    def fake_get(*args, **kwargs):
        calls.append(1)
        return responses.pop(0)

    monkeypatch.setattr("paperlab.enrich.http.requests.Session.get", fake_get)

    response = get_json("https://example.com")

    assert response.status_code == 200
    assert len(calls) == 2


def test_get_session_returns_distinct_sessions_across_threads():
    import threading

    barrier = threading.Barrier(4)

    def worker(_index: int) -> tuple[int, int, int]:
        barrier.wait()
        first = _get_session()
        second = _get_session()
        return threading.get_ident(), id(first), id(second)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))

    # Same thread reuses its session
    for _tid, first_id, second_id in results:
        assert first_id == second_id

    # Distinct threads receive distinct Session instances
    unique_threads = {tid for tid, _, _ in results}
    unique_sessions = {first_id for _, first_id, _ in results}
    assert len(unique_threads) == 4
    assert len(unique_sessions) == 4


def test_get_json_honors_retry_after_with_jitter_on_429(monkeypatch):
    sleeps: list[float] = []
    responses = [
        _FakeResponse(429, headers={"Retry-After": "3"}),
        _FakeResponse(200),
    ]

    monkeypatch.setattr("paperlab.enrich.http.random.uniform", lambda a, b: 0.25)
    monkeypatch.setattr("paperlab.enrich.http.time.sleep", sleeps.append)
    monkeypatch.setattr(
        "paperlab.enrich.http.requests.Session.get",
        lambda *args, **kwargs: responses.pop(0),
    )

    response = get_json("https://example.com", backoff_base=0.5)

    assert response.status_code == 200
    assert sleeps == [3.25]


def test_get_json_honors_retry_after_with_jitter_on_503(monkeypatch):
    sleeps: list[float] = []
    responses = [
        _FakeResponse(503, headers={"Retry-After": "1.5"}),
        _FakeResponse(200),
    ]

    monkeypatch.setattr("paperlab.enrich.http.random.uniform", lambda a, b: 0.1)
    monkeypatch.setattr("paperlab.enrich.http.time.sleep", sleeps.append)
    monkeypatch.setattr(
        "paperlab.enrich.http.requests.Session.get",
        lambda *args, **kwargs: responses.pop(0),
    )

    response = get_json("https://example.com", backoff_base=0.5)

    assert response.status_code == 200
    assert sleeps == [1.6]


def test_get_json_aborts_retry_when_retry_after_exceeds_max(monkeypatch):
    sleeps: list[float] = []
    calls = 0

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _FakeResponse(429, headers={"Retry-After": "3600"})

    monkeypatch.setattr("paperlab.enrich.http.time.sleep", sleeps.append)
    monkeypatch.setattr("paperlab.enrich.http.requests.Session.get", fake_get)

    response = get_json("https://example.com", max_retry_after=60.0)

    assert response.status_code == 429
    assert calls == 1
    assert sleeps == []


def test_get_json_applies_bounded_jitter_to_exponential_backoff(monkeypatch):
    sleeps: list[float] = []
    responses = [_FakeResponse(429), _FakeResponse(500), _FakeResponse(200)]

    monkeypatch.setattr("paperlab.enrich.http.random.uniform", lambda a, b: b * 0.5)
    monkeypatch.setattr("paperlab.enrich.http.time.sleep", sleeps.append)
    monkeypatch.setattr(
        "paperlab.enrich.http.requests.Session.get",
        lambda *args, **kwargs: responses.pop(0),
    )

    response = get_json("https://example.com", backoff_base=0.5, retries=3)

    assert response.status_code == 200
    # attempt 0: 0.5 + 0.25 = 0.75; attempt 1: 1.0 + 0.25 = 1.25
    assert sleeps == [0.75, 1.25]


def test_get_json_jittered_backoff_on_invalid_retry_after(monkeypatch):
    sleeps: list[float] = []
    responses = [
        _FakeResponse(429, headers={"Retry-After": "not-a-number"}),
        _FakeResponse(503, headers={"Retry-After": "-2"}),
        _FakeResponse(200),
    ]

    monkeypatch.setattr("paperlab.enrich.http.time.sleep", sleeps.append)
    monkeypatch.setattr("paperlab.enrich.http.random.uniform", lambda lo, hi: hi)
    monkeypatch.setattr(
        "paperlab.enrich.http.requests.Session.get",
        lambda *args, **kwargs: responses.pop(0),
    )

    response = get_json("https://example.com", retries=3, backoff_base=0.5)

    assert response.status_code == 200
    # attempt 0: base=0.5, jitter=0.5 -> 1.0; attempt 1: base=1.0, jitter=0.5 -> 1.5
    assert sleeps == [1.0, 1.5]
