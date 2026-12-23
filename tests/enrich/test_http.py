from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from paperlab.enrich.http import _get_session, get_json


class _FakeResponse:
    def __init__(self, status_code: int, headers: dict[str, str] | None = None):
        self.status_code = status_code
        if headers is not None:
            self.headers = headers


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


def test_get_session_is_thread_local():
    same_thread_a = _get_session()
    same_thread_b = _get_session()
    assert same_thread_a is same_thread_b

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_get_session)
        f2 = pool.submit(_get_session)
        s1 = f1.result()
        s2 = f2.result()

    assert s1 is not same_thread_a
    assert s2 is not same_thread_a


def test_get_json_honors_numeric_retry_after(monkeypatch):
    slept: list[float] = []
    responses = [_FakeResponse(429, headers={"Retry-After": "1.75"}), _FakeResponse(200)]

    monkeypatch.setattr("paperlab.enrich.http.time.sleep", slept.append)
    monkeypatch.setattr("paperlab.enrich.http.requests.Session.get", lambda *a, **kw: responses.pop(0))

    response = get_json("https://example.com", backoff_base=0.5)

    assert response.status_code == 200
    assert slept == [1.75]


def test_get_json_jittered_backoff_on_invalid_retry_after(monkeypatch):
    slept: list[float] = []
    responses = [
        _FakeResponse(429, headers={"Retry-After": "not-a-number"}),
        _FakeResponse(503, headers={"Retry-After": "-2"}),
        _FakeResponse(200),
    ]

    monkeypatch.setattr("paperlab.enrich.http.time.sleep", slept.append)
    monkeypatch.setattr("paperlab.enrich.http.random.uniform", lambda lo, hi: hi)
    monkeypatch.setattr("paperlab.enrich.http.requests.Session.get", lambda *a, **kw: responses.pop(0))

    response = get_json("https://example.com", retries=3, backoff_base=0.5)

    assert response.status_code == 200
    # attempt 0: base=0.5, jitter=0.25 -> 0.75; attempt 1: base=1.0, jitter=0.5 -> 1.5
    assert slept == [0.75, 1.5]
