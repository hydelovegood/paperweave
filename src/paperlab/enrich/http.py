from __future__ import annotations

import math
import random
import threading
import time
from typing import Any

import requests

_thread_local = threading.local()
MAX_RETRY_AFTER_SECONDS = 60.0


def _get_session() -> requests.Session:
    session: requests.Session | None = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        _thread_local.session = session
    return session


def _parse_retry_after(response: requests.Response) -> float | None:
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        delay = float(str(raw).strip())
    except ValueError:
        return None
    if not math.isfinite(delay) or delay < 0:
        return None
    return delay


def _compute_retry_delay(
    response: requests.Response,
    attempt: int,
    backoff_base: float,
    *,
    max_retry_after: float = MAX_RETRY_AFTER_SECONDS,
) -> float | None:
    base_delay = backoff_base * (2**attempt)
    jitter_cap = max(0.0, min(backoff_base, 0.5))
    jitter = random.uniform(0.0, jitter_cap)

    if response.status_code in {429, 503}:
        retry_after = _parse_retry_after(response)
        if retry_after is not None:
            if retry_after > max_retry_after:
                return None
            return retry_after + jitter

    return base_delay + jitter


def get_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    retries: int = 3,
    backoff_base: float = 0.5,
    max_retry_after: float = MAX_RETRY_AFTER_SECONDS,
) -> requests.Response:
    last_response: requests.Response | None = None
    for attempt in range(retries):
        response = _get_session().get(url, params=params, headers=headers, timeout=timeout)
        last_response = response
        if response.status_code in {429, 500, 502, 503, 504} and attempt < retries - 1:
            delay = _compute_retry_delay(
                response,
                attempt,
                backoff_base,
                max_retry_after=max_retry_after,
            )
            if delay is None:
                return response
            time.sleep(delay)
            continue
        return response
    assert last_response is not None
    return last_response
