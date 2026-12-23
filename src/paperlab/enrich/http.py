from __future__ import annotations

import math
import random
import threading
import time
from typing import Any

import requests

_thread_local = threading.local()


def _get_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        _thread_local.session = session
    return session


def _retry_delay(response: requests.Response, attempt: int, backoff_base: float) -> float:
    headers = getattr(response, "headers", None) or {}
    retry_after = headers.get("Retry-After") if "Retry-After" in headers else headers.get("retry-after")
    if retry_after is not None:
        try:
            parsed = float(retry_after)
            if math.isfinite(parsed) and parsed >= 0:
                return parsed
        except (TypeError, ValueError):
            pass
    base_delay = backoff_base * (2**attempt)
    return base_delay + random.uniform(0, base_delay * 0.5)


def get_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    retries: int = 3,
    backoff_base: float = 0.5,
) -> requests.Response:
    last_response: requests.Response | None = None
    for attempt in range(retries):
        response = _get_session().get(url, params=params, headers=headers, timeout=timeout)
        last_response = response
        if response.status_code in {429, 500, 502, 503, 504} and attempt < retries - 1:
            time.sleep(_retry_delay(response, attempt, backoff_base))
            continue
        return response
    assert last_response is not None
    return last_response
