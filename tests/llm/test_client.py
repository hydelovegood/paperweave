from __future__ import annotations

import pytest

from paperlab.llm.client import call_llm


def test_call_llm_raises_when_api_key_missing():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        call_llm(
            api_key="",
            base_url="https://open.bigmodel.cn/api/coding/paas/v4",
            model="glm-5.1",
            system_prompt="You are a test.",
            user_prompt="Return JSON.",
        )


def test_call_llm_raises_when_base_url_missing():
    with pytest.raises(ValueError, match="base_url"):
        call_llm(
            api_key="dummy-key",
            base_url="",
            model="glm-5.1",
            system_prompt="You are a test.",
            user_prompt="Return JSON.",
        )


def test_call_llm_raises_when_model_missing():
    with pytest.raises(ValueError, match="model"):
        call_llm(
            api_key="dummy-key",
            base_url="https://open.bigmodel.cn/api/coding/paas/v4",
            model="",
            system_prompt="You are a test.",
            user_prompt="Return JSON.",
        )


def test_client_cache_key_does_not_store_raw_api_key(monkeypatch):
    from paperlab.llm import client as llm_client

    created = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)

    llm_client._client_cache.clear()
    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)

    raw_key = "secret-api-key-for-cache-test"
    llm_client._get_client(raw_key, "https://example.test/v1", max_retries=2)

    assert created[0]["api_key"] == raw_key
    assert all(raw_key not in cache_key for cache_key in llm_client._client_cache)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://open.bigmodel.cn/api/coding/paas/v4",
        "http://127.0.0.1:8000/v1",
        "https://127.0.0.1:8443/v1",
        "https://localhost/v1",
        "https://sub.localhost/v1",
        "https://[::1]/v1",
        "https://[::ffff:127.0.0.1]/v1",
        "https://10.0.0.1/v1",
        "https://172.16.0.1/v1",
        "https://192.168.1.1/v1",
        "https://169.254.169.254/latest/meta-data",
        "https://[fe80::1]/v1",
        "https://metadata.google.internal/computeMetadata/v1",
        "https://user:secret@api.example.com/v1",
    ],
)
def test_call_llm_rejects_unsafe_base_urls_before_creating_client(monkeypatch, bad_url):
    from paperlab.llm import client as llm_client

    created = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)

    llm_client._client_cache.clear()
    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)

    with pytest.raises(ValueError):
        call_llm(
            api_key="canary-secret-key",
            base_url=bad_url,
            model="glm-5.1",
            system_prompt="You are a test.",
            user_prompt="Return JSON.",
        )

    assert created == []


def test_call_llm_rejects_hostname_resolving_to_private_ip(monkeypatch):
    import socket

    from paperlab.llm import client as llm_client

    created = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)

    llm_client._client_cache.clear()
    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))],
    )

    with pytest.raises(ValueError, match="blocked loopback, private, or link-local"):
        call_llm(
            api_key="canary-secret-key",
            base_url="https://rebind.example.com/v1",
            model="glm-5.1",
            system_prompt="You are a test.",
            user_prompt="Return JSON.",
        )

    assert created == []

