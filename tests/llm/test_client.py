from __future__ import annotations

import pytest

from paperlab.llm.client import call_llm, extract_json_array, extract_json_object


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


def _patch_fake_client(monkeypatch, response):
    from types import SimpleNamespace

    from paperlab.llm import client as llm_client

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response),
        )
    )
    monkeypatch.setattr(llm_client, "_get_client", lambda *a, **kw: fake_client)


def test_call_llm_raises_value_error_on_empty_choices(monkeypatch):
    from types import SimpleNamespace

    _patch_fake_client(monkeypatch, SimpleNamespace(choices=[]))
    with pytest.raises(ValueError, match="no choices"):
        call_llm(
            api_key="dummy-key",
            base_url="https://example.test/v1",
            model="glm-5.1",
            system_prompt="sys",
            user_prompt="usr",
        )


@pytest.mark.parametrize("bad_content", [None, "", "   ", 123])
def test_call_llm_raises_value_error_on_invalid_or_empty_content(monkeypatch, bad_content):
    from types import SimpleNamespace

    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=bad_content))])
    _patch_fake_client(monkeypatch, response)
    with pytest.raises(ValueError, match="empty or non-string content"):
        call_llm(
            api_key="dummy-key",
            base_url="https://example.test/v1",
            model="glm-5.1",
            system_prompt="sys",
            user_prompt="usr",
        )


@pytest.mark.parametrize("bad_input", [None, 123, ["a"], {"k": "v"}])
def test_extract_json_helpers_raise_value_error_on_non_string_input(bad_input):
    with pytest.raises(ValueError, match="must be a string"):
        extract_json_object(bad_input)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be a string"):
        extract_json_array(bad_input)  # type: ignore[arg-type]
