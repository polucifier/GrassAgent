"""OpenAI-compatible provider: tool calls, usage, and host pinning."""

from __future__ import annotations

import json

import pytest

from config import GenerationConfig
from llm_provider import (
    DEFAULT_REMOTE_MAX_TOKENS,
    OpenAICompatProvider,
    ToolCallRequest,
    build_provider,
)


def test_remote_completion_cap_allows_benchmark_scripts():
    assert DEFAULT_REMOTE_MAX_TOKENS == 8192


def _provider(**overrides) -> OpenAICompatProvider:
    config = GenerationConfig(
        model="deepseek-v4.1-flash",
        provider="openai-compat",
        base_url="https://opencode.ai/zen/go/v1",
        api_key_env="TEST_OPENAI_KEY",
        provider_timeout_s=30,
        **overrides,
    )
    return OpenAICompatProvider(
        config,
        default_options={"num_predict": 512},
        embedding_provider=object(),
    )


def _response(content="", tool_calls=None, prompt=11, completion=4):
    return {
        "choices": [{"message": {"content": content, "tool_calls": tool_calls or []}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


def test_chat_with_tools_parses_native_calls_and_usage(monkeypatch):
    provider = _provider()
    payloads: list[dict] = []
    monkeypatch.setattr(
        provider,
        "_post",
        lambda payload: payloads.append(payload)
        or _response(
            tool_calls=[
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "describe_raster",
                        "arguments": json.dumps({"map_name": "elevation"}),
                    },
                }
            ]
        ),
    )

    content, calls, stats = provider.chat_with_tools(
        [{"role": "user", "content": "inspect"}],
        tools=[{"type": "function", "function": {"name": "describe_raster"}}],
    )

    assert content == ""
    assert calls == [
        ToolCallRequest(
            name="describe_raster",
            arguments={"map_name": "elevation"},
            id="call_abc",
        )
    ]
    assert stats == {"prompt_tokens": 11, "completion_tokens": 4}
    assert payloads[0]["model"] == "deepseek-v4.1-flash"
    assert payloads[0]["max_tokens"] == 512
    assert "tools" in payloads[0]
    assert "/chat/completions" in provider._endpoint


def test_chat_with_tools_assigns_ids_to_text_fallback_calls(monkeypatch):
    provider = _provider()
    monkeypatch.setattr(
        provider,
        "_post",
        lambda payload: _response(
            content=(
                '〔{"name": "get_manual_card", '
                '"arguments": {"module_name": "r.recode"}}〕'
            )
        ),
    )

    _, calls, _ = provider.chat_with_tools(
        [{"role": "user", "content": "inspect"}],
        tools=[{"type": "function", "function": {"name": "get_manual_card"}}],
    )

    assert calls[0].name == "get_manual_card"
    assert calls[0].id


def test_tool_history_is_normalised_for_openai(monkeypatch):
    provider = _provider()
    monkeypatch.setattr(
        provider,
        "_post",
        lambda payload: _response(content="done"),
    )
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1"}]},
        {"role": "tool", "name": "describe_raster", "content": "obs"},
    ]

    provider.chat(messages)

    prepared = provider._prepare_messages(messages)
    assert "name" not in prepared[1]
    assert prepared[1]["tool_call_id"] == "call_1"


def test_embeddings_delegate_to_local_provider():
    class Local:
        def generate_embeddings(self, text):
            return [0.5, 0.25]

    config = GenerationConfig(
        provider="openai-compat",
        base_url="https://opencode.ai/zen/go/v1",
        api_key_env="TEST_OPENAI_KEY",
    )
    provider = OpenAICompatProvider(config, embedding_provider=Local())
    assert provider.generate_embeddings("slope") == [0.5, 0.25]


def test_invalid_base_url_is_rejected():
    config = GenerationConfig(
        provider="openai-compat",
        base_url="ftp://example.test/v1",
    )
    with pytest.raises(ValueError):
        OpenAICompatProvider(config, embedding_provider=object())


def test_build_provider_selects_openai_compat():
    config = GenerationConfig(
        provider="openai-compat",
        base_url="https://opencode.ai/zen/go/v1",
        api_key_env="TEST_OPENAI_KEY",
    )
    provider = build_provider(config)
    assert isinstance(provider, OpenAICompatProvider)


def test_missing_key_fails_before_network(monkeypatch):
    provider = _provider()
    monkeypatch.delenv("TEST_OPENAI_KEY", raising=False)
    with pytest.raises(RuntimeError):
        provider.chat([{"role": "user", "content": "hello"}])


def test_opencode_session_header_is_sent(monkeypatch):
    provider = _provider()
    monkeypatch.setenv("TEST_OPENAI_KEY", "test-key")
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(_response(content="ok")).encode()

    class Opener:
        def open(self, request, timeout=None):
            captured["request"] = request
            return Response()

    provider._opener = Opener()
    assert provider.chat([{"role": "user", "content": "hello"}]) == "ok"
    request = captured["request"]
    assert request.get_header("X-opencode-session") == provider.session_id
    assert request.get_header("User-agent") == "grass-agent/1.0"
