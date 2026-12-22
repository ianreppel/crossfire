"""Tests for the provider abstraction and wire-protocol adapters."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any

import httpx
import pytest

import crossfire.core.providers as providers_module
from crossfire.core.domain import ProviderConfiguration, Role, strip_provider_pin
from crossfire.core.providers import (
    AuthenticationError,
    EmptyResponseError,
    InputBlockedError,
    InsufficientCreditsError,
    Protocol,
    RefusalResponseError,
    TruncatedResponseError,
    UnsupportedProtocolError,
    build_request,
    call_model,
    call_with_retry,
    extract_response_text,
    extract_usage,
    resolve_protocol,
)

_OPENCODE = ProviderConfiguration(
    name="opencode-zen",
    base_url="https://opencode.ai/zen/v1",
    api_key_env="OPENCODE_API_KEY",
    requires_session=True,
)
_OPENROUTER = ProviderConfiguration(
    name="openrouter",
    base_url="https://openrouter.ai/api/v1",
    api_key_env="OPENROUTER_API_KEY",
)
_OLLAMA = ProviderConfiguration(
    name="ollama",
    base_url="https://ollama.com/v1",
    api_key_env="OLLAMA_API_KEY",
)
_SYNTHETIC = ProviderConfiguration(
    name="synthetic",
    base_url="https://api.synthetic.new/openai/v1",
    api_key_env="SYNTHETIC_API_KEY",
)
_REFUSELESS = ProviderConfiguration(
    name="refuseless",
    base_url="https://api.refuseless.com/v1",
    api_key_env="REFUSELESS_API_KEY",
)
_VENICE = ProviderConfiguration(
    name="venice",
    base_url="https://api.venice.ai/api/v1",
    api_key_env="VENICE_API_KEY",
)


class TestStripProviderPin:
    def test_strips_known_provider_pin(self) -> None:
        assert strip_provider_pin("opencode-zen:glm-5.3") == "glm-5.3"
        assert strip_provider_pin("openrouter:anthropic/claude-sonnet-4") == "anthropic/claude-sonnet-4"
        assert strip_provider_pin("ollama:kimi-k3") == "kimi-k3"
        assert strip_provider_pin("refuseless:kimi-k3.1-pro-abliterated") == "kimi-k3.1-pro-abliterated"
        assert strip_provider_pin("venice:obliteratus-kimi-k3-1-pro") == "obliteratus-kimi-k3-1-pro"

    def test_leaves_neutral_slug_untouched(self) -> None:
        assert strip_provider_pin("anthropic/claude-sonnet-4") == "anthropic/claude-sonnet-4"

    def test_leaves_colon_in_wire_id_untouched(self) -> None:
        assert strip_provider_pin("anthropic/claude-sonnet-4:batch") == "anthropic/claude-sonnet-4:batch"
        assert strip_provider_pin("syn:large:text") == "syn:large:text"
        assert strip_provider_pin("hf:zai-org/GLM-5.3-Flash") == "hf:zai-org/GLM-5.3-Flash"

    def test_strips_configured_provider_pin(self) -> None:
        assert strip_provider_pin("custom:vendor/model", {"custom"}) == "vendor/model"


class TestResolveProtocol:
    @pytest.mark.parametrize(
        ("wire_model_id", "expected"),
        [
            ("glm-5.3", "chat"),
            ("kimi-k3", "chat"),
            ("deepseek-v4.1-flash", "chat"),
            ("claude-fable-5-1", "messages"),
            ("qwen3.8-flash", "messages"),
            ("qwen3.6-plus", "messages"),
            ("qwen3.8-max", "chat"),
            ("minimax-m3", "chat"),
            ("gpt-6-astra", "responses"),
            ("gpt-6-luna", "responses"),
            ("gpt-5.6-luna", "responses"),
            ("gpt-5.5", "responses"),
            ("gpt-5-codex", "responses"),
            ("grok-4.7", "responses"),
        ],
    )
    def test_opencode_protocols(self, wire_model_id: str, expected: str):
        assert resolve_protocol(_OPENCODE, wire_model_id) == expected

    def test_openrouter_is_always_chat(self):
        assert resolve_protocol(_OPENROUTER, "anthropic/claude-sonnet-4") == "chat"

    def test_ollama_is_always_chat(self):
        # Ollama Cloud serves every model on the OpenAI-compatible chat endpoint, so family-like names such as
        # muse-spark-open must not select the responses protocol.
        assert resolve_protocol(_OLLAMA, "kimi-k3") == "chat"
        assert resolve_protocol(_OLLAMA, "gpt-oss:120b") == "chat"
        assert resolve_protocol(_OLLAMA, "muse-spark-open") == "chat"

    def test_synthetic_is_always_chat(self):
        assert resolve_protocol(_SYNTHETIC, "syn:large:text") == "chat"
        assert resolve_protocol(_SYNTHETIC, "hf:zai-org/GLM-5.3-Flash") == "chat"
        assert _SYNTHETIC.resolve_wire_model_id("syn:large:text") == "syn:large:text"
        assert _SYNTHETIC.resolve_wire_model_id("hf:zai-org/GLM-5.3-Flash") == "hf:zai-org/GLM-5.3-Flash"

    def test_refuseless_is_always_chat(self):
        # Real catalogue id plus a muse- control: the short-circuit fires before the family prefixes.
        assert resolve_protocol(_REFUSELESS, "deepseek-v4.1-flash-abliterated") == "chat"
        assert resolve_protocol(_REFUSELESS, "muse-spark-open") == "chat"

    def test_venice_is_always_chat(self):
        # Real catalogue id plus a muse- control: the short-circuit fires before the family prefixes.
        assert resolve_protocol(_VENICE, "obliteratus-kimi-k3-1-pro") == "chat"
        assert resolve_protocol(_VENICE, "muse-spark-open") == "chat"

    def test_pinned_alias_keeps_its_resolved_protocol(self) -> None:
        provider = ProviderConfiguration(
            name="opencode-zen",
            base_url="https://opencode.ai/zen/v1",
            api_key_env="OPENCODE_API_KEY",
            model_ids=(("openai/gpt-6-sol", "gpt-6-sol"),),
        )
        wire_model_id = provider.resolve_wire_model_id("opencode-zen:openai/gpt-6-sol")
        assert wire_model_id == "gpt-6-sol"
        assert resolve_protocol(provider, wire_model_id) == "responses"

    def test_gemini_raises(self):
        with pytest.raises(UnsupportedProtocolError):
            resolve_protocol(_OPENCODE, "gemini-3.8-flash")


class TestBuildRequest:
    def test_chat_request(self):
        url, headers, payload = build_request(
            provider=_OPENCODE,
            protocol="chat",
            wire_model_id="glm-5.3",
            system_prompt="sys",
            user_prompt="usr",
            api_key="k",
            max_tokens=64,
            temperature=0.7,
            session_id="session-1",
        )
        assert url == "https://opencode.ai/zen/v1/chat/completions"
        assert headers["Authorization"] == "Bearer k"
        assert headers["x-opencode-session"] == "session-1"
        assert payload["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
        assert payload["temperature"] == 0.7
        assert payload["max_tokens"] == 64

    def test_chat_omits_temperature_when_none(self):
        _, _, payload = build_request(
            provider=_OPENCODE,
            protocol="chat",
            wire_model_id="glm-5.3",
            system_prompt="sys",
            user_prompt="usr",
            api_key="k",
            max_tokens=64,
            temperature=None,
            session_id="session-1",
        )
        assert "temperature" not in payload

    def test_ollama_chat_request(self):
        url, headers, payload = build_request(
            provider=_OLLAMA,
            protocol="chat",
            wire_model_id="kimi-k3",
            system_prompt="sys",
            user_prompt="usr",
            api_key="k",
            max_tokens=64,
            temperature=0.2,
            session_id="session-1",
        )
        assert url == "https://ollama.com/v1/chat/completions"
        assert headers["Authorization"] == "Bearer k"
        assert "x-opencode-session" not in headers
        assert "provider" not in payload
        assert payload["model"] == "kimi-k3"
        assert payload["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]

    @pytest.mark.parametrize(
        ("provider", "wire_model_id", "base_url"),
        [
            (_REFUSELESS, "deepseek-v4.1-flash-abliterated", "https://api.refuseless.com/v1"),
            (_VENICE, "obliteratus-kimi-k3-1-pro", "https://api.venice.ai/api/v1"),
        ],
    )
    def test_refuseless_and_venice_chat_requests(
        self, provider: ProviderConfiguration, wire_model_id: str, base_url: str
    ) -> None:
        url, headers, payload = build_request(
            provider=provider,
            protocol="chat",
            wire_model_id=wire_model_id,
            system_prompt="sys",
            user_prompt="usr",
            api_key="k",
            max_tokens=64,
            temperature=0.2,
            session_id="session-1",
        )
        assert url == f"{base_url}/chat/completions"
        assert headers["Authorization"] == "Bearer k"
        assert "x-opencode-session" not in headers
        assert "provider" not in payload
        assert payload["model"] == wire_model_id
        assert payload["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]

    def test_session_header_omitted_when_not_required(self):
        _, headers, _ = build_request(
            provider=_OPENROUTER,
            protocol="chat",
            wire_model_id="anthropic/claude-sonnet-4",
            system_prompt="sys",
            user_prompt="usr",
            api_key="k",
            max_tokens=64,
            temperature=0.2,
            session_id="session-1",
        )
        assert "x-opencode-session" not in headers

    def test_messages_request(self):
        url, headers, payload = build_request(
            provider=_OPENCODE,
            protocol="messages",
            wire_model_id="claude-fable-5-1",
            system_prompt="sys",
            user_prompt="usr",
            api_key="k",
            max_tokens=128,
            temperature=None,
            session_id="session-1",
            reasoning_effort="high",
        )
        assert url == "https://opencode.ai/zen/v1/messages"
        assert headers["x-api-key"] == "k"
        assert headers["anthropic-version"]
        assert payload["system"] == "sys"
        assert payload["messages"] == [{"role": "user", "content": "usr"}]
        assert "temperature" not in payload
        # Reasoning effort has no messages-protocol equivalent, so it is never sent.
        assert "thinking" not in payload

    def test_responses_request_with_reasoning(self):
        url, headers, payload = build_request(
            provider=_OPENCODE,
            protocol="responses",
            wire_model_id="gpt-6-luna",
            system_prompt="sys",
            user_prompt="usr",
            api_key="k",
            max_tokens=128,
            temperature=None,
            session_id="session-1",
            reasoning_effort="low",
        )
        assert url == "https://opencode.ai/zen/v1/responses"
        assert headers["Authorization"] == "Bearer k"
        assert payload["instructions"] == "sys"
        assert payload["input"] == "usr"
        assert payload["max_output_tokens"] == 128
        assert payload["reasoning"] == {"effort": "low"}

    @pytest.mark.parametrize(
        ("deny_data_collection", "require_zdr", "expected"),
        [
            (True, True, {"data_collection": "deny", "zdr": True}),
            (True, False, {"data_collection": "deny"}),
            (False, True, {"zdr": True}),
            (False, False, None),
        ],
    )
    def test_openrouter_routing_follows_the_privacy_settings(
        self, deny_data_collection: bool, require_zdr: bool, expected: dict[str, object] | None
    ):
        provider = replace(_OPENROUTER, deny_data_collection=deny_data_collection, require_zdr=require_zdr)
        _, _, payload = build_request(
            provider=provider,
            protocol="chat",
            wire_model_id="anthropic/claude-sonnet-4",
            system_prompt="sys",
            user_prompt="usr",
            api_key="k",
            max_tokens=64,
            temperature=0.2,
            session_id="session-1",
        )
        assert payload.get("provider") == expected

    @pytest.mark.parametrize("provider", [_OPENCODE, _SYNTHETIC])
    def test_other_gateways_carry_no_routing_object(self, provider: ProviderConfiguration):
        _, _, payload = build_request(
            provider=provider,
            protocol="chat",
            wire_model_id="glm-5.3" if provider is _OPENCODE else "syn:large:text",
            system_prompt="sys",
            user_prompt="usr",
            api_key="k",
            max_tokens=64,
            temperature=0.2,
            session_id="session-1",
        )
        assert "provider" not in payload


class TestExtractResponseText:
    def test_chat(self):
        data = {"choices": [{"finish_reason": "stop", "message": {"content": "hello"}}]}
        assert extract_response_text("chat", data) == "hello"

    def test_messages(self):
        data = {"content": [{"type": "text", "text": "hello"}]}
        assert extract_response_text("messages", data) == "hello"

    def test_responses(self):
        data = {"output": [{"type": "message", "content": [{"type": "output_text", "text": "hello"}]}]}
        assert extract_response_text("responses", data) == "hello"

    def test_empty_raises(self):
        with pytest.raises(EmptyResponseError):
            extract_response_text("chat", {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]})

    def test_truncated_empty_raises_truncated(self):
        data = {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}
        with pytest.raises(TruncatedResponseError):
            extract_response_text("chat", data)

    def test_messages_truncated(self):
        with pytest.raises(TruncatedResponseError):
            extract_response_text("messages", {"stop_reason": "max_tokens", "content": []})

    def test_messages_refusal_raises_refusal(self):
        with pytest.raises(RefusalResponseError):
            extract_response_text("messages", {"stop_reason": "refusal", "content": []})

    def test_chat_content_filter_raises_refusal(self):
        data = {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}
        with pytest.raises(RefusalResponseError):
            extract_response_text("chat", data)

    def test_responses_truncated(self):
        data = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
        with pytest.raises(TruncatedResponseError):
            extract_response_text("responses", data)

    def test_responses_content_filter_raises_refusal(self):
        data = {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}}
        with pytest.raises(RefusalResponseError):
            extract_response_text("responses", data)

    def test_empty_diagnostics_included(self):
        with pytest.raises(EmptyResponseError, match="stop_reason"):
            extract_response_text("messages", {"stop_reason": "end_turn", "content": []})

    @pytest.mark.parametrize(
        ("protocol", "data"),
        [
            ("chat", {"choices": [{"finish_reason": "length", "message": {"content": "half a candidate"}}]}),
            ("messages", {"stop_reason": "max_tokens", "content": [{"type": "text", "text": "half a candidate"}]}),
            (
                "responses",
                {
                    "status": "incomplete",
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": "half a candidate"}]}],
                },
            ),
        ],
    )
    def test_truncated_partial_text_still_raises(self, protocol: Protocol, data: dict[str, Any]) -> None:
        with pytest.raises(TruncatedResponseError):
            extract_response_text(protocol, data)

    @pytest.mark.parametrize(
        ("protocol", "data"),
        [
            ("chat", {"choices": [{"finish_reason": "content_filter", "message": {"content": "filtered"}}]}),
            ("messages", {"stop_reason": "refusal", "content": [{"type": "text", "text": "I cannot"}]}),
            (
                "responses",
                {
                    "status": "incomplete",
                    "incomplete_details": {"reason": "content_filter"},
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": "filtered"}]}],
                },
            ),
        ],
    )
    def test_refusal_with_text_still_raises(self, protocol: Protocol, data: dict[str, Any]) -> None:
        with pytest.raises(RefusalResponseError):
            extract_response_text(protocol, data)


class TestExtractUsage:
    def test_chat_with_cost_and_cache(self):
        data = {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "cost": 0.0005,
                "prompt_tokens_details": {"cached_tokens": 80, "cache_write_tokens": 5},
            }
        }
        usage = extract_usage("chat", data)
        assert usage.input_tokens == 100
        assert usage.output_tokens == 20
        assert usage.cache_read_tokens == 80
        assert usage.cache_write_tokens == 5
        assert usage.cost == pytest.approx(0.0005)

    def test_chat_without_cost(self):
        usage = extract_usage("chat", {"usage": {"prompt_tokens": 10, "completion_tokens": 2}})
        assert usage.cost is None

    def test_messages(self):
        data = {
            "usage": {
                "input_tokens": 50,
                "output_tokens": 8,
                "cache_read_input_tokens": 40,
                "cache_creation_input_tokens": 3,
            }
        }
        usage = extract_usage("messages", data)
        assert (usage.input_tokens, usage.output_tokens) == (50, 8)
        assert (usage.cache_read_tokens, usage.cache_write_tokens) == (40, 3)

    def test_responses(self):
        data = {
            "usage": {
                "input_tokens": 21,
                "output_tokens": 5,
                "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 1},
            }
        }
        usage = extract_usage("responses", data)
        assert (usage.input_tokens, usage.output_tokens) == (21, 5)
        assert (usage.cache_read_tokens, usage.cache_write_tokens) == (4, 1)


class TestCallModel:
    def test_posts_built_request(self):
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("Authorization")
            captured["body"] = request.content
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        async def scenario() -> dict[str, object]:
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                return await call_model(
                    provider=_OPENCODE,
                    protocol="chat",
                    wire_model_id="glm-5.3",
                    system_prompt="sys",
                    user_prompt="usr",
                    api_key="secret",
                    max_tokens=64,
                    temperature=0.5,
                    semaphore=asyncio.Semaphore(1),
                    client=client,
                    session_id="session-1",
                )
            finally:
                await client.aclose()

        result = asyncio.run(scenario())
        assert result == {"choices": [{"message": {"content": "ok"}}]}
        assert captured["url"] == "https://opencode.ai/zen/v1/chat/completions"
        assert captured["auth"] == "Bearer secret"

    @pytest.mark.parametrize(
        ("protocol", "wire_model_id", "endpoint", "response_data"),
        [
            (
                "chat",
                "glm-5.3",
                "chat/completions",
                {"choices": [{"finish_reason": "stop", "message": {"content": "round-trip"}}]},
            ),
            (
                "messages",
                "claude-opus-5-5",
                "messages",
                {"stop_reason": "end_turn", "content": [{"type": "text", "text": "round-trip"}]},
            ),
            (
                "responses",
                "gpt-6-luna",
                "responses",
                {
                    "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": "round-trip"}]}],
                },
            ),
        ],
    )
    def test_http_round_trip_for_each_protocol(
        self,
        protocol: Protocol,
        wire_model_id: str,
        endpoint: str,
        response_data: dict[str, Any],
    ) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["headers"] = request.headers
            captured["payload"] = json.loads(request.content)
            return httpx.Response(200, json=response_data, request=request)

        async def scenario() -> dict[str, Any]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                return await call_model(
                    provider=_OPENCODE,
                    protocol=protocol,
                    wire_model_id=wire_model_id,
                    system_prompt="system",
                    user_prompt="user",
                    api_key="test-key",
                    max_tokens=64,
                    temperature=0.5,
                    semaphore=asyncio.Semaphore(1),
                    client=client,
                    session_id="session-1",
                    reasoning_effort="low",
                )

        result = asyncio.run(scenario())
        headers: httpx.Headers = captured["headers"]
        payload: dict[str, Any] = captured["payload"]
        assert captured["url"] == f"https://opencode.ai/zen/v1/{endpoint}"
        assert payload["model"] == wire_model_id
        assert headers["x-opencode-session"] == "session-1"
        assert extract_response_text(protocol, result) == "round-trip"
        auth_header = "x-api-key" if protocol == "messages" else "authorization"
        expected_auth = "test-key" if protocol == "messages" else "Bearer test-key"
        assert headers[auth_header] == expected_auth


class TestCallWithRetry:
    def test_payment_required_maps_to_insufficient_credits(self):
        request = httpx.Request("POST", "https://example.test/v1/chat/completions")
        response = httpx.Response(402, request=request)

        async def factory() -> dict[str, object]:
            raise httpx.HTTPStatusError("402 Payment Required", request=request, response=response)

        with pytest.raises(InsufficientCreditsError, match=r"doughnuts|credits"):
            asyncio.run(
                call_with_retry(
                    factory,
                    role=Role.GENERATOR,
                    model="glm-5.3",
                    round_num=1,
                    provider_name="opencode-zen",
                )
            )

    def test_payment_required_names_the_ollama_cloud_message(self):
        request = httpx.Request("POST", "https://ollama.com/v1/chat/completions")
        response = httpx.Response(402, request=request)

        async def factory() -> dict[str, object]:
            raise httpx.HTTPStatusError("402 Payment Required", request=request, response=response)

        with pytest.raises(
            InsufficientCreditsError, match=r"Ollama Cloud is out of credits\. Top up at https://ollama\.com/settings"
        ):
            asyncio.run(
                call_with_retry(
                    factory,
                    role=Role.GENERATOR,
                    model="kimi-k3",
                    round_num=1,
                    provider_name="ollama",
                )
            )

    @pytest.mark.parametrize(
        ("provider_name", "expected"),
        [
            (
                "refuseless",
                r"Refuseless has run out of credits\. Top up at https://refuseless\.com/console",
            ),
            (
                "venice",
                r"Venice has run out of USD or Diem balance\. Top up at https://venice\.ai/settings/api",
            ),
        ],
    )
    def test_payment_required_names_the_refuseless_and_venice_messages(self, provider_name: str, expected: str):
        request = httpx.Request("POST", "https://example.test/v1/chat/completions")
        response = httpx.Response(402, request=request)

        async def factory() -> dict[str, object]:
            raise httpx.HTTPStatusError("402 Payment Required", request=request, response=response)

        with pytest.raises(InsufficientCreditsError, match=expected):
            asyncio.run(
                call_with_retry(
                    factory,
                    role=Role.GENERATOR,
                    model="kimi-k3.1-pro-abliterated",
                    round_num=1,
                    provider_name=provider_name,
                )
            )

    def test_blocked_input_maps_to_input_blocked_error(self):
        request = httpx.Request("POST", "https://api.refuseless.com/v1/chat/completions")
        response = httpx.Response(
            400,
            text='{"error":{"message":"Input text data may contain inappropriate content."}}',
            request=request,
        )
        calls = {"count": 0}

        async def factory() -> dict[str, object]:
            calls["count"] += 1
            raise httpx.HTTPStatusError("400 Bad Request", request=request, response=response)

        with pytest.raises(InputBlockedError, match="Input text data may contain inappropriate content"):
            asyncio.run(
                call_with_retry(
                    factory,
                    role=Role.GENERATOR,
                    model="qwen4-35b-abliterated",
                    round_num=1,
                    provider_name="refuseless",
                )
            )
        assert calls["count"] == 1

    def test_other_bad_request_stays_fatal(self):
        request = httpx.Request("POST", "https://api.refuseless.com/v1/chat/completions")
        response = httpx.Response(400, text='{"error":{"message":"bad request"}}', request=request)

        async def factory() -> dict[str, object]:
            raise httpx.HTTPStatusError("400 Bad Request", request=request, response=response)

        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(
                call_with_retry(
                    factory,
                    role=Role.GENERATOR,
                    model="qwen4-35b-abliterated",
                    round_num=1,
                    provider_name="refuseless",
                )
            )

    def test_zero_retries_is_single_shot(self):
        calls = {"count": 0}

        async def factory() -> dict[str, object]:
            calls["count"] += 1
            raise httpx.TimeoutException("too slow")

        with pytest.raises(RuntimeError, match="timed out after 1 attempts"):
            asyncio.run(
                call_with_retry(
                    factory,
                    role=Role.ENRICHER,
                    model="gpt-6-luna",
                    round_num=0,
                    provider_name="opencode-zen",
                    max_retries=0,
                )
            )
        assert calls["count"] == 1

    def test_refusal_is_not_retried(self):
        calls = {"count": 0}

        async def factory() -> dict[str, object]:
            calls["count"] += 1
            data: dict[str, object] = {"stop_reason": "refusal", "content": []}
            extract_response_text("messages", data)
            return data

        with pytest.raises(RefusalResponseError):
            asyncio.run(
                call_with_retry(
                    factory,
                    role=Role.SYNTHESIZER,
                    model="claude-fable-5-1",
                    round_num=1,
                    provider_name="opencode-zen",
                )
            )
        assert calls["count"] == 1

    def test_unauthorized_maps_to_authentication_error(self):
        request = httpx.Request("POST", "https://example.test/v1/chat/completions")
        response = httpx.Response(401, request=request)

        async def factory() -> dict[str, object]:
            raise httpx.HTTPStatusError("401 Unauthorized", request=request, response=response)

        with pytest.raises(AuthenticationError, match="opencode-zen rejected the API key"):
            asyncio.run(
                call_with_retry(
                    factory,
                    role=Role.GENERATOR,
                    model="glm-5.3",
                    round_num=1,
                    provider_name="opencode-zen",
                )
            )

    def test_transient_error_is_retried_then_succeeds(self, monkeypatch: pytest.MonkeyPatch):
        async def no_sleep(_seconds: float) -> None:
            return None

        monkeypatch.setattr(providers_module.asyncio, "sleep", no_sleep)

        request = httpx.Request("POST", "https://example.test/v1/chat/completions")
        response = httpx.Response(503, request=request)
        calls = {"count": 0}

        async def factory() -> dict[str, object]:
            calls["count"] += 1
            if calls["count"] == 1:
                raise httpx.HTTPStatusError("503 Service Unavailable", request=request, response=response)
            return {"ok": True}

        result = asyncio.run(
            call_with_retry(
                factory,
                role=Role.GENERATOR,
                model="glm-5.3",
                round_num=1,
                provider_name="opencode-zen",
            )
        )
        assert result == {"ok": True}
        assert calls["count"] == 2
