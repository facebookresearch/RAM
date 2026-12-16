# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json

import httpx
import pytest

from tastybench.providers import (
    MalformedResponseError,
    NetworkProviderError,
    Provider,
    ProviderConfig,
)


@pytest.mark.parametrize("transport", ["responses", "chat_completions"])
def test_public_transports_and_redacted_provenance(monkeypatch, transport):
    secret = "secret-test-only-credential"
    monkeypatch.setenv("TEST_MODEL_KEY", secret)
    requests = []

    def handler(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer " + secret
        data = json.loads(request.content)
        assert data["model"] == "public-model"
        if transport == "responses":
            assert request.url.path == "/v1/responses"
            assert data["input"] == "test prompt"
            assert data["max_output_tokens"] == 123
            return httpx.Response(
                200,
                json={
                    "output": [
                        {
                            "type": "reasoning",
                            "content": [{"text": "HIDDEN_REASONING"}],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "answer"}],
                        },
                    ]
                },
            )
        assert request.url.path == "/v1/chat/completions"
        assert data["messages"] == [{"role": "user", "content": "test prompt"}]
        assert data["max_tokens"] == 123
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "answer",
                            "reasoning_content": "HIDDEN_REASONING",
                        }
                    }
                ]
            },
        )

    config = ProviderConfig(
        model="public-model",
        base_url="https://provider.invalid/v1/",
        approved_hosts=("provider.invalid",),
        api_key_env="TEST_MODEL_KEY",
        transport=transport,
        max_output_tokens=123,
        temperature=0.0,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = Provider(config, client=client)
        assert requests == []
        assert provider.complete("test prompt") == "answer"
        provenance = json.dumps(provider.provenance())
    assert len(requests) == 1
    assert secret not in provenance
    assert "Authorization" not in provenance
    assert secret not in repr(config)
    assert "HIDDEN_REASONING" not in provenance


@pytest.mark.parametrize(
    "url",
    [
        "https://user:password@provider.invalid/v1",
        "https://provider.invalid/v1?password=SECRET",
        "https://provider.invalid/v1#Authorization=SECRET",
        "file:///credentials",
        "https://provider.invalid:BAD/v1",
    ],
)
def test_url_credentials_rejected_without_echo(url):
    with pytest.raises(ValueError) as error:
        ProviderConfig(model="public-model", base_url=url)
    assert url not in str(error.value)
    assert "SECRET" not in str(error.value)
    assert "password@" not in str(error.value)


def test_provenance_redacts_accidental_secret_and_authorization(monkeypatch):
    monkeypatch.setenv("TEST_MODEL_KEY", "VERYSECRET")
    provider = Provider(
        ProviderConfig(
            model="Authorization: Bearer VERYSECRET",
            api_key_env="TEST_MODEL_KEY",
            base_url="https://provider.invalid/VERYSECRET",
            approved_hosts=("provider.invalid",),
        )
    )
    provenance = json.dumps(provider.provenance())
    assert "VERYSECRET" not in provenance
    assert "Authorization" not in provenance


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_credentials_never_calls_transport(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("TEST_MODEL_KEY", raising=False)
    else:
        monkeypatch.setenv("TEST_MODEL_KEY", value)

    def handler(request):
        pytest.fail("transport must not be called without credentials")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = Provider(
            ProviderConfig(model="public-model", api_key_env="TEST_MODEL_KEY"),
            client=client,
        )
        with pytest.raises(NetworkProviderError, match="unset or empty"):
            provider.complete("prompt")


@pytest.mark.parametrize(
    "status,expected_calls", [(401, 1), (403, 1), (302, 1), (429, 3), (503, 3)]
)
def test_bounded_http_errors_do_not_retain_secrets(monkeypatch, status, expected_calls):
    monkeypatch.setenv("TEST_MODEL_KEY", "PRIVATE_TEST_KEY")
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            status, text="Authorization: PRIVATE_TEST_KEY; HIDDEN_REASONING"
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = Provider(
            ProviderConfig(
                model="public-model",
                api_key_env="TEST_MODEL_KEY",
                retry_backoff_seconds=0,
            ),
            client=client,
        )
        with pytest.raises(NetworkProviderError) as error:
            provider.complete("prompt")
    assert len(calls) == expected_calls
    assert "PRIVATE_TEST_KEY" not in str(error.value)
    assert "HIDDEN_REASONING" not in str(error.value)
    assert "Authorization" not in str(error.value)


def test_network_retry_can_recover(monkeypatch):
    monkeypatch.setenv("TEST_MODEL_KEY", "test-secret")
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadTimeout("Authorization: test-secret", request=request)
        return httpx.Response(200, json={"output_text": "ok"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = Provider(
            ProviderConfig(
                model="public-model",
                api_key_env="TEST_MODEL_KEY",
                retry_backoff_seconds=0,
            ),
            client=client,
        )
        assert provider.complete("prompt") == "ok"
    assert len(calls) == 2


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"output": {}},
        {"output": [{"type": "message", "content": "not-a-list"}]},
        {"output_text": ""},
        {"output": [{"type": "reasoning", "content": [{"text": "not-an-answer"}]}]},
    ],
)
def test_malformed_provider_envelope_is_not_network_error(monkeypatch, payload):
    monkeypatch.setenv("TEST_MODEL_KEY", "test-secret")
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = Provider(
            ProviderConfig(model="public-model", api_key_env="TEST_MODEL_KEY"),
            client=client,
        )
        with pytest.raises(MalformedResponseError) as error:
            provider.complete("prompt")
    assert not isinstance(error.value, NetworkProviderError)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"retries": 11},
        {"retries": -1},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": 0},
        {"retry_backoff_seconds": 61},
        {"max_output_tokens": 0},
        {"temperature": float("nan")},
    ],
)
def test_config_budgets_are_bounded(kwargs):
    with pytest.raises(ValueError):
        ProviderConfig(model="public-model", **kwargs)


@pytest.mark.parametrize(
    "url",
    [
        "http://api.openai.com/v1",
        "https://other.example/v1",
        "https://api.openai.com:8443/v1",
    ],
)
def test_default_provider_rejects_unapproved_or_insecure_destination(url):
    with pytest.raises(ValueError):
        ProviderConfig(model="synthetic", base_url=url)


def test_provider_custom_destination_requires_explicit_exact_https_host():
    cfg = ProviderConfig(
        model="synthetic",
        base_url="https://models.example/v1",
        approved_hosts=("models.example",),
    )
    assert Provider(cfg).provenance()["approved_hosts"] == ["models.example"]
    for hosts in ((), ("*.example",), ("example",)):
        with pytest.raises(ValueError, match="explicitly allowed"):
            ProviderConfig(
                model="synthetic", base_url=cfg.base_url, approved_hosts=hosts
            )
