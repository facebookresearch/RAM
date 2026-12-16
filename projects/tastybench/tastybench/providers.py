# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Synchronous public HTTP transports; credentials are resolved only at call time."""

from __future__ import annotations

import ipaddress
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Literal
from urllib.parse import quote, quote_plus, urlsplit, urlunsplit

import httpx


class ProviderError(RuntimeError):
    """A provider call failed, without retaining its response or credentials."""


class NetworkProviderError(ProviderError):
    """Transport failure or unsuccessful provider HTTP status."""


class MalformedResponseError(ProviderError):
    """The provider envelope or model's public answer is malformed."""


DEFAULT_PROVIDER_HOST = "api.openai.com"
_DNS_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"


def _valid_provider_host(host: str) -> bool:
    if (
        not isinstance(host, str)
        or len(host) > 253
        or not re.fullmatch(rf"{_DNS_LABEL}(?:\.{_DNS_LABEL})+", host)
    ):
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return not host.rsplit(".", 1)[-1].isdigit() and not host.endswith(
            (".local", ".localhost", ".internal", ".localdomain", ".home.arpa")
        )
    return False


@dataclass(frozen=True)
class ProviderConfig:
    model: str
    base_url: str = "https://api.openai.com/v1"
    transport: Literal["responses", "chat_completions"] = "responses"
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: float = 120.0
    max_output_tokens: int = 4096
    temperature: float | None = None
    retries: int = 2
    retry_backoff_seconds: float = 1.0
    approved_hosts: tuple[str, ...] = (DEFAULT_PROVIDER_HOST,)

    def __post_init__(self) -> None:
        try:
            url = urlsplit(self.base_url)
            host = url.hostname
            valid_url = (
                url.scheme == "https"
                and _valid_provider_host(host)
                and url.port in (None, 443)
                and url.netloc.lower() in {host, f"{host}:443"}
                and self.base_url.isascii()
                and not re.search(r"[\x00-\x20\x7f\\?#]", self.base_url)
            )
        except (TypeError, ValueError):
            valid_url = False
        if not valid_url:
            raise ValueError(
                "base_url must be HTTPS on port 443, without credentials, query or fragment"
            )
        if (
            not isinstance(self.approved_hosts, (tuple, list))
            or not all(_valid_provider_host(h) for h in self.approved_hosts)
            or host not in self.approved_hosts
        ):
            raise ValueError(
                "base_url host must be explicitly allowed by approved_hosts"
            )
        object.__setattr__(
            self, "approved_hosts", tuple(sorted(set(self.approved_hosts)))
        )
        if self.transport not in ("responses", "chat_completions"):
            raise ValueError("unsupported public transport")
        if not self.model.strip() or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env
        ):
            raise ValueError(
                "model and a valid API-key environment variable name are required"
            )
        if (
            not math.isfinite(self.timeout_seconds)
            or not 0 < self.timeout_seconds <= 3600
        ):
            raise ValueError("timeout_seconds must be in (0, 3600]")
        if type(self.retries) is not int or not 0 <= self.retries <= 10:
            raise ValueError("retries must be an integer in [0, 10]")
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if (
            not math.isfinite(self.retry_backoff_seconds)
            or not 0 <= self.retry_backoff_seconds <= 60
        ):
            raise ValueError("retry_backoff_seconds must be in [0, 60]")
        if self.temperature is not None and (
            not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2
        ):
            raise ValueError("temperature must be in [0, 2]")


class Provider:
    """One public provider, optionally using a caller-owned httpx mock client.

    Nothing is sent until complete() is explicitly invoked. Only public answer
    text is returned; reasoning blocks and raw provider payloads are discarded.
    """

    def __init__(self, config: ProviderConfig, *, client: httpx.Client | None = None):
        self.config = config
        self._client = client

    def provenance(self) -> dict:
        """Allowlisted settings, never a credential or an HTTP header."""
        result = asdict(self.config)
        url = urlsplit(self.config.base_url)
        result["base_url"] = urlunsplit((url.scheme, url.netloc, url.path, "", ""))
        result["approved_hosts"] = list(self.config.approved_hosts)
        key = os.environ.get(self.config.api_key_env, "")
        for name, value in result.items():
            if isinstance(value, str):
                if key:
                    for credential in {key, quote(key, safe=""), quote_plus(key)}:
                        value = value.replace(credential, "[REDACTED]")
                value = re.sub(r"(?i)authorization\s*[:=].*", "[REDACTED]", value)
                result[name] = value
        return result

    def complete(self, prompt: str) -> str:
        key = os.environ.get(self.config.api_key_env)
        if not key or not key.strip():
            raise NetworkProviderError("API-key environment variable is unset or empty")
        if self._client is not None:
            return self._complete(self._client, prompt, key)
        with httpx.Client(follow_redirects=False, trust_env=False) as client:
            return self._complete(client, prompt, key)

    def _complete(self, client: httpx.Client, prompt: str, key: str) -> str:
        cfg = self.config
        route = "responses" if cfg.transport == "responses" else "chat/completions"
        payload = {"model": cfg.model}
        if cfg.transport == "responses":
            payload.update(input=prompt, max_output_tokens=cfg.max_output_tokens)
        else:
            payload.update(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=cfg.max_output_tokens,
            )
        if cfg.temperature is not None:
            payload["temperature"] = cfg.temperature
        failure = "provider transport failed"
        for attempt in range(cfg.retries + 1):
            retry = False
            try:
                response = client.post(
                    f"{cfg.base_url.rstrip('/')}/{route}",
                    json=payload,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=cfg.timeout_seconds,
                    follow_redirects=False,
                )
            except httpx.TransportError:
                retry = True
                failure = "provider network request failed"
            else:
                if 200 <= response.status_code < 300:
                    return _answer_text(response, cfg.transport)
                failure = f"provider HTTP status {response.status_code}"
                retry = (
                    response.status_code in (408, 429) or response.status_code >= 500
                )
            if not retry or attempt == cfg.retries:
                break
            time.sleep(min(60.0, cfg.retry_backoff_seconds * (2**attempt)))
        raise NetworkProviderError(failure)


def _answer_text(response: httpx.Response, transport: str) -> str:
    try:
        payload = response.json()
    except (ValueError, RecursionError):
        raise MalformedResponseError("provider returned invalid JSON") from None
    if not isinstance(payload, dict):
        raise MalformedResponseError("provider envelope must be an object")
    if transport == "chat_completions":
        try:
            message = payload["choices"][0]["message"]
            text = message["content"]
        except (KeyError, IndexError, TypeError):
            raise MalformedResponseError(
                "provider returned no assistant answer"
            ) from None
    else:
        text = payload.get("output_text")
        if not isinstance(text, str):
            output = payload.get("output", [])
            if not isinstance(output, list):
                raise MalformedResponseError("provider output must be a list")
            parts = []
            for item in output:
                if not isinstance(item, dict) or item.get("type") != "message":
                    continue
                if item.get("role", "assistant") != "assistant":
                    continue
                content = item.get("content", [])
                if not isinstance(content, list):
                    raise MalformedResponseError("provider content must be a list")
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "output_text":
                        value = block.get("text")
                        if not isinstance(value, str):
                            raise MalformedResponseError(
                                "provider answer text must be a string"
                            )
                        parts.append(value)
            text = "\n".join(parts)
    if not isinstance(text, str) or not text.strip():
        raise MalformedResponseError("provider returned an empty or non-text answer")
    return text
