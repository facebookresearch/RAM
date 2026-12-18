# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pinned OpenCode commands and visible-only, redacted step observations.

No Harbor imports, host subprocesses, native transcript exports, permission
bypass flags, or model calls occur on import. Commands run only in the supplied
isolated environment. Native session data remains in container-local /tmp.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import shlex
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, urlsplit, urlunsplit
from uuid import uuid4

from tastybench.execution.models import StepObservation
from tastybench.providers import ProviderConfig

OPENCODE_VERSION = "1.19.5"
AUTHORITATIVE_PACKAGES_PREFIX = "# tastybench: authoritative-pip-freeze\n"
_HIDDEN_FIELDS = {"reasoning", "reasoning_content", "reasoning_text", "thinking"}
_ALLOWED_TOOLS = {
    "bash",
    "read",
    "edit",
    "write",
    "apply_patch",
    "glob",
    "grep",
    "list",
}


class ExecutionBridgeError(RuntimeError):
    """Safe bridge failure; never carries subprocess output or provider bodies."""


class SecretRedactor:
    def __init__(self, secrets: tuple[str, ...] = ()):
        self.add(*secrets)

    def add(self, *secrets: str) -> None:
        values = {value for value in secrets if value} | set(
            getattr(self, "_values", ())
        )
        self._values = sorted(
            values
            | {quote(value, safe="") for value in values}
            | {quote_plus(value) for value in values},
            key=len,
            reverse=True,
        )

    def text(self, text: str) -> str:
        for value in self._values:
            text = text.replace(value, "[REDACTED]")
        text = re.sub(r"(?i)authorization\s*[:=][^\r\n]*", "[REDACTED]", text)

        def clean_url(match):
            try:
                parsed = urlsplit(match.group(0))
                host = parsed.hostname or ""
                if ":" in host:
                    host = "[" + host + "]"
                if parsed.port is not None:
                    host += ":" + str(parsed.port)
                return urlunsplit((parsed.scheme, host, parsed.path, "", ""))
            except ValueError:
                return "[REDACTED_URL]"

        return re.sub(r"https?://[^\s\"'<>]+", clean_url, text)

    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, dict):
            return {
                self.text(str(key)): self.value(item)
                for key, item in value.items()
                if str(key).lower() not in _HIDDEN_FIELDS
            }
        return value


def permission_config() -> dict:
    # Explicit denies remain effective; no CLI or environment auto-approval.
    return {
        "*": "deny",
        **{tool: "allow" for tool in sorted(_ALLOWED_TOOLS)},
        "task": "deny",
        "skill": "deny",
        "webfetch": "deny",
        "websearch": "deny",
        "external_directory": "deny",
        "question": "deny",
        "plan_enter": "deny",
        "plan_exit": "deny",
    }


def opencode_config(
    provider: ProviderConfig, *, broker_base_url: str, system_prompt: str = ""
) -> dict:
    try:
        url = urlsplit(broker_base_url)
        valid = (
            url.scheme == "http"
            and url.hostname in {"127.0.0.1", "::1"}
            and url.port is not None
            and 0 < url.port <= 65535
            and url.username is None
            and url.password is None
            and url.path == "/v1"
            and not url.query
            and not url.fragment
            and not re.search(r"[\s\\?#]", broker_base_url)
        )
    except ValueError:
        valid = False
    if not valid:
        raise ExecutionBridgeError("executor requires a scoped loopback broker URL")
    model = "tastybench_public/" + provider.model
    permissions = permission_config()
    agent = {
        "mode": "primary",
        "description": "Implement only the supplied reviewed plan step",
        "permission": permissions,
    }
    if system_prompt:
        agent["prompt"] = system_prompt
    if provider.temperature is not None:
        agent["temperature"] = provider.temperature
    return {
        "model": model,
        "default_agent": "tastybench",
        "permission": permissions,
        "agent": {"tastybench": agent},
        "plugin": [],
        "mcp": {},
        "provider": {
            "tastybench_public": {
                "npm": (
                    "@ai-sdk/openai"
                    if provider.transport == "responses"
                    else "@ai-sdk/openai-compatible"
                ),
                "models": {
                    provider.model: {
                        "name": provider.model,
                        "tool_call": True,
                        "options": {"maxOutputTokens": provider.max_output_tokens},
                    }
                },
                "options": {
                    "apiKey": "{env:TASTYBENCH_TRIAL_TOKEN}",
                    "baseURL": broker_base_url,
                    "timeout": max(1, math.ceil(provider.timeout_seconds * 1000)),
                    "headerTimeout": max(1, math.ceil(provider.timeout_seconds * 1000)),
                    "chunkTimeout": max(1, math.ceil(provider.timeout_seconds * 1000)),
                },
            }
        },
    }


def run_argv(
    binary: str, model: str, prompt: str, *, session_id: str | None = None
) -> list[str]:
    argv = [
        binary,
        "run",
        "--format",
        "json",
        "--model",
        model,
        "--agent",
        "tastybench",
    ]
    if session_id is not None:
        if not re.fullmatch(r"ses_[A-Za-z0-9_-]{1,128}", session_id):
            raise ExecutionBridgeError("invalid OpenCode session identifier")
        argv.extend(["--session", session_id])
    return argv + ["--", prompt]


def parse_step_output(
    stdout: str,
    *,
    return_code: int,
    step_index: int,
    plan_step_index: int,
    redactor: SecretRedactor,
    session_id: str | None = None,
) -> tuple[StepObservation, str | None]:
    """Parse only completed visible events; untrusted error details are discarded."""
    texts, tools, diffs = [], [], []
    failed = return_code != 0
    found_session = session_id
    visible_event = False
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            failed = True
            continue
        if not isinstance(event, dict):
            failed = True
            continue
        kind = event.get("type")
        if kind == "reasoning":
            continue
        if kind not in {"text", "tool_use", "step_start", "step_finish", "error"}:
            continue
        sid = event.get("sessionID")
        if not isinstance(sid, str) or not re.fullmatch(
            r"ses_[A-Za-z0-9_-]{1,128}", sid
        ):
            failed = True
            continue
        if found_session is None:
            found_session = sid
        elif sid != found_session:
            failed = True
            continue
        if kind == "error":
            failed = True
            continue
        part = event.get("part")
        if not isinstance(part, dict):
            failed = True
            continue
        if kind == "text" and part.get("type") == "text":
            text = part.get("text")
            if not isinstance(text, str):
                failed = True
                continue
            visible_event = True
            texts.append(redactor.text(text))
        elif kind == "tool_use" and part.get("type") == "tool":
            state = part.get("state")
            name = part.get("tool")
            if not isinstance(state, dict) or name not in _ALLOWED_TOOLS:
                failed = True
                continue
            if state.get("status") != "completed":
                failed = True
                continue
            tool_input = state.get("input", {})
            output = state.get("output", "")
            if not isinstance(tool_input, dict) or not isinstance(output, str):
                failed = True
                continue
            visible_event = True
            tools.append(
                {
                    "tool": name,
                    "input": redactor.value(tool_input),
                    "output": redactor.text(output),
                }
            )
            metadata = state.get("metadata", {})
            if isinstance(metadata, dict) and isinstance(metadata.get("diff"), str):
                diffs.append(redactor.text(metadata["diff"]))
    if not visible_event or found_session is None:
        failed = True
    observation = StepObservation(
        step_index=step_index,
        plan_step_index=plan_step_index,
        assistant_text="\n".join(texts),
        tool_calls=tools,
        file_diff="\n".join(diffs),
        return_code=return_code if return_code else (1 if failed else 0),
    )
    return observation, found_session


def normalized_packages(snapshot: str) -> str:
    lines = [
        line.strip()
        for line in snapshot.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return "\n".join(sorted(lines)) + ("\n" if lines else "")


def validate_package_snapshot(actual: str, declared: str) -> bool:
    authoritative = declared.startswith(AUTHORITATIVE_PACKAGES_PREFIX)
    if authoritative and normalized_packages(actual) != normalized_packages(declared):
        raise ExecutionBridgeError("authoritative installed-package snapshot mismatch")
    return authoritative


async def install_pinned_opencode(
    environment, *, version: str, timeout_sec: float
) -> None:
    """Use the public SDK's installer only, without its runner or output logger."""
    if version != OPENCODE_VERSION:
        raise ExecutionBridgeError("this bridge requires OpenCode 1.19.5")
    policy = getattr(environment, "network_policy", None)
    if policy is None or policy.network_mode != "public":
        raise ExecutionBridgeError(
            "pinned installation requires explicitly public setup network; provide a preinstalled binary otherwise"
        )
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.agents.installed.opencode import OpenCode

    class InstallOnly(BaseInstalledAgent):
        @staticmethod
        def name():
            return "tastybench-opencode-installer"

        async def install(self, environment):
            # Only this installer method is reused, never OpenCode.run().
            await OpenCode.install(self, environment)

        async def run(self, instruction, environment, context):
            raise ExecutionBridgeError("installer cannot execute model tasks")

        async def _exec(
            self, environment, command, user=None, env=None, cwd=None, timeout_sec=None
        ):
            try:
                result = await asyncio.wait_for(
                    environment.exec(
                        command="set -o pipefail; " + command,
                        user=user,
                        env=env,
                        cwd=cwd,
                        timeout_sec=timeout_sec or limit,
                    ),
                    timeout=timeout_sec or limit,
                )
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, TimeoutError):
                raise asyncio.TimeoutError("pinned installation timed out") from None
            except Exception:
                raise ExecutionBridgeError("pinned installation failed") from None
            if result.return_code != 0:
                raise ExecutionBridgeError("pinned installation command failed")
            return result

    limit = timeout_sec
    installer = InstallOnly(
        logs_dir=Path("/unused-tastybench-installer-logs"), version=version
    )
    await asyncio.wait_for(installer.install(environment), timeout=timeout_sec)


class OpenCodeSession:
    """Per-agent OpenCode state. Never uses a process-global continuation session."""

    supported_family_overlay_mode = "public_reviewed_family_overlay_v1"

    def configure_family_overlay(self, mode: str, overlay: dict) -> None:
        if mode != self.supported_family_overlay_mode:
            raise ExecutionBridgeError(
                "OpenCode runner does not support this reviewed family overlay mode"
            )
        if set(overlay) != {
            "system_prompt_append",
            "continue_msg",
            "shutdown_msg",
            "submission_rule",
        } or any(
            not isinstance(value, str) or not value.strip()
            for value in overlay.values()
        ):
            raise ExecutionBridgeError("invalid reviewed family overlay configuration")
        self._family_overlay_mode = mode

    def __init__(
        self,
        provider: ProviderConfig,
        *,
        broker_base_url: str,
        trial_token: str,
        redactor: SecretRedactor,
        version: str = OPENCODE_VERSION,
    ):
        if version != OPENCODE_VERSION:
            raise ExecutionBridgeError("this bridge requires OpenCode 1.19.5")
        if not trial_token or not re.fullmatch(r"[A-Za-z0-9_-]+", trial_token):
            raise ExecutionBridgeError(
                "executor requires a valid per-trial broker token"
            )
        opencode_config(provider, broker_base_url=broker_base_url)
        self.provider = provider
        self._broker_base_url = broker_base_url
        self._trial_token = trial_token
        self.redactor = redactor
        self.redactor.add(trial_token)
        self.version = version
        self.session_id: str | None = None
        self.system_prompt = ""
        self.binary = "opencode"
        self._state_dir = "/tmp/tastybench-opencode-" + uuid4().hex
        self._ready = False

    async def _exec(self, environment, command: str, *, timeout_sec: float, **kwargs):
        try:
            return await asyncio.wait_for(
                environment.exec(command=command, timeout_sec=timeout_sec, **kwargs),
                timeout=timeout_sec,
            )
        except asyncio.CancelledError:
            raise
        except (asyncio.TimeoutError, TimeoutError):
            raise asyncio.TimeoutError("isolated command timed out") from None
        except Exception:
            raise ExecutionBridgeError("isolated command failed") from None

    async def setup(self, environment, *, timeout_sec: float) -> None:
        # Only a matching preinstalled version or an explicit pinned install.
        version_command = "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; opencode --version"
        probe = await self._exec(environment, version_command, timeout_sec=timeout_sec)
        if probe.return_code != 0 or (probe.stdout or "").strip() != self.version:
            await install_pinned_opencode(
                environment, version=self.version, timeout_sec=timeout_sec
            )
            probe = await self._exec(
                environment, version_command, timeout_sec=timeout_sec
            )
            if probe.return_code != 0 or (probe.stdout or "").strip() != self.version:
                raise ExecutionBridgeError("installed OpenCode version mismatch")
        location = await self._exec(
            environment,
            "[ -f ~/.nvm/nvm.sh ] && . ~/.nvm/nvm.sh; command -v opencode",
            timeout_sec=timeout_sec,
        )
        binary = (location.stdout or "").strip()
        if location.return_code != 0 or not binary.startswith("/") or "\n" in binary:
            raise ExecutionBridgeError("installed OpenCode binary could not be located")
        self.binary = binary
        prerequisites = await self._exec(
            environment,
            "command -v bash && command -v timeout && command -v python",
            timeout_sec=timeout_sec,
        )
        if prerequisites.return_code != 0:
            raise ExecutionBridgeError(
                "task image requires bash, coreutils timeout, Python and pip"
            )
        self._ready = True

    async def execute_step(
        self,
        environment,
        prompt: str,
        timeout_sec: float,
        step_index: int,
        plan_step_index: int,
    ) -> StepObservation:
        if not self._ready:
            raise ExecutionBridgeError("OpenCode setup has not completed")
        argv = run_argv(
            self.binary,
            "tastybench_public/" + self.provider.model,
            prompt,
            session_id=self.session_id,
        )
        # GNU timeout kills the process group inside the container; Harbor owns
        # environment teardown on host-side cancellation and outer timeout.
        command = (
            shlex.join(
                ["timeout", "--signal=TERM", "--kill-after=5", f"{timeout_sec:.6f}s"]
                + argv
            )
            + " </dev/null"
        )
        env = {
            "TASTYBENCH_TRIAL_TOKEN": self._trial_token,
            "OPENCODE_CONFIG_CONTENT": json.dumps(
                opencode_config(
                    self.provider,
                    broker_base_url=self._broker_base_url,
                    system_prompt=self.system_prompt,
                )
            ),
            "OPENCODE_DISABLE_PROJECT_CONFIG": "true",
            "OPENCODE_DISABLE_AUTOUPDATE": "true",
            "XDG_CONFIG_HOME": self._state_dir + "/config",
            "XDG_DATA_HOME": self._state_dir + "/data",
            "XDG_STATE_HOME": self._state_dir + "/state",
        }
        result = await self._exec(
            environment, command, timeout_sec=timeout_sec + 6, env=env
        )
        if result.return_code in {124, 137}:
            raise asyncio.TimeoutError("OpenCode invocation timed out")
        observation, sid = parse_step_output(
            result.stdout or "",
            return_code=result.return_code,
            step_index=step_index,
            plan_step_index=plan_step_index,
            redactor=self.redactor,
            session_id=self.session_id,
        )
        if observation.return_code == 0:
            self.session_id = sid
        return observation
