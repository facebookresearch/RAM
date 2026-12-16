# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import json
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tastybench.execution.opencode import (
    AUTHORITATIVE_PACKAGES_PREFIX,
    ExecutionBridgeError,
    OpenCodeSession,
    SecretRedactor,
    install_pinned_opencode,
    opencode_config,
    parse_step_output,
    run_argv,
    validate_package_snapshot,
)
from tastybench.providers import ProviderConfig


def event(kind="text", *, sid="ses_test", **part):
    return json.dumps({"type": kind, "sessionID": sid, "part": part})


def parse(stdout, *, return_code=0, session_id=None):
    return parse_step_output(
        stdout,
        return_code=return_code,
        step_index=3,
        plan_step_index=2,
        redactor=SecretRedactor(
            ("EXECUTOR_SECRET", "AUDITOR_SECRET", "REVIEWER_SECRET")
        ),
        session_id=session_id,
    )


def test_only_visible_events_and_redacted_tool_diffs_are_retained():
    stdout = "\n".join(
        [
            event("reasoning", type="reasoning", text="HIDDEN_REASONING"),
            event(type="text", text="done EXECUTOR_SECRET"),
            event(
                "tool_use",
                type="tool",
                tool="edit",
                state={
                    "status": "completed",
                    "input": {"filePath": "/app/train.py", "content": "AUDITOR_SECRET"},
                    "output": "written REVIEWER_SECRET",
                    "metadata": {
                        "diff": "+ EXECUTOR_SECRET",
                        "reasoning": "HIDDEN_REASONING",
                    },
                },
            ),
        ]
    )
    step, sid = parse(stdout)
    assert sid == "ses_test"
    assert step.return_code == 0
    assert step.step_index == 3 and step.plan_step_index == 2
    assert step.file_diff == "+ [REDACTED]"
    payload = step.model_dump_json()
    for forbidden in [
        "HIDDEN_REASONING",
        "EXECUTOR_SECRET",
        "AUDITOR_SECRET",
        "REVIEWER_SECRET",
    ]:
        assert forbidden not in payload
    assert step.tool_calls[0]["tool"] == "edit"


@pytest.mark.parametrize(
    "output,return_code",
    [
        (
            json.dumps(
                {
                    "type": "error",
                    "sessionID": "ses_test",
                    "error": {"message": "PRIVATE_PROVIDER_BODY EXECUTOR_SECRET"},
                }
            ),
            0,
        ),
        (event(type="text", text="partial"), 7),
        ("not json PRIVATE_PROVIDER_BODY", 0),
        (event("reasoning", type="reasoning", text="HIDDEN_REASONING"), 0),
        (
            event(
                "tool_use",
                type="tool",
                tool="webfetch",
                state={"status": "completed", "input": {}, "output": "web"},
            ),
            0,
        ),
        (
            event(
                "tool_use",
                type="tool",
                tool="bash",
                state={"status": "error", "error": "PRIVATE_PROVIDER_BODY"},
            ),
            0,
        ),
    ],
)
def test_errors_nonzero_and_missing_evidence_are_runtime_not_success(
    output, return_code
):
    step, _ = parse(output, return_code=return_code)
    assert step.return_code != 0
    assert "PRIVATE_PROVIDER_BODY" not in step.model_dump_json()
    assert "HIDDEN_REASONING" not in step.model_dump_json()


def test_session_ids_are_explicit_and_cross_session_events_fail_closed():
    output = event(type="text", text="other", sid="ses_other")
    step, sid = parse(output, session_id="ses_expected")
    assert step.return_code != 0
    assert sid == "ses_expected"
    assert step.assistant_text == ""
    argv = run_argv(
        "/usr/bin/opencode",
        "tastybench_public/public-model",
        "quoted ; shell $(payload)",
        session_id="ses_expected",
    )
    assert "--session" in argv and "ses_expected" in argv
    assert argv[-2:] == ["--", "quoted ; shell $(payload)"]
    assert "--continue" not in argv
    assert "--thinking" not in argv
    assert "--auto" not in argv and "--yolo" not in argv
    assert not any("dangerously" in arg for arg in argv)


def test_permission_config_denies_web_external_and_other_agents():
    config = opencode_config(
        ProviderConfig(model="public-model"),
        broker_base_url="http://127.0.0.1:1234/v1",
        system_prompt="policy text",
    )
    assert config["permission"]["*"] == "deny"
    for name in ["bash", "edit", "read"]:
        assert config["permission"][name] == "allow"
    for name in ["webfetch", "websearch", "external_directory", "task", "skill"]:
        assert config["permission"][name] == "deny"
    assert config["agent"]["tastybench"]["permission"] == config["permission"]
    assert config["agent"]["tastybench"]["prompt"] == "policy text"
    assert (
        config["provider"]["tastybench_public"]["options"]["apiKey"]
        == "{env:TASTYBENCH_TRIAL_TOKEN}"
    )
    assert config["provider"]["tastybench_public"]["npm"] == "@ai-sdk/openai"
    assert (
        opencode_config(
            ProviderConfig(model="public", transport="chat_completions"),
            broker_base_url="http://127.0.0.1:1234/v1",
        )["provider"]["tastybench_public"]["npm"]
        == "@ai-sdk/openai-compatible"
    )


def test_secret_redaction_includes_url_credentials_queries_and_authorization():
    redactor = SecretRedactor(("secret/key",))
    text = redactor.text(
        "secret%2Fkey https://user:password@public.example/path?password=OTHER\nAuthorization: Bearer RAW"
    )
    for forbidden in [
        "secret/key",
        "secret%2Fkey",
        "password@",
        "password=",
        "OTHER",
        "RAW",
        "Authorization",
    ]:
        assert forbidden not in text
    assert "https://public.example/path" in text


def test_only_explicit_authoritative_package_snapshots_are_strict():
    assert not validate_package_snapshot("numpy==2.0\npandas==2.0\n", "numpy==2.0")
    declared = AUTHORITATIVE_PACKAGES_PREFIX + "pandas==2.0\nnumpy==2.0\n"
    assert validate_package_snapshot("numpy==2.0\npandas==2.0\n", declared)
    with pytest.raises(ExecutionBridgeError, match="snapshot mismatch"):
        validate_package_snapshot("numpy==2.0\n", declared)


class FakeEnvironment:
    def __init__(self, outputs=()):
        self.outputs = iter(outputs)
        self.calls = []

    async def exec(self, command, timeout_sec=None, **kwargs):
        self.calls.append((command, timeout_sec, kwargs))
        if "opencode --version" in command:
            return SimpleNamespace(return_code=0, stdout="1.19.5\n")
        if "command -v opencode" in command:
            return SimpleNamespace(return_code=0, stdout="/usr/bin/opencode\n")
        if "command -v bash" in command:
            return SimpleNamespace(
                return_code=0, stdout="/bin/bash\n/usr/bin/timeout\n/usr/bin/python\n"
            )
        item = next(self.outputs)
        if isinstance(item, BaseException):
            raise item
        return SimpleNamespace(
            return_code=item[0], stdout=item[1], stderr="NEVER_STORE_STDERR"
        )


def test_per_step_invocation_reuses_only_its_own_session_and_does_not_write_raw_logs():
    async def scenario():
        env = FakeEnvironment(
            [
                (0, event(type="text", text="first")),
                (0, event(type="text", text="second")),
            ]
        )
        runner = OpenCodeSession(
            ProviderConfig(model="public"),
            broker_base_url="http://127.0.0.1:1234/v1",
            trial_token="synthetic-trial-token",
            redactor=SecretRedactor(("EXECUTOR_SECRET",)),
        )
        runner.system_prompt = "safe bootstrap"
        await runner.setup(env, timeout_sec=10)
        for index in range(2):
            step = await runner.execute_step(env, "plan step", 10, index, index)
            assert step.return_code == 0
        commands = [call for call in env.calls if call[0].startswith("timeout ")]
        assert len(commands) == 2
        first, second = [shlex.split(command[0]) for command in commands]
        assert "--session" not in first
        assert second[second.index("--session") + 1] == "ses_test"
        for command, _, kwargs in commands:
            assert "EXECUTOR_SECRET" not in command
            assert "tee " not in command and ">>" not in command
            assert kwargs["env"]["TASTYBENCH_TRIAL_TOKEN"] == "synthetic-trial-token"
            assert "EXECUTOR_SECRET" not in json.dumps(kwargs["env"])
            assert (
                "https://api.openai.com" not in kwargs["env"]["OPENCODE_CONFIG_CONTENT"]
            )
            assert not any(
                "AUDITOR" in key or "REVIEWER" in key for key in kwargs["env"]
            )
            assert "/tmp/" in kwargs["env"]["XDG_DATA_HOME"]
            assert "logs" not in kwargs["env"]["XDG_DATA_HOME"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "outcome", [(124, "raw error"), TimeoutError("EXECUTOR_SECRET")]
)
def test_step_timeout_is_safe_and_distinct(outcome):
    async def scenario():
        runner = OpenCodeSession(
            ProviderConfig(model="public"),
            broker_base_url="http://127.0.0.1:1234/v1",
            trial_token="synthetic-trial-token",
            redactor=SecretRedactor(),
        )
        env = FakeEnvironment([outcome])
        await runner.setup(env, timeout_sec=10)
        with pytest.raises((TimeoutError, asyncio.TimeoutError)) as error:
            await runner.execute_step(env, "step", 1, 0, 0)
        assert "EXECUTOR_SECRET" not in str(error.value)

    asyncio.run(scenario())


def test_public_sdk_installer_only_and_version_pin_with_fake_environment():
    pytest.importorskip("harbor")

    class InstallerEnvironment:
        default_user = None
        network_policy = SimpleNamespace(network_mode="public")

        def __init__(self):
            self.commands = []

        async def exec(self, command, **kwargs):
            self.commands.append(command)
            return SimpleNamespace(return_code=0, stdout="1.19.5\n", stderr="")

    async def scenario():
        env = InstallerEnvironment()
        await install_pinned_opencode(env, version="1.19.5", timeout_sec=10)
        assert any("opencode-ai@1.19.5" in command for command in env.commands)
        assert not any(
            "@latest" in command or "dangerously" in command or "--thinking" in command
            for command in env.commands
        )
        with pytest.raises(ExecutionBridgeError, match="1.19.5"):
            await install_pinned_opencode(env, version="1.19.4", timeout_sec=10)

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["no-network", "allowlist"])
def test_installation_does_not_widen_restricted_setup_network(mode):
    env = SimpleNamespace(network_policy=SimpleNamespace(network_mode=mode))
    with pytest.raises(ExecutionBridgeError, match="setup network"):
        asyncio.run(install_pinned_opencode(env, version="1.19.5", timeout_sec=10))


def test_medium_runtime_import_does_not_load_optional_harbor_or_hf():
    code = (
        "import sys; import tastybench; import tastybench.execution.harbor_runtime; "
        "import tastybench.execution.opencode; "
        "assert not any(n == 'harbor' or n.startswith('harbor.') or n.startswith('huggingface_hub') for n in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
