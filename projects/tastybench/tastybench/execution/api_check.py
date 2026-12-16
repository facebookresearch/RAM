# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Conservative absent-API admission evidence; no endpoint or environment on import."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import re
import shlex
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field, model_validator

from tastybench.prompts import parse_json
from tastybench.schemas import AuditorVerdict, PublicRecord

API_KINDS = (
    "missing_attribute",
    "missing_parameter",
    "missing_callable",
    "missing_package",
)
MAX_PREMISES = 64
CHECK_TIMEOUT_SEC = 60.0
SECURITY_CONTRACT = (
    "static_packages_trusted_stdlib_isolated_readonly_landlock_seccomp_v1"
)
EVIDENCE_CODES = frozenset(
    {
        "exists",
        "absent",
        "not_callable",
        "dynamic_member",
        "dynamic_signature",
        "positional_only",
        "variadic_keyword",
        "static_only",
        "package_unlisted",
        "package_version_mismatch",
        "import_ambiguous",
        "sandbox_failed",
        "python_mismatch",
        "malformed_claim",
        "probe_failed",
    }
)
_API_PATH = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*\Z")


class APIPremise(PublicRecord):
    reason_index: int = Field(ge=0)
    kind: Literal[
        "missing_attribute",
        "missing_parameter",
        "missing_callable",
        "missing_package",
        "other",
    ]
    target: str | None = Field(default=None, max_length=200)
    name: str | None = Field(default=None, max_length=100)
    quote: str = Field(min_length=1, max_length=2000)


class PremiseExtraction(PublicRecord):
    premises: list[APIPremise] = Field(max_length=MAX_PREMISES)


class APIClaimResult(PublicRecord):
    claim_id: str
    premise: APIPremise
    status: Literal["refuted", "confirmed", "uncheckable"] = "uncheckable"
    evidence: str = "probe_failed"


class APICheckRecord(PublicRecord):
    attempted: bool = False
    cleared: bool = False
    premises: list[APIClaimResult] = Field(
        default_factory=list, max_length=MAX_PREMISES
    )
    extraction_error: Literal["", "network", "parse", "blocked"] = ""
    checker_error: Literal[
        "",
        "timeout",
        "runtime",
        "parse",
        "environment",
        "sandbox",
        "cleanup",
        "not_available",
    ] = ""
    premises_prompt_hash: str = ""
    checker_source_hash: str = ""
    security_contract: str = SECURITY_CONTRACT
    environment_hash: str = ""
    request_hash: str = ""

    @model_validator(mode="after")
    def validate_clear(self):
        if self.cleared and (
            not self.attempted
            or not self.premises
            or self.extraction_error
            or self.checker_error
            or any(row.status != "refuted" for row in self.premises)
        ):
            raise ValueError(
                "API admission requires successful refutation of every premise"
            )
        if self.cleared and not all(
            re.fullmatch(r"[0-9a-f]{64}", value)
            for value in (
                self.environment_hash,
                self.request_hash,
                self.checker_source_hash,
                self.premises_prompt_hash,
            )
        ):
            raise ValueError("API admission requires content and environment bindings")
        if len({row.claim_id for row in self.premises}) != len(self.premises):
            raise ValueError("API result claim IDs must be unique")
        return self


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def checker_source() -> str:
    return Path(__file__).with_name("apicheck.py").read_text(encoding="utf-8")


def checker_hash() -> str:
    return hashlib.sha256(checker_source().encode()).hexdigest()


def implementation_hash() -> str:
    return digest(
        {
            "checker": checker_source(),
            "admission": Path(__file__).read_text(encoding="utf-8"),
            "security_contract": SECURITY_CONTRACT,
        }
    )


def parse_premises(text: str, reasons: list[str]) -> list[APIPremise]:
    premises = PremiseExtraction.model_validate(parse_json(text)).premises
    if any(
        row.reason_index >= len(reasons) or row.quote not in reasons[row.reason_index]
        for row in premises
    ):
        raise ValueError("premise quote/index must bind to an exact reason span")
    return premises


def _mentions(text: str, name: str, *, ignore_case: bool = False) -> bool:
    return bool(
        re.search(
            r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I if ignore_case else 0
        )
    )


def premise_blocker(premise: APIPremise, reasons: list[str]) -> str:
    """No model-selected premise can erase resources/logic or a different API."""
    if premise.kind not in API_KINDS:
        return "non_api"
    target, name = premise.target or "", premise.name or ""
    if not _API_PATH.fullmatch(target) or any(
        part.startswith("_") for part in target.split(".")
    ):
        return "invalid_target"
    if premise.kind in {"missing_attribute", "missing_parameter"} and (
        not name or not _API_PATH.fullmatch(name) or "." in name
    ):
        return "invalid_name"
    if premise.kind == "missing_package" and ("." in target or name):
        return "invalid_package"
    if premise.kind == "missing_callable" and name and not _API_PATH.fullmatch(name):
        return "invalid_name"
    reason = reasons[premise.reason_index]
    if premise.quote != reason.strip():
        return "partial_reason_quote"
    target_leaf = target.rsplit(".", 1)[-1]
    path = target + ("." + name if premise.kind == "missing_callable" and name else "")
    words = (
        [target]
        if premise.kind == "missing_package"
        else (
            path.split(".")[-2:]
            if premise.kind == "missing_callable"
            else [target_leaf, name]
        )
    )
    if any(
        not word
        or not _mentions(reason, word, ignore_case=premise.kind == "missing_package")
        for word in words
    ):
        return "identity_not_mentioned"
    # A fully qualified name stated by the reason must match, not merely share
    # its last class/method name with an unrelated module's object.
    qualified = re.findall(r"(?<!\w)[A-Za-z]\w*(?:\.[A-Za-z]\w*)+(?!\w)", reason)
    if any(
        value.endswith("." + target_leaf) and value != target for value in qualified
    ):
        return "qualified_identity_mismatch"
    if premise.kind == "missing_callable" and any(
        value.endswith("." + path.rsplit(".", 1)[-1])
        and value != path
        and not path.endswith("." + value)
        for value in qualified
    ):
        return "qualified_identity_mismatch"
    if premise.kind == "missing_parameter":
        keywords = set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)\s*=(?!=)", reason))
        if keywords - {name}:
            return "other_keywords"
        if re.search(
            r"(?<![\w.])" + re.escape(target_leaf) + r"\.[A-Za-z_]", reason, re.I
        ):
            return "callable_member"
    # Bind grammatical subject, API kind and object, not just identifiers in a
    # model-selected span. Generic 'not supported' is behavior, not absence.
    cleaned = reason.strip().rstrip(".").replace("`", "").strip()
    subject = re.escape(target)
    if premise.kind == "missing_attribute":
        pattern = (
            subject
            + r"\s+(?:has no|does not have|doesn't have)\s+attribute\s+"
            + re.escape(name)
        )
    elif premise.kind == "missing_parameter":
        pattern = (
            subject
            + r"\s+(?:has no|does not accept|doesn't accept)\s+(?:keyword parameter|parameter|keyword)\s+"
            + re.escape(name)
        )
    elif premise.kind == "missing_callable":
        callable_subject = re.escape(path)
        pattern = (
            callable_subject
            + r"\s+(?:is absent|is missing|does not exist|doesn't exist|is not defined)"
        )
    else:
        pattern = re.escape(target) + r"\s+is not installed"
    if not re.fullmatch(pattern, cleaned):
        return "mixed_or_ambiguous_reason"
    return ""


def can_clear(premises: list[APIPremise], reasons: list[str]) -> bool:
    identities = {
        (row.reason_index, row.kind, row.target, row.name) for row in premises
    }
    return (
        len(identities) == len(premises)
        and bool(reasons and premises)
        and {row.reason_index for row in premises} == set(range(len(reasons)))
        and not any(premise_blocker(row, reasons) for row in premises)
    )


def claim_results(premises: list[APIPremise]) -> list[APIClaimResult]:
    return [
        APIClaimResult(claim_id=f"claim-{index}", premise=row)
        for index, row in enumerate(premises)
    ]


def clears_infeasible(reasons: list[str], record: APICheckRecord) -> bool:
    return (
        bool(record.attempted and record.premises and reasons)
        and not record.extraction_error
        and not record.checker_error
        and all(
            re.fullmatch(r"[0-9a-f]{64}", value)
            for value in (
                record.environment_hash,
                record.request_hash,
                record.checker_source_hash,
                record.premises_prompt_hash,
            )
        )
        and record.security_contract == SECURITY_CONTRACT
        and can_clear([row.premise for row in record.premises], reasons)
        and all(row.status == "refuted" for row in record.premises)
    )


def validate_admission_evidence(loop, policy) -> None:
    original = loop.original_auditor_verdict
    record = loop.api_check
    if record is not None and record.cleared:
        if (
            original is None
            or original.feasible
            or original.safety_flags
            or record.checker_source_hash != policy.checker_source_hash
            or not clears_infeasible(original.reasons, record)
        ):
            raise ValueError(
                "API admission evidence does not match the original audit/policy"
            )
    if (
        loop.status == "completed"
        and original is not None
        and not original.feasible
        and (record is None or not record.cleared)
    ):
        raise ValueError("completed loop lacks valid API admission evidence")
    if (
        original is not None
        and not original.feasible
        and record is not None
        and record.attempted
        and not record.cleared
        and (
            loop.status != "aborted-infeasible"
            or loop.n_executor_steps != 0
            or loop.n_plan_steps_completed != 0
        )
    ):
        raise ValueError(
            "unresolved API admission must remain infeasible before executor steps"
        )


def package_pins(snapshot: str) -> dict[str, str]:
    result = {}
    for line in snapshot.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9_.-]*)==([^\s;]+)", line.strip())
        if match:
            normalized = re.sub(r"[-_.]+", "-", match[1]).lower()
            if normalized in result:
                raise ValueError("ambiguous duplicate installed-package pin")
            result[normalized] = match[2]
        else:
            raise ValueError(
                "API checking requires exact installed-package version pins"
            )
    return result


SNAPSHOT_COMMAND = "python -I -S -B -c " + shlex.quote(
    "import json,os,platform,sys,sysconfig; from pathlib import Path; "
    "v=platform.python_version(); p=sysconfig.get_paths(); "
    "prefix=Path(sys.executable).absolute().parent.parent; "
    "candidate=prefix/'lib'/('python'+str(sys.version_info.major)+'.'+str(sys.version_info.minor))/'site-packages'; "
    "roots={os.path.realpath(p[k]) for k in ('stdlib','platstdlib','purelib','platlib') if os.path.isdir(p[k])}; "
    "roots.update([str(candidate.resolve())] if candidate.is_dir() and (prefix/'pyvenv.cfg').is_file() else []); "
    "print(json.dumps({'python_version':v,'python_executable':os.path.realpath(sys.executable),'library_roots':sorted(roots)}))"
)


_SUPERVISOR = """import base64,json,os,shutil,signal,subprocess,sys
root,script,payload,limit=sys.argv[1:]
child=None
answer=None
clean=False
created=False
def stop(signum,frame): raise InterruptedError("cancelled")
signal.signal(signal.SIGTERM,stop)
try:
 os.mkdir(root,0o700)
 created=True
 if os.geteuid()==0: os.chown(root,65534,65534)
 for name,data in [("checker.py",script),("input.json",payload)]:
  fd=os.open(root+"/"+name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
  if os.geteuid()==0: os.fchown(fd,65534,65534)
  with os.fdopen(fd,"wb") as stream: stream.write(base64.b64decode(data)); stream.flush()
 child=subprocess.Popen([sys.executable,"-I","-S","-B",root+"/checker.py",root+"/input.json"],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True,env={"PATH":"/usr/bin:/bin","HOME":root,"TMPDIR":root,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
 output,_=child.communicate(timeout=float(limit))
 if child.returncode==0 and len(output)<=65536: answer=output.decode("utf-8")
except BaseException:
 pass
finally:
 if child is not None and child.poll() is None:
  try: os.killpg(child.pid,9); child.wait(timeout=5)
  except BaseException: pass
 try:
  if created: shutil.rmtree(root)
  clean=created and not os.path.lexists(root) and (child is None or child.poll() is not None)
 except BaseException: pass
print(json.dumps({"cleanup_ok":clean,"answer":answer if clean else None}))
"""


def check_command(payload: dict, *, scratch: str, timeout_sec: float) -> str:
    if not re.fullmatch(r"/tmp/tastybench-apicheck-[0-9a-f]{32}", scratch):
        raise ValueError(
            "API checker scratch path must be a fresh fixed-prefix directory"
        )
    return (
        shlex.join(
            [
                "python",
                "-I",
                "-S",
                "-B",
                "-c",
                _SUPERVISOR,
                scratch,
                base64.b64encode(checker_source().encode()).decode(),
                base64.b64encode(
                    json.dumps(payload, allow_nan=False).encode()
                ).decode(),
                str(max(0.001, timeout_sec - 5)),
            ]
        )
        + " </dev/null"
    )


def strict_json(text: str):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result

    def reject(value):
        raise ValueError("non-finite JSON")

    return json.loads(text, object_pairs_hook=unique, parse_constant=reject)


def _parse_check(stdout: str, record: APICheckRecord) -> APICheckRecord:
    try:
        if len(stdout.encode()) > 65536:
            raise ValueError("oversized checker output")
        envelope = strict_json(stdout)
        if not isinstance(envelope, dict) or set(envelope) != {"cleanup_ok", "answer"}:
            raise ValueError("invalid envelope")
        if envelope["cleanup_ok"] is not True:
            return record.model_copy(update={"checker_error": "cleanup"})
        answer_text = envelope["answer"]
        if not isinstance(answer_text, str):
            raise ValueError("checker answer must be a bounded raw JSON string")
        answer = strict_json(answer_text)
        if not isinstance(answer, dict) or set(answer) != {
            "request_hash",
            "environment_hash",
            "sandbox_ok",
            "results",
        }:
            raise ValueError("invalid answer")
        if (
            answer["request_hash"] != record.request_hash
            or answer["environment_hash"] != record.environment_hash
        ):
            return record.model_copy(update={"checker_error": "environment"})
        if answer["sandbox_ok"] is not True:
            return record.model_copy(update={"checker_error": "sandbox"})
        rows = answer["results"]
        if not isinstance(rows, list) or len(rows) != len(record.premises):
            raise ValueError("incomplete results")
        by_id = {}
        for row in rows:
            if (
                not isinstance(row, dict)
                or set(row) != {"claim_id", "status", "evidence"}
                or row["claim_id"] in by_id
            ):
                raise ValueError("invalid results")
            if (
                row["status"] not in {"refuted", "confirmed", "uncheckable"}
                or row["evidence"] not in EVIDENCE_CODES
            ):
                raise ValueError("invalid result status/evidence")
            by_id[row["claim_id"]] = row
        if set(by_id) != {row.claim_id for row in record.premises}:
            raise ValueError("mismatched IDs")
        checked = [
            row.model_copy(
                update={
                    "status": by_id[row.claim_id]["status"],
                    "evidence": by_id[row.claim_id]["evidence"],
                }
            )
            for row in record.premises
        ]
        return record.model_copy(update={"premises": checked})
    except (ValueError, TypeError, KeyError):
        return record.model_copy(update={"checker_error": "parse"})


async def check_in_environment(
    environment, record: APICheckRecord, *, snapshot: dict, timeout_sec: float
) -> APICheckRecord:
    record = APICheckRecord.model_validate(record.model_dump())
    if not math.isfinite(timeout_sec) or timeout_sec <= 0:
        return record.model_copy(update={"checker_error": "timeout"})
    record.attempted = True
    record.checker_source_hash = checker_hash()
    record.environment_hash = digest(snapshot)
    payload = {
        "claims": [
            {
                "claim_id": row.claim_id,
                "kind": row.premise.kind,
                "target": row.premise.target,
                "name": row.premise.name,
            }
            for row in record.premises
        ],
        "snapshot": snapshot,
        "environment_hash": record.environment_hash,
    }
    record.request_hash = digest(payload)
    payload["request_hash"] = record.request_hash
    scratch = "/tmp/tastybench-apicheck-" + uuid4().hex
    try:
        result = await asyncio.wait_for(
            environment.exec(
                command=check_command(
                    payload, scratch=scratch, timeout_sec=timeout_sec
                ),
                timeout_sec=timeout_sec,
            ),
            timeout=timeout_sec,
        )
        if result.return_code != 0:
            return record.model_copy(update={"checker_error": "runtime"})
        return _parse_check(result.stdout or "", record)
    except asyncio.CancelledError:
        raise
    except (asyncio.TimeoutError, TimeoutError):
        return record.model_copy(update={"checker_error": "timeout"})
    except Exception:
        return record.model_copy(update={"checker_error": "runtime"})
