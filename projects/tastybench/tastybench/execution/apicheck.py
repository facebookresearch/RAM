# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone conservative checker, run only as python -I -S -B in fresh scratch.

Only fixed trusted standard-library objects are inspected at runtime. Third-party
packages are NEVER imported or executed: bounded AST/metadata evidence remains
uncheckable, because declarations alone do not prove runtime availability.
Unsupported sandbox/interpreter/signature/export conditions refute nothing.
"""

from __future__ import annotations

import ast
import ctypes
import importlib.metadata
import json
import math
import os
import platform
import re
import resource
import socket
import struct
import sys
import sysconfig
import types
from pathlib import Path

API_KINDS = {
    "missing_attribute",
    "missing_parameter",
    "missing_callable",
    "missing_package",
}
API_PATH = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*\Z")
# This closed set is package-authored code, not a model-selected import program.
TRUSTED_MODULES = {"json": json, "math": math}
ABSENT = object()
AMBIGUOUS = object()


class SandboxError(RuntimeError):
    pass


def _instruction(code, k, jt=0, jf=0):
    return struct.pack("HBBI", code, jt, jf, k)


def install_security(roots: list[str]) -> None:
    """Drop privileges, confine reads, prohibit writes/processes and IP sockets."""
    if sys.platform != "linux":
        raise SandboxError("unsupported sandbox")
    if os.geteuid() == 0:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    if os.geteuid() == 0:
        raise SandboxError("privilege drop failed")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:
        raise SandboxError("no_new_privs unavailable")
    # Landlock ABI3 handles filesystem writes (including truncate), while only
    # fixed installed library roots receive read permissions. No task, verifier,
    # home, /proc, socket path or root directory is accessible through the FS.
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 3:
        raise SandboxError("read-only filesystem confinement unavailable")
    handled = (1 << 15) - 1

    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    ruleset = Ruleset(handled)
    fd = libc.syscall(444, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0)
    if fd < 0:
        raise SandboxError("filesystem ruleset unavailable")

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int)]

    try:
        for root in roots:
            target = os.open(root, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW)
            try:
                rule = PathRule((1 << 2) | (1 << 3), target)
                if libc.syscall(445, fd, 1, ctypes.byref(rule), 0) != 0:
                    raise SandboxError("filesystem path rule failed")
            finally:
                os.close(target)
        if libc.syscall(446, fd, 0) != 0:
            raise SandboxError("filesystem confinement failed")
    finally:
        os.close(fd)
    architectures = {
        "x86_64": (0xC000003E, 41, 53, {56, 57, 58, 59, 322, 425, 435}, True),
        "aarch64": (0xC00000B7, 198, 199, {220, 221, 281, 425, 435}, False),
    }
    if platform.machine() not in architectures:
        raise SandboxError("unsupported syscall architecture")
    arch, socket_nr, pair_nr, forbidden, x32 = architectures[platform.machine()]
    load, equal, greater, ret = 0x20, 0x15, 0x35, 0x06
    deny, allow = 0x00050000 | 13, 0x7FFF0000
    instructions = [
        _instruction(load, 4),
        _instruction(equal, arch, jt=1),
        _instruction(ret, deny),
        _instruction(load, 0),
    ]
    if x32:
        instructions += [
            _instruction(greater, 0x40000000, jf=1),
            _instruction(ret, deny),
        ]
    for nr in sorted(forbidden):
        instructions += [_instruction(equal, nr, jf=1), _instruction(ret, deny)]
    instructions += [
        _instruction(equal, socket_nr, jt=1),
        _instruction(equal, pair_nr, jf=3),
        _instruction(load, 16),
        _instruction(equal, socket.AF_UNIX, jt=1),
        _instruction(ret, deny),
        _instruction(ret, allow),
    ]
    filters = ctypes.create_string_buffer(b"".join(instructions))

    class Program(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    program = Program(len(instructions), ctypes.cast(filters, ctypes.c_void_p))
    if libc.prctl(22, 2, ctypes.byref(program), 0, 0) != 0:
        raise SandboxError("seccomp unavailable")
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            socket.socket(family, socket.SOCK_DGRAM).close()
        except PermissionError:
            pass
        else:
            raise SandboxError("IP socket denial self-test failed")
    try:
        os.open("/proc/self/status", os.O_RDONLY)
    except PermissionError:
        pass
    else:
        raise SandboxError("read confinement self-test failed")


def library_roots(snapshot: dict) -> list[str]:
    paths = snapshot.get("library_roots")
    if not isinstance(paths, list) or not paths or len(paths) > 8:
        raise SandboxError("invalid library roots")
    roots = []
    for path in paths:
        if (
            not isinstance(path, str)
            or not os.path.isabs(path)
            or os.path.realpath(path) != path
        ):
            raise SandboxError("invalid library root")
        # Only installed Python library directories; never allow a caller/model
        # target path, parent prefix, workspace, arbitrary temp dir or /proc.
        if not re.search(
            r"/lib(?:64)?/python\d+\.\d+(?:/(?:site|dist)-packages)?$", path
        ):
            raise SandboxError("non-library root")
        if not os.path.isdir(path):
            raise SandboxError("library root missing")
        roots.append(path)
    return sorted(set(roots))


def static_member(obj, name):
    if type(obj) is types.ModuleType:
        return vars(obj).get(name, AMBIGUOUS if "__getattr__" in vars(obj) else ABSENT)
    if type(obj) is type:
        for parent in type.__getattribute__(obj, "__mro__"):
            values = type.__getattribute__(parent, "__dict__")
            if name in values:
                return values[name]
        return ABSENT
    return AMBIGUOUS


def resolve_trusted(path):
    parts = path.split(".")
    value = TRUSTED_MODULES.get(parts[0], AMBIGUOUS)
    for part in parts[1:]:
        value = static_member(value, part)
        if value is ABSENT or value is AMBIGUOUS:
            break
    return value


def parameter_status(obj, name, *, bound_method: bool = False):
    is_constructor = type(obj) is type
    if is_constructor:
        if static_member(obj, "__new__") is not object.__new__:
            return "uncheckable", "dynamic_signature"
        obj = static_member(obj, "__init__")
    if type(obj) is not types.FunctionType:
        return "uncheckable", "dynamic_signature"
    # Code object names/flags only; never inspect.signature, __signature__,
    # annotations, wrapped callables, user descriptors, or metaclass hooks.
    if "__signature__" in obj.__dict__ or "__wrapped__" in obj.__dict__:
        return "uncheckable", "dynamic_signature"
    code = obj.__code__
    positional = code.co_argcount
    pos_only = code.co_posonlyargcount
    receiver = is_constructor or bound_method
    keywords = code.co_varnames[
        max(pos_only, 1 if receiver else 0) : positional + code.co_kwonlyargcount
    ]
    if receiver and code.co_argcount and name == code.co_varnames[0]:
        return "uncheckable", "dynamic_signature"
    if name in keywords:
        return "refuted", "exists"
    if code.co_flags & 8:
        return "uncheckable", "variadic_keyword"
    if name in code.co_varnames[:pos_only]:
        return "uncheckable", "positional_only"
    return "confirmed", "absent"


def trusted_check(kind, target, name):
    if kind == "missing_package":
        return (
            ("refuted", "exists")
            if target in TRUSTED_MODULES
            else ("uncheckable", "package_unlisted")
        )
    path = target + ("." + name if kind == "missing_callable" and name else "")
    value = resolve_trusted(path)
    if value is AMBIGUOUS:
        return "uncheckable", "dynamic_member"
    if kind == "missing_callable":
        if value is ABSENT:
            return "confirmed", "absent"
        if type(value) in {types.FunctionType, types.BuiltinFunctionType, type}:
            return "refuted", "exists"
        return "uncheckable", "not_callable"
    if value is ABSENT:
        return "uncheckable", "dynamic_member"
    if kind == "missing_parameter":
        owner = (
            resolve_trusted(target.rsplit(".", 1)[0]) if "." in target else AMBIGUOUS
        )
        return parameter_status(value, name, bound_method=type(owner) is type)
    member = static_member(value, name)
    if member is ABSENT:
        return (
            ("uncheckable", "dynamic_member")
            if type(value) is type
            else ("confirmed", "absent")
        )
    if member is AMBIGUOUS or type(member) in {property, staticmethod, classmethod}:
        return "uncheckable", "dynamic_member"
    return "refuted", "exists"


def static_package_check(kind, target, name, packages, roots):
    top = target.split(".")[0]
    normalized = lambda value: re.sub(r"[-_.]+", "-", value).lower()
    permitted = {normalized(key): value for key, value in packages.items()}
    # Metadata and bounded AST parsing read code but never execute it. An AST
    # name alone cannot prove that an import/version-dependent export is live.
    for count, dist in enumerate(importlib.metadata.distributions(path=roots)):
        if count > 1024:
            return "uncheckable", "probe_failed"
        dist_name = dist.metadata.get("Name", "")
        if normalized(dist_name) not in permitted:
            continue
        tops = (dist.read_text("top_level.txt") or "").split()
        if top not in tops and normalized(top) != normalized(dist_name):
            continue
        if dist.version != permitted[normalized(dist_name)]:
            return "uncheckable", "package_version_mismatch"
        for root in roots:
            for candidate in (
                Path(root) / (top + ".py"),
                Path(root) / top / "__init__.py",
            ):
                if candidate.is_file() and not candidate.is_symlink():
                    if candidate.stat().st_size > 1048576:
                        return "uncheckable", "static_only"
                    ast.parse(candidate.read_text(encoding="utf-8"))
                    return "uncheckable", "static_only"
        return "uncheckable", "import_ambiguous"
    return "uncheckable", "package_unlisted"


def run(payload):
    claims = payload["claims"]
    snapshot = payload["snapshot"]
    if (
        type(snapshot.get("python_version")) is not str
        or snapshot["python_version"] != platform.python_version()
    ):
        raise SandboxError("python mismatch")
    if snapshot.get("python_executable") != os.path.realpath(sys.executable):
        raise SandboxError("interpreter mismatch")
    packages = snapshot.get("packages")
    if (
        not isinstance(packages, dict)
        or len(packages) > 1024
        or any(
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key)
            or not isinstance(value, str)
            or not value
            for key, value in packages.items()
        )
    ):
        raise SandboxError("invalid package snapshot")
    roots = library_roots(snapshot)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    os.chdir("/")
    install_security(roots)
    self_test = [
        (("missing_package", "json", None), "refuted"),
        (("missing_callable", "json.dumps", None), "refuted"),
        (("missing_callable", "json.absent", None), "confirmed"),
        (("missing_attribute", "json.JSONEncoder", "encode"), "refuted"),
        (("missing_parameter", "json.JSONEncoder", "indent"), "refuted"),
        (("missing_parameter", "json.JSONEncoder", "absent"), "confirmed"),
    ]
    if any(trusted_check(*spec)[0] != expected for spec, expected in self_test):
        raise SandboxError("static runtime self-test failed")
    results = []
    for claim in claims:
        kind, target, name = claim["kind"], claim["target"], claim["name"]
        valid = (
            kind in API_KINDS
            and isinstance(target, str)
            and len(target) <= 200
            and API_PATH.fullmatch(target)
            and (
                name is None
                or isinstance(name, str)
                and len(name) <= 100
                and API_PATH.fullmatch(name)
            )
        )
        if not valid:
            status, evidence = "uncheckable", "malformed_claim"
        elif target.split(".")[0] in TRUSTED_MODULES:
            status, evidence = trusted_check(kind, target, name)
        else:
            try:
                status, evidence = static_package_check(
                    kind, target, name, packages, roots
                )
            except (Exception, SystemExit):
                status, evidence = "uncheckable", "probe_failed"
        results.append(
            {"claim_id": claim["claim_id"], "status": status, "evidence": evidence}
        )
    return results


def main():
    answer = {
        "request_hash": "",
        "environment_hash": "",
        "sandbox_ok": False,
        "results": [],
    }
    try:
        if (
            not sys.flags.isolated
            or not sys.flags.no_site
            or not sys.dont_write_bytecode
        ):
            raise SandboxError("isolated startup required")
        with open(sys.argv[1], encoding="utf-8") as stream:
            text = stream.read(65537)
        if len(text) > 65536:
            raise SandboxError("input too large")
        payload = json.loads(text)
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("claims"), list)
            or not 1 <= len(payload["claims"]) <= 64
        ):
            raise SandboxError("invalid input")
        answer["request_hash"] = payload["request_hash"]
        answer["environment_hash"] = payload["environment_hash"]
        answer["results"] = run(payload)
        answer["sandbox_ok"] = True
    except (Exception, SystemExit):
        # No exception/provider/source text enters result evidence or log output.
        pass
    print(json.dumps(answer, allow_nan=False))


if __name__ == "__main__":
    main()
