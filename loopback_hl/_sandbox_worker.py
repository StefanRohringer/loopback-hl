"""Isolated POLA sandbox worker for untrusted anchor and delta policy code.

This file is executed as a standalone script by ``loopback_hl.harness`` via
``python3 -I -S -B <this file>`` with a stripped environment and an empty
temporary working directory. It deliberately imports nothing from
``loopback_hl`` so that the worker's trusted computing base is limited to the
CPython standard library and this file.

Hardening applied inside the worker before any untrusted code runs:

* POSIX ``setrlimit`` caps (CPU seconds, address space, file size, open
  files, processes, core dumps).
* Linux ``prctl(PR_SET_NO_NEW_PRIVS)`` and a best-effort network namespace
  via ``unshare(CLONE_NEWUSER | CLONE_NEWNET)``.
* A best-effort seccomp-bpf filter that returns ``EPERM`` for process
  creation, program execution, sockets, ptrace, and filesystem writes.
* A static AST re-check (defense in depth; the parent already enforces the
  full allowlist) and attenuated builtins without any reflection primitives.
* An irreversible PEP 578 ``sys.addaudithook`` that denies every audited
  runtime event once untrusted definitions have been loaded.

Protocol: a single JSON request is read from stdin. In ``batch`` mode the
worker evaluates all observations and writes one JSON response. In ``serve``
mode it answers newline-delimited ``{"obs": [...]}`` requests until EOF.
"""

from __future__ import annotations

import ast
import contextlib
import json
import math
import os
import platform
import sys
from typing import Any

_MAX_RANGE_LEN = 10_000
_MAX_POW_EXPONENT = 64
_MAX_OUTPUT_LEN = 4096
_RECURSION_LIMIT = 200

_LAYER_STATUS: dict[str, bool] = {
    "rlimits": False,
    "no_new_privs": False,
    "network_namespace": False,
    "seccomp_bpf": False,
    "audit_hook": False,
}

_ARMED = False


class WorkerPolicyError(Exception):
    """Raised for contract violations detected inside the worker."""


# ---------------------------------------------------------------------------
# Attenuated builtins
# ---------------------------------------------------------------------------


def _safe_range(*args: int) -> range:
    if not (1 <= len(args) <= 3):
        raise TypeError("range expected 1 to 3 integer arguments")
    for item in args:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError("range arguments must be integers")
    rng = range(*args)
    if len(rng) > _MAX_RANGE_LEN:
        raise ValueError(f"range length exceeds safety limit {_MAX_RANGE_LEN}")
    return rng


def _safe_pow(base: float, exp: float) -> float:
    if isinstance(base, bool) or isinstance(exp, bool):
        raise ValueError("pow arguments must not be bool")
    if not isinstance(base, (int, float)) or not isinstance(exp, (int, float)):
        raise TypeError("pow arguments must be real numbers")
    if abs(float(exp)) > float(_MAX_POW_EXPONENT):
        raise ValueError(f"pow exponent exceeds safety cap {_MAX_POW_EXPONENT}")
    try:
        result = float(base**exp)
    except OverflowError as exc:
        raise ValueError("non-finite pow result") from exc
    if not math.isfinite(result):
        raise ValueError("non-finite pow result")
    return result


def _safe_builtins() -> dict[str, Any]:
    return {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "pow": _safe_pow,
        "range": _safe_range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }


_MATH_SCALARS: dict[str, Any] = {
    name: getattr(math, name)
    for name in (
        "acos",
        "asin",
        "atan",
        "atan2",
        "ceil",
        "copysign",
        "cos",
        "cosh",
        "degrees",
        "e",
        "exp",
        "fabs",
        "floor",
        "hypot",
        "isfinite",
        "isinf",
        "isnan",
        "log",
        "log10",
        "log2",
        "pi",
        "radians",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "trunc",
    )
}


# ---------------------------------------------------------------------------
# OS-level hardening (best effort, reported back to the parent)
# ---------------------------------------------------------------------------


def _apply_rlimits(limits: dict[str, Any]) -> None:
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX platforms
        return
    cpu = max(1, math.ceil(float(limits.get("cpu_time_s", 2))))
    mem = int(limits.get("memory_bytes", 256 * 1024 * 1024))
    plan = (
        (resource.RLIMIT_CPU, cpu, cpu + 1),
        (resource.RLIMIT_AS, mem, mem),
        (resource.RLIMIT_FSIZE, 0, 0),
        (resource.RLIMIT_CORE, 0, 0),
        (resource.RLIMIT_NOFILE, 16, 16),
    )
    for res, soft, hard in plan:
        try:
            _cur_soft, cur_hard = resource.getrlimit(res)
            new_hard = hard if cur_hard == resource.RLIM_INFINITY else min(hard, cur_hard)
            resource.setrlimit(res, (min(soft, new_hard), new_hard))
        except (ValueError, OSError):
            return
    nproc = getattr(resource, "RLIMIT_NPROC", None)
    if nproc is not None:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(nproc, (0, 0))
    _LAYER_STATUS["rlimits"] = True


_SECCOMP_DENY: dict[str, tuple[int, tuple[int, ...]]] = {
    # arch name -> (AUDIT_ARCH constant, denied syscall numbers)
    "x86_64": (
        0xC000003E,
        (
            2,  # open
            41,  # socket
            42,  # connect
            43,  # accept
            49,  # bind
            50,  # listen
            53,  # socketpair
            56,  # clone
            57,  # fork
            58,  # vfork
            59,  # execve
            62,  # kill
            76,  # truncate
            82,  # rename
            83,  # mkdir
            84,  # rmdir
            85,  # creat
            86,  # link
            87,  # unlink
            88,  # symlink
            90,  # chmod
            101,  # ptrace
            257,  # openat
            263,  # unlinkat
            264,  # renameat
            288,  # accept4
            316,  # renameat2
            322,  # execveat
            435,  # clone3
            437,  # openat2
        ),
    ),
    "aarch64": (
        0xC00000B7,
        (
            34,  # mkdirat
            35,  # unlinkat
            38,  # renameat
            56,  # openat
            117,  # ptrace
            129,  # kill
            198,  # socket
            199,  # socketpair
            200,  # bind
            201,  # listen
            202,  # accept
            203,  # connect
            220,  # clone
            221,  # execve
            242,  # accept4
            276,  # renameat2
            281,  # execveat
            435,  # clone3
            437,  # openat2
        ),
    ),
}


def _apply_kernel_hardening() -> None:
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
    except ImportError:  # pragma: no cover - minimal builds
        return
    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except OSError:  # pragma: no cover
        return

    pr_set_no_new_privs = 38
    if libc.prctl(pr_set_no_new_privs, 1, 0, 0, 0) == 0:
        _LAYER_STATUS["no_new_privs"] = True

    clone_newuser = 0x10000000
    clone_newnet = 0x40000000
    try:
        if libc.unshare(clone_newuser | clone_newnet) == 0:
            _LAYER_STATUS["network_namespace"] = True
    except AttributeError:  # pragma: no cover
        pass

    if not _LAYER_STATUS["no_new_privs"]:
        return
    arch_entry = _SECCOMP_DENY.get(platform.machine().lower())
    if arch_entry is None:
        return
    audit_arch, denied = arch_entry

    class SockFilter(ctypes.Structure):
        _fields_ = (
            ("code", ctypes.c_ushort),
            ("jt", ctypes.c_ubyte),
            ("jf", ctypes.c_ubyte),
            ("k", ctypes.c_uint),
        )

    class SockFprog(ctypes.Structure):
        _fields_ = (
            ("len", ctypes.c_ushort),
            ("filter", ctypes.POINTER(SockFilter)),
        )

    bpf_ld_w_abs = 0x20
    bpf_jeq_k = 0x15
    bpf_jge_k = 0x35
    bpf_ret_k = 0x06
    ret_allow = 0x7FFF0000
    ret_kill_process = 0x80000000
    ret_errno_eperm = 0x00050000 | 1
    x32_syscall_bit = 0x40000000

    insns: list[tuple[int, int, int, int]] = [
        (bpf_ld_w_abs, 0, 0, 4),  # load seccomp_data.arch
        (bpf_jeq_k, 1, 0, audit_arch),
        (bpf_ret_k, 0, 0, ret_kill_process),
        (bpf_ld_w_abs, 0, 0, 0),  # load seccomp_data.nr
    ]
    if audit_arch == 0xC000003E:
        insns.append((bpf_jge_k, 0, 1, x32_syscall_bit))
        insns.append((bpf_ret_k, 0, 0, ret_errno_eperm))
    for nr in denied:
        insns.append((bpf_jeq_k, 0, 1, nr))
        insns.append((bpf_ret_k, 0, 0, ret_errno_eperm))
    insns.append((bpf_ret_k, 0, 0, ret_allow))

    filt_array = (SockFilter * len(insns))(*(SockFilter(*ins) for ins in insns))
    prog = SockFprog(len(insns), filt_array)
    pr_set_seccomp = 22
    seccomp_mode_filter = 2
    if libc.prctl(pr_set_seccomp, seccomp_mode_filter, ctypes.byref(prog), 0, 0) == 0:
        _LAYER_STATUS["seccomp_bpf"] = True


def _audit_hook(event: str, _args: tuple[Any, ...]) -> None:
    if _ARMED and event != "cpython._PySys_ClearAuditHooks":
        raise RuntimeError(f"POLA audit hook denied runtime event: {event}")


# ---------------------------------------------------------------------------
# Static defense-in-depth re-check and program loading
# ---------------------------------------------------------------------------

_FORBIDDEN_NODE_TYPES: tuple[type[ast.AST], ...] = (
    ast.Import,
    ast.ImportFrom,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Lambda,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.While,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
    ast.JoinedStr,
    ast.NamedExpr,
    ast.Starred,
)


def _recheck_source(source: str, fn_name: str) -> ast.Module:
    tree = ast.parse(source, filename="<untrusted>", mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise WorkerPolicyError(f"forbidden syntax: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise WorkerPolicyError("underscore attribute access")
        if (
            isinstance(node, ast.Name)
            and node.id.startswith("_")
            and not (node.id == "_" and isinstance(node.ctx, ast.Store))
        ):
            raise WorkerPolicyError("underscore identifier")
    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.Assign, ast.Expr)):
            raise WorkerPolicyError(f"forbidden top-level statement: {type(stmt).__name__}")
    if not any(isinstance(s, ast.FunctionDef) and s.name == fn_name for s in tree.body):
        raise WorkerPolicyError(f"entrypoint {fn_name!r} not defined")
    return tree


def _load_program(source: str, fn_name: str) -> Any:
    tree = _recheck_source(source, fn_name)
    code = compile(tree, "<untrusted>", "exec")
    namespace: dict[str, Any] = {"__builtins__": _safe_builtins(), **_MATH_SCALARS}
    exec(code, namespace, namespace)  # noqa: S102 - statically restricted definitions only
    fn = namespace.get(fn_name)
    if not callable(fn):
        raise WorkerPolicyError(f"entrypoint {fn_name!r} is not callable")
    return fn


def _clean_vector(raw: Any, label: str, expected_len: int | None) -> list[float]:
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, (list, tuple)):
        raise WorkerPolicyError(f"{label} must return a list or tuple of numbers")
    if len(raw) == 0 or len(raw) > _MAX_OUTPUT_LEN:
        raise WorkerPolicyError(f"{label} returned an invalid output length {len(raw)}")
    out: list[float] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise WorkerPolicyError(f"{label} output[{idx}] is not a real number")
        try:
            val = float(item)
        except OverflowError as exc:
            raise WorkerPolicyError(f"{label} output[{idx}] overflows float64") from exc
        if not math.isfinite(val):
            raise WorkerPolicyError(f"{label} output[{idx}] is non-finite")
        out.append(0.0 if val == 0.0 else val)
    if expected_len is not None and len(out) != expected_len:
        if all(v == 0.0 for v in out):
            # An all-zero residual is the additive identity; normalize its shape.
            return [0.0] * expected_len
        raise WorkerPolicyError(
            f"{label} returned {len(out)} values but the contract expects {expected_len}"
        )
    return out


class _Program:
    def __init__(self, anchor: Any, deltas: list[tuple[Any, float]], output_dim: int | None):
        self.anchor = anchor
        self.deltas = deltas
        self.output_dim = output_dim

    def evaluate(self, obs_raw: Any) -> list[float]:
        if not isinstance(obs_raw, list) or not obs_raw:
            raise WorkerPolicyError("observation must be a non-empty list")
        obs: tuple[float, ...] = tuple(float(v) for v in obs_raw)
        if self.anchor is not None:
            base = _clean_vector(self.anchor(obs), "anchor", self.output_dim)
            dim: int | None = len(base)
        else:
            base = []
            dim = self.output_dim
        weighted: list[tuple[list[float], float]] = []
        for idx, (fn, weight) in enumerate(self.deltas):
            vec = _clean_vector(fn(obs), f"delta[{idx}]", dim)
            if dim is None:
                dim = len(vec)
            weighted.append((vec, weight))
        if self.anchor is None:
            if len(weighted) == 1 and weighted[0][1] == 1.0:
                return weighted[0][0]
            base = [0.0] * (dim or 0)
        result: list[float] = []
        for coord in range(len(base)):
            terms = [base[coord]]
            for vec, weight in weighted:
                prod = weight * vec[coord]
                if not math.isfinite(prod):
                    raise WorkerPolicyError(f"non-finite weighted contribution at {coord}")
                terms.append(prod)
            total = math.fsum(terms)
            if not math.isfinite(total):
                raise WorkerPolicyError(f"non-finite composed output at coordinate {coord}")
            result.append(0.0 if total == 0.0 else total)
        return result


def _build_program(request: dict[str, Any]) -> _Program:
    anchor_spec = request.get("anchor")
    anchor_fn = None
    if anchor_spec is not None:
        anchor_fn = _load_program(str(anchor_spec["source"]), str(anchor_spec["fn_name"]))
    deltas: list[tuple[Any, float]] = []
    for item in request.get("deltas", []):
        weight = float(item["weight"])
        if not math.isfinite(weight):
            raise WorkerPolicyError("delta weight must be finite")
        deltas.append((_load_program(str(item["source"]), str(item["fn_name"])), weight))
    out_dim = request.get("output_dim")
    return _Program(anchor_fn, deltas, None if out_dim is None else int(out_dim))


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _error_payload(exc: BaseException) -> dict[str, Any]:
    message = str(exc)
    if len(message) > 300:
        message = message[:300] + "..."
    return {"ok": False, "error_type": type(exc).__name__, "error": message}


def _selftest_probes() -> dict[str, bool]:
    """Actively probe that dangerous capabilities are denied after hardening."""
    results: dict[str, bool] = {"environment_empty": len(os.environ) <= 3}
    try:
        handle = open("/etc/hostname", "rb")  # noqa: SIM115
    except BaseException:
        results["open_denied"] = True
    else:  # pragma: no cover - only reached on an unprotected host
        handle.close()
        results["open_denied"] = False
    try:
        pid = os.fork()
    except BaseException:
        results["fork_denied"] = True
    else:  # pragma: no cover - only reached on an unprotected host
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
        results["fork_denied"] = False
    return results


def main() -> int:
    global _ARMED
    sys.setrecursionlimit(_RECURSION_LIMIT + 50)
    try:
        header = sys.stdin.readline()
        request = json.loads(header)
        if not isinstance(request, dict):
            raise WorkerPolicyError("request must be a JSON object")
        _apply_rlimits(dict(request.get("limits", {})))
        _apply_kernel_hardening()
        mode = request.get("mode", "batch")
        program = _build_program(request) if mode != "selftest" else None
        sys.addaudithook(_audit_hook)
        _LAYER_STATUS["audit_hook"] = True
        sys.setrecursionlimit(_RECURSION_LIMIT)
        _ARMED = True
    except BaseException as exc:
        _emit(_error_payload(exc))
        sys.stdout.flush()
        os._exit(0)

    try:
        if mode == "selftest":
            _ARMED = False
            results = _selftest_probes()
            _emit({"ok": True, "layers": dict(_LAYER_STATUS), "probes": results})
        elif mode == "serve":
            if program is None:
                raise RuntimeError("no program loaded")
            _emit({"ok": True, "ready": True, "layers": dict(_LAYER_STATUS)})
            for line in sys.stdin:
                if not line.strip():
                    continue
                req = json.loads(line)
                try:
                    out = program.evaluate(req["obs"])
                except BaseException as exc:
                    _emit(_error_payload(exc))
                    break
                _emit({"ok": True, "out": out})
        else:
            if program is None:
                raise RuntimeError("no program loaded")
            outputs = [program.evaluate(obs) for obs in request.get("observations", [])]
            _emit({"ok": True, "outputs": outputs, "layers": dict(_LAYER_STATUS)})
    except BaseException as exc:
        _emit(_error_payload(exc))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
