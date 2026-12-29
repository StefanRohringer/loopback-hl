"""POLA 6-layer defense-in-depth gate for untrusted Builder code.

The :class:`POLAGate` is the only component allowed to execute untrusted
anchor or delta source code. Its six layers are:

* **L1 - static caps:** source size, line count, AST node count, AST depth,
  parenthesis nesting, McCabe cyclomatic complexity, function count, and
  constant ``**`` / ``<<`` / ``>>`` exponents.
* **L2 - default-deny AST allowlist:** only pure arithmetic, comparisons,
  conditionals, bounded ``for`` loops, comprehensions, and plain function
  definitions are permitted. Every identifier, argument, keyword, and
  attribute starting with ``_`` is rejected, attribute access is limited to a
  small container-method allowlist (which blocks ``str.format`` /
  ``format_map`` C-level dunder traversal), and reflection or I/O builtin
  names (``eval``, ``exec``, ``open``, ``getattr``, ``globals``, ...) are
  rejected by name.
* **L3 - attenuated builtins:** the worker exposes only scalar math, simple
  containers, a bounded ``range``, and a bounded ``pow``.
* **L4 - PEP 578 audit hook:** an irreversible ``sys.addaudithook`` denies
  every audited runtime event once definitions are loaded.
* **L5 - process isolation:** an isolated ``python3 -I -S -B`` worker with a
  stripped environment, an empty temporary working directory, POSIX
  ``setrlimit`` caps, ``PR_SET_NO_NEW_PRIVS``, a best-effort network
  namespace, a best-effort seccomp-bpf filter, a wall-clock deadline enforced
  with ``killpg``, and strict ``allow_nan=False`` JSON IPC.
* **L6 - dual-run determinism:** probes are evaluated in two independent
  worker processes and must agree bit for bit.

These layers reduce risk; they are not a substitute for an OS-level boundary
such as a container, gVisor, Firecracker, or a dedicated VM when running
fully adversarial code. See ``SECURITY.md``.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import keyword
import math
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tokenize
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from loopback_hl.core import AnchorPolicy, TaskContract
from loopback_hl.tasks import _ALLOWED_AST_NODES as _TASK_ALLOWED_AST_NODES
from loopback_hl.tasks import _SAFE_CONTAINER_ATTRS as _TASK_SAFE_CONTAINER_ATTRS
from loopback_hl.tasks import DeltaProposalLike

__all__ = [
    "ALLOWED_BUILTIN_NAMES",
    "DENIED_NAMES",
    "SAFE_CONTAINER_ATTRS",
    "AuthorityViolationError",
    "CircuitBreakerTrippedError",
    "DeltaProposal",
    "GateResult",
    "HarnessError",
    "POLAGate",
    "POLAViolationError",
    "SandboxExecutionError",
    "SandboxLimits",
    "SandboxSession",
    "analyze_source",
]

_WORKER_PATH: Final[Path] = Path(__file__).with_name("_sandbox_worker.py")
_WORKER_ENV: Final[dict[str, str]] = {"LC_ALL": "C.UTF-8", "LANG": "C.UTF-8"}

SAFE_CONTAINER_ATTRS: Final[frozenset[str]] = _TASK_SAFE_CONTAINER_ATTRS

ALLOWED_BUILTIN_NAMES: Final[tuple[str, ...]] = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "float",
    "int",
    "len",
    "list",
    "max",
    "min",
    "pow",
    "range",
    "round",
    "set",
    "sorted",
    "sum",
    "tuple",
    "zip",
)

ALLOWED_MATH_NAMES: Final[tuple[str, ...]] = (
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

DENIED_NAMES: Final[frozenset[str]] = frozenset(
    {
        "breakpoint",
        "callable",
        "classmethod",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "format",
        "getattr",
        "globals",
        "hasattr",
        "hash",
        "help",
        "id",
        "input",
        "isinstance",
        "issubclass",
        "iter",
        "locals",
        "memoryview",
        "next",
        "object",
        "open",
        "print",
        "property",
        "quit",
        "repr",
        "setattr",
        "staticmethod",
        "super",
        "type",
        "vars",
    }
)

_EXTRA_FORBIDDEN_NODES: Final[tuple[type[ast.AST], ...]] = (
    ast.AnnAssign,
    ast.Set,
    ast.SetComp,
)
_ALLOWED_NODES: Final[tuple[type[ast.AST], ...]] = tuple(
    node for node in _TASK_ALLOWED_AST_NODES if node not in _EXTRA_FORBIDDEN_NODES
)
_IMMEDIATE_GENEXP_CONSUMERS: Final[frozenset[str]] = frozenset(
    {"all", "any", "list", "max", "min", "sorted", "sum", "tuple"}
)

_LAYER_STATIC_CAPS: Final[str] = "L1_static_caps"
_LAYER_AST_ALLOWLIST: Final[str] = "L2_ast_allowlist"
_LAYER_RUNTIME: Final[str] = "L3_L5_sandbox_runtime"
_LAYER_DETERMINISM: Final[str] = "L6_determinism"
_LAYER_PASSED: Final[str] = "passed"

_MAX_STRING_CONSTANT: Final[int] = 256
_MAX_INT_CONSTANT: Final[int] = 10**12
_MAX_STDERR_BYTES: Final[int] = 4096


class HarnessError(Exception):
    """Base class for all CAIS harness and POLA sandbox errors."""


class POLAViolationError(HarnessError):
    """Raised when untrusted code violates the POLA static or runtime policy."""


class SandboxExecutionError(HarnessError):
    """Raised when the isolated worker fails, times out, or returns invalid data."""


class AuthorityViolationError(HarnessError, AttributeError):
    """Raised when a role requests a capability outside its CAIS authority."""


class CircuitBreakerTrippedError(HarnessError):
    """Raised when the harness halts after too many consecutive failed proposals."""


@dataclass(frozen=True)
class SandboxLimits:
    """Static and runtime resource limits enforced by the POLA gate."""

    max_source_bytes: int = 8192
    max_source_lines: int = 200
    max_ast_nodes: int = 500
    max_ast_depth: int = 16
    max_cyclomatic_complexity: int = 15
    max_function_defs: int = 4
    max_static_exponent: int = 64
    max_paren_nesting: int = 32
    wall_timeout_s: float = 10.0
    cpu_time_s: float = 5.0
    memory_bytes: int = 256 * 1024 * 1024
    max_output_bytes: int = 8 * 1024 * 1024
    max_probe_observations: int = 4096

    def __post_init__(self) -> None:
        for name in (
            "max_source_bytes",
            "max_source_lines",
            "max_ast_nodes",
            "max_ast_depth",
            "max_cyclomatic_complexity",
            "max_function_defs",
            "max_static_exponent",
            "max_paren_nesting",
            "memory_bytes",
            "max_output_bytes",
            "max_probe_observations",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"SandboxLimits.{name} must be a positive int, got {val!r}")
        for name in ("wall_timeout_s", "cpu_time_s"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"SandboxLimits.{name} must be a real number, got {val!r}")
            if not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"SandboxLimits.{name} must be finite and > 0, got {val!r}")
        if self.memory_bytes < 64 * 1024 * 1024:
            raise ValueError("SandboxLimits.memory_bytes must be at least 64 MiB")

    def worker_limits(self) -> dict[str, Any]:
        """Return the subset of limits enforced inside the worker via setrlimit."""
        return {"cpu_time_s": float(self.cpu_time_s), "memory_bytes": int(self.memory_bytes)}

    def to_dict(self) -> dict[str, Any]:
        """Serialize limits to a JSON-compatible dictionary."""
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class DeltaProposal:
    """Untrusted residual delta proposal submitted by a Builder."""

    source_code: str
    fn_name: str = "delta"
    rationale: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.source_code, str):
            raise TypeError("DeltaProposal.source_code must be a str")
        if not isinstance(self.fn_name, str):
            raise TypeError("DeltaProposal.fn_name must be a str")
        if not isinstance(self.rationale, str):
            raise TypeError("DeltaProposal.rationale must be a str")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("DeltaProposal.metadata must be a Mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the proposal to a JSON-compatible dictionary."""
        return {
            "source_code": self.source_code,
            "fn_name": self.fn_name,
            "rationale": self.rationale,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class GateResult:
    """Verdict produced by :class:`POLAGate` for a single source program."""

    passed: bool
    rejection_reason: str | None = None
    layer: str = _LAYER_PASSED
    ast_nodes: int = 0
    cyclomatic_complexity: int = 0
    max_depth: int = 0
    function_defs: int = 0
    sha256: str = ""
    deterministic: bool | None = None
    probe_outputs: tuple[tuple[float, ...], ...] = ()

    @property
    def ok(self) -> bool:
        """Alias for :attr:`passed`."""
        return self.passed

    def to_dict(self) -> dict[str, Any]:
        """Serialize the verdict to a JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "rejection_reason": self.rejection_reason,
            "layer": self.layer,
            "ast_nodes": self.ast_nodes,
            "cyclomatic_complexity": self.cyclomatic_complexity,
            "max_depth": self.max_depth,
            "function_defs": self.function_defs,
            "sha256": self.sha256,
            "deterministic": self.deterministic,
            "probe_outputs": [list(row) for row in self.probe_outputs],
        }


@dataclass(frozen=True)
class _StaticMetrics:
    ast_nodes: int
    cyclomatic_complexity: int
    max_depth: int
    function_defs: int


def _max_paren_nesting(source_code: str) -> int:
    depth = 0
    peak = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source_code).readline):
            if tok.type == tokenize.OP and tok.string in "([{":
                depth += 1
                peak = max(peak, depth)
            elif tok.type == tokenize.OP and tok.string in ")]}":
                depth -= 1
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        raise POLAViolationError(f"Tokenization failed: {exc}") from exc
    return peak


def _constant_number(expr: ast.AST) -> int | float | None:
    sign = 1
    cur = expr
    while isinstance(cur, ast.UnaryOp) and isinstance(cur.op, (ast.UAdd, ast.USub)):
        if isinstance(cur.op, ast.USub):
            sign = -sign
        cur = cur.operand
    if isinstance(cur, ast.Constant):
        val = cur.value
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        if not math.isfinite(float(val)):
            return None
        return sign * val
    return None


def _check_exponent(op: ast.operator, rhs: ast.AST, cap: int) -> None:
    if isinstance(op, ast.Pow):
        val = _constant_number(rhs)
        if val is None:
            raise POLAViolationError(
                "Operator '**' requires a numeric constant exponent; use pow(base, exp)"
            )
        if abs(float(val)) > float(cap):
            raise POLAViolationError(f"Static exponent {val} exceeds safety cap {cap}")
    elif isinstance(op, (ast.LShift, ast.RShift)):
        val = _constant_number(rhs)
        if val is None or not isinstance(val, int) or not (0 <= val <= cap):
            raise POLAViolationError(f"Bit-shift count must be an integer constant in [0, {cap}]")


def _is_literal_constant(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, (int, float, str, bool)) or expr.value is None
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _is_literal_constant(expr.operand)
    if isinstance(expr, ast.Tuple):
        return all(_is_literal_constant(elt) for elt in expr.elts)
    return False


def analyze_source(
    source_code: str,
    fn_name: str,
    expected_arity: int = 1,
    limits: SandboxLimits | None = None,
) -> tuple[_StaticMetrics, str]:
    """Run POLA layers L1 and L2 and return static metrics plus the failing layer.

    Raises :class:`POLAViolationError` on any violation. The second tuple item
    names the layer that was evaluated last (always ``"passed"`` on success).
    """
    lim = limits if limits is not None else SandboxLimits()
    if (
        not isinstance(fn_name, str)
        or not fn_name.isidentifier()
        or keyword.iskeyword(fn_name)
        or fn_name.startswith("_")
    ):
        raise POLAViolationError(f"Invalid entrypoint name: {fn_name!r}")
    if isinstance(expected_arity, bool) or not isinstance(expected_arity, int):
        raise POLAViolationError("expected_arity must be an int")
    if expected_arity < 0:
        raise POLAViolationError("expected_arity must be >= 0")
    if not isinstance(source_code, str) or not source_code.strip():
        raise POLAViolationError("Source code must be a non-empty string")
    if "\x00" in source_code:
        raise POLAViolationError("Source code must not contain NUL bytes")
    if len(source_code.encode("utf-8")) > lim.max_source_bytes:
        raise POLAViolationError(f"Source exceeds {lim.max_source_bytes}-byte cap")
    if len(source_code.splitlines()) > lim.max_source_lines:
        raise POLAViolationError(f"Source exceeds {lim.max_source_lines}-line cap")
    if _max_paren_nesting(source_code) > lim.max_paren_nesting:
        raise POLAViolationError(f"Bracket nesting exceeds {lim.max_paren_nesting}-level cap")

    try:
        tree = ast.parse(source_code, filename="<untrusted>", mode="exec")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise POLAViolationError(f"Source failed to parse: {type(exc).__name__}: {exc}") from exc

    consumed_genexps: set[int] = set()
    for cand in ast.walk(tree):
        if (
            isinstance(cand, ast.Call)
            and isinstance(cand.func, ast.Name)
            and cand.func.id in _IMMEDIATE_GENEXP_CONSUMERS
            and len(cand.args) == 1
            and not cand.keywords
            and isinstance(cand.args[0], ast.GeneratorExp)
        ):
            consumed_genexps.add(id(cand.args[0]))

    node_count = 0
    max_depth = 0
    complexity = 1
    fn_defs = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        node_count += 1
        max_depth = max(max_depth, depth)
        if node_count > lim.max_ast_nodes:
            raise POLAViolationError(f"AST exceeds {lim.max_ast_nodes}-node cap")
        if max_depth > lim.max_ast_depth:
            raise POLAViolationError(f"AST depth exceeds {lim.max_ast_depth}-level cap")
        if isinstance(node, ast.GeneratorExp):
            if id(node) not in consumed_genexps:
                raise POLAViolationError("Disallowed syntax: GeneratorExp")
        elif not isinstance(node, _ALLOWED_NODES):
            raise POLAViolationError(f"Disallowed syntax: {type(node).__name__}")
        if isinstance(node, (ast.If, ast.For, ast.IfExp)):
            complexity += 1
        elif isinstance(node, ast.comprehension):
            complexity += 1 + len(node.ifs)
        elif isinstance(node, ast.BoolOp):
            complexity += max(0, len(node.values) - 1)
        if complexity > lim.max_cyclomatic_complexity:
            raise POLAViolationError(
                f"McCabe complexity exceeds cap {lim.max_cyclomatic_complexity}"
            )

        if isinstance(node, ast.FunctionDef):
            fn_defs += 1
            if fn_defs > lim.max_function_defs:
                raise POLAViolationError(f"More than {lim.max_function_defs} function definitions")
            if node.decorator_list:
                raise POLAViolationError("Decorators are not allowed")
            if node.returns is not None:
                raise POLAViolationError("Return annotations are not allowed")
            if node.name.startswith("_") or node.name in DENIED_NAMES:
                raise POLAViolationError(f"Forbidden function name: {node.name!r}")
            for default in [*node.args.defaults, *node.args.kw_defaults]:
                if default is not None and not _is_literal_constant(default):
                    raise POLAViolationError("Parameter defaults must be literal constants")
        elif isinstance(node, ast.arg):
            if node.arg.startswith("_") or node.arg in DENIED_NAMES:
                raise POLAViolationError(f"Forbidden parameter name: {node.arg!r}")
            if node.annotation is not None:
                raise POLAViolationError("Parameter annotations are not allowed")
        elif isinstance(node, ast.Name):
            # A bare ``_`` used purely as a write-only throwaway target (e.g. tuple
            # unpacking ``a, _, b = obs`` or ``for _ in range(3)``) cannot reach any
            # object graph, so it is allowed. Reading ``_`` and every other
            # leading-underscore name (``_x``, ``__class__`` ...) stays forbidden.
            throwaway_store = node.id == "_" and isinstance(node.ctx, ast.Store)
            if node.id.startswith("_") and not throwaway_store:
                raise POLAViolationError(f"Underscore identifier is not allowed: {node.id!r}")
            if node.id in DENIED_NAMES:
                raise POLAViolationError(f"Reflection or I/O builtin is not allowed: {node.id!r}")
        elif isinstance(node, ast.keyword):
            if node.arg is None:
                raise POLAViolationError("Keyword unpacking (**kwargs) is not allowed")
            if node.arg.startswith("_"):
                raise POLAViolationError(f"Underscore keyword is not allowed: {node.arg!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in SAFE_CONTAINER_ATTRS:
                raise POLAViolationError(f"Attribute access is not allowed: .{node.attr}")
        elif isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, (bytes, complex)) or val is Ellipsis:
                raise POLAViolationError(f"Constant type is not allowed: {type(val).__name__}")
            if isinstance(val, str) and len(val) > _MAX_STRING_CONSTANT:
                raise POLAViolationError("String constant exceeds length cap")
            if (
                isinstance(val, int)
                and not isinstance(val, bool)
                and abs(val) > _MAX_INT_CONSTANT
            ):
                raise POLAViolationError("Integer constant exceeds magnitude cap")
        elif isinstance(node, ast.Expr) and not (
            isinstance(node.value, ast.Constant)
            or (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr in SAFE_CONTAINER_ATTRS
            )
        ):
            raise POLAViolationError("Bare expression statements are not allowed")
        elif isinstance(node, ast.BinOp):
            _check_exponent(node.op, node.right, lim.max_static_exponent)
        elif isinstance(node, ast.AugAssign):
            _check_exponent(node.op, node.value, lim.max_static_exponent)

        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))

    entrypoints: list[ast.FunctionDef] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name == fn_name:
                entrypoints.append(stmt)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        elif isinstance(stmt, ast.Assign):
            if not _is_literal_constant(stmt.value):
                raise POLAViolationError("Module-level assignments must bind literal constants")
            for target in stmt.targets:
                if not isinstance(target, ast.Name):
                    raise POLAViolationError("Module-level assignment targets must be names")
                if target.id == fn_name:
                    raise POLAViolationError(f"Module-level rebinding of {fn_name!r}")
        else:
            raise POLAViolationError(f"Top-level statement is not allowed: {type(stmt).__name__}")

    if not entrypoints:
        raise POLAViolationError(f"Entrypoint function {fn_name!r} is not defined")
    if len(entrypoints) > 1:
        raise POLAViolationError(f"Entrypoint function {fn_name!r} is defined more than once")
    args = entrypoints[0].args
    if (
        args.posonlyargs
        or args.vararg is not None
        or args.kwonlyargs
        or args.kwarg is not None
        or args.defaults
        or len(args.args) != expected_arity
    ):
        raise POLAViolationError(
            f"Entrypoint {fn_name!r} must take exactly {expected_arity} positional "
            "parameter(s) without defaults, varargs, or keyword-only parameters"
        )
    return _StaticMetrics(node_count, complexity, max_depth, fn_defs), _LAYER_PASSED


def _coerce_observations(observations: Sequence[Sequence[float]], cap: int) -> list[list[float]]:
    raw: object = observations
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise SandboxExecutionError("observations must be a sequence of numeric sequences")
    if len(observations) > cap:
        raise SandboxExecutionError(f"Too many observations: {len(observations)} > {cap}")
    out: list[list[float]] = []
    for idx, obs in enumerate(observations):
        if isinstance(obs, (str, bytes, bytearray)) or not isinstance(obs, Sequence) or not obs:
            raise SandboxExecutionError(f"observations[{idx}] must be a non-empty sequence")
        row: list[float] = []
        for val in obs:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise SandboxExecutionError(f"observations[{idx}] contains a non-real value")
            fval = float(val)
            if not math.isfinite(fval):
                raise SandboxExecutionError(f"observations[{idx}] contains a non-finite value")
            row.append(fval)
        out.append(row)
    return out


def _parse_worker_line(raw: bytes) -> dict[str, Any]:
    def _reject(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant {token!r}")

    try:
        payload = json.loads(raw.decode("utf-8"), parse_constant=_reject)
    except (UnicodeDecodeError, ValueError) as exc:
        raise SandboxExecutionError(f"Worker returned malformed JSON: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("ok"), bool):
        raise SandboxExecutionError("Worker returned an invalid response envelope")
    return payload


def _validate_rows(rows: Any, count: int) -> tuple[tuple[float, ...], ...]:
    if not isinstance(rows, list) or len(rows) != count:
        raise SandboxExecutionError("Worker returned the wrong number of output rows")
    result: list[tuple[float, ...]] = []
    for row in rows:
        result.append(_validate_vector(row))
    return tuple(result)


def _validate_vector(row: Any) -> tuple[float, ...]:
    if not isinstance(row, list) or not row:
        raise SandboxExecutionError("Worker returned an invalid output row")
    vec: list[float] = []
    for val in row:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise SandboxExecutionError("Worker returned a non-numeric output")
        fval = float(val)
        if not math.isfinite(fval):
            raise SandboxExecutionError("Worker returned a non-finite output")
        vec.append(fval)
    return tuple(vec)


class _WorkerProcess:
    """Owns one isolated worker subprocess and its private temporary directory."""

    def __init__(self, limits: SandboxLimits) -> None:
        self._limits = limits
        self._tmpdir = tempfile.mkdtemp(prefix="loopback_hl_sbx_")
        try:
            self.proc: subprocess.Popen[bytes] = subprocess.Popen(
                [sys.executable, "-I", "-S", "-B", str(_WORKER_PATH)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self._tmpdir,
                env=dict(_WORKER_ENV),
                start_new_session=True,
                close_fds=True,
            )
        except OSError as exc:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            raise SandboxExecutionError(f"Failed to start sandbox worker: {exc}") from exc
        self._buffer = b""

    def kill(self) -> None:
        if self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.proc.pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError):
                self.proc.kill()

    def close(self) -> None:
        self.kill()
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=5.0)
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def send(self, payload: Mapping[str, Any]) -> None:
        line = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
        stdin = self.proc.stdin
        if stdin is None:
            raise SandboxExecutionError("Worker stdin is not available")
        try:
            stdin.write(line)
            stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise SandboxExecutionError(f"Worker terminated unexpectedly: {exc}") from exc

    def readline(self, timeout_s: float) -> dict[str, Any]:
        stdout = self.proc.stdout
        if stdout is None:
            raise SandboxExecutionError("Worker stdout is not available")
        deadline = time.monotonic() + timeout_s
        fd = stdout.fileno()
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            while b"\n" not in self._buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    self.kill()
                    raise SandboxExecutionError(
                        f"Sandbox wall-clock timeout after {timeout_s:.3f}s (killpg)"
                    )
                if not sel.select(timeout=remaining):
                    continue
                chunk = os.read(fd, 65536)
                if not chunk:
                    self.kill()
                    raise SandboxExecutionError(self._termination_message())
                self._buffer += chunk
                if len(self._buffer) > self._limits.max_output_bytes:
                    self.kill()
                    raise SandboxExecutionError("Worker output exceeded the byte cap")
        line, _, rest = self._buffer.partition(b"\n")
        self._buffer = rest
        return _parse_worker_line(line)

    def _termination_message(self) -> str:
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=2.0)
        code = self.proc.returncode
        if code is not None and code < 0:
            try:
                sig_name = signal.Signals(-code).name
            except ValueError:
                sig_name = str(-code)
            return f"Sandbox worker was terminated by signal {sig_name} (resource limit)"
        return f"Sandbox worker exited without a response (exit code {code})"


def _raise_worker_error(payload: Mapping[str, Any]) -> None:
    err_type = str(payload.get("error_type", "Error"))[:80]
    err_msg = str(payload.get("error", ""))[:300]
    raise SandboxExecutionError(f"Sandboxed code failed: {err_type}: {err_msg}")


class SandboxSession:
    """Persistent sandboxed policy evaluator for sequential episode rollouts.

    Instances are callables ``obs -> tuple[float, ...]`` that forward each
    observation to a single isolated worker over line-delimited JSON. Use as
    a context manager so the worker is always terminated.
    """

    def __init__(
        self,
        limits: SandboxLimits,
        anchor: AnchorPolicy,
        weighted_deltas: Sequence[tuple[str, str, float]],
        output_dim: int | None = None,
    ) -> None:
        self._limits = limits
        self._request = _build_request("serve", limits, anchor, weighted_deltas, output_dim)
        self._worker: _WorkerProcess | None = None
        self.calls = 0
        self.layers: dict[str, bool] = {}

    def __enter__(self) -> SandboxSession:
        self._worker = _WorkerProcess(self._limits)
        try:
            self._worker.send(self._request)
            ready = self._worker.readline(self._limits.wall_timeout_s)
            if not ready.get("ok"):
                _raise_worker_error(ready)
            layers = ready.get("layers", {})
            self.layers = dict(layers) if isinstance(layers, dict) else {}
        except BaseException:
            self._worker.close()
            self._worker = None
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def __call__(self, obs: Sequence[float]) -> tuple[float, ...]:
        if self._worker is None:
            raise SandboxExecutionError("SandboxSession is not open")
        row = _coerce_observations([obs], 1)[0]
        self._worker.send({"obs": row})
        reply = self._worker.readline(self._limits.wall_timeout_s)
        if not reply.get("ok"):
            _raise_worker_error(reply)
        self.calls += 1
        return _validate_vector(reply.get("out"))


def _build_request(
    mode: str,
    limits: SandboxLimits,
    anchor: AnchorPolicy | None,
    weighted_deltas: Sequence[tuple[str, str, float]],
    output_dim: int | None,
    observations: list[list[float]] | None = None,
) -> dict[str, Any]:
    deltas: list[dict[str, Any]] = []
    for idx, item in enumerate(weighted_deltas):
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise SandboxExecutionError(
                f"weighted_deltas[{idx}] must be a (source_code, fn_name, weight) triple"
            )
        src, fn_name, weight = item
        if not isinstance(src, str) or not isinstance(fn_name, str):
            raise SandboxExecutionError(f"weighted_deltas[{idx}] has invalid source or name")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise SandboxExecutionError(f"weighted_deltas[{idx}] weight must be a real number")
        if not math.isfinite(float(weight)):
            raise SandboxExecutionError(f"weighted_deltas[{idx}] weight must be finite")
        deltas.append({"source": src, "fn_name": fn_name, "weight": float(weight)})
    request: dict[str, Any] = {
        "mode": mode,
        "limits": limits.worker_limits(),
        "deltas": deltas,
        "output_dim": output_dim,
    }
    if anchor is not None:
        request["anchor"] = {"source": anchor.source_code, "fn_name": anchor.fn_name}
    if observations is not None:
        request["observations"] = observations
    return request


class POLAGate:
    """Principle-of-least-authority gate: static analysis plus an isolated worker."""

    def __init__(self, limits: SandboxLimits | None = None) -> None:
        if limits is not None and not isinstance(limits, SandboxLimits):
            raise TypeError(f"limits must be SandboxLimits, got {type(limits).__name__}")
        self._limits = limits if limits is not None else SandboxLimits()

    @property
    def limits(self) -> SandboxLimits:
        """Return the immutable sandbox limits."""
        return self._limits

    # -- Layers L1 + L2 -----------------------------------------------------

    def validate_static(
        self,
        source_code: str,
        fn_name: str = "delta",
        expected_arity: int = 1,
    ) -> GateResult:
        """Apply static layers L1 (caps) and L2 (AST allowlist) without executing code."""
        sha = hashlib.sha256(source_code.encode("utf-8")).hexdigest() if isinstance(
            source_code, str
        ) else ""
        try:
            metrics, _ = analyze_source(source_code, fn_name, expected_arity, self._limits)
        except POLAViolationError as exc:
            msg = str(exc)
            layer = _LAYER_STATIC_CAPS if "cap" in msg or "exceeds" in msg else _LAYER_AST_ALLOWLIST
            return GateResult(passed=False, rejection_reason=msg, layer=layer, sha256=sha)
        return GateResult(
            passed=True,
            layer=_LAYER_PASSED,
            ast_nodes=metrics.ast_nodes,
            cyclomatic_complexity=metrics.cyclomatic_complexity,
            max_depth=metrics.max_depth,
            function_defs=metrics.function_defs,
            sha256=sha,
        )

    # -- Layers L3..L5 ------------------------------------------------------

    def _run_batch(
        self,
        anchor: AnchorPolicy | None,
        weighted_deltas: Sequence[tuple[str, str, float]],
        observations: Sequence[Sequence[float]],
        output_dim: int | None,
    ) -> tuple[tuple[float, ...], ...]:
        rows = _coerce_observations(observations, self._limits.max_probe_observations)
        request = _build_request("batch", self._limits, anchor, weighted_deltas, output_dim, rows)
        worker = _WorkerProcess(self._limits)
        try:
            worker.send(request)
            reply = worker.readline(self._limits.wall_timeout_s)
        finally:
            worker.close()
        if not reply.get("ok"):
            _raise_worker_error(reply)
        return _validate_rows(reply.get("outputs"), len(rows))

    def evaluate_batch_sandboxed(
        self,
        anchor: AnchorPolicy,
        weighted_deltas: Sequence[tuple[str, str, float]],
        observations: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, ...], ...]:
        """Evaluate ``h_0(x) + sum_i c_i * delta_i(x)`` for each observation in the sandbox.

        Every program (anchor and deltas) is statically validated first, then
        executed inside a fresh isolated worker process.
        """
        if not isinstance(anchor, AnchorPolicy):
            raise TypeError(f"anchor must be an AnchorPolicy, got {type(anchor).__name__}")
        analyze_source(anchor.source_code, anchor.fn_name, 1, self._limits)
        for idx, item in enumerate(weighted_deltas):
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise SandboxExecutionError(
                    f"weighted_deltas[{idx}] must be a (source_code, fn_name, weight) triple"
                )
            analyze_source(str(item[0]), str(item[1]), 1, self._limits)
        if len(observations) == 0:
            return ()
        return self._run_batch(anchor, weighted_deltas, observations, anchor.contract.action_dim)

    def open_session(
        self,
        anchor: AnchorPolicy,
        weighted_deltas: Sequence[tuple[str, str, float]],
    ) -> SandboxSession:
        """Return a persistent sandboxed policy callable (use as a context manager)."""
        analyze_source(anchor.source_code, anchor.fn_name, 1, self._limits)
        for item in weighted_deltas:
            analyze_source(str(item[0]), str(item[1]), 1, self._limits)
        return SandboxSession(self._limits, anchor, weighted_deltas, anchor.contract.action_dim)

    # -- Full pipeline: L1..L6 ----------------------------------------------

    def validate_and_probe(
        self,
        proposal: DeltaProposalLike | DeltaProposal,
        contract: TaskContract,
        probe_observations: Sequence[Sequence[float]],
    ) -> GateResult:
        """Run static validation, then a dual-run determinism and finiteness probe."""
        source = getattr(proposal, "source_code", None)
        fn_name = getattr(proposal, "fn_name", "delta")
        if not isinstance(source, str) or not isinstance(fn_name, str):
            return GateResult(
                passed=False,
                rejection_reason="Proposal must expose string source_code and fn_name",
                layer=_LAYER_AST_ALLOWLIST,
            )
        if not isinstance(contract, TaskContract):
            raise TypeError(f"contract must be a TaskContract, got {type(contract).__name__}")
        static = self.validate_static(source, fn_name, 1)
        if not static.passed:
            return static
        probes = [contract.validate_observation(obs) for obs in probe_observations]
        if not probes:
            return GateResult(
                passed=False,
                rejection_reason="At least one probe observation is required",
                layer=_LAYER_RUNTIME,
                ast_nodes=static.ast_nodes,
                cyclomatic_complexity=static.cyclomatic_complexity,
                sha256=static.sha256,
            )
        runs: list[tuple[tuple[float, ...], ...]] = []
        for _attempt in range(2):
            try:
                runs.append(
                    self._run_batch(None, [(source, fn_name, 1.0)], probes, contract.action_dim)
                )
            except SandboxExecutionError as exc:
                return GateResult(
                    passed=False,
                    rejection_reason=str(exc),
                    layer=_LAYER_RUNTIME,
                    ast_nodes=static.ast_nodes,
                    cyclomatic_complexity=static.cyclomatic_complexity,
                    max_depth=static.max_depth,
                    function_defs=static.function_defs,
                    sha256=static.sha256,
                )
        if runs[0] != runs[1]:
            return GateResult(
                passed=False,
                rejection_reason="Nondeterministic outputs across two isolated worker runs",
                layer=_LAYER_DETERMINISM,
                ast_nodes=static.ast_nodes,
                cyclomatic_complexity=static.cyclomatic_complexity,
                max_depth=static.max_depth,
                function_defs=static.function_defs,
                sha256=static.sha256,
                deterministic=False,
            )
        return GateResult(
            passed=True,
            layer=_LAYER_PASSED,
            ast_nodes=static.ast_nodes,
            cyclomatic_complexity=static.cyclomatic_complexity,
            max_depth=static.max_depth,
            function_defs=static.function_defs,
            sha256=static.sha256,
            deterministic=True,
            probe_outputs=runs[0],
        )

    # -- Introspection ------------------------------------------------------

    def sandbox_selftest(self) -> dict[str, Any]:
        """Start a worker in self-test mode and report active OS-level layers."""
        request = {"mode": "selftest", "limits": self._limits.worker_limits()}
        worker = _WorkerProcess(self._limits)
        try:
            worker.send(request)
            reply = worker.readline(self._limits.wall_timeout_s)
        finally:
            worker.close()
        if not reply.get("ok"):
            _raise_worker_error(reply)
        layers = reply.get("layers", {})
        probes = reply.get("probes", {})
        return {
            "layers": dict(layers) if isinstance(layers, dict) else {},
            "probes": dict(probes) if isinstance(probes, dict) else {},
        }


@contextlib.contextmanager
def sandboxed_policy(
    gate: POLAGate,
    anchor: AnchorPolicy,
    weighted_deltas: Sequence[tuple[str, str, float]],
) -> Iterator[SandboxSession]:
    """Context manager yielding a sandboxed policy callable."""
    with gate.open_session(anchor, weighted_deltas) as session:
        yield session
