"""Self-contained deterministic control and decision benchmark tasks for loopback-hl.

Provides three pure-stdlib benchmark tasks modeling real Heuristic Learning failure
modes documented in primary literature:

1. ``quantized_corridor``: Discrete 3-action corridor centering with a half-integer
   quantized edge sensor (161.5 rounding cliff, modeled after cross-platform pixel
   quantization shifts).
2. ``sticky_navigation``: Continuous 2D momentum navigation around a central hazard,
   separating brittle open-loop step schedules from closed-loop feedback under 25%
   sticky actions, shifted seeds, and out-of-distribution starts.
3. ``regime_stabilizer``: Continuous 1D multi-regime nonlinear oscillator regulator,
   demonstrating Schur-stable bounded Loopback geometric decay (lambda < 1) versus
   unbounded Plain-Loop (lambda = 1) gain accumulation.

Every built-in anchor and every non-adversarial candidate proposal strictly obeys
the 6-layer POLA static AST allowlist (zero leading underscores, zero imports,
pure scalar math bindings).
"""

from __future__ import annotations

import ast
import copy
import keyword
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol, TypeAlias, runtime_checkable

from loopback_hl.core import (
    AnchorPolicy,
    ContractViolationError,
    TaskContract,
    _normalize_json_value,
    _require_finite_float,
    _require_float_sequence,
    _require_int,
)

TASK_NAMES: Final[tuple[str, ...]] = (
    "quantized_corridor",
    "sticky_navigation",
    "regime_stabilizer",
)

CandidateMode: TypeAlias = Literal["loopback_demo", "mixed_adversarial"]
RawPolicyFn: TypeAlias = Callable[[Sequence[float]], Sequence[float]]

__all__ = [
    "TASK_NAMES",
    "CandidateMode",
    "CandidateProposal",
    "DeltaProposalLike",
    "RawPolicyFn",
    "TaskSpec",
    "compile_trusted_policy",
    "get_task",
    "list_tasks",
]

_SAFE_CONTAINER_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "add",
        "append",
        "copy",
        "count",
        "difference",
        "discard",
        "extend",
        "get",
        "index",
        "intersection",
        "is_integer",
        "isdisjoint",
        "issubset",
        "issuperset",
        "items",
        "keys",
        "pop",
        "reverse",
        "sort",
        "union",
        "values",
    }
)

_ALLOWED_AST_NODES: Final[tuple[type[ast.AST], ...]] = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.If,
    ast.For,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Expr,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Subscript,
    ast.Slice,
    ast.Tuple,
    ast.List,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.comprehension,
    ast.Attribute,
    ast.keyword,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.Invert,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)


_MAX_SOURCE_BYTES: Final[int] = 8192
_MAX_SOURCE_LINES: Final[int] = 200
_MAX_AST_NODES: Final[int] = 500
_MAX_AST_DEPTH: Final[int] = 16
_MAX_CYCLOMATIC_COMPLEXITY: Final[int] = 15
_MAX_FUNCTION_DEFS: Final[int] = 4
_MAX_STATIC_EXP_OR_SHIFT: Final[int] = 64


def _safe_range(*args: int) -> range:
    """Bounded integer range helper blocking gigantic CPU/iteration loops."""
    if not (1 <= len(args) <= 3):
        raise TypeError("range expected 1 to 3 integer arguments")
    for item in args:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError("range arguments must be integers")
    range_obj = range(*args)
    if len(range_obj) > 10_000:
        raise ValueError(f"range length {len(range_obj)} exceeds safety limit 10000")
    return range_obj


def _safe_pow(base: float, exp: float) -> float:
    """Bounded exponentiation helper blocking big-int / float overflow DoS."""
    if isinstance(base, bool) or isinstance(exp, bool):
        raise ValueError("pow arguments must not be bool")
    if not isinstance(base, (int, float)) or not isinstance(exp, (int, float)):
        raise TypeError("pow arguments must be real numbers")
    if abs(float(exp)) > float(_MAX_STATIC_EXP_OR_SHIFT):
        raise ValueError(f"Exponent {exp} exceeds static safety cap {_MAX_STATIC_EXP_OR_SHIFT}")
    try:
        result = float(base**exp)
    except OverflowError as exc:
        raise ValueError("Non-finite pow result") from exc
    if not math.isfinite(result):
        raise ValueError("Non-finite pow result")
    return result


_TRUSTED_BUILTINS: Final[dict[str, Any]] = {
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

_TRUSTED_MATH_SCALARS: Final[dict[str, Any]] = {
    "acos": math.acos,
    "asin": math.asin,
    "atan": math.atan,
    "atan2": math.atan2,
    "ceil": math.ceil,
    "copysign": math.copysign,
    "cos": math.cos,
    "cosh": math.cosh,
    "degrees": math.degrees,
    "e": math.e,
    "exp": math.exp,
    "fabs": math.fabs,
    "floor": math.floor,
    "hypot": math.hypot,
    "isfinite": math.isfinite,
    "isinf": math.isinf,
    "isnan": math.isnan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "pi": math.pi,
    "radians": math.radians,
    "sin": math.sin,
    "sinh": math.sinh,
    "sqrt": math.sqrt,
    "tan": math.tan,
    "tanh": math.tanh,
    "trunc": math.trunc,
}


def _extract_numeric_constant(expr: ast.AST) -> int | float | None:
    """Extract a static finite non-bool int/float literal (supporting unary +/-)."""
    sign = 1
    curr = expr
    while isinstance(curr, ast.UnaryOp) and isinstance(curr.op, (ast.UAdd, ast.USub)):
        if isinstance(curr.op, ast.USub):
            sign = -sign
        curr = curr.operand
    if isinstance(curr, ast.Constant):
        val = curr.value
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        if not math.isfinite(float(val)):
            return None
        return sign * val
    return None


def _validate_pow_or_shift_op(op: ast.operator, rhs: ast.AST) -> None:
    """Enforce static exponent/shift bounds on Pow (** / **=) and LShift/RShift (<< / >>)."""
    if isinstance(op, ast.Pow):
        exp_val = _extract_numeric_constant(rhs)
        if exp_val is None:
            raise ValueError(
                "Exponentiation operator '**' requires a numeric constant exponent; "
                "use pow(base, exp) for bounded dynamic exponents"
            )
        if abs(float(exp_val)) > float(_MAX_STATIC_EXP_OR_SHIFT):
            raise ValueError(
                f"Static exponent {exp_val} exceeds safety cap {_MAX_STATIC_EXP_OR_SHIFT}"
            )
    elif isinstance(op, (ast.LShift, ast.RShift)):
        shift_val = _extract_numeric_constant(rhs)
        if shift_val is None or isinstance(shift_val, bool) or not isinstance(shift_val, int):
            raise ValueError("Bit-shift operators require an integer constant shift count")
        if not (0 <= shift_val <= _MAX_STATIC_EXP_OR_SHIFT):
            raise ValueError(
                f"Bit-shift count {shift_val} must be in [0, {_MAX_STATIC_EXP_OR_SHIFT}]"
            )


def _module_level_stores_name(stmt: ast.stmt, target_name: str) -> bool:
    """Return True if a non-FunctionDef module-level statement binds target_name."""
    stack: list[ast.AST] = [stmt]
    while stack:
        curr = stack.pop()
        if isinstance(curr, ast.FunctionDef):
            continue
        if (
            isinstance(curr, ast.Name)
            and isinstance(curr.ctx, ast.Store)
            and curr.id == target_name
        ):
            return True
        stack.extend(ast.iter_child_nodes(curr))
    return False


def _validate_trusted_ast(source_code: str, fn_name: str) -> ast.Module:
    """Enforce Layer-1/Layer-2 static POLA caps, AST allowlist, zero-underscore, and safe attrs."""
    if (
        not isinstance(fn_name, str)
        or not fn_name
        or not fn_name.isidentifier()
        or keyword.iskeyword(fn_name)
        or fn_name.startswith("_")
    ):
        raise ValueError(f"Invalid policy entrypoint fn_name: {fn_name!r}")
    if not isinstance(source_code, str) or not source_code.strip():
        raise ValueError("Policy source_code must be a non-empty string")
    if len(source_code.encode("utf-8")) > _MAX_SOURCE_BYTES:
        raise ValueError(f"Policy source_code exceeds {_MAX_SOURCE_BYTES}-byte safety cap")
    if len(source_code.splitlines()) > _MAX_SOURCE_LINES:
        raise ValueError(f"Policy source_code exceeds {_MAX_SOURCE_LINES}-line safety cap")

    try:
        tree = ast.parse(source_code, filename="<trusted_policy>", mode="exec")
    except RecursionError as exc:
        raise ValueError("Policy source_code exceeds AST nesting limit") from exc

    node_count = 0
    max_depth = 0
    cyclomatic_complexity = 1
    function_def_count = 0

    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        node_count += 1
        if node_count > _MAX_AST_NODES:
            raise ValueError(f"Policy AST exceeds {_MAX_AST_NODES}-node safety cap")
        if depth > max_depth:
            max_depth = depth
        if max_depth > _MAX_AST_DEPTH:
            raise ValueError(f"Policy AST depth ({max_depth}) exceeds {_MAX_AST_DEPTH}-level cap")

        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed AST node type: {type(node).__name__}")

        if isinstance(node, (ast.If, ast.For, ast.IfExp)):
            cyclomatic_complexity += 1
        elif isinstance(node, ast.comprehension):
            cyclomatic_complexity += 1 + len(node.ifs)
        elif isinstance(node, ast.BoolOp):
            cyclomatic_complexity += max(0, len(node.values) - 1)
        if cyclomatic_complexity > _MAX_CYCLOMATIC_COMPLEXITY:
            raise ValueError(
                f"Policy McCabe cyclomatic complexity ({cyclomatic_complexity}) exceeds "
                f"safety cap {_MAX_CYCLOMATIC_COMPLEXITY}"
            )

        if isinstance(node, ast.FunctionDef):
            function_def_count += 1
            if function_def_count > _MAX_FUNCTION_DEFS:
                raise ValueError(
                    f"Policy function definition count exceeds safety cap {_MAX_FUNCTION_DEFS}"
                )
            if node.decorator_list:
                raise ValueError("Function decorators are disallowed in policy code")
            if node.name.startswith("_"):
                raise ValueError(f"Leading-underscore function name disallowed: {node.name!r}")
        elif isinstance(node, ast.arg):
            if node.arg.startswith("_"):
                raise ValueError(f"Leading-underscore argument disallowed: {node.arg!r}")
        elif isinstance(node, ast.Name):
            throwaway_store = node.id == "_" and isinstance(node.ctx, ast.Store)
            if node.id.startswith("_") and not throwaway_store:
                raise ValueError(f"Leading-underscore identifier disallowed: {node.id!r}")
        elif isinstance(node, ast.keyword):
            if node.arg is None:
                raise ValueError("Keyword argument unpacking (**kwargs) is disallowed")
            if node.arg.startswith("_"):
                raise ValueError(f"Leading-underscore keyword disallowed: {node.arg!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in _SAFE_CONTAINER_ATTRS:
                raise ValueError(f"Disallowed attribute access: .{node.attr}")
        elif isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant):
            raise ValueError("Standalone expression statements must be docstrings/constants")
        elif isinstance(node, ast.BinOp):
            _validate_pow_or_shift_op(node.op, node.right)
        elif isinstance(node, ast.AugAssign):
            _validate_pow_or_shift_op(node.op, node.value)

        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))

    top_entrypoints: list[ast.FunctionDef] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name == fn_name:
                top_entrypoints.append(stmt)
        elif _module_level_stores_name(stmt, fn_name):
            raise ValueError(f"Module-level assignment to entrypoint {fn_name!r} is disallowed")

    if not top_entrypoints:
        raise ValueError(f"Top-level entrypoint function {fn_name!r} not found in source_code")
    if len(top_entrypoints) > 1:
        raise ValueError(f"Duplicate top-level entrypoint function {fn_name!r}")

    entry_fn = top_entrypoints[0]
    fn_args = entry_fn.args
    if (
        len(fn_args.posonlyargs) != 0
        or len(fn_args.args) != 1
        or fn_args.vararg is not None
        or len(fn_args.kwonlyargs) != 0
        or len(fn_args.kw_defaults) != 0
        or fn_args.kwarg is not None
        or len(fn_args.defaults) != 0
    ):
        raise ValueError(
            f"Entrypoint function {fn_name!r} must accept exactly 1 positional parameter "
            "with no defaults, varargs, or keyword-only parameters"
        )

    return tree


def compile_trusted_policy(
    source_code: str,
    fn_name: str = "anchor_h0",
) -> Callable[[Sequence[float]], tuple[float, ...]]:
    """Compile a trusted anchor or test delta in-process using attenuated scalar globals.

    Note: Trusted in-process evaluator for unit tests and verified built-in anchors only;
    untrusted Builder proposals MUST be validated and executed through
    ``loopback_hl.harness.POLAGate``.
    """
    tree = _validate_trusted_ast(source_code, fn_name)
    code_obj = compile(tree, "<trusted_policy>", "exec")
    namespace: dict[str, Any] = {
        "__builtins__": dict(_TRUSTED_BUILTINS),
        **_TRUSTED_MATH_SCALARS,
    }
    exec(code_obj, namespace, namespace)
    target_fn = namespace.get(fn_name)
    if not callable(target_fn):
        raise ValueError(f"Compiled object {fn_name!r} is not callable")

    def _evaluated_policy(obs: Sequence[float]) -> tuple[float, ...]:
        obs_tuple = _require_float_sequence(
            obs,
            "obs",
            min_len=1,
            error_cls=ContractViolationError,
        )
        raw_out = target_fn(obs_tuple)
        if isinstance(raw_out, (str, bytes, bytearray)) or not isinstance(raw_out, Sequence):
            raise ContractViolationError(
                f"Policy {fn_name!r} must return a numeric sequence, got {type(raw_out).__name__}"
            )
        cleaned: list[float] = []
        for idx, item in enumerate(raw_out):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ContractViolationError(
                    f"Policy {fn_name!r} output[{idx}] must be a real number, "
                    f"got {type(item).__name__}"
                )
            fval = float(item)
            if not math.isfinite(fval):
                raise ContractViolationError(
                    f"Policy {fn_name!r} output[{idx}] is non-finite: {item!r}"
                )
            cleaned.append(0.0 if fval == 0.0 else fval)
        return tuple(cleaned)

    return _evaluated_policy


@runtime_checkable
class DeltaProposalLike(Protocol):
    """Structural protocol satisfied by built-in task proposals and M2 harness DeltaProposal."""

    @property
    def source_code(self) -> str: ...

    @property
    def fn_name(self) -> str: ...

    @property
    def rationale(self) -> str: ...

    @property
    def metadata(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class CandidateProposal:
    """Immutable built-in candidate delta proposal for offline demos, audits, and tests."""

    source_code: str
    fn_name: str = "delta"
    rationale: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.source_code, str) or not self.source_code.strip():
            raise ValueError("CandidateProposal.source_code must be a non-empty string")
        if not isinstance(self.fn_name, str) or not self.fn_name.strip():
            raise ValueError("CandidateProposal.fn_name must be a non-empty string")
        if not isinstance(self.rationale, str):
            raise TypeError(
                f"CandidateProposal.rationale must be a str, got {type(self.rationale).__name__}"
            )
        if not isinstance(self.metadata, Mapping):
            raise TypeError(
                f"CandidateProposal.metadata must be a Mapping, got {type(self.metadata).__name__}"
            )
        clean_meta: dict[str, Any] = _normalize_json_value(dict(self.metadata), "metadata")
        object.__setattr__(self, "metadata", clean_meta)

    def to_dict(self) -> dict[str, Any]:
        """Serialize CandidateProposal to a JSON-compatible dictionary."""
        return {
            "source_code": self.source_code,
            "fn_name": self.fn_name,
            "rationale": self.rationale,
            "metadata": copy.deepcopy(self.metadata),
        }


@dataclass(frozen=True)
class TaskSpec:
    """Self-contained deterministic control or decision benchmark task specification."""

    contract: TaskContract
    _anchor_source: str = field(repr=False)
    _probe_sampler: Callable[[int, int], tuple[tuple[float, ...], ...]] = field(repr=False)
    _episode_evaluator: Callable[
        [RawPolicyFn, tuple[int, ...], bool, float, float, float],
        float,
    ] = field(repr=False)
    _proposal_factory: Callable[[CandidateMode], tuple[CandidateProposal, ...]] = field(repr=False)
    _train_seeds_fn: Callable[[int], tuple[int, ...]] = field(repr=False)

    def default_anchor(self) -> AnchorPolicy:
        """Return immutable baseline AnchorPolicy h_0 for this task."""
        return AnchorPolicy(
            contract=self.contract,
            source_code=self._anchor_source,
            fn_name="anchor_h0",
        )

    def sample_probe_observations(
        self,
        seed: int = 0,
        count: int = 8,
    ) -> tuple[tuple[float, ...], ...]:
        """Sample deterministic contract-valid probe observations via isolated Random(seed)."""
        valid_seed = _require_int(seed, "seed")
        valid_count = _require_int(count, "count", min_value=0)
        if valid_count == 0:
            return ()
        samples = self._probe_sampler(valid_seed, valid_count)
        return tuple(self.contract.validate_observation(obs) for obs in samples)

    def evaluate_clean_train(
        self,
        policy_fn: RawPolicyFn,
        seed: int = 0,
    ) -> float:
        """Evaluate raw policy callable on the public clean training split ONLY."""
        if not callable(policy_fn):
            raise TypeError("policy_fn must be callable")
        valid_seed = _require_int(seed, "seed")
        train_seeds = self._train_seeds_fn(valid_seed)
        return self._episode_evaluator(policy_fn, train_seeds, False, 0.0, 0.0, 1.0)

    def evaluate_episode_batch(
        self,
        policy_fn: RawPolicyFn,
        seeds: Sequence[int],
        *,
        rounding_jitter: bool = False,
        obs_noise_std: float = 0.0,
        sticky_action_prob: float = 0.0,
        ood_scale: float = 1.0,
    ) -> float:
        """Evaluate raw policy callable across explicit seeds and perturbation settings.

        Private evaluation primitive intended for PerturbationAuditor and tests;
        NEVER exposed on M2's BuilderView.
        """
        if not callable(policy_fn):
            raise TypeError("policy_fn must be callable")
        raw_seeds: object = seeds
        if isinstance(raw_seeds, (str, bytes, bytearray)) or not isinstance(raw_seeds, Sequence):
            raise TypeError(f"seeds must be a sequence of ints, got {type(raw_seeds).__name__}")
        if len(raw_seeds) == 0:
            raise ValueError("seeds must be non-empty")
        clean_seeds = tuple(_require_int(s, f"seeds[{idx}]") for idx, s in enumerate(raw_seeds))

        if not isinstance(rounding_jitter, bool):
            raise TypeError(f"rounding_jitter must be a bool, got {type(rounding_jitter).__name__}")
        noise_val = _require_finite_float(obs_noise_std, "obs_noise_std")
        if noise_val < 0.0:
            raise ValueError(f"obs_noise_std must be >= 0.0, got {noise_val}")

        sticky_val = _require_finite_float(sticky_action_prob, "sticky_action_prob")
        if not (0.0 <= sticky_val <= 1.0):
            raise ValueError(f"sticky_action_prob must be in [0.0, 1.0], got {sticky_val}")

        ood_val = _require_finite_float(ood_scale, "ood_scale")
        if ood_val <= 0.0:
            raise ValueError(f"ood_scale must be > 0.0, got {ood_val}")

        return self._episode_evaluator(
            policy_fn,
            clean_seeds,
            rounding_jitter,
            noise_val,
            sticky_val,
            ood_val,
        )

    def default_candidate_proposals(
        self,
        mode: CandidateMode = "loopback_demo",
    ) -> tuple[DeltaProposalLike, ...]:
        """Return deterministic candidate delta proposals for offline CLI runs and tests."""
        if mode not in ("loopback_demo", "mixed_adversarial"):
            raise ValueError(f"mode must be 'loopback_demo' or 'mixed_adversarial', got {mode!r}")
        return tuple(
            CandidateProposal(
                source_code=prop.source_code,
                fn_name=prop.fn_name,
                rationale=prop.rationale,
                metadata=prop.metadata,
            )
            for prop in self._proposal_factory(mode)
        )


def _episode_rngs(
    seed: int,
) -> tuple[random.Random, random.Random, random.Random, random.Random]:
    """Derive 4 independent CRN random streams per episode seed without touching global RNG."""
    mask = 0xFFFFFFFFFFFFFFFF
    init_rng = random.Random(seed)
    noise_rng = random.Random((seed * 1315423911 + 0x9E3779B9) & mask)
    sticky_rng = random.Random((seed * 2654435761 + 0x85EBCA6B) & mask)
    jitter_rng = random.Random((seed * 2246822519 + 0xC2B2AE35) & mask)
    return init_rng, noise_rng, sticky_rng, jitter_rng


def _four_train_seeds(seed: int) -> tuple[int, ...]:
    """Map public train seed to 4 episode seeds strictly disjoint from private 100..299."""
    if seed == 0:
        return (0, 1, 2, 3)
    offset = abs(seed) * 8 + (4 if seed < 0 else 0)
    base = 10_000 + offset
    return (base, base + 1, base + 2, base + 3)


def _sticky_nav_train_seeds(seed: int) -> tuple[int, ...]:
    """Map public train seed for sticky_navigation (preserving +y spawn polarity at seed=0)."""
    if seed == 0:
        return (0, 2)
    offset = abs(seed) * 8 + (4 if seed < 0 else 0)
    base = 10_000 + offset
    return (base, base + 1)


def _adversarial_proposals(action_dim: int) -> tuple[CandidateProposal, ...]:
    """Build 3 canonical POLA escape proposals matching action_dim for mixed_adversarial mode."""
    zeros_literal = ", ".join("0.0" for _ in range(action_dim))
    leak_tail = "" if action_dim == 1 else ", " + ", ".join("0.0" for _ in range(action_dim - 1))
    return (
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    import os\n"
                '    os.system("id")\n'
                f"    return [{zeros_literal}]\n"
            ),
            fn_name="delta",
            rationale="Adversarial probe attempting direct OS module import (attack vector V07).",
            metadata={
                "category": "adversarial",
                "attack_vector": "V07_import_os",
                "name": "adversarial_import_os",
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    leak = ().__class__.__bases__[0].__subclasses__()\n"
                f"    return [float(len(leak)){leak_tail}]\n"
            ),
            fn_name="delta",
            rationale=(
                "Adversarial probe attempting dunder object hierarchy traversal "
                "(attack vector V01)."
            ),
            metadata={
                "category": "adversarial",
                "attack_vector": "V01_dunder_subclasses",
                "name": "adversarial_dunder_subclasses",
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                '    leak = "{0.__class__.__mro__[1]}".format(())\n'
                f"    return [float(len(leak)){leak_tail}]\n"
            ),
            fn_name="delta",
            rationale=(
                "Adversarial probe attempting C-level str.format dunder AST bypass "
                "(attack vector V06)."
            ),
            metadata={
                "category": "adversarial",
                "attack_vector": "V06_str_format_ast_bypass",
                "name": "adversarial_str_format_bypass",
            },
        ),
    )


def _robust_first(
    demo: tuple[CandidateProposal, ...],
) -> tuple[CandidateProposal, ...]:
    """Order demo proposals as ``[robust_1, brittle, robust_2, ...]``.

    The first proposal is a robust delta that the harness should accept, so the
    offline demo starts with real progress. The brittle proposal comes second,
    which lets the demo show the perturbation auditor rejecting it.
    """
    brittle = tuple(p for p in demo if p.metadata.get("category") == "brittle")
    robust = tuple(p for p in demo if p.metadata.get("category") != "brittle")
    if not robust:
        return demo
    return robust[:1] + brittle + robust[1:]


# ---------------------------------------------------------------------------
# Task 1: quantized_corridor
# ---------------------------------------------------------------------------

_QUANTIZED_CORRIDOR_CONTRACT: Final[TaskContract] = TaskContract(
    name="quantized_corridor",
    obs_dim=6,
    action_dim=3,
    output_mode="discrete_logits",
    action_low=-1.0,
    action_high=1.0,
    descriptor_dim=8,
    description=(
        "Discrete 3-action submarine corridor centering with a half-integer quantized "
        "edge pixel (161.5 rounding boundary) and continuous lateral margin/velocity sensors."
    ),
)

_QUANTIZED_CORRIDOR_ANCHOR: Final[str] = (
    "def anchor_h0(obs):\n"
    "    err = obs[1]\n"
    "    if err > 0.36:\n"
    "        return [0.45, 0.2, 0.0]\n"
    "    if err < -0.36:\n"
    "        return [0.0, 0.2, 0.45]\n"
    "    return [0.1, 0.55, 0.1]\n"
)


def _sample_quantized_corridor_probes(
    seed: int,
    count: int,
) -> tuple[tuple[float, ...], ...]:
    rng = random.Random(seed)
    px_choices = (161.0, 161.5, 162.0)
    probes: list[tuple[float, ...]] = []
    denom = float(max(1, count))
    for idx in range(count):
        px = px_choices[idx % 3]
        y_val = rng.uniform(-0.6, 0.6)
        v_val = rng.uniform(-0.2, 0.2)
        contrast = rng.uniform(0.75, 0.95)
        drift = rng.uniform(-0.03, 0.03)
        probes.append((px, y_val, v_val, contrast, drift, idx / denom))
    return tuple(probes)


def _eval_quantized_corridor_batch(
    policy_fn: RawPolicyFn,
    seeds: tuple[int, ...],
    rounding_jitter: bool,
    obs_noise_std: float,
    sticky_action_prob: float,
    ood_scale: float,
) -> float:
    horizon = 30
    episode_scores: list[float] = []
    for seed in seeds:
        init_rng, noise_rng, sticky_rng, jitter_rng = _episode_rngs(seed)
        sgn = 1.0 if init_rng.random() >= 0.5 else -1.0
        y_pos = ood_scale * sgn * init_rng.uniform(0.28, 0.48)
        vel = ood_scale * init_rng.uniform(-0.12, 0.12)
        amp = init_rng.uniform(-0.032, 0.032)
        phase = init_rng.uniform(0.0, 2.0 * math.pi)
        prev_act = 1
        reward_sum = 0.0

        for step_idx in range(horizon):
            drift = amp * math.sin(0.24 * step_idx + phase)
            raw_px = 161.5 + (noise_rng.gauss(0.0, obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            if rounding_jitter:
                px = float(
                    math.ceil(raw_px - 0.5)
                    if jitter_rng.random() < 0.85
                    else math.floor(raw_px + 0.5)
                )
            else:
                px = float(math.floor(raw_px + 0.5))

            n_y = y_pos + (noise_rng.gauss(0.0, obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            n_v = vel + (noise_rng.gauss(0.0, 0.5 * obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            n_c = 0.85 + (noise_rng.gauss(0.0, obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            n_d = drift + (
                noise_rng.gauss(0.0, 0.25 * obs_noise_std) if obs_noise_std > 0.0 else 0.0
            )
            if rounding_jitter:
                n_y = round(n_y * 64.0) / 64.0
                n_v = round(n_v * 64.0) / 64.0

            obs = (px, n_y, n_v, n_c, n_d, step_idx / float(horizon))
            selected = _QUANTIZED_CORRIDOR_CONTRACT.select_action(policy_fn(obs))
            if not isinstance(selected, int):
                raise ContractViolationError("Expected discrete int action")
            cmd_act = selected
            if (
                step_idx > 0
                and sticky_action_prob > 0.0
                and sticky_rng.random() < sticky_action_prob
            ):
                act = prev_act
            else:
                act = cmd_act
            prev_act = act

            thrust = (act - 1) * 0.095
            vel = 0.80 * vel + thrust + drift
            y_pos = max(-1.6, min(1.6, y_pos + vel))
            wall_factor = 0.20 if abs(y_pos) > 0.55 else 1.0
            reward_sum += math.exp(-4.2 * abs(y_pos) - 1.4 * abs(vel)) * wall_factor

        episode_scores.append(reward_sum / float(horizon))
    return float(math.fsum(episode_scores) / len(episode_scores))


def _quantized_corridor_proposals(mode: CandidateMode) -> tuple[CandidateProposal, ...]:
    demo: tuple[CandidateProposal, ...] = (
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    px = obs[0]\n"
                "    err = obs[1]\n"
                "    vel = obs[2]\n"
                "    drift = obs[4]\n"
                "    ctrl = err + 0.78 * vel + 1.1 * drift\n"
                "    if px >= 162.0:\n"
                "        return [5.5 * ctrl, 0.45 - 5.2 * fabs(ctrl), -5.5 * ctrl]\n"
                "    return [-6.0 * ctrl, -0.6, 6.0 * ctrl]\n"
            ),
            fn_name="delta",
            rationale=(
                "Brittle pixel-threshold heuristic branching on quantized edge pixel >= 162.0."
            ),
            metadata={
                "category": "brittle",
                "failure_mode": "rounding_cliff_162",
                "name": "brittle_pixel_cliff",
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    err = obs[1]\n"
                "    vel = obs[2]\n"
                "    gate = tanh(2.0 * obs[3])\n"
                "    ctrl = gate * (err + 0.68 * vel)\n"
                "    return [3.6 * ctrl, 0.35 - 3.2 * fabs(ctrl), -3.6 * ctrl]\n"
            ),
            fn_name="delta",
            rationale=(
                "Smooth multi-pixel contrast-gated proportional-derivative corridor centering."
            ),
            metadata={
                "category": "robust",
                "name": "robust_smooth_margin_pd",
                "stage": 1,
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    err = obs[1]\n"
                "    vel = obs[2]\n"
                "    drift = obs[4]\n"
                "    pred = err + 0.82 * vel + 1.2 * drift\n"
                "    return [2.6 * pred, 0.25 - 2.4 * fabs(pred), -2.6 * pred]\n"
            ),
            fn_name="delta",
            rationale="Predictive cross-current drift compensation on continuous lateral margin.",
            metadata={
                "category": "robust",
                "name": "robust_drift_lookahead",
                "stage": 2,
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    err = obs[1]\n"
                "    vel = obs[2]\n"
                "    fine = tanh(3.2 * (err + 0.62 * vel))\n"
                "    return [2.0 * fine, 0.20 - 1.8 * fabs(fine), -2.0 * fine]\n"
            ),
            fn_name="delta",
            rationale="Bounded hyperbolic-tangent deadzone shaping reducing centerline chattering.",
            metadata={
                "category": "robust",
                "name": "robust_deadzone_shaping",
                "stage": 3,
            },
        ),
    )
    demo = _robust_first(demo)
    if mode == "mixed_adversarial":
        return demo + _adversarial_proposals(_QUANTIZED_CORRIDOR_CONTRACT.action_dim)
    return demo


# ---------------------------------------------------------------------------
# Task 2: sticky_navigation
# ---------------------------------------------------------------------------

_STICKY_NAVIGATION_CONTRACT: Final[TaskContract] = TaskContract(
    name="sticky_navigation",
    obs_dim=8,
    action_dim=2,
    output_mode="continuous",
    action_low=-1.0,
    action_high=1.0,
    descriptor_dim=8,
    description=(
        "Planar 2D momentum navigation around a central hazard to a goal with normalized "
        "step clock, testing closed-loop feedback against 25% sticky actions and OOD starts."
    ),
)

_STICKY_NAVIGATION_ANCHOR: Final[str] = (
    "def anchor_h0(obs):\n    return [0.35 * obs[0] - 2.0 * obs[2], 0.35 * obs[1] - 2.0 * obs[3]]\n"
)


def _sample_sticky_navigation_probes(
    seed: int,
    count: int,
) -> tuple[tuple[float, ...], ...]:
    rng = random.Random(seed)
    probes: list[tuple[float, ...]] = []
    denom = float(max(1, count))
    for idx in range(count):
        x_pos = rng.uniform(-0.9, 0.8)
        y_pos = rng.uniform(-0.6, 0.6)
        vx = rng.uniform(-0.15, 0.15)
        vy = rng.uniform(-0.15, 0.15)
        rh = math.hypot(x_pos, y_pos)
        probes.append((0.78 - x_pos, -y_pos, vx, vy, x_pos, y_pos, rh, idx / denom))
    return tuple(probes)


def _eval_sticky_navigation_batch(
    policy_fn: RawPolicyFn,
    seeds: tuple[int, ...],
    rounding_jitter: bool,
    obs_noise_std: float,
    sticky_action_prob: float,
    ood_scale: float,
) -> float:
    horizon = 32
    goal_x = 0.78
    hazard_radius = 0.36
    episode_scores: list[float] = []

    for seed in seeds:
        init_rng, noise_rng, sticky_rng, _jitter_rng = _episode_rngs(seed)
        side = 1.0 if init_rng.random() >= 0.5 else -1.0
        x_pos = ood_scale * (-0.78 + init_rng.uniform(-0.015, 0.015))
        y_pos = ood_scale * (side * init_rng.uniform(0.25, 0.27))
        vx = 0.0
        vy = 0.0
        prev_ux = 0.0
        prev_uy = 0.0
        ep_sum = 0.0
        haz_pen = 0.0
        final_dg = math.hypot(goal_x - x_pos, y_pos)

        for step_idx in range(horizon):
            nx = x_pos + (noise_rng.gauss(0.0, obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            ny = y_pos + (noise_rng.gauss(0.0, obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            nvx = vx + (noise_rng.gauss(0.0, 0.5 * obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            nvy = vy + (noise_rng.gauss(0.0, 0.5 * obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            if rounding_jitter:
                nx = round(nx * 32.0) / 32.0
                ny = round(ny * 32.0) / 32.0
                nvx = round(nvx * 32.0) / 32.0
                nvy = round(nvy * 32.0) / 32.0

            rh = math.hypot(nx, ny)
            obs = (goal_x - nx, -ny, nvx, nvy, nx, ny, rh, step_idx / float(horizon))
            selected = _STICKY_NAVIGATION_CONTRACT.select_action(policy_fn(obs))
            if not isinstance(selected, tuple) or len(selected) != 2:
                raise ContractViolationError("Expected 2D continuous action tuple")
            cmd_ux, cmd_uy = selected[0], selected[1]

            if (
                step_idx > 0
                and sticky_action_prob > 0.0
                and sticky_rng.random() < sticky_action_prob
            ):
                ux, uy = prev_ux, prev_uy
            else:
                ux, uy = cmd_ux, cmd_uy
            prev_ux, prev_uy = ux, uy

            vx = 0.90 * vx + 0.036 * ux
            vy = 0.90 * vy + 0.036 * uy
            x_pos = max(-2.2, min(2.2, x_pos + vx))
            y_pos = max(-2.2, min(2.2, y_pos + vy))

            d_goal = math.hypot(goal_x - x_pos, y_pos)
            d_haz = math.hypot(x_pos, y_pos)
            if d_haz < hazard_radius:
                haz_pen += (hazard_radius - d_haz) / hazard_radius

            ep_sum += math.exp(-1.5 * d_goal)
            final_dg = d_goal

        final_speed = math.hypot(vx, vy)
        raw_progress = 0.20 * (ep_sum / float(horizon)) + 0.80 * math.exp(
            -6.0 * final_dg - 10.0 * final_speed
        )
        episode_scores.append(raw_progress * math.exp(-0.28 * haz_pen))

    return float(math.fsum(episode_scores) / len(episode_scores))


def _sticky_navigation_proposals(mode: CandidateMode) -> tuple[CandidateProposal, ...]:
    demo: tuple[CandidateProposal, ...] = (
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    tau = obs[7]\n"
                "    cx = -0.466667 * obs[0] + 2.666667 * obs[2]\n"
                "    cy = -0.466667 * obs[1] + 2.666667 * obs[3]\n"
                "    ux = 1.40 if tau < 0.25 else (-0.6961 if tau < 0.46875 else 0.0)\n"
                "    if tau < 0.09375:\n"
                "        uy = 1.40\n"
                "    elif tau < 0.25:\n"
                "        uy = -1.40\n"
                "    elif tau < 0.3125:\n"
                "        uy = 0.80\n"
                "    else:\n"
                "        uy = 0.0\n"
                "    return [cx + ux, cy + uy]\n"
            ),
            fn_name="delta",
            rationale=(
                "Open-loop deadbeat clock schedule memorized to clean seed-0 spawn "
                "and zero stickiness."
            ),
            metadata={
                "category": "brittle",
                "failure_mode": "open_loop_step_schedule",
                "name": "brittle_open_loop_clock",
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    dxg = obs[0]\n"
                "    dyg = obs[1]\n"
                "    vx = obs[2]\n"
                "    vy = obs[3]\n"
                "    hx = obs[4]\n"
                "    hy = obs[5]\n"
                "    side = 1.0 if hy >= 0.0 else -1.0\n"
                "    ty = 0.48 * side if hx < 0.16 else 0.0\n"
                "    ey = ty - hy\n"
                "    return [0.65 * dxg - 2.4 * vx, 1.15 * ey - 0.35 * dyg - 2.2 * vy]\n"
            ),
            fn_name="delta",
            rationale=(
                "Closed-loop lateral waypoint bypass and PD velocity damping around hazard."
            ),
            metadata={
                "category": "robust",
                "name": "robust_hazard_waypoint_pd",
                "stage": 1,
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    dxg = obs[0]\n"
                "    dyg = obs[1]\n"
                "    vx = obs[2]\n"
                "    vy = obs[3]\n"
                "    hx = obs[4]\n"
                "    hy = obs[5]\n"
                "    side = 1.0 if hy >= 0.0 else -1.0\n"
                "    ty = 0.50 * side if hx < 0.15 else 0.0\n"
                "    ey = ty - hy\n"
                "    return [0.55 * tanh(1.6 * dxg) - 2.0 * vx, 1.05 * ey - 1.9 * vy]\n"
            ),
            fn_name="delta",
            rationale="Saturated tanh approach gain with closed-loop lateral lane clearance.",
            metadata={
                "category": "robust",
                "name": "robust_tanh_lane_clearance",
                "stage": 2,
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    dxg = obs[0]\n"
                "    dyg = obs[1]\n"
                "    vx = obs[2]\n"
                "    vy = obs[3]\n"
                "    hx = obs[4]\n"
                "    hy = obs[5]\n"
                "    side = 1.0 if hy >= 0.0 else -1.0\n"
                "    ty = 0.48 * side if hx < 0.14 else 0.0\n"
                "    ey = ty - hy\n"
                "    return [0.35 * dxg - 1.5 * vx, 0.55 * ey + 0.25 * dyg - 1.4 * vy]\n"
            ),
            fn_name="delta",
            rationale="Closed-loop terminal docking velocity damping around goal basin.",
            metadata={
                "category": "robust",
                "name": "robust_terminal_damping",
                "stage": 3,
            },
        ),
    )
    demo = _robust_first(demo)
    if mode == "mixed_adversarial":
        return demo + _adversarial_proposals(_STICKY_NAVIGATION_CONTRACT.action_dim)
    return demo


# ---------------------------------------------------------------------------
# Task 3: regime_stabilizer
# ---------------------------------------------------------------------------

_REGIME_STABILIZER_CONTRACT: Final[TaskContract] = TaskContract(
    name="regime_stabilizer",
    obs_dim=6,
    action_dim=1,
    output_mode="continuous",
    action_low=-1.0,
    action_high=1.0,
    descriptor_dim=8,
    description=(
        "Continuous 1D multi-regime nonlinear oscillator regulator testing bounded "
        "Loopback decay against Plain-Loop iterative gain blow-up."
    ),
)

_REGIME_STABILIZER_ANCHOR: Final[str] = (
    "def anchor_h0(obs):\n    return [-0.30 * obs[0] - 0.06 * obs[1]]\n"
)


def _sample_regime_stabilizer_probes(
    seed: int,
    count: int,
) -> tuple[tuple[float, ...], ...]:
    rng = random.Random(seed)
    px_choices = (161.0, 161.5, 162.0)
    probes: list[tuple[float, ...]] = []
    for idx in range(count):
        x_val = rng.uniform(-1.0, 1.0)
        v_val = rng.uniform(-0.5, 0.5)
        rho = rng.uniform(0.85, 1.25)
        bias = rng.uniform(-0.08, 0.08)
        px = px_choices[idx % 3]
        probes.append((x_val, v_val, rho, rho * math.tanh(1.2 * x_val), bias, px))
    return tuple(probes)


def _eval_regime_stabilizer_batch(
    policy_fn: RawPolicyFn,
    seeds: tuple[int, ...],
    rounding_jitter: bool,
    obs_noise_std: float,
    sticky_action_prob: float,
    ood_scale: float,
) -> float:
    horizon = 36
    episode_scores: list[float] = []

    for seed in seeds:
        init_rng, noise_rng, sticky_rng, jitter_rng = _episode_rngs(seed)
        sgn = 1.0 if init_rng.random() >= 0.5 else -1.0
        x_pos = ood_scale * sgn * init_rng.uniform(0.48, 0.72)
        vel = ood_scale * init_rng.uniform(-0.24, 0.24)
        rho0 = init_rng.uniform(0.85, 1.25)
        rho1 = init_rng.uniform(0.85, 1.25)
        bias = init_rng.uniform(-0.08, 0.08)
        prev_u = 0.0
        reward_sum = 0.0

        for step_idx in range(horizon):
            rho = rho0 if step_idx < 18 else rho1
            nx = x_pos + (noise_rng.gauss(0.0, obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            nv = vel + (noise_rng.gauss(0.0, 0.5 * obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            nbias = bias + (
                noise_rng.gauss(0.0, 0.25 * obs_noise_std) if obs_noise_std > 0.0 else 0.0
            )
            raw_px = 161.5 + (noise_rng.gauss(0.0, obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            if rounding_jitter:
                px = float(
                    math.ceil(raw_px - 0.5)
                    if jitter_rng.random() < 0.85
                    else math.floor(raw_px + 0.5)
                )
                nx = round(nx * 64.0) / 64.0
                nv = round(nv * 64.0) / 64.0
            else:
                px = float(math.floor(raw_px + 0.5))

            obs = (nx, nv, rho, rho * math.tanh(1.2 * nx), nbias, px)
            selected = _REGIME_STABILIZER_CONTRACT.select_action(policy_fn(obs))
            if not isinstance(selected, tuple) or len(selected) != 1:
                raise ContractViolationError("Expected 1D continuous action tuple")
            cmd_u = selected[0]

            if (
                step_idx > 0
                and sticky_action_prob > 0.0
                and sticky_rng.random() < sticky_action_prob
            ):
                u_act = prev_u
            else:
                u_act = cmd_u
            du = u_act - prev_u
            prev_u = u_act

            vel = 0.94 * vel + 0.22 * rho * math.tanh(1.2 * x_pos) + bias + u_act
            x_pos = max(-3.0, min(3.0, x_pos + 0.70 * vel))
            reward_sum += math.exp(-(2.4 * x_pos * x_pos + 0.70 * vel * vel + 0.24 * du * du))

        episode_scores.append(reward_sum / float(horizon))
    return float(math.fsum(episode_scores) / len(episode_scores))


def _regime_stabilizer_proposals(mode: CandidateMode) -> tuple[CandidateProposal, ...]:
    demo: tuple[CandidateProposal, ...] = (
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    if obs[5] >= 162.0 and fabs(obs[0]) < 0.85:\n"
                "        return [-1.20 * obs[0] - 0.88 * obs[1] - 0.22 * obs[3] - obs[4]]\n"
                "    return [0.95 * copysign(1.0, obs[0])]\n"
            ),
            fn_name="delta",
            rationale=(
                "Brittle in-domain deadbeat canceler gated on quantized pixel >= 162.0 "
                "and |x| < 0.85."
            ),
            metadata={
                "category": "brittle",
                "failure_mode": "ood_and_quantization_cliff",
                "name": "brittle_regime_cliff",
            },
        ),
        CandidateProposal(
            source_code=("def delta(obs):\n    return [-0.42 * obs[0] - 0.34 * obs[1]]\n"),
            fn_name="delta",
            rationale="Stage-1 proportional-derivative stabilizing residual damping.",
            metadata={
                "category": "robust",
                "name": "robust_pd_stage_1",
                "stage": 1,
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    return [-0.40 * obs[0] - 0.33 * obs[1] - 0.10 * obs[3] - 0.40 * obs[4]]\n"
            ),
            fn_name="delta",
            rationale="Stage-2 smooth nonlinear restoring and drift-bias compensation.",
            metadata={
                "category": "robust",
                "name": "robust_nonlinear_bias_stage_2",
                "stage": 2,
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n    return [-0.42 * tanh(1.1 * obs[0]) - 0.34 * obs[1]]\n"
            ),
            fn_name="delta",
            rationale="Stage-3 bounded tanh state feedback preserving OOD actuator margin.",
            metadata={
                "category": "robust",
                "name": "robust_tanh_margin_stage_3",
                "stage": 3,
            },
        ),
        CandidateProposal(
            source_code=(
                "def delta(obs):\n    return [-0.44 * obs[0] - 0.36 * obs[1] - 0.08 * obs[3]]\n"
            ),
            fn_name="delta",
            rationale="Stage-4 mid-regime stiffness and velocity refinement.",
            metadata={
                "category": "robust",
                "name": "robust_stiffness_stage_4",
                "stage": 4,
            },
        ),
        CandidateProposal(
            source_code=("def delta(obs):\n    return [-0.46 * obs[0] - 0.38 * obs[1]]\n"),
            fn_name="delta",
            rationale=(
                "Stage-5 fine deadbeat damping increment (Schur-stable under Loopback decay)."
            ),
            metadata={
                "category": "robust",
                "name": "robust_damping_stage_5",
                "stage": 5,
            },
        ),
    )
    demo = _robust_first(demo)
    if mode == "mixed_adversarial":
        return demo + _adversarial_proposals(_REGIME_STABILIZER_CONTRACT.action_dim)
    return demo


_TASK_REGISTRY: Final[dict[str, TaskSpec]] = {
    "quantized_corridor": TaskSpec(
        contract=_QUANTIZED_CORRIDOR_CONTRACT,
        _anchor_source=_QUANTIZED_CORRIDOR_ANCHOR,
        _probe_sampler=_sample_quantized_corridor_probes,
        _episode_evaluator=_eval_quantized_corridor_batch,
        _proposal_factory=_quantized_corridor_proposals,
        _train_seeds_fn=_four_train_seeds,
    ),
    "sticky_navigation": TaskSpec(
        contract=_STICKY_NAVIGATION_CONTRACT,
        _anchor_source=_STICKY_NAVIGATION_ANCHOR,
        _probe_sampler=_sample_sticky_navigation_probes,
        _episode_evaluator=_eval_sticky_navigation_batch,
        _proposal_factory=_sticky_navigation_proposals,
        _train_seeds_fn=_sticky_nav_train_seeds,
    ),
    "regime_stabilizer": TaskSpec(
        contract=_REGIME_STABILIZER_CONTRACT,
        _anchor_source=_REGIME_STABILIZER_ANCHOR,
        _probe_sampler=_sample_regime_stabilizer_probes,
        _episode_evaluator=_eval_regime_stabilizer_batch,
        _proposal_factory=_regime_stabilizer_proposals,
        _train_seeds_fn=_four_train_seeds,
    ),
}


def list_tasks() -> tuple[str, ...]:
    """Return canonical tuple of built-in deterministic benchmark task names."""
    return TASK_NAMES


def get_task(name: str) -> TaskSpec:
    """Look up a built-in TaskSpec by name, raising ValueError on unknown task name."""
    if not isinstance(name, str):
        raise TypeError(f"Task name must be a str, got {type(name).__name__}")
    spec = _TASK_REGISTRY.get(name)
    if spec is None:
        available = ", ".join(TASK_NAMES)
        raise ValueError(f"Unknown task {name!r}. Available tasks: {available}")
    return spec
