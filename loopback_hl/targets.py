"""Multi-target zero-token policy transpilers: ANSI C99 single-header (.h) and ES-Module (.mjs).

Translates already POLA-verified anchor and delta Python ASTs into dependency-free
ANSI C99 (``<math.h>``, ``<stddef.h>``, ``<stdint.h>`` only; zero heap allocations;
``-std=c99 -pedantic -Wall -Wextra -Werror`` clean) and standalone ES-Module
JavaScript (zero dependencies; Node.js and browser compatible), supporting both
static Loopback weights and live state-conditioned ``ContentPriorReader`` routing.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, TypeAlias

from loopback_hl.core import (
    AnchorPolicy,
    DeltaRecord,
    GeometricDecay,
    LoopbackConfig,
)
from loopback_hl.sandbox import POLAViolationError

__all__ = [
    "CanonicalTarget",
    "CompileTarget",
    "DynamicRoutingTable",
    "TranspilationError",
    "build_dynamic_routing_table",
    "normalize_compile_target",
    "render_c99_header",
    "render_js_module",
]

CompileTarget: TypeAlias = Literal["python", "py", "c99", "c", "js", "mjs"]
CanonicalTarget: TypeAlias = Literal["python", "c99", "js"]


class TranspilationError(POLAViolationError):
    """Raised when a verified AST uses a construct unsupported by C99/JS lowering."""


@dataclass(frozen=True)
class DynamicRoutingTable:
    """Precomputed Loopback ContentPriorReader parameters for compiled artifacts."""

    descriptor_dim: int
    budget_b_s: float
    reader_temperature: float
    log_priors: tuple[float, ...]
    norm_keys: tuple[tuple[float, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "descriptor_dim": self.descriptor_dim,
            "budget_b_s": self.budget_b_s,
            "reader_temperature": self.reader_temperature,
            "log_priors": list(self.log_priors),
            "norm_keys": [list(row) for row in self.norm_keys],
        }


def normalize_compile_target(target: str) -> CanonicalTarget:
    """Canonicalize target aliases to 'python', 'c99', or 'js'."""
    if not isinstance(target, str):
        raise ValueError(f"target must be a string, got {type(target).__name__}")
    low = target.strip().lower()
    if low in ("python", "py"):
        return "python"
    if low in ("c99", "c", "h"):
        return "c99"
    if low in ("js", "mjs", "javascript"):
        return "js"
    raise ValueError(f"Unsupported compile target: {target!r} (expected python, c99, or js)")


def build_dynamic_routing_table(
    accepted_records: Sequence[DeltaRecord],
    config: LoopbackConfig,
    descriptor_dim: int,
) -> DynamicRoutingTable:
    """Precompute exact RMS-normalized keys and log geometric priors matching core.py."""
    m = len(accepted_records)
    if m == 0:
        return DynamicRoutingTable(
            descriptor_dim=descriptor_dim,
            budget_b_s=0.0,
            reader_temperature=config.reader_temperature,
            log_priors=(),
            norm_keys=(),
        )
    k_size = config.block_size_k
    head_block = m // k_size
    priors = GeometricDecay.prior_weights(m, config)
    budget_b_s = float(math.fsum(priors))
    log_lambda = math.log(config.decay_lambda)
    log_priors = tuple((head_block - (idx // k_size)) * log_lambda for idx in range(m))

    sqrt_d = math.sqrt(float(descriptor_dim))
    sqrt_eps = math.sqrt(config.rms_eps)
    norm_keys: list[tuple[float, ...]] = []
    for rec in accepted_records:
        phi = rec.descriptor
        if len(phi) != descriptor_dim:
            raise ValueError(
                f"Descriptor length {len(phi)} does not match descriptor_dim {descriptor_dim}"
            )
        max_abs = max(abs(coord) for coord in phi)
        if max_abs == 0.0:
            norm_keys.append((0.0,) * descriptor_dim)
        else:
            u_vec = [coord / max_abs for coord in phi]
            rms_u = math.hypot(math.hypot(*u_vec) / sqrt_d, sqrt_eps / max_abs)
            norm_keys.append(tuple(val / rms_u for val in u_vec))

    return DynamicRoutingTable(
        descriptor_dim=descriptor_dim,
        budget_b_s=budget_b_s,
        reader_temperature=config.reader_temperature,
        log_priors=log_priors,
        norm_keys=tuple(norm_keys),
    )


def _fmt_float(value: float) -> str:
    fval = float(value)
    if not math.isfinite(fval):
        raise TranspilationError(f"Non-finite constant cannot be emitted: {fval!r}")
    if fval == 0.0:
        return "0.0"
    rendered = repr(fval)
    if "." not in rendered and "e" not in rendered and "E" not in rendered:
        rendered += ".0"
    return rendered


# ---------------------------------------------------------------------------
# JavaScript ES-Module Transpiler (.mjs)
# ---------------------------------------------------------------------------

_JS_MATH_MAP: Final[dict[str, str]] = {
    "abs": "Math.abs",
    "fabs": "Math.abs",
    "acos": "Math.acos",
    "asin": "Math.asin",
    "atan": "Math.atan",
    "atan2": "Math.atan2",
    "ceil": "Math.ceil",
    "cos": "Math.cos",
    "cosh": "Math.cosh",
    "exp": "Math.exp",
    "floor": "Math.floor",
    "hypot": "Math.hypot",
    "log": "Math.log",
    "log10": "Math.log10",
    "log2": "Math.log2",
    "round": "Math.round",
    "sin": "Math.sin",
    "sinh": "Math.sinh",
    "sqrt": "Math.sqrt",
    "tan": "Math.tan",
    "tanh": "Math.tanh",
    "trunc": "Math.trunc",
    "min": "Math.min",
    "max": "Math.max",
    "copysign": "_copysign",
    "degrees": "_degrees",
    "radians": "_radians",
    "isfinite": "Number.isFinite",
    "isnan": "Number.isNaN",
    "isinf": "_isInf",
    "pow": "_safePow",
    "range": "_safeRange",
    "sum": "_sum",
    "len": "_len",
    "float": "Number",
    "int": "Math.trunc",
    "bool": "Boolean",
}

_JS_CONST_MAP: Final[dict[str, str]] = {
    "pi": "Math.PI",
    "e": "Math.E",
    "True": "true",
    "False": "false",
}


def _rewrite_throwaway_stores(tree: ast.Module) -> ast.Module:
    """Rename write-only bare ``_`` targets to unique safe non-underscore names."""
    existing: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            existing.add(node.id)
        elif isinstance(node, ast.arg):
            existing.add(node.arg)
        elif isinstance(node, ast.FunctionDef):
            existing.add(node.name)
    counter = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "_" and isinstance(node.ctx, ast.Store):
            while True:
                fresh = f"lb_unused_{counter}"
                counter += 1
                if fresh not in existing:
                    existing.add(fresh)
                    node.id = fresh
                    break
    return tree


class _JSTranspiler:
    def __init__(self) -> None:
        self._tmp_idx = 0

    def _next_tmp(self) -> str:
        self._tmp_idx += 1
        return f"_cmp_{self._tmp_idx}"

    def _collect_locals(self, fn: ast.FunctionDef) -> list[str]:
        params = {a.arg for a in fn.args.args}
        nested_fns: set[str] = set()
        names: list[str] = []
        seen: set[str] = set()

        def _visit(node: ast.AST) -> None:
            if isinstance(node, ast.FunctionDef):
                nested_fns.add(node.name)
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
                return
            if isinstance(node, ast.For):
                for target_name in _extract_store_names(node.target):
                    if target_name not in params and target_name not in seen:
                        seen.add(target_name)
                        names.append(target_name)
                for stmt in node.body:
                    _visit(stmt)
                for stmt in node.orelse:
                    _visit(stmt)
                return
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for tgt in targets:
                    for target_name in _extract_store_names(tgt):
                        if target_name not in params and target_name not in seen:
                            seen.add(target_name)
                            names.append(target_name)
                return
            if isinstance(node, ast.AugAssign):
                for target_name in _extract_store_names(node.target):
                    if target_name not in params and target_name not in seen:
                        seen.add(target_name)
                        names.append(target_name)
                return
            for child in ast.iter_child_nodes(node):
                _visit(child)

        for stmt in fn.body:
            _visit(stmt)
        return [n for n in names if n not in nested_fns]

    def transpile_top(self, source_code: str, fn_name: str, export_as: str) -> str:
        tree = _rewrite_throwaway_stores(
            ast.parse(source_code, filename=f"<{fn_name}>", mode="exec")
        )
        target_fn: ast.FunctionDef | None = None
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == fn_name:
                target_fn = stmt
                break
        if target_fn is None:
            raise TranspilationError(f"Entrypoint {fn_name!r} not found during JS transpilation")
        return self._emit_func(target_fn, override_name=export_as, indent=0)

    def _emit_func(self, fn: ast.FunctionDef, override_name: str | None, indent: int) -> str:
        pad = "  " * indent
        inner_pad = "  " * (indent + 1)
        fname = override_name if override_name is not None else fn.name
        params = ", ".join(a.arg for a in fn.args.args)
        lines = [f"{pad}function {fname}({params}) {{"]
        locals_list = self._collect_locals(fn)
        if locals_list:
            decl = ", ".join(f"{name} = 0" for name in locals_list)
            lines.append(f"{inner_pad}let {decl};")
        for stmt in fn.body:
            lines.extend(self._emit_stmt(stmt, indent + 1))
        lines.append(f"{pad}}}")
        return "\n".join(lines)

    def _emit_stmt(self, stmt: ast.stmt, indent: int) -> list[str]:
        pad = "  " * indent
        if isinstance(stmt, ast.FunctionDef):
            return [self._emit_func(stmt, override_name=None, indent=indent)]
        if isinstance(stmt, ast.Pass):
            return [f"{pad}/* pass */"]
        if isinstance(stmt, ast.Break):
            return [f"{pad}break;"]
        if isinstance(stmt, ast.Continue):
            return [f"{pad}continue;"]
        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                return [f"{pad}return undefined;"]
            return [f"{pad}return {self._emit_expr(stmt.value)};"]
        if isinstance(stmt, ast.Assign):
            rhs = self._emit_expr(stmt.value)
            out_lines: list[str] = []
            for tgt in stmt.targets:
                out_lines.append(f"{pad}{self._emit_target(tgt)} = {rhs};")
            return out_lines
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is None:
                return []
            return [f"{pad}{self._emit_target(stmt.target)} = {self._emit_expr(stmt.value)};"]
        if isinstance(stmt, ast.AugAssign):
            lhs = self._emit_target(stmt.target)
            rhs = self._emit_expr(stmt.value)
            if isinstance(stmt.op, ast.Pow):
                return [f"{pad}{lhs} = _safePow({lhs}, {rhs});"]
            if isinstance(stmt.op, ast.FloorDiv):
                return [f"{pad}{lhs} = Math.floor({lhs} / {rhs});"]
            if isinstance(stmt.op, ast.Mod):
                return [f"{pad}{lhs} = _pyMod({lhs}, {rhs});"]
            op_sym = _binop_symbol(stmt.op)
            return [f"{pad}{lhs} {op_sym}= {rhs};"]
        if isinstance(stmt, ast.If):
            lines = [f"{pad}if ({self._emit_expr(stmt.test)}) {{"]
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent + 1))
            if stmt.orelse:
                if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
                    nested = self._emit_stmt(stmt.orelse[0], indent)
                    nested[0] = f"{pad}}} else {nested[0].lstrip()}"
                    lines.extend(nested)
                    return lines
                lines.append(f"{pad}}} else {{")
                for s in stmt.orelse:
                    lines.extend(self._emit_stmt(s, indent + 1))
            lines.append(f"{pad}}}")
            return lines
        if isinstance(stmt, ast.For):
            tgt_s = self._emit_target(stmt.target)
            it = self._emit_expr(stmt.iter)
            lines = [f"{pad}for ({tgt_s} of {it}) {{"]
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent + 1))
            lines.append(f"{pad}}}")
            return lines
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return []
            return [f"{pad}{self._emit_expr(stmt.value)};"]
        raise TranspilationError(f"Unsupported statement in JS transpiler: {type(stmt).__name__}")

    def _emit_target(self, target: ast.expr) -> str:
        if isinstance(target, ast.Name):
            return target.id
        if isinstance(target, (ast.Tuple, ast.List)):
            inner = ", ".join(self._emit_target(e) for e in target.elts)
            return f"[{inner}]"
        if isinstance(target, ast.Subscript):
            return f"{self._emit_expr(target.value)}[{self._emit_expr(target.slice)}]"
        raise TranspilationError(f"Unsupported assignment target in JS: {type(target).__name__}")

    def _emit_expr(self, expr: ast.expr) -> str:
        if isinstance(expr, ast.Constant):
            val = expr.value
            if isinstance(val, bool):
                return "true" if val else "false"
            if isinstance(val, (int, float)):
                return _fmt_float(float(val)) if isinstance(val, float) else repr(val)
            if isinstance(val, str):
                return json.dumps(val)
            if val is None:
                return "null"
            raise TranspilationError(f"Unsupported JS constant: {val!r}")
        if isinstance(expr, ast.Name):
            if expr.id in _JS_CONST_MAP:
                return _JS_CONST_MAP[expr.id]
            return expr.id
        if isinstance(expr, ast.UnaryOp):
            operand = self._emit_expr(expr.operand)
            if isinstance(expr.op, ast.USub):
                return f"(-({operand}))"
            if isinstance(expr.op, ast.UAdd):
                return f"(+({operand}))"
            if isinstance(expr.op, ast.Not):
                return f"(!({operand}))"
            raise TranspilationError(f"Unsupported JS UnaryOp: {type(expr.op).__name__}")
        if isinstance(expr, ast.BinOp):
            left = self._emit_expr(expr.left)
            right = self._emit_expr(expr.right)
            if isinstance(expr.op, ast.Pow):
                return f"_safePow({left}, {right})"
            if isinstance(expr.op, ast.FloorDiv):
                return f"Math.floor(({left}) / ({right}))"
            if isinstance(expr.op, ast.Mod):
                return f"_pyMod({left}, {right})"
            return f"(({left}) {_binop_symbol(expr.op)} ({right}))"
        if isinstance(expr, ast.BoolOp):
            op_js = " && " if isinstance(expr.op, ast.And) else " || "
            return "(" + op_js.join(f"({self._emit_expr(v)})" for v in expr.values) + ")"
        if isinstance(expr, ast.IfExp):
            return (
                f"(({self._emit_expr(expr.test)}) ? ({self._emit_expr(expr.body)}) "
                f": ({self._emit_expr(expr.orelse)}))"
            )
        if isinstance(expr, ast.Compare):
            if len(expr.ops) == 1:
                left = self._emit_expr(expr.left)
                right = self._emit_expr(expr.comparators[0])
                return f"(({left}) {_cmp_symbol(expr.ops[0])} ({right}))"
            tmps = [self._next_tmp() for _ in range(len(expr.comparators) + 1)]
            inits = [f"{tmps[0]} = ({self._emit_expr(expr.left)})"]
            for i, comp in enumerate(expr.comparators):
                inits.append(f"{tmps[i + 1]} = ({self._emit_expr(comp)})")
            checks = [
                f"({tmps[i]} {_cmp_symbol(op)} {tmps[i + 1]})" for i, op in enumerate(expr.ops)
            ]
            return f"((() => {{ const {', '.join(inits)}; return {' && '.join(checks)}; }})())"
        if isinstance(expr, (ast.List, ast.Tuple)):
            elems = ", ".join(self._emit_expr(e) for e in expr.elts)
            return f"[{elems}]"
        if isinstance(expr, ast.Subscript):
            base = self._emit_expr(expr.value)
            if isinstance(expr.slice, ast.Slice):
                low = "undefined" if expr.slice.lower is None else self._emit_expr(expr.slice.lower)
                high = (
                    "undefined" if expr.slice.upper is None else self._emit_expr(expr.slice.upper)
                )
                return f"({base}).slice({low}, {high})"
            return f"_at({base}, {self._emit_expr(expr.slice)})"
        if isinstance(expr, ast.ListComp):
            if len(expr.generators) != 1:
                raise TranspilationError("Nested comprehensions are unsupported in JS target")
            gen = expr.generators[0]
            tgt = self._emit_target(gen.target)
            it = self._emit_expr(gen.iter)
            elt = self._emit_expr(expr.elt)
            if gen.ifs:
                cond = " && ".join(f"({self._emit_expr(c)})" for c in gen.ifs)
                return f"Array.from({it}).filter(({tgt}) => ({cond})).map(({tgt}) => ({elt}))"
            return f"Array.from({it}, ({tgt}) => ({elt}))"
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Name):
                fname = expr.func.id
                args_js = ", ".join(self._emit_expr(a) for a in expr.args)
                if fname == "min" and len(expr.args) == 1:
                    return f"Math.min(...({args_js}))"
                if fname == "max" and len(expr.args) == 1:
                    return f"Math.max(...({args_js}))"
                mapped = _JS_MATH_MAP.get(fname, fname)
                return f"{mapped}({args_js})"
            if isinstance(expr.func, ast.Attribute):
                obj = self._emit_expr(expr.func.value)
                attr = expr.func.attr
                args_js = ", ".join(self._emit_expr(a) for a in expr.args)
                if attr == "append":
                    return f"({obj}).push({args_js})"
                if attr == "extend":
                    return f"({obj}).push(...({args_js}))"
                if attr == "copy":
                    return f"({obj}).slice()"
                return f"({obj}).{attr}({args_js})"
        raise TranspilationError(f"Unsupported JS expression: {type(expr).__name__}")


def _extract_store_names(node: ast.expr) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[str] = []
        for el in node.elts:
            out.extend(_extract_store_names(el))
        return out
    return []


def _binop_symbol(op: ast.operator) -> str:
    if isinstance(op, ast.Add):
        return "+"
    if isinstance(op, ast.Sub):
        return "-"
    if isinstance(op, ast.Mult):
        return "*"
    if isinstance(op, ast.Div):
        return "/"
    if isinstance(op, ast.BitAnd):
        return "&"
    if isinstance(op, ast.BitOr):
        return "|"
    if isinstance(op, ast.BitXor):
        return "^"
    raise TranspilationError(f"Unsupported binary operator: {type(op).__name__}")


def _cmp_symbol(op: ast.cmpop) -> str:
    if isinstance(op, ast.Lt):
        return "<"
    if isinstance(op, ast.LtE):
        return "<="
    if isinstance(op, ast.Gt):
        return ">"
    if isinstance(op, ast.GtE):
        return ">="
    if isinstance(op, ast.Eq):
        return "==="
    if isinstance(op, ast.NotEq):
        return "!=="
    raise TranspilationError(f"Unsupported comparison operator: {type(op).__name__}")


def render_js_module(
    *,
    anchor: AnchorPolicy,
    active_items: Sequence[tuple[str, str, str, float]],
    manifest: dict[str, Any],
    golden_probes: Sequence[Sequence[float]],
    golden_raws: Sequence[Sequence[float]],
    golden_actions: Sequence[int | tuple[float, ...]],
    dynamic_routing: DynamicRoutingTable | None = None,
) -> str:
    """Render a standalone, zero-dependency ES-Module (.mjs) policy artifact."""
    contract = anchor.contract
    transpiler = _JSTranspiler()
    blocks = [transpiler.transpile_top(anchor.source_code, anchor.fn_name, "anchorH0")]
    delta_entries: list[str] = []
    for idx, (_did, d_src, d_fn, weight) in enumerate(active_items):
        fn_id = f"deltaFn{idx:04d}"
        blocks.append(transpiler.transpile_top(d_src, d_fn, fn_id))
        delta_entries.append(f"  [{fn_id}, {_fmt_float(weight)}],")

    manifest_json = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
    probes_json = json.dumps([list(p) for p in golden_probes], allow_nan=False)
    raws_json = json.dumps([list(r) for r in golden_raws], allow_nan=False)
    actions_json = json.dumps(
        [a if isinstance(a, int) else list(a) for a in golden_actions], allow_nan=False
    )
    routing_json = "null" if dynamic_routing is None else json.dumps(dynamic_routing.to_dict())
    is_dyn = "true" if dynamic_routing is not None else "false"
    placeholder = "0" * 64

    header_body = "\n\n".join(blocks)
    deltas_block = (
        "const ACTIVE_DELTAS = [\n" + "\n".join(delta_entries) + ("\n];" if delta_entries else "];")
    )

    template = f"""// Standalone zero-token ES-Module policy compiled by loopback-hl 1.1.0 (0 deps).
import {{ readFileSync }} from "node:fs";
import {{ fileURLToPath }} from "node:url";

export const ARTIFACT_BODY_SHA256 = "{placeholder}";
export const PROVENANCE_MANIFEST = {manifest_json};
export const OBS_DIM = {contract.obs_dim};
export const ACTION_DIM = {contract.action_dim};
export const OUTPUT_MODE = {json.dumps(contract.output_mode)};
export const ACTION_LOW = {_fmt_float(contract.action_low)};
export const ACTION_HIGH = {_fmt_float(contract.action_high)};
export const DYNAMIC_ROUTING = {is_dyn};

const ROUTING_TABLE = {routing_json};
const GOLDEN_PROBES = {probes_json};
const GOLDEN_RAWS = {raws_json};
const GOLDEN_ACTIONS = {actions_json};

function _copysign(x, y) {{
  return Object.is(y, -0) || y < 0 ? -Math.abs(x) : Math.abs(x);
}}
function _degrees(x) {{ return (x * 180.0) / Math.PI; }}
function _radians(x) {{ return (x * Math.PI) / 180.0; }}
function _isInf(x) {{ return !Number.isFinite(x) && !Number.isNaN(x); }}
function _pyMod(a, b) {{ return ((a % b) + b) % b; }}
function _len(x) {{ return x.length; }}
function _sum(arr) {{
  let total = 0.0;
  for (const v of arr) total += v;
  return total;
}}
function _at(arr, idx) {{
  return idx < 0 ? arr[arr.length + idx] : arr[idx];
}}
function _safePow(base, exp) {{
  if (!Number.isFinite(base) || !Number.isFinite(exp)) throw new RangeError("non-finite pow");
  if (Math.abs(exp) > 64.0) throw new RangeError("pow exponent exceeds cap");
  const out = Math.pow(base, exp);
  if (!Number.isFinite(out)) throw new RangeError("non-finite pow result");
  return out;
}}
function _safeRange(a, b, step = 1) {{
  const start = b === undefined ? 0 : a;
  const stop = b === undefined ? a : b;
  const out = [];
  if (step === 0) throw new RangeError("range step must be non-zero");
  for (let i = start; step > 0 ? i < stop : i > stop; i += step) {{
    if (out.length >= 10000) throw new RangeError("range exceeds cap");
    out.push(i);
  }}
  return out;
}}

{header_body}

{deltas_block}

function _computeDynamicWeights(obs) {{
  const m = ACTIVE_DELTAS.length;
  if (m === 0 || !ROUTING_TABLE) return [];
  const d = ROUTING_TABLE.descriptor_dim;
  const q = new Array(d);
  let qMax = 0.0;
  for (let slot = 0; slot < d; slot++) {{
    let acc = 0.0;
    for (let i = slot; i < obs.length; i += d) acc += obs[i];
    const qv = Math.tanh(acc);
    q[slot] = qv === 0.0 ? 0.0 : qv;
    if (Math.abs(q[slot]) > qMax) qMax = Math.abs(q[slot]);
  }}
  const sqrtD = Math.sqrt(d);
  const tau = ROUTING_TABLE.reader_temperature;
  const logits = new Array(m);
  let maxLogit = -Infinity;
  for (let i = 0; i < m; i++) {{
    let z = 0.0;
    if (qMax > 0.0) {{
      const kVec = ROUTING_TABLE.norm_keys[i];
      let dot = 0.0;
      for (let slot = 0; slot < d; slot++) dot += (q[slot] / qMax) * kVec[slot];
      const unitDot = dot / sqrtD;
      z = unitDot === 0.0 ? 0.0 : (unitDot * qMax) / tau;
    }}
    const lv = z + ROUTING_TABLE.log_priors[i];
    logits[i] = lv;
    if (lv > maxLogit) maxLogit = lv;
  }}
  let denom = 0.0;
  const exps = new Array(m);
  for (let i = 0; i < m; i++) {{
    exps[i] = Math.exp(logits[i] - maxLogit);
    denom += exps[i];
  }}
  const bS = ROUTING_TABLE.budget_b_s;
  return exps.map((ev) => bS * (ev / denom));
}}

export function predictRaw(obs) {{
  if (!Array.isArray(obs) || obs.length !== OBS_DIM) {{
    throw new TypeError(`Expected array of length ${{OBS_DIM}}`);
  }}
  const cleanObs = obs.map((v) => {{
    if (typeof v !== "number" || !Number.isFinite(v)) {{
      throw new RangeError("Observation entries must be finite numbers");
    }}
    return v === 0.0 ? 0.0 : v;
  }});
  const base = anchorH0(cleanObs);
  const out = new Array(ACTION_DIM);
  for (let c = 0; c < ACTION_DIM; c++) out[c] = base[c];
  if (ACTIVE_DELTAS.length === 0) return out.map((v) => (v === 0.0 ? 0.0 : v));
  const weights = DYNAMIC_ROUTING ? _computeDynamicWeights(cleanObs) : null;
  for (let i = 0; i < ACTIVE_DELTAS.length; i++) {{
    const [fn, staticW] = ACTIVE_DELTAS[i];
    const w = weights ? weights[i] : staticW;
    const dVec = fn(cleanObs);
    for (let c = 0; c < ACTION_DIM; c++) out[c] += w * dVec[c];
  }}
  return out.map((v) => {{
    if (!Number.isFinite(v)) throw new RangeError("Non-finite composed output");
    return v === 0.0 ? 0.0 : v;
  }});
}}

export function act(obs) {{
  const raw = predictRaw(obs);
  if (OUTPUT_MODE === "continuous") {{
    return raw.map((v) => {{
      const clamped = Math.min(Math.max(v, ACTION_LOW), ACTION_HIGH);
      return clamped === 0.0 ? 0.0 : clamped;
    }});
  }}
  let bestIdx = 0;
  let bestVal = raw[0];
  for (let i = 1; i < ACTION_DIM; i++) {{
    if (raw[i] > bestVal) {{
      bestVal = raw[i];
      bestIdx = i;
    }}
  }}
  return bestIdx;
}}

export function selfTest() {{
  for (let i = 0; i < GOLDEN_PROBES.length; i++) {{
    const gotRaw = predictRaw(GOLDEN_PROBES[i]);
    const expRaw = GOLDEN_RAWS[i];
    for (let c = 0; c < ACTION_DIM; c++) {{
      if (!Number.isFinite(gotRaw[c]) || Math.abs(gotRaw[c] - expRaw[c]) > 1e-9) return false;
    }}
    const gotAct = act(GOLDEN_PROBES[i]);
    const expAct = GOLDEN_ACTIONS[i];
    if (typeof expAct === "number") {{
      if (gotAct !== expAct) return false;
    }} else {{
      for (let c = 0; c < expAct.length; c++) {{
        if (Math.abs(gotAct[c] - expAct[c]) > 1e-9) return false;
      }}
    }}
  }}
  return true;
}}

const _isMain =
  typeof process !== "undefined" &&
  Array.isArray(process.argv) &&
  process.argv[1] &&
  fileURLToPath(import.meta.url) === process.argv[1];

if (_isMain) {{
  const args = process.argv.slice(2);
  const asJson = args.includes("--json");
  if (args.includes("--self-test")) {{
    const ok = selfTest();
    if (asJson) {{
      console.log(JSON.stringify({{
        ok,
        passed: ok,
        target: "js",
        task_name: PROVENANCE_MANIFEST.task_name,
        active_deltas: ACTIVE_DELTAS.length,
        dynamic_routing: DYNAMIC_ROUTING,
        sha256: ARTIFACT_BODY_SHA256,
      }}));
    }} else {{
      console.log(ok ? "SELF-TEST PASSED" : "SELF-TEST FAILED");
    }}
    process.exit(ok ? 0 : 1);
  }}
  const predIdx = args.indexOf("--predict");
  if (predIdx !== -1 && args[predIdx + 1]) {{
    const obs = JSON.parse(args[predIdx + 1]);
    const raw = predictRaw(obs);
    const action = act(obs);
    console.log(JSON.stringify({{ raw, action }}));
    process.exit(0);
  }}
  // Suppress unused import lint while keeping artifact self-verifiable.
  void readFileSync;
}}
"""
    digest = hashlib.sha256(template.encode("utf-8")).hexdigest()
    return template.replace(
        f'export const ARTIFACT_BODY_SHA256 = "{placeholder}";',
        f'export const ARTIFACT_BODY_SHA256 = "{digest}";',
        1,
    )


# ---------------------------------------------------------------------------
# ANSI C99 Single-Header Transpiler (.h)
# ---------------------------------------------------------------------------

_C99_MATH_FN_MAP: Final[dict[str, str]] = {
    "abs": "fabs",
    "fabs": "fabs",
    "acos": "acos",
    "asin": "asin",
    "atan": "atan",
    "atan2": "atan2",
    "ceil": "ceil",
    "copysign": "copysign",
    "cos": "cos",
    "cosh": "cosh",
    "exp": "exp",
    "floor": "floor",
    "hypot": "hypot",
    "log": "log",
    "log10": "log10",
    "log2": "log2",
    "round": "round",
    "sin": "sin",
    "sinh": "sinh",
    "sqrt": "sqrt",
    "tan": "tan",
    "tanh": "tanh",
    "trunc": "trunc",
    "degrees": "_lb_degrees",
    "radians": "_lb_radians",
    "isfinite": "isfinite",
    "isinf": "isinf",
    "isnan": "isnan",
    "pow": "_lb_safe_pow",
    "float": "",
    "int": "(int)",
}

_C99_CONST_MAP: Final[dict[str, str]] = {
    "pi": "LB_PI",
    "e": "LB_E",
    "True": "1.0",
    "False": "0.0",
}


class _C99Transpiler:
    def __init__(self, action_dim: int, obs_dim: int) -> None:
        self._action_dim = action_dim
        self._obs_dim = obs_dim

    def transpile_unit(
        self,
        source_code: str,
        fn_name: str,
        c_export_name: str,
        prefix: str,
    ) -> list[str]:
        tree = _rewrite_throwaway_stores(
            ast.parse(source_code, filename=f"<{fn_name}>", mode="exec")
        )
        entry_fn: ast.FunctionDef | None = None
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == fn_name:
                entry_fn = stmt
                break
        if entry_fn is None:
            raise TranspilationError(f"Entrypoint {fn_name!r} not found during C99 transpilation")

        hoisted_defs: list[tuple[str, ast.FunctionDef]] = []
        hoisted_map: dict[str, str] = {}
        body_without_defs: list[ast.stmt] = []
        for stmt in entry_fn.body:
            if isinstance(stmt, ast.FunctionDef):
                c_nested = f"{prefix}_{stmt.name}"
                hoisted_map[stmt.name] = c_nested
                hoisted_defs.append((c_nested, stmt))
            else:
                body_without_defs.append(stmt)

        emitted: list[str] = []
        for c_nested, nested_ast in hoisted_defs:
            emitted.append(
                self._emit_policy_func(
                    nested_ast.body,
                    param_name=nested_ast.args.args[0].arg,
                    c_name=c_nested,
                    hoisted_map=hoisted_map,
                )
            )
        emitted.append(
            self._emit_policy_func(
                body_without_defs,
                param_name=entry_fn.args.args[0].arg,
                c_name=c_export_name,
                hoisted_map=hoisted_map,
            )
        )
        return emitted

    def _emit_policy_func(
        self,
        stmts: Sequence[ast.stmt],
        *,
        param_name: str,
        c_name: str,
        hoisted_map: dict[str, str],
    ) -> str:
        scalar_vars: list[str] = []
        scalar_seen: set[str] = set()
        array_vars: dict[str, int] = {}
        loop_vars: list[str] = []
        loop_seen: set[str] = set()

        def _reg_scalar(name: str) -> None:
            if name == param_name or name in array_vars or name in scalar_seen:
                return
            scalar_seen.add(name)
            scalar_vars.append(name)

        def _scan(node_list: Sequence[ast.stmt]) -> None:
            for s in node_list:
                if isinstance(s, ast.Assign):
                    if (
                        len(s.targets) == 1
                        and isinstance(s.targets[0], ast.Name)
                        and isinstance(s.value, ast.Call)
                        and isinstance(s.value.func, ast.Name)
                        and s.value.func.id in hoisted_map
                    ):
                        array_vars[s.targets[0].id] = self._action_dim
                        continue
                    if (
                        len(s.targets) == 1
                        and isinstance(s.targets[0], ast.Name)
                        and isinstance(s.value, (ast.List, ast.Tuple))
                    ):
                        array_vars[s.targets[0].id] = len(s.value.elts)
                        continue
                    for tgt in s.targets:
                        for name in _extract_store_names(tgt):
                            _reg_scalar(name)
                elif (isinstance(s, ast.AnnAssign) and s.value is not None) or isinstance(
                    s, ast.AugAssign
                ):
                    for name in _extract_store_names(s.target):
                        _reg_scalar(name)
                elif isinstance(s, ast.If):
                    _scan(s.body)
                    _scan(s.orelse)
                elif isinstance(s, ast.For):
                    if isinstance(s.target, ast.Name) and s.target.id not in loop_seen:
                        loop_seen.add(s.target.id)
                        loop_vars.append(s.target.id)
                    _scan(s.body)
                    _scan(s.orelse)

        _scan(stmts)
        scalar_vars = [v for v in scalar_vars if v not in loop_seen]
        lines = [f"static inline void {c_name}(const double *{param_name}, double *out) {{"]
        lines.append(f"    (void){param_name};")
        for aname, alen in array_vars.items():
            lines.append(f"    double {aname}[{max(1, alen)}] = {{0.0}};")
            lines.append(f"    (void){aname};")
        for vname in scalar_vars:
            lines.append(f"    double {vname} = 0.0;")
            lines.append(f"    (void){vname};")
        for lvar in loop_vars:
            lines.append(f"    int {lvar} = 0;")
            lines.append(f"    (void){lvar};")
        for c_i in range(self._action_dim):
            lines.append(f"    out[{c_i}] = 0.0;")

        for s in stmts:
            lines.extend(
                self._emit_stmt(
                    s,
                    param_name=param_name,
                    hoisted_map=hoisted_map,
                    array_vars=array_vars,
                    indent=1,
                )
            )
        lines.append("}")
        return "\n".join(lines)

    def _emit_stmt(
        self,
        stmt: ast.stmt,
        *,
        param_name: str,
        hoisted_map: dict[str, str],
        array_vars: dict[str, int],
        indent: int,
    ) -> list[str]:
        pad = "    " * indent
        if isinstance(stmt, ast.Pass):
            return []
        if isinstance(stmt, ast.Break):
            return [f"{pad}break;"]
        if isinstance(stmt, ast.Continue):
            return [f"{pad}continue;"]
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return []
            raise TranspilationError(
                f"Unsupported expression statement in C99: {type(stmt.value).__name__}"
            )
        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                return [f"{pad}return;"]
            if isinstance(stmt.value, (ast.List, ast.Tuple)):
                elts = stmt.value.elts
                if len(elts) != self._action_dim:
                    if elts and all(
                        isinstance(e, ast.Constant)
                        and isinstance(e.value, (int, float))
                        and float(e.value) == 0.0
                        for e in elts
                    ):
                        return [f"{pad}out[{i}] = 0.0;" for i in range(self._action_dim)] + [
                            f"{pad}return;"
                        ]
                    raise TranspilationError(
                        f"Return vector length {len(elts)} does not match "
                        f"action_dim {self._action_dim}"
                    )
                out_l = [
                    f"{pad}out[{i}] = {self._emit_expr(e, hoisted_map)};"
                    for i, e in enumerate(elts)
                ]
                out_l.append(f"{pad}return;")
                return out_l
            if isinstance(stmt.value, ast.Name) and stmt.value.id in array_vars:
                out_l = [
                    f"{pad}out[{i}] = {stmt.value.id}[{i}];" for i in range(self._action_dim)
                ]
                out_l.append(f"{pad}return;")
                return out_l
            raise TranspilationError(
                f"Unsupported C99 return expression: {type(stmt.value).__name__}"
            )
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise TranspilationError("Chained assignments unsupported in C99 target")
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name):
                if (
                    isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id in hoisted_map
                ):
                    arg_s = self._emit_expr(stmt.value.args[0], hoisted_map)
                    return [f"{pad}{hoisted_map[stmt.value.func.id]}({arg_s}, {tgt.id});"]
                if isinstance(stmt.value, (ast.List, ast.Tuple)):
                    return [
                        f"{pad}{tgt.id}[{i}] = {self._emit_expr(el, hoisted_map)};"
                        for i, el in enumerate(stmt.value.elts)
                    ]
                return [f"{pad}{tgt.id} = {self._emit_expr(stmt.value, hoisted_map)};"]
            if isinstance(tgt, (ast.Tuple, ast.List)):
                if isinstance(stmt.value, ast.Name):
                    rhs_name = stmt.value.id
                    out_l = []
                    for i, el in enumerate(tgt.elts):
                        if not isinstance(el, ast.Name):
                            raise TranspilationError("Nested unpacking unsupported in C99 target")
                        out_l.append(f"{pad}{el.id} = {rhs_name}[{i}];")
                    return out_l
                if isinstance(stmt.value, (ast.Tuple, ast.List)) and len(stmt.value.elts) == len(
                    tgt.elts
                ):
                    out_l = []
                    for el, val in zip(tgt.elts, stmt.value.elts, strict=True):
                        if not isinstance(el, ast.Name):
                            raise TranspilationError("Nested unpacking unsupported in C99 target")
                        out_l.append(f"{pad}{el.id} = {self._emit_expr(val, hoisted_map)};")
                    return out_l
                raise TranspilationError("Unsupported tuple unpacking RHS in C99 target")
            if isinstance(tgt, ast.Subscript):
                arr = self._emit_expr(tgt.value, hoisted_map)
                idx = self._emit_expr(tgt.slice, hoisted_map)
                return [f"{pad}{arr}[(int)({idx})] = {self._emit_expr(stmt.value, hoisted_map)};"]
            raise TranspilationError(f"Unsupported assignment target in C99: {type(tgt).__name__}")
        if (
            isinstance(stmt, ast.AnnAssign)
            and stmt.value is not None
            and isinstance(stmt.target, ast.Name)
        ):
            return [f"{pad}{stmt.target.id} = {self._emit_expr(stmt.value, hoisted_map)};"]
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            lhs = stmt.target.id
            rhs = self._emit_expr(stmt.value, hoisted_map)
            if isinstance(stmt.op, ast.Pow):
                return [f"{pad}{lhs} = _lb_safe_pow({lhs}, {rhs});"]
            if isinstance(stmt.op, ast.FloorDiv):
                return [f"{pad}{lhs} = floor({lhs} / {rhs});"]
            if isinstance(stmt.op, ast.Mod):
                return [f"{pad}{lhs} = _lb_py_mod({lhs}, {rhs});"]
            return [f"{pad}{lhs} {_binop_symbol(stmt.op)}= {rhs};"]
        if isinstance(stmt, ast.If):
            lines = [f"{pad}if ({self._emit_expr(stmt.test, hoisted_map)}) {{"]
            for s in stmt.body:
                lines.extend(
                    self._emit_stmt(
                        s,
                        param_name=param_name,
                        hoisted_map=hoisted_map,
                        array_vars=array_vars,
                        indent=indent + 1,
                    )
                )
            if stmt.orelse:
                if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
                    nested = self._emit_stmt(
                        stmt.orelse[0],
                        param_name=param_name,
                        hoisted_map=hoisted_map,
                        array_vars=array_vars,
                        indent=indent,
                    )
                    nested[0] = f"{pad}}} else {nested[0].lstrip()}"
                    lines.extend(nested)
                    return lines
                lines.append(f"{pad}}} else {{")
                for s in stmt.orelse:
                    lines.extend(
                        self._emit_stmt(
                            s,
                            param_name=param_name,
                            hoisted_map=hoisted_map,
                            array_vars=array_vars,
                            indent=indent + 1,
                        )
                    )
            lines.append(f"{pad}}}")
            return lines
        if isinstance(stmt, ast.For):
            if (
                isinstance(stmt.target, ast.Name)
                and isinstance(stmt.iter, ast.Call)
                and isinstance(stmt.iter.func, ast.Name)
                and stmt.iter.func.id == "range"
                and 1 <= len(stmt.iter.args) <= 2
            ):
                var = stmt.target.id
                if len(stmt.iter.args) == 1:
                    start_s = "0"
                    stop_s = self._emit_expr(stmt.iter.args[0], hoisted_map)
                else:
                    start_s = self._emit_expr(stmt.iter.args[0], hoisted_map)
                    stop_s = self._emit_expr(stmt.iter.args[1], hoisted_map)
                lines = [
                    f"{pad}for ({var} = (int)({start_s}); {var} < (int)({stop_s}); ++{var}) {{"
                ]
                for s in stmt.body:
                    lines.extend(
                        self._emit_stmt(
                            s,
                            param_name=param_name,
                            hoisted_map=hoisted_map,
                            array_vars=array_vars,
                            indent=indent + 1,
                        )
                    )
                lines.append(f"{pad}}}")
                return lines
            raise TranspilationError("Only simple range() for-loops are supported in C99 target")
        raise TranspilationError(f"Unsupported statement in C99 target: {type(stmt).__name__}")

    def _emit_expr(self, expr: ast.expr, hoisted_map: dict[str, str]) -> str:
        if isinstance(expr, ast.Constant):
            val = expr.value
            if isinstance(val, bool):
                return "1.0" if val else "0.0"
            if isinstance(val, (int, float)):
                return _fmt_float(float(val))
            raise TranspilationError(f"Unsupported C99 constant: {val!r}")
        if isinstance(expr, ast.Name):
            return _C99_CONST_MAP.get(expr.id, expr.id)
        if isinstance(expr, ast.UnaryOp):
            opd = self._emit_expr(expr.operand, hoisted_map)
            if isinstance(expr.op, ast.USub):
                return f"(-({opd}))"
            if isinstance(expr.op, ast.UAdd):
                return f"(+({opd}))"
            if isinstance(expr.op, ast.Not):
                return f"(!({opd}))"
            raise TranspilationError(f"Unsupported C99 UnaryOp: {type(expr.op).__name__}")
        if isinstance(expr, ast.BinOp):
            left = self._emit_expr(expr.left, hoisted_map)
            right = self._emit_expr(expr.right, hoisted_map)
            if isinstance(expr.op, ast.Pow):
                return f"_lb_safe_pow({left}, {right})"
            if isinstance(expr.op, ast.FloorDiv):
                return f"floor(({left}) / ({right}))"
            if isinstance(expr.op, ast.Mod):
                return f"_lb_py_mod({left}, {right})"
            return f"(({left}) {_binop_symbol(expr.op)} ({right}))"
        if isinstance(expr, ast.BoolOp):
            op_c = " && " if isinstance(expr.op, ast.And) else " || "
            inner = op_c.join(f"({self._emit_expr(v, hoisted_map)})" for v in expr.values)
            return f"({inner})"
        if isinstance(expr, ast.IfExp):
            return (
                f"(({self._emit_expr(expr.test, hoisted_map)}) ? "
                f"({self._emit_expr(expr.body, hoisted_map)}) : "
                f"({self._emit_expr(expr.orelse, hoisted_map)}))"
            )
        if isinstance(expr, ast.Compare):
            parts: list[str] = []
            prev = expr.left
            for op, nxt in zip(expr.ops, expr.comparators, strict=True):
                if isinstance(op, ast.Eq):
                    c_op = "=="
                elif isinstance(op, ast.NotEq):
                    c_op = "!="
                else:
                    c_op = _cmp_symbol(op)
                lhs_e = self._emit_expr(prev, hoisted_map)
                rhs_e = self._emit_expr(nxt, hoisted_map)
                parts.append(f"(({lhs_e}) {c_op} ({rhs_e}))")
                prev = nxt
            return "(" + " && ".join(parts) + ")"
        if isinstance(expr, ast.Subscript):
            if isinstance(expr.slice, ast.Slice):
                raise TranspilationError("Slicing is unsupported in C99 target")
            arr = self._emit_expr(expr.value, hoisted_map)
            if isinstance(expr.slice, ast.Constant) and isinstance(expr.slice.value, int):
                idx = expr.slice.value
                if idx < 0:
                    raise TranspilationError("Negative literal indexing unsupported in C99 target")
                return f"{arr}[{idx}]"
            return f"{arr}[(int)({self._emit_expr(expr.slice, hoisted_map)})]"
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
            fname = expr.func.id
            args = [self._emit_expr(a, hoisted_map) for a in expr.args]
            if fname == "min" and len(args) >= 2:
                acc = args[0]
                for item in args[1:]:
                    acc = f"_lb_min({acc}, {item})"
                return acc
            if fname == "max" and len(args) >= 2:
                acc = args[0]
                for item in args[1:]:
                    acc = f"_lb_max({acc}, {item})"
                return acc
            if fname == "float" and len(args) == 1:
                return f"({args[0]})"
            if fname == "int" and len(args) == 1:
                return f"(double)((int)({args[0]}))"
            if _C99_MATH_FN_MAP.get(fname):
                return f"{_C99_MATH_FN_MAP[fname]}({', '.join(args)})"
            raise TranspilationError(f"Unsupported call in C99 target: {fname!r}")
        raise TranspilationError(f"Unsupported C99 expression: {type(expr).__name__}")


def _c_double_array_2d(rows: Sequence[Sequence[float]], indent: str = "    ") -> str:
    formatted = [
        f"{indent}{{ " + ", ".join(_fmt_float(float(v)) for v in row) + " }" for row in rows
    ]
    return ",\n".join(formatted)


def render_c99_header(
    *,
    anchor: AnchorPolicy,
    active_items: Sequence[tuple[str, str, str, float]],
    manifest: dict[str, Any],
    golden_probes: Sequence[Sequence[float]],
    golden_raws: Sequence[Sequence[float]],
    golden_actions: Sequence[int | tuple[float, ...]],
    dynamic_routing: DynamicRoutingTable | None = None,
) -> str:
    """Render a zero-dependency, zero-malloc ANSI C99 single-header (.h) policy artifact."""
    contract = anchor.contract
    transpiler = _C99Transpiler(action_dim=contract.action_dim, obs_dim=contract.obs_dim)
    fn_blocks = transpiler.transpile_unit(
        anchor.source_code,
        anchor.fn_name,
        c_export_name="_lb_anchor_h0",
        prefix="_lb_h0",
    )
    delta_weights: list[str] = []
    delta_calls: list[str] = []
    for idx, (_did, d_src, d_fn, weight) in enumerate(active_items):
        cname = f"_lb_delta_{idx:04d}"
        fn_blocks.extend(
            transpiler.transpile_unit(d_src, d_fn, c_export_name=cname, prefix=f"_lb_d{idx:04d}")
        )
        delta_weights.append(_fmt_float(weight))
        delta_calls.append(f"    {cname}(obs, dvec);")

    n_deltas = len(active_items)
    n_probes = len(golden_probes)
    is_dyn = 1 if dynamic_routing is not None else 0
    is_cont = 1 if contract.output_mode == "continuous" else 0
    head_hash = str(manifest.get("ledger_head_hash", ""))
    placeholder = "0" * 64

    weights_init = ", ".join(delta_weights) if delta_weights else "0.0"
    fn_code = "\n\n".join(fn_blocks)

    if n_deltas > 0:
        static_acc_lines = []
        for idx in range(n_deltas):
            static_acc_lines.append(f"    _lb_delta_{idx:04d}(obs, dvec);")
            w_expr = f"dyn_w[{idx}]" if is_dyn else f"_lb_static_weights[{idx}]"
            static_acc_lines.append(f"    w = {w_expr};")
            static_acc_lines.append(
                "    for (c = 0; c < LOOPBACK_HL_ACTION_DIM; ++c) { out_raw[c] += w * dvec[c]; }"
            )
        eval_deltas_block = "\n".join(static_acc_lines)
    else:
        eval_deltas_block = "    (void)dvec; (void)w; (void)c;"

    if dynamic_routing is not None and n_deltas > 0:
        d_dim = dynamic_routing.descriptor_dim
        log_priors_s = ", ".join(_fmt_float(v) for v in dynamic_routing.log_priors)
        keys_2d = _c_double_array_2d(dynamic_routing.norm_keys)
        routing_block = f"""
static const double _lb_log_priors[{n_deltas}] = {{ {log_priors_s} }};
static const double _lb_norm_keys[{n_deltas}][{d_dim}] = {{
{keys_2d}
}};

static inline void _lb_compute_dynamic_weights(const double *obs, double *out_w) {{
    double q[{d_dim}];
    double q_max = 0.0;
    double logits[{n_deltas}];
    double max_logit = -1e300;
    double exps[{n_deltas}];
    double denom = 0.0;
    double sqrt_d = sqrt((double){d_dim});
    double tau = {_fmt_float(dynamic_routing.reader_temperature)};
    double budget_bs = {_fmt_float(dynamic_routing.budget_b_s)};
    int slot = 0, i = 0;
    for (slot = 0; slot < {d_dim}; ++slot) {{
        double acc = 0.0;
        for (i = slot; i < LOOPBACK_HL_OBS_DIM; i += {d_dim}) {{ acc += obs[i]; }}
        q[slot] = tanh(acc);
        if (q[slot] == 0.0) {{ q[slot] = 0.0; }}
        if (fabs(q[slot]) > q_max) {{ q_max = fabs(q[slot]); }}
    }}
    for (i = 0; i < {n_deltas}; ++i) {{
        double z = 0.0;
        if (q_max > 0.0) {{
            double dot = 0.0;
            double unit_dot = 0.0;
            for (slot = 0; slot < {d_dim}; ++slot) {{
                dot += (q[slot] / q_max) * _lb_norm_keys[i][slot];
            }}
            unit_dot = dot / sqrt_d;
            z = (unit_dot == 0.0) ? 0.0 : (unit_dot * q_max) / tau;
        }}
        logits[i] = z + _lb_log_priors[i];
        if (logits[i] > max_logit) {{ max_logit = logits[i]; }}
    }}
    for (i = 0; i < {n_deltas}; ++i) {{
        exps[i] = exp(logits[i] - max_logit);
        denom += exps[i];
    }}
    for (i = 0; i < {n_deltas}; ++i) {{
        out_w[i] = budget_bs * (exps[i] / denom);
    }}
}}
"""
        dyn_call = (
            f"    double dyn_w[{n_deltas}];\n"
            "    _lb_compute_dynamic_weights(obs, dyn_w);"
        )
    else:
        routing_block = ""
        dyn_call = ""

    probes_2d = _c_double_array_2d(golden_probes)
    raws_2d = _c_double_array_2d(golden_raws)
    if is_cont:
        act_arrays = (
            "static const double _lb_golden_actions["
            + str(n_probes)
            + "][LOOPBACK_HL_ACTION_DIM] = {\n"
            + _c_double_array_2d(
                [a if isinstance(a, (list, tuple)) else [float(a)] for a in golden_actions]
            )
            + "\n};"
        )
        act_check = """        double got_act[LOOPBACK_HL_ACTION_DIM];
        loopback_act_continuous(_lb_golden_probes[p], got_act);
        for (c = 0; c < LOOPBACK_HL_ACTION_DIM; ++c) {
            if (!isfinite(got_act[c]) || fabs(got_act[c] - _lb_golden_actions[p][c]) > 1e-9) {
                return 0;
            }
        }"""
    else:
        ints_s = ", ".join(str(int(a)) if isinstance(a, int) else "0" for a in golden_actions)
        act_arrays = f"static const int _lb_golden_actions[{n_probes}] = {{ {ints_s} }};"
        act_check = """        int got_d = loopback_act_discrete(_lb_golden_probes[p]);
        if (got_d != _lb_golden_actions[p]) {
            return 0;
        }"""

    template = f"""/* Standalone zero-token ANSI C99 policy compiled by loopback-hl 1.1.0.
 * Zero heap allocations, zero external dependencies (requires only -lm).
 * Task: {contract.name} | Ledger Head: {head_hash}
 * License: MIT
 */
#ifndef LOOPBACK_HL_POLICY_H
#define LOOPBACK_HL_POLICY_H

#if defined(LOOPBACK_HL_MAIN) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define LOOPBACK_HL_OBS_DIM {contract.obs_dim}
#define LOOPBACK_HL_ACTION_DIM {contract.action_dim}
#define LOOPBACK_HL_NUM_DELTAS {n_deltas}
#define LOOPBACK_HL_DYNAMIC_ROUTING {is_dyn}
#define LOOPBACK_HL_ACTION_LOW ({_fmt_float(contract.action_low)})
#define LOOPBACK_HL_ACTION_HIGH ({_fmt_float(contract.action_high)})
#define LOOPBACK_HL_ARTIFACT_SHA256 "{placeholder}"
#define LOOPBACK_HL_LEDGER_HEAD_HASH "{head_hash}"

#define LB_PI 3.14159265358979323846
#define LB_E  2.71828182845904523536

static inline double _lb_min(double a, double b) {{ return a < b ? a : b; }}
static inline double _lb_max(double a, double b) {{ return a > b ? a : b; }}
static inline double _lb_degrees(double x) {{ return (x * 180.0) / LB_PI; }}
static inline double _lb_radians(double x) {{ return (x * LB_PI) / 180.0; }}
static inline double _lb_py_mod(double a, double b) {{
    double r = fmod(a, b);
    return (r != 0.0 && ((r < 0.0) != (b < 0.0))) ? (r + b) : r;
}}
static inline double _lb_safe_pow(double base, double exp_v) {{
    if (fabs(exp_v) > 64.0) {{ return 0.0; }}
    return pow(base, exp_v);
}}

{fn_code}

static const double _lb_static_weights[{max(1, n_deltas)}] = {{ {weights_init} }};
{routing_block}
static inline void loopback_predict_raw(const double *obs, double *out_raw) {{
    double dvec[LOOPBACK_HL_ACTION_DIM];
    double w = 0.0;
    int c = 0;
    _lb_anchor_h0(obs, out_raw);
{dyn_call}
{eval_deltas_block}
    for (c = 0; c < LOOPBACK_HL_ACTION_DIM; ++c) {{
        if (out_raw[c] == 0.0) {{ out_raw[c] = 0.0; }}
    }}
}}

static inline void loopback_act_continuous(const double *obs, double *out_action) {{
    double raw[LOOPBACK_HL_ACTION_DIM];
    int c = 0;
    loopback_predict_raw(obs, raw);
    for (c = 0; c < LOOPBACK_HL_ACTION_DIM; ++c) {{
        double v = _lb_min(_lb_max(raw[c], LOOPBACK_HL_ACTION_LOW), LOOPBACK_HL_ACTION_HIGH);
        out_action[c] = (v == 0.0) ? 0.0 : v;
    }}
}}

static inline int loopback_act_discrete(const double *obs) {{
    double raw[LOOPBACK_HL_ACTION_DIM];
    int best_idx = 0;
    int c = 0;
    double best_val = 0.0;
    loopback_predict_raw(obs, raw);
    best_val = raw[0];
    for (c = 1; c < LOOPBACK_HL_ACTION_DIM; ++c) {{
        if (raw[c] > best_val) {{
            best_val = raw[c];
            best_idx = c;
        }}
    }}
    return best_idx;
}}

static const double _lb_golden_probes[{n_probes}][LOOPBACK_HL_OBS_DIM] = {{
{probes_2d}
}};
static const double _lb_golden_raws[{n_probes}][LOOPBACK_HL_ACTION_DIM] = {{
{raws_2d}
}};
{act_arrays}

static inline int loopback_self_test(void) {{
    int p = 0;
    int c = 0;
    for (p = 0; p < {n_probes}; ++p) {{
        double got_raw[LOOPBACK_HL_ACTION_DIM];
        loopback_predict_raw(_lb_golden_probes[p], got_raw);
        for (c = 0; c < LOOPBACK_HL_ACTION_DIM; ++c) {{
            if (!isfinite(got_raw[c]) || fabs(got_raw[c] - _lb_golden_raws[p][c]) > 1e-9) {{
                return 0;
            }}
        }}
{act_check}
    }}
    return 1;
}}

#ifdef LOOPBACK_HL_MAIN
#include <stdio.h>
#include <string.h>
#include <time.h>

int main(int argc, char **argv) {{
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {{
        const long iters = 200000L;
        long i = 0;
        volatile double sink = 0.0;
        double out_raw[LOOPBACK_HL_ACTION_DIM];
        struct timespec t0, t1;
        double ns_per_call = 0.0;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (i = 0; i < iters; ++i) {{
            loopback_predict_raw(_lb_golden_probes[i % {n_probes}], out_raw);
            sink += out_raw[0];
        }}
        clock_gettime(CLOCK_MONOTONIC, &t1);
        ns_per_call = (
            (double)((t1.tv_sec - t0.tv_sec) * 1000000000.0 + (t1.tv_nsec - t0.tv_nsec))
            / (double)iters
        );
        printf(
            "{{\\"iters\\": %ld, \\"ns_per_call\\": %.2f, \\"sink\\": %.6f}}\\n",
            iters,
            ns_per_call,
            (double)sink
        );
        return 0;
    }}
    if (loopback_self_test()) {{
        printf("SELF-TEST PASSED\\n");
        return 0;
    }}
    fprintf(stderr, "SELF-TEST FAILED\\n");
    return 1;
}}
#endif /* LOOPBACK_HL_MAIN */

#endif /* LOOPBACK_HL_POLICY_H */
"""
    digest = hashlib.sha256(template.encode("utf-8")).hexdigest()
    return template.replace(
        f'#define LOOPBACK_HL_ARTIFACT_SHA256 "{placeholder}"',
        f'#define LOOPBACK_HL_ARTIFACT_SHA256 "{digest}"',
        1,
    )
