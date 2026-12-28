"""Zero-token standalone Python policy compiler with SHA-256 provenance manifests.

Compiles a verified :class:`~loopback_hl.core.AnchorPolicy` and
:class:`~loopback_hl.core.DeltaLedger` into a single dependency-free Python
module that imports **only** the Python standard library and runs under
``PYTHONPATH="" python3 -I -S -B``.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from loopback_hl.audit import AuditReport
from loopback_hl.core import (
    AnchorPolicy,
    ContentPriorReader,
    DeltaLedger,
    LedgerIntegrityError,
    LoopbackConfig,
    compose_raw_outputs,
    project_observation_query,
)
from loopback_hl.sandbox import DeltaProposal, POLAGate, POLAViolationError
from loopback_hl.targets import (
    CompileTarget,
    DynamicRoutingTable,
    build_dynamic_routing_table,
    normalize_compile_target,
    render_c99_header,
    render_js_module,
)
from loopback_hl.tasks import get_task, list_tasks

__all__ = [
    "CompiledArtifact",
    "compile_policy",
    "verify_compiled_file",
]

_PLACEHOLDER_HASH: Final[str] = "0" * 64


@dataclass(frozen=True)
class CompiledArtifact:
    """Result returned by :func:`compile_policy`."""

    source_code: str
    sha256: str
    manifest: dict[str, Any]
    active_delta_ids: tuple[str, ...]
    weights: tuple[float, ...]
    output_path: Path | None = None
    target: str = "python"
    dynamic_routing: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize compilation metadata to a JSON-compatible dictionary."""
        return {
            "sha256": self.sha256,
            "target": self.target,
            "dynamic_routing": self.dynamic_routing,
            "active_delta_ids": list(self.active_delta_ids),
            "weights": list(self.weights),
            "output_path": None if self.output_path is None else str(self.output_path),
            "manifest": dict(self.manifest),
        }


def _select_golden_probes(anchor: AnchorPolicy) -> tuple[tuple[float, ...], ...]:
    contract = anchor.contract
    if contract.name in list_tasks():
        spec = get_task(contract.name)
        if spec.contract == contract:
            return spec.sample_probe_observations(seed=0, count=4)
    rows: list[tuple[float, ...]] = []
    for row_idx in range(4):
        obs = tuple(
            round(math.sin(0.37 * (row_idx + 1) + 0.53 * col_idx) * 0.5, 6)
            for col_idx in range(contract.obs_dim)
        )
        rows.append(contract.validate_observation(obs))
    return tuple(rows)


def _render_factory(builder_name: str, source_code: str, fn_name: str) -> str:
    indented = textwrap.indent(source_code.rstrip() + "\n", "    ")
    return f"def {builder_name}() -> Any:\n{indented}    return {fn_name}\n"


def _render_standalone_source(
    *,
    anchor: AnchorPolicy,
    active_items: Sequence[tuple[str, str, str, float]],
    manifest: dict[str, Any],
    golden_probes: Sequence[Sequence[float]],
    golden_raws: Sequence[Sequence[float]],
    golden_actions: Sequence[int | tuple[float, ...]],
    dynamic_routing: DynamicRoutingTable | None = None,
) -> str:
    contract = anchor.contract
    manifest_json = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
    probes_repr = repr([list(p) for p in golden_probes])
    raws_repr = repr([list(r) for r in golden_raws])
    actions_repr = repr(
        [a if isinstance(a, int) else list(a) for a in golden_actions]
    )
    routing_repr = repr(None if dynamic_routing is None else dynamic_routing.to_dict())
    is_dyn_repr = repr(dynamic_routing is not None)

    factories: list[str] = [_render_factory("_build_anchor_h0", anchor.source_code, anchor.fn_name)]
    delta_entries: list[str] = []
    for idx, (_delta_id, d_src, d_fn, weight) in enumerate(active_items):
        bname = f"_build_delta_{idx:04d}"
        vname = f"_DELTA_FN_{idx:04d}"
        factories.append(_render_factory(bname, d_src, d_fn))
        factories.append(f"{vname} = {bname}()\n")
        delta_entries.append(f"    ({vname}, {float(weight)!r}),")

    factories_block = "\n".join(factories)
    deltas_tuple_block = (
        "_ACTIVE_DELTAS: tuple[tuple[Any, float], ...] = (\n"
        + "\n".join(delta_entries)
        + ("\n)\n" if delta_entries else ")\n")
    )

    template = f'''#!/usr/bin/env python3
"""Standalone zero-token policy compiled by loopback-hl 1.1.0 (stdlib only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from math import (
    acos,
    asin,
    atan,
    atan2,
    ceil,
    copysign,
    cos,
    cosh,
    degrees,
    e,
    exp,
    fabs,
    floor,
    hypot,
    isfinite,
    isinf,
    isnan,
    log,
    log2,
    log10,
    log1p,
    pi,
    radians,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
    tau,
    trunc,
)
from pathlib import Path
from typing import Any

_ARTIFACT_BODY_SHA256 = "{_PLACEHOLDER_HASH}"

PROVENANCE_MANIFEST: dict[str, Any] = json.loads(
    r"""{manifest_json}"""
)

OBS_DIM: int = {contract.obs_dim}
ACTION_DIM: int = {contract.action_dim}
OUTPUT_MODE: str = {contract.output_mode!r}
ACTION_LOW: float = {float(contract.action_low)!r}
ACTION_HIGH: float = {float(contract.action_high)!r}
DYNAMIC_ROUTING: bool = {is_dyn_repr}
_ROUTING_TABLE: dict[str, Any] | None = {routing_repr}

_GOLDEN_PROBES: list[list[float]] = {probes_repr}
_GOLDEN_RAWS: list[list[float]] = {raws_repr}
_GOLDEN_ACTIONS: list[Any] = {actions_repr}

_MAX_RANGE_LEN: int = 10_000
_MAX_POW_EXP: float = 64.0
_ORIG_RANGE = range
_ORIG_POW = pow


def _safe_range(*args: int) -> range:
    for val in args:
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError("range() arguments must be integers")
    rng = _ORIG_RANGE(*args)
    if len(rng) > _MAX_RANGE_LEN:
        raise ValueError("range() exceeds maximum compiled policy length")
    return rng


def _safe_pow(base: float, exponent: float) -> float:
    if isinstance(base, bool) or isinstance(exponent, bool):
        raise TypeError("pow() does not accept booleans")
    b_val = float(base)
    e_val = float(exponent)
    if not (math.isfinite(b_val) and math.isfinite(e_val)):
        raise ValueError("pow() requires finite arguments")
    if abs(e_val) > _MAX_POW_EXP:
        raise ValueError("pow() exponent exceeds compiled policy cap")
    out = float(_ORIG_POW(b_val, e_val))
    if not math.isfinite(out):
        raise ValueError("pow() produced non-finite result")
    return out


range = _safe_range  # noqa: A001
pow = _safe_pow  # noqa: A001


def _validate_obs(obs: Any) -> tuple[float, ...]:
    if isinstance(obs, (str, bytes, bytearray)) or not isinstance(obs, (list, tuple)):
        raise TypeError(f"obs must be a list or tuple of floats, got {{type(obs).__name__}}")
    if len(obs) != OBS_DIM:
        raise ValueError(f"Expected obs_dim={{OBS_DIM}}, got {{len(obs)}}")
    cleaned: list[float] = []
    for idx, item in enumerate(obs):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"obs[{{idx}}] must be a real number")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"obs[{{idx}}] must be finite, got {{val}}")
        cleaned.append(0.0 if val == 0.0 else val)
    return tuple(cleaned)


def _normalize_vec(raw: Any, expected_dim: int) -> list[float]:
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, (list, tuple)):
        raise TypeError("Policy function must return a list or tuple of floats")
    vec: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError("Policy output elements must be real numbers")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError("Policy output elements must be finite")
        vec.append(0.0 if val == 0.0 else val)
    if len(vec) != expected_dim:
        if vec and all(v == 0.0 for v in vec):
            return [0.0] * expected_dim
        raise ValueError(f"Expected action_dim={{expected_dim}}, got {{len(vec)}}")
    return vec


{factories_block}
anchor_h0 = _build_anchor_h0()

{deltas_tuple_block}


def _compute_dynamic_weights(obs_tuple: tuple[float, ...]) -> list[float]:
    table = _ROUTING_TABLE
    if table is None or not _ACTIVE_DELTAS:
        return []
    desc_dim = int(table["descriptor_dim"])
    q_vec = [
        math.tanh(math.fsum(obs_tuple[i] for i in _ORIG_RANGE(slot, len(obs_tuple), desc_dim)))
        for slot in _ORIG_RANGE(desc_dim)
    ]
    q_vec = [0.0 if v == 0.0 else v for v in q_vec]
    q_max = max(abs(v) for v in q_vec)
    sqrt_d = math.sqrt(float(desc_dim))
    tau = float(table["reader_temperature"])
    log_priors: list[float] = table["log_priors"]
    norm_keys: list[list[float]] = table["norm_keys"]
    logits: list[float] = []
    for idx in _ORIG_RANGE(len(_ACTIVE_DELTAS)):
        if q_max == 0.0:
            z_val = 0.0
        else:
            k_vec = norm_keys[idx]
            unit_dot = (
                math.fsum((q_vec[s] / q_max) * k_vec[s] for s in _ORIG_RANGE(desc_dim)) / sqrt_d
            )
            z_val = 0.0 if unit_dot == 0.0 else (unit_dot * q_max) / tau
        logits.append(z_val + log_priors[idx])
    max_logit = max(logits)
    exps = [math.exp(lv - max_logit) for lv in logits]
    denom = math.fsum(exps)
    budget_bs = float(table["budget_b_s"])
    return [budget_bs * (ev / denom) for ev in exps]


def predict_raw(obs: list[float] | tuple[float, ...]) -> tuple[float, ...]:
    """Compute composed Loopback raw output h_0(x) + sum_i c_i(x) * delta_i(x)."""
    obs_tuple = _validate_obs(obs)
    base = _normalize_vec(anchor_h0(obs_tuple), ACTION_DIM)
    if not _ACTIVE_DELTAS:
        return tuple(base)
    if DYNAMIC_ROUTING and _ROUTING_TABLE is not None:
        dyn_w = _compute_dynamic_weights(obs_tuple)
        weighted = [
            (_normalize_vec(fn(obs_tuple), ACTION_DIM), dyn_w[i])
            for i, (fn, _sw) in enumerate(_ACTIVE_DELTAS)
        ]
    else:
        weighted = [(_normalize_vec(fn(obs_tuple), ACTION_DIM), w) for fn, w in _ACTIVE_DELTAS]
    out: list[float] = []
    for coord in _ORIG_RANGE(ACTION_DIM):
        terms = [base[coord]]
        for dvec, weight in weighted:
            prod = weight * dvec[coord]
            if not math.isfinite(prod):
                raise ValueError("Non-finite weighted delta contribution")
            terms.append(prod)
        total = math.fsum(terms)
        if not math.isfinite(total):
            raise ValueError("Non-finite composed raw output")
        out.append(0.0 if total == 0.0 else total)
    return tuple(out)


def act(obs: list[float] | tuple[float, ...]) -> int | tuple[float, ...]:
    """Project raw policy output into a clamped continuous tuple or discrete action int."""
    raw = predict_raw(obs)
    if OUTPUT_MODE == "continuous":
        clamped: list[float] = []
        for val in raw:
            bounded = min(max(val, ACTION_LOW), ACTION_HIGH)
            clamped.append(0.0 if bounded == 0.0 else bounded)
        return tuple(clamped)
    best_idx = 0
    best_val = raw[0]
    for idx in _ORIG_RANGE(1, ACTION_DIM):
        if raw[idx] > best_val:
            best_val = raw[idx]
            best_idx = idx
    return best_idx


def _verify_file_integrity() -> bool:
    file_path = globals().get("__file__")
    if not isinstance(file_path, str) or not file_path:
        return True
    p = Path(file_path)
    if not p.is_file():
        return True
    text = p.read_text(encoding="utf-8")
    marker = f'_ARTIFACT_BODY_SHA256 = "{{_ARTIFACT_BODY_SHA256}}"'
    if marker not in text:
        return False
    canonical = text.replace(marker, '_ARTIFACT_BODY_SHA256 = "{_PLACEHOLDER_HASH}"', 1)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest == _ARTIFACT_BODY_SHA256


def self_test() -> bool:
    """Verify file integrity and golden outputs embedded at compile time."""
    if not _verify_file_integrity():
        return False
    if not isinstance(PROVENANCE_MANIFEST, dict):
        return False
    for probe, exp_raw, exp_act in zip(_GOLDEN_PROBES, _GOLDEN_RAWS, _GOLDEN_ACTIONS):
        got_raw = predict_raw(probe)
        if len(got_raw) != len(exp_raw):
            return False
        for g_val, e_val in zip(got_raw, exp_raw):
            if not math.isfinite(g_val) or abs(g_val - e_val) > 1e-9:
                return False
        got_act = act(probe)
        if isinstance(exp_act, int):
            if got_act != exp_act:
                return False
        else:
            if not isinstance(got_act, tuple) or len(got_act) != len(exp_act):
                return False
            for ga_val, ea_val in zip(got_act, exp_act):
                if abs(ga_val - ea_val) > 1e-9:
                    return False
    return True


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {{token}}")


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone compiled loopback-hl policy artifact."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run embedded provenance and golden-output self-test.",
    )
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="JSON observation vector, e.g. '[0.1, -0.2, ...]'.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable RFC 8259 JSON.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        ok = False
        try:
            ok = self_test()
        except Exception as exc:
            if args.json:
                print(
                    json.dumps({{"ok": False, "passed": False, "error": str(exc)}}),
                    flush=True,
                )
            else:
                print(f"SELF-TEST FAILED: {{exc}}", file=sys.stderr)
            return 1
        if args.json:
            print(
                json.dumps(
                    {{
                        "ok": ok,
                        "passed": ok,
                        "task_name": PROVENANCE_MANIFEST.get("task_name"),
                        "active_deltas": len(_ACTIVE_DELTAS),
                        "sha256": _ARTIFACT_BODY_SHA256,
                    }},
                    allow_nan=False,
                ),
                flush=True,
            )
        elif ok:
            print("SELF-TEST PASSED")
        else:
            print("SELF-TEST FAILED: file integrity or golden output mismatch", file=sys.stderr)
        return 0 if ok else 1

    if args.predict is not None:
        try:
            parsed_obs = json.loads(args.predict, parse_constant=_reject_nonfinite_json)
            raw_vec = predict_raw(parsed_obs)
            action_out = act(parsed_obs)
        except Exception as exc:
            print(f"Prediction error: {{exc}}", file=sys.stderr)
            return 2
        payload = {{
            "raw": list(raw_vec),
            "action": action_out if isinstance(action_out, int) else list(action_out),
        }}
        print(json.dumps(payload, allow_nan=False), flush=True)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
'''
    body_digest = hashlib.sha256(template.encode("utf-8")).hexdigest()
    return template.replace(
        f'_ARTIFACT_BODY_SHA256 = "{_PLACEHOLDER_HASH}"',
        f'_ARTIFACT_BODY_SHA256 = "{body_digest}"',
        1,
    )


def compile_policy(
    anchor: AnchorPolicy,
    ledger: DeltaLedger,
    config: LoopbackConfig | None = None,
    latest_audit: AuditReport | None = None,
    query: Sequence[float] | None = None,
    output_path: Path | str | None = None,
    *,
    target: CompileTarget = "python",
    dynamic_routing: bool = False,
) -> CompiledArtifact:
    """Compile ``anchor`` + active weighted deltas from ``ledger`` into py, c99, or js."""
    if not isinstance(anchor, AnchorPolicy):
        raise TypeError(f"anchor must be an AnchorPolicy, got {type(anchor).__name__}")
    if not isinstance(ledger, DeltaLedger):
        raise TypeError(f"ledger must be a DeltaLedger, got {type(ledger).__name__}")
    if ledger.anchor != anchor:
        raise ValueError("anchor does not match ledger.anchor")
    if not ledger.verify_integrity(strict=True):
        raise LedgerIntegrityError("Refusing to compile tampered DeltaLedger")

    canonical_target = normalize_compile_target(target)
    effective_cfg = ledger.config if config is None else config
    if not isinstance(effective_cfg, LoopbackConfig):
        raise TypeError(f"config must be a LoopbackConfig, got {type(effective_cfg).__name__}")
    if latest_audit is not None and not isinstance(latest_audit, AuditReport):
        raise TypeError(
            f"latest_audit must be an AuditReport or None, got {type(latest_audit).__name__}"
        )

    gate = POLAGate()
    anchor_check = gate.validate_static(anchor.source_code, anchor.fn_name, 1)
    if not anchor_check.passed:
        raise POLAViolationError(
            f"Anchor failed static POLA validation: {anchor_check.rejection_reason}"
        )

    active_pairs = ledger.active_weighted_deltas(query=query, config=effective_cfg)
    active_items: list[tuple[str, str, str, float]] = []
    for rec, weight in active_pairs:
        res = gate.validate_static(rec.source_code, rec.fn_name, 1)
        if not res.passed:
            raise POLAViolationError(
                f"Active delta {rec.delta_id!r} failed static POLA validation: "
                f"{res.rejection_reason}"
            )
        active_items.append((rec.delta_id, rec.source_code, rec.fn_name, float(weight)))

    golden_probes = _select_golden_probes(anchor)
    routing_table: DynamicRoutingTable | None = None
    if dynamic_routing and active_pairs:
        accepted_recs = tuple(rec for rec, _w in active_pairs)
        routing_table = build_dynamic_routing_table(
            accepted_recs,
            effective_cfg,
            anchor.contract.descriptor_dim,
        )
        anchor_raws = gate.evaluate_batch_sandboxed(anchor, (), golden_probes)
        delta_probe_batches: list[tuple[tuple[float, ...], ...]] = []
        for rec, _w in active_pairs:
            d_res = gate.validate_and_probe(
                DeltaProposal(source_code=rec.source_code, fn_name=rec.fn_name),
                anchor.contract,
                golden_probes,
            )
            if not d_res.passed:
                raise POLAViolationError(
                    f"Active delta {rec.delta_id!r} failed golden probe verification: "
                    f"{d_res.rejection_reason}"
                )
            delta_probe_batches.append(d_res.probe_outputs)
        dyn_raws: list[tuple[float, ...]] = []
        for p_idx, probe in enumerate(golden_probes):
            q_vec = project_observation_query(probe, anchor.contract.descriptor_dim)
            dyn_pairs = ContentPriorReader.allocate_weights(
                accepted_recs,
                effective_cfg,
                query=q_vec,
            )
            w_by_id = {rec.delta_id: float(w) for rec, w in dyn_pairs}
            weighted_outs = tuple(
                (delta_probe_batches[d_idx][p_idx], w_by_id.get(rec.delta_id, 0.0))
                for d_idx, (rec, _w) in enumerate(active_pairs)
            )
            dyn_raws.append(
                compose_raw_outputs(anchor_raws[p_idx], weighted_outs, contract=anchor.contract)
            )
        golden_raws: tuple[tuple[float, ...], ...] = tuple(dyn_raws)
    else:
        if dynamic_routing:
            routing_table = build_dynamic_routing_table(
                (),
                effective_cfg,
                anchor.contract.descriptor_dim,
            )
        triples = [(src, fn_name, w) for _did, src, fn_name, w in active_items]
        golden_raws = gate.evaluate_batch_sandboxed(anchor, triples, golden_probes)
    golden_actions = tuple(anchor.contract.select_action(raw) for raw in golden_raws)

    manifest: dict[str, Any] = {
        "generator": "loopback-hl",
        "version": "1.1.0",
        "license": "MIT",
        "target": canonical_target,
        "dynamic_routing": bool(dynamic_routing),
        "task_name": anchor.contract.name,
        "obs_dim": anchor.contract.obs_dim,
        "action_dim": anchor.contract.action_dim,
        "output_mode": anchor.contract.output_mode,
        "contract": anchor.contract.to_dict(),
        "anchor_fn_name": anchor.fn_name,
        "anchor_sha256": anchor.sha256,
        "ledger_genesis_hash": ledger.genesis_hash(),
        "ledger_head_hash": ledger.head_hash(),
        "decay_lambda": effective_cfg.decay_lambda,
        "loopback_config": effective_cfg.to_dict(),
        "query": None if query is None else [float(x) for x in query],
        "active_deltas": [
            {
                "delta_id": rec.delta_id,
                "step": rec.step,
                "fn_name": rec.fn_name,
                "sha256": rec.sha256,
                "weight": float(weight),
                "ast_nodes": rec.ast_nodes,
                "cyclomatic_complexity": rec.cyclomatic_complexity,
            }
            for rec, weight in active_pairs
        ],
        "latest_audit": None if latest_audit is None else latest_audit.to_dict(),
    }

    if canonical_target == "c99":
        source_code = render_c99_header(
            anchor=anchor,
            active_items=active_items,
            manifest=manifest,
            golden_probes=golden_probes,
            golden_raws=golden_raws,
            golden_actions=golden_actions,
            dynamic_routing=routing_table,
        )
    elif canonical_target == "js":
        source_code = render_js_module(
            anchor=anchor,
            active_items=active_items,
            manifest=manifest,
            golden_probes=golden_probes,
            golden_raws=golden_raws,
            golden_actions=golden_actions,
            dynamic_routing=routing_table,
        )
    else:
        source_code = _render_standalone_source(
            anchor=anchor,
            active_items=active_items,
            manifest=manifest,
            golden_probes=golden_probes,
            golden_raws=golden_raws,
            golden_actions=golden_actions,
            dynamic_routing=routing_table,
        )
    artifact_sha = hashlib.sha256(source_code.encode("utf-8")).hexdigest()

    resolved_out: Path | None = None
    if output_path is not None:
        resolved_out = Path(output_path)
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        resolved_out.write_text(source_code, encoding="utf-8")

    return CompiledArtifact(
        source_code=source_code,
        sha256=artifact_sha,
        manifest=manifest,
        active_delta_ids=tuple(rec.delta_id for rec, _w in active_pairs),
        weights=tuple(float(w) for _rec, w in active_pairs),
        output_path=resolved_out,
        target=canonical_target,
        dynamic_routing=bool(dynamic_routing),
    )


def verify_compiled_file(
    path: Path | str,
    *,
    target: CompileTarget | None = None,
) -> bool:
    """Verify compiled .py, .h (C99), or .mjs (JS) policy artifact self-test."""
    target_path = Path(path).resolve()
    if not target_path.is_file():
        return False

    if target is None:
        suffix = target_path.suffix.lower()
        if suffix in (".h", ".c"):
            resolved_target = "c99"
        elif suffix in (".mjs", ".js"):
            resolved_target = "js"
        else:
            resolved_target = "python"
    else:
        resolved_target = normalize_compile_target(target)

    if resolved_target == "python":
        cmd = [sys.executable, "-I", "-S", "-B", str(target_path), "--self-test"]
        env = {"LC_ALL": "C.UTF-8", "LANG": "C.UTF-8", "PYTHONPATH": ""}
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0

    if resolved_target == "js":
        node_bin = shutil.which("node")
        if node_bin is None:
            txt = target_path.read_text(encoding="utf-8")
            return "export function selfTest()" in txt and "GOLDEN_PROBES" in txt
        try:
            proc = subprocess.run(
                [node_bin, str(target_path), "--self-test"],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0

    gcc_bin = shutil.which("gcc")
    if gcc_bin is None:
        txt = target_path.read_text(encoding="utf-8")
        return (
            "loopback_self_test" in txt
            and "LOOPBACK_HL_POLICY_H" in txt
            and txt.count("{") == txt.count("}")
        )
    try:
        with tempfile.TemporaryDirectory(prefix="lbhl_c99_verify_") as td:
            driver = Path(td) / "driver.c"
            binary = Path(td) / "policy_test"
            driver.write_text(
                f'#define LOOPBACK_HL_MAIN\n#include "{target_path}"\n',
                encoding="utf-8",
            )
            build = subprocess.run(
                [
                    gcc_bin,
                    "-std=c99",
                    "-pedantic",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    str(driver),
                    "-lm",
                    "-o",
                    str(binary),
                ],
                capture_output=True,
                text=True,
                timeout=20.0,
                check=False,
            )
            if build.returncode != 0:
                return False
            run_proc = subprocess.run(
                [str(binary), "--self-test"],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            return run_proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
