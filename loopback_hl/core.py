"""Loopback depth-memory core for executable Heuristic Learning policies.

Implements an independent clean-room adaptation of the anchor-separated residual
depth-memory equations of Ouyang et al. (arXiv:2611.07226v1, Eqs. 10-16) together
with append-only cryptographic audit ledgers and reversible rollback transitions
inspired by Krier (arXiv:2612.04545v2):

- Separate immutable anchor path (a = 1): baseline policy h_0(x) and TaskContract.
- Append-only pure residual delta ledger (chi = 1): isolated updates delta_i(x)
  linked by a domain-separated SHA-256 parent_hash chain with non-destructive
  ROLLED_BACK transitions.
- Geometric decay schedule:
      c^0_{s,i} = lambda^{floor((s + 1) / K) - floor(i / K)},
      B_s = sum_{i=0}^s c^0_{s,i} < K * lambda / (1 - lambda)  for 0 < lambda < 1,
  with lambda = 1 recovering Plain-Loop HL (B_s = s + 1).
- Content-prior softmax reader with complexity-budget pruning:
      pi_{s,i} = softmax_i(z_{s,i} + log c^0_{s,i}),   c_{s,i} = B_s * pi_{s,i}.
"""

from __future__ import annotations

import copy
import hashlib
import json
import keyword
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias, overload

OutputMode: TypeAlias = Literal["continuous", "discrete_logits"]

_GENESIS_DOMAIN: Final[str] = "loopback_hl.genesis.v1"
_RECORD_DOMAIN: Final[str] = "loopback_hl.delta_record.v1"
_LEDGER_SCHEMA_VERSION: Final[int] = 1
_MAX_FINITE_LOGIT_CLAMP: Final[float] = 1e300
_HEX_LOWER_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")

__all__ = [
    "AnchorPolicy",
    "ContentPriorReader",
    "ContractViolationError",
    "DeltaLedger",
    "DeltaRecord",
    "DeltaStatus",
    "GeometricDecay",
    "LedgerIntegrityError",
    "LoopbackConfig",
    "LoopbackCoreError",
    "OutputMode",
    "TaskContract",
    "compose_callable_policy",
    "compose_dynamic_policy",
    "compose_dynamic_raw_policy",
    "compose_raw_outputs",
    "compose_raw_policy",
    "compute_genesis_hash",
    "project_observation_query",
]


class LoopbackCoreError(ValueError):
    """Base error for Loopback core validation and integrity failures."""


class ContractViolationError(LoopbackCoreError):
    """Raised when an observation, raw output, or contract bound violates TaskContract."""


class LedgerIntegrityError(LoopbackCoreError):
    """Raised when SHA-256 or cryptographic parent-hash chain verification fails."""


def _utc_now_iso() -> str:
    """Return current UTC timestamp formatted as an ISO-8601 string with trailing Z."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_safe_identifier(name: object) -> bool:
    """Return True iff name is a valid non-keyword Python identifier without leading '_'."""
    return (
        isinstance(name, str)
        and bool(name)
        and name.isidentifier()
        and not keyword.iskeyword(name)
        and not name.startswith("_")
    )


def _is_sha256_hex(value: object) -> bool:
    """Return True iff value is a 64-character lowercase hexadecimal SHA-256 digest."""
    return (
        isinstance(value, str) and len(value) == 64 and all(ch in _HEX_LOWER_CHARS for ch in value)
    )


def _require_sha256_hex(value: object, field_name: str) -> str:
    """Validate that value is a non-empty 64-lowercase-hex SHA-256 string."""
    if not isinstance(value, str) or not _is_sha256_hex(value):
        raise LedgerIntegrityError(
            f"{field_name} must be a 64-character lowercase hex SHA-256 digest, got {value!r}"
        )
    return value


def _disambiguate_id(base_id: str, existing_ids: set[str]) -> str:
    """Disambiguate an auto-generated record identifier against existing ledger IDs."""
    if base_id not in existing_ids:
        return base_id
    suffix = 1
    while f"{base_id}_{suffix}" in existing_ids:
        suffix += 1
    return f"{base_id}_{suffix}"


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    error_cls: type[ValueError] = ValueError,
) -> int:
    """Validate that value is an integer (explicitly rejecting bool) >= min_value."""
    if isinstance(value, bool):
        raise error_cls(f"{name} must be an integer, got bool")
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise error_cls(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_finite_float(
    value: object,
    name: str,
    *,
    error_cls: type[ValueError] = ValueError,
) -> float:
    """Validate that value is a finite real int/float (rejecting bool, NaN, Inf)."""
    if isinstance(value, bool):
        raise error_cls(f"{name} must be a finite real number, got bool")
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float or int, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise error_cls(f"{name} must be finite, got {value!r}")
    return 0.0 if fval == 0.0 else fval


def _require_float_sequence(
    values: object,
    name: str,
    *,
    expected_len: int | None = None,
    min_len: int = 0,
    error_cls: type[ValueError] = ValueError,
) -> tuple[float, ...]:
    """Validate a finite numeric sequence (rejecting str/bytes, bool, NaN, Inf)."""
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise error_cls(f"{name} must be a numeric sequence, got {type(values).__name__}")
    if len(values) < min_len:
        raise error_cls(f"{name} must have length >= {min_len}, got {len(values)}")
    if expected_len is not None and len(values) != expected_len:
        raise error_cls(f"{name} must have length {expected_len}, got {len(values)}")
    result: list[float] = []
    for idx, item in enumerate(values):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise error_cls(
                f"{name}[{idx}] must be a finite real number, got {type(item).__name__}"
            )
        fval = float(item)
        if not math.isfinite(fval):
            raise error_cls(f"{name}[{idx}] must be finite, got {item!r}")
        result.append(0.0 if fval == 0.0 else fval)
    return tuple(result)


def _normalize_json_value(value: Any, path: str = "metadata") -> Any:
    """Deep-copy and validate strictly JSON-compatible data without NaN/Inf or non-str keys."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains non-finite float: {value!r}")
        return 0.0 if value == 0.0 else value
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be str, got {type(key).__name__}")
            normalized[key] = _normalize_json_value(item, f"{path}.{key}")
        return normalized
    raise TypeError(f"{path} contains non-JSON-serializable value of type {type(value).__name__}")


def _canonical_json(payload: Any) -> str:
    """Serialize payload deterministically to compact sorted-key ASCII JSON."""
    clean = _normalize_json_value(payload, "payload")
    return json.dumps(
        clean,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


@dataclass(frozen=True)
class TaskContract:
    """Immutable input/output schema and projection contract for a control or decision task."""

    name: str
    obs_dim: int
    action_dim: int
    output_mode: OutputMode
    action_low: float = -1.0
    action_high: float = 1.0
    descriptor_dim: int = 8
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("TaskContract.name must be a non-empty string")
        _require_int(self.obs_dim, "obs_dim", min_value=1, error_cls=ContractViolationError)
        _require_int(self.action_dim, "action_dim", min_value=1, error_cls=ContractViolationError)
        if self.output_mode not in ("continuous", "discrete_logits"):
            raise ContractViolationError(
                f"output_mode must be 'continuous' or 'discrete_logits', got {self.output_mode!r}"
            )
        low = _require_finite_float(self.action_low, "action_low", error_cls=ContractViolationError)
        high = _require_finite_float(
            self.action_high, "action_high", error_cls=ContractViolationError
        )
        if low > high:
            raise ContractViolationError(f"action_low ({low}) must be <= action_high ({high})")
        object.__setattr__(self, "action_low", low)
        object.__setattr__(self, "action_high", high)
        _require_int(
            self.descriptor_dim,
            "descriptor_dim",
            min_value=1,
            error_cls=ContractViolationError,
        )
        if not isinstance(self.description, str):
            raise TypeError(f"description must be a str, got {type(self.description).__name__}")

    def validate_observation(self, obs: Sequence[float]) -> tuple[float, ...]:
        """Validate an observation vector against obs_dim and finiteness requirements."""
        return _require_float_sequence(
            obs,
            "obs",
            expected_len=self.obs_dim,
            error_cls=ContractViolationError,
        )

    def project_output(self, raw: Sequence[float]) -> tuple[float, ...]:
        """Validate raw policy output and clamp continuous actions to [action_low, action_high]."""
        vec = _require_float_sequence(
            raw,
            "raw",
            expected_len=self.action_dim,
            error_cls=ContractViolationError,
        )
        if self.output_mode == "continuous":
            clamped: list[float] = []
            for val in vec:
                bounded = min(max(val, self.action_low), self.action_high)
                clamped.append(0.0 if bounded == 0.0 else bounded)
            return tuple(clamped)
        return vec

    def select_action(self, raw: Sequence[float]) -> int | tuple[float, ...]:
        """Project raw policy output into an executable continuous tuple or discrete action int."""
        projected = self.project_output(raw)
        if self.output_mode == "continuous":
            return projected
        best_idx = 0
        best_val = projected[0]
        for idx in range(1, len(projected)):
            if projected[idx] > best_val:
                best_val = projected[idx]
                best_idx = idx
        return best_idx

    def to_dict(self) -> dict[str, Any]:
        """Serialize TaskContract to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "output_mode": self.output_mode,
            "action_low": self.action_low,
            "action_high": self.action_high,
            "descriptor_dim": self.descriptor_dim,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskContract:
        """Reconstruct and validate a TaskContract from a dictionary."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for TaskContract, got {type(data).__name__}")
        try:
            return cls(
                name=data["name"],
                obs_dim=data["obs_dim"],
                action_dim=data["action_dim"],
                output_mode=data["output_mode"],
                action_low=data.get("action_low", -1.0),
                action_high=data.get("action_high", 1.0),
                descriptor_dim=data.get("descriptor_dim", 8),
                description=data.get("description", ""),
            )
        except KeyError as exc:
            raise ValueError(f"Missing required TaskContract field: {exc}") from exc


@dataclass(frozen=True)
class AnchorPolicy:
    """Frozen baseline policy h_0 on a separate unweighted identity path (a = 1)."""

    contract: TaskContract
    source_code: str
    fn_name: str = "anchor_h0"
    sha256: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.contract, TaskContract):
            raise TypeError(
                f"AnchorPolicy.contract must be a TaskContract, got {type(self.contract).__name__}"
            )
        if not isinstance(self.source_code, str) or not self.source_code.strip():
            raise ValueError("AnchorPolicy.source_code must be a non-empty string")
        if not _is_safe_identifier(self.fn_name):
            raise ValueError(
                "AnchorPolicy.fn_name must be a valid non-keyword identifier without leading '_', "
                f"got {self.fn_name!r}"
            )
        if not isinstance(self.sha256, str):
            raise TypeError(f"AnchorPolicy.sha256 must be a str, got {type(self.sha256).__name__}")
        expected = self.compute_sha256()
        if self.sha256 == "":
            object.__setattr__(self, "sha256", expected)
        elif self.sha256 != expected:
            raise ValueError(
                f"AnchorPolicy sha256 mismatch: expected {expected}, got {self.sha256!r}"
            )

    def compute_sha256(self) -> str:
        """Compute UTF-8 SHA-256 hex digest of source_code."""
        if not isinstance(self.source_code, str):
            raise TypeError(
                f"AnchorPolicy.source_code must be a str, got {type(self.source_code).__name__}"
            )
        return hashlib.sha256(self.source_code.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize AnchorPolicy to a JSON-compatible dictionary."""
        return {
            "contract": self.contract.to_dict(),
            "source_code": self.source_code,
            "fn_name": self.fn_name,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnchorPolicy:
        """Reconstruct and verify an AnchorPolicy from a dictionary."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for AnchorPolicy, got {type(data).__name__}")
        try:
            raw_contract = data["contract"]
            raw_source = data["source_code"]
        except KeyError as exc:
            raise ValueError(f"Missing required AnchorPolicy field: {exc}") from exc
        return cls(
            contract=TaskContract.from_dict(raw_contract),
            source_code=raw_source,
            fn_name=data.get("fn_name", "anchor_h0"),
            sha256=data.get("sha256", ""),
        )


class DeltaStatus(str, Enum):
    """Lifecycle status of an entry recorded in the append-only DeltaLedger."""

    ACCEPTED = "ACCEPTED"
    REJECTED_POLA = "REJECTED_POLA"
    REJECTED_DETERMINISM = "REJECTED_DETERMINISM"
    REJECTED_AUDIT = "REJECTED_AUDIT"
    ROLLED_BACK = "ROLLED_BACK"
    PRUNED = "PRUNED"


_VALIDATED_CODE_STATUSES: Final[frozenset[DeltaStatus]] = frozenset(
    {
        DeltaStatus.ACCEPTED,
        DeltaStatus.ROLLED_BACK,
        DeltaStatus.PRUNED,
    }
)


@dataclass(frozen=True)
class DeltaRecord:
    """Immutable append-only record for a pure residual delta proposal or rollback event."""

    delta_id: str
    step: int
    source_code: str
    fn_name: str
    sha256: str
    descriptor: tuple[float, ...]
    ast_nodes: int
    cyclomatic_complexity: int
    train_score_diff: float
    clean_score: float
    robustness_score: float
    brittleness_gap: float
    status: DeltaStatus
    created_at_utc: str
    parent_hash: str
    rationale: str = ""
    rejection_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.delta_id, str) or not self.delta_id.strip():
            raise ValueError("delta_id must be a non-empty string")
        _require_int(self.step, "step", min_value=0)

        raw_status: object = self.status
        if isinstance(raw_status, DeltaStatus):
            status_enum = raw_status
        elif isinstance(raw_status, str):
            status_enum = DeltaStatus(raw_status)
            object.__setattr__(self, "status", status_enum)
        else:
            raise TypeError(f"status must be a DeltaStatus or str, got {type(raw_status).__name__}")

        if not isinstance(self.source_code, str):
            raise TypeError(f"source_code must be a str, got {type(self.source_code).__name__}")
        if not isinstance(self.fn_name, str) or not self.fn_name:
            raise ValueError("fn_name must be a non-empty string")

        if status_enum in _VALIDATED_CODE_STATUSES:
            if not self.source_code.strip():
                raise ValueError(f"source_code cannot be empty for status {status_enum.value}")
            if not _is_safe_identifier(self.fn_name):
                raise ValueError(
                    "fn_name must be a valid non-keyword identifier without leading '_' "
                    f"for status {status_enum.value}, got {self.fn_name!r}"
                )

        if not isinstance(self.sha256, str):
            raise TypeError(f"sha256 must be a str, got {type(self.sha256).__name__}")
        expected_sha = self.compute_source_sha256()
        if self.sha256 == "":
            object.__setattr__(self, "sha256", expected_sha)
        elif self.sha256 != expected_sha:
            raise ValueError(
                f"DeltaRecord sha256 mismatch: expected {expected_sha}, got {self.sha256!r}"
            )

        min_desc_len = 1 if status_enum == DeltaStatus.ACCEPTED else 0
        norm_desc = _require_float_sequence(
            self.descriptor,
            "descriptor",
            min_len=min_desc_len,
        )
        object.__setattr__(self, "descriptor", norm_desc)

        _require_int(self.ast_nodes, "ast_nodes", min_value=0)
        min_complexity = 1 if status_enum in _VALIDATED_CODE_STATUSES else 0
        _require_int(
            self.cyclomatic_complexity,
            "cyclomatic_complexity",
            min_value=min_complexity,
        )

        object.__setattr__(
            self,
            "train_score_diff",
            _require_finite_float(self.train_score_diff, "train_score_diff"),
        )
        object.__setattr__(
            self,
            "clean_score",
            _require_finite_float(self.clean_score, "clean_score"),
        )
        object.__setattr__(
            self,
            "robustness_score",
            _require_finite_float(self.robustness_score, "robustness_score"),
        )
        object.__setattr__(
            self,
            "brittleness_gap",
            _require_finite_float(self.brittleness_gap, "brittleness_gap"),
        )

        if not isinstance(self.created_at_utc, str) or not self.created_at_utc.strip():
            raise ValueError("created_at_utc must be a non-empty string")
        if not isinstance(self.parent_hash, str):
            raise TypeError(f"parent_hash must be a str, got {type(self.parent_hash).__name__}")
        if not isinstance(self.rationale, str):
            raise TypeError(f"rationale must be a str, got {type(self.rationale).__name__}")
        if self.rejection_reason is not None and not isinstance(self.rejection_reason, str):
            raise TypeError(
                f"rejection_reason must be str or None, got {type(self.rejection_reason).__name__}"
            )
        if not isinstance(self.metadata, Mapping):
            raise TypeError(f"metadata must be a Mapping, got {type(self.metadata).__name__}")
        clean_meta: dict[str, Any] = _normalize_json_value(dict(self.metadata), "metadata")
        object.__setattr__(self, "metadata", clean_meta)

    def compute_source_sha256(self) -> str:
        """Compute UTF-8 SHA-256 hex digest of source_code."""
        if not isinstance(self.source_code, str):
            raise TypeError(
                f"DeltaRecord.source_code must be a str, got {type(self.source_code).__name__}"
            )
        return hashlib.sha256(self.source_code.encode("utf-8")).hexdigest()

    def compute_record_hash(self) -> str:
        """Compute domain-separated canonical SHA-256 digest over all 18 record fields."""
        if not isinstance(self.delta_id, str) or not self.delta_id.strip():
            raise ValueError("delta_id must be a non-empty string")
        if not isinstance(self.fn_name, str) or not self.fn_name:
            raise ValueError("fn_name must be a non-empty string")
        if not isinstance(self.source_code, str):
            raise TypeError("source_code must be a str")
        if not isinstance(self.sha256, str):
            raise TypeError("sha256 must be a str")
        if not isinstance(self.created_at_utc, str) or not self.created_at_utc.strip():
            raise ValueError("created_at_utc must be a non-empty string")
        if not isinstance(self.parent_hash, str):
            raise TypeError("parent_hash must be a str")
        if not isinstance(self.rationale, str):
            raise TypeError("rationale must be a str")
        if self.rejection_reason is not None and not isinstance(self.rejection_reason, str):
            raise TypeError("rejection_reason must be str or None")
        raw_meta: object = self.metadata
        if not isinstance(raw_meta, Mapping):
            raise TypeError("metadata must be a Mapping")
        raw_status: object = self.status
        if isinstance(raw_status, DeltaStatus):
            status_val = raw_status.value
        elif isinstance(raw_status, str):
            status_val = DeltaStatus(raw_status).value
        else:
            raise TypeError("status must be a DeltaStatus")

        payload = {
            "domain": _RECORD_DOMAIN,
            "ast_nodes": _require_int(self.ast_nodes, "ast_nodes", min_value=0),
            "brittleness_gap": _require_finite_float(self.brittleness_gap, "brittleness_gap"),
            "clean_score": _require_finite_float(self.clean_score, "clean_score"),
            "created_at_utc": self.created_at_utc,
            "cyclomatic_complexity": _require_int(
                self.cyclomatic_complexity, "cyclomatic_complexity", min_value=0
            ),
            "delta_id": self.delta_id,
            "descriptor": list(_require_float_sequence(self.descriptor, "descriptor")),
            "fn_name": self.fn_name,
            "metadata": self.metadata,
            "parent_hash": self.parent_hash,
            "rationale": self.rationale,
            "rejection_reason": self.rejection_reason,
            "robustness_score": _require_finite_float(self.robustness_score, "robustness_score"),
            "sha256": self.sha256,
            "source_code": self.source_code,
            "status": status_val,
            "step": _require_int(self.step, "step", min_value=0),
            "train_score_diff": _require_finite_float(self.train_score_diff, "train_score_diff"),
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    @property
    def record_hash(self) -> str:
        """Return canonical SHA-256 record hash linking into the next record's parent_hash."""
        return self.compute_record_hash()

    def to_dict(self) -> dict[str, Any]:
        """Serialize DeltaRecord to a JSON-compatible dictionary."""
        return {
            "delta_id": self.delta_id,
            "step": self.step,
            "source_code": self.source_code,
            "fn_name": self.fn_name,
            "sha256": self.sha256,
            "descriptor": list(self.descriptor),
            "ast_nodes": self.ast_nodes,
            "cyclomatic_complexity": self.cyclomatic_complexity,
            "train_score_diff": self.train_score_diff,
            "clean_score": self.clean_score,
            "robustness_score": self.robustness_score,
            "brittleness_gap": self.brittleness_gap,
            "status": self.status.value,
            "created_at_utc": self.created_at_utc,
            "parent_hash": self.parent_hash,
            "rationale": self.rationale,
            "rejection_reason": self.rejection_reason,
            "metadata": copy.deepcopy(self.metadata),
            "record_hash": self.compute_record_hash(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DeltaRecord:
        """Reconstruct and cryptographically validate a DeltaRecord from a dictionary."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for DeltaRecord, got {type(data).__name__}")
        expected_source_sha = _require_sha256_hex(data.get("sha256"), "DeltaRecord.sha256")
        try:
            raw_descriptor = data["descriptor"]
            if isinstance(raw_descriptor, (str, bytes, bytearray)) or not isinstance(
                raw_descriptor, Sequence
            ):
                raise ValueError(
                    f"descriptor must be a numeric sequence, got {type(raw_descriptor).__name__}"
                )
            raw_status = data["status"]
            if not isinstance(raw_status, (str, DeltaStatus)):
                raise TypeError(f"status must be a str, got {type(raw_status).__name__}")
            record = cls(
                delta_id=data["delta_id"],
                step=data["step"],
                source_code=data["source_code"],
                fn_name=data["fn_name"],
                sha256=expected_source_sha,
                descriptor=tuple(raw_descriptor),
                ast_nodes=data["ast_nodes"],
                cyclomatic_complexity=data["cyclomatic_complexity"],
                train_score_diff=data["train_score_diff"],
                clean_score=data["clean_score"],
                robustness_score=data["robustness_score"],
                brittleness_gap=data["brittleness_gap"],
                status=DeltaStatus(raw_status),
                created_at_utc=data["created_at_utc"],
                parent_hash=data["parent_hash"],
                rationale=data.get("rationale", ""),
                rejection_reason=data.get("rejection_reason"),
                metadata=data.get("metadata", {}),
            )
        except KeyError as exc:
            raise LedgerIntegrityError(
                f"Serialized DeltaRecord is missing required field: {exc}"
            ) from exc
        except LoopbackCoreError:
            raise
        except ValueError as exc:
            if "sha256 mismatch" in str(exc):
                raise LedgerIntegrityError(str(exc)) from exc
            raise
        stored_record_hash = data.get("record_hash")
        if stored_record_hash is not None:
            checked_hash = _require_sha256_hex(stored_record_hash, "DeltaRecord.record_hash")
            actual_hash = record.compute_record_hash()
            if checked_hash != actual_hash:
                raise LedgerIntegrityError(
                    f"DeltaRecord record_hash mismatch for {record.delta_id!r}: "
                    f"expected {actual_hash}, got {checked_hash!r}"
                )
        return record


@dataclass(frozen=True)
class LoopbackConfig:
    """Hyperparameters governing Loopback geometric decay, content reader, and budgets."""

    decay_lambda: float = 0.75
    block_size_k: int = 1
    reader_temperature: float = 1.0
    rms_eps: float = 1e-6
    max_active_deltas: int = 8
    max_total_complexity: int = 64

    def __post_init__(self) -> None:
        lam = _require_finite_float(self.decay_lambda, "decay_lambda")
        if not (0.0 < lam <= 1.0):
            raise ValueError(f"decay_lambda must be in (0.0, 1.0], got {lam}")
        object.__setattr__(self, "decay_lambda", lam)

        _require_int(self.block_size_k, "block_size_k", min_value=1)

        tau = _require_finite_float(self.reader_temperature, "reader_temperature")
        if tau <= 0.0:
            raise ValueError(f"reader_temperature must be > 0.0, got {tau}")
        object.__setattr__(self, "reader_temperature", tau)

        eps = _require_finite_float(self.rms_eps, "rms_eps")
        if eps <= 0.0:
            raise ValueError(f"rms_eps must be > 0.0, got {eps}")
        object.__setattr__(self, "rms_eps", eps)

        _require_int(self.max_active_deltas, "max_active_deltas", min_value=1)
        _require_int(self.max_total_complexity, "max_total_complexity", min_value=1)

    def to_dict(self) -> dict[str, Any]:
        """Serialize LoopbackConfig to a JSON-compatible dictionary."""
        return {
            "decay_lambda": self.decay_lambda,
            "block_size_k": self.block_size_k,
            "reader_temperature": self.reader_temperature,
            "rms_eps": self.rms_eps,
            "max_active_deltas": self.max_active_deltas,
            "max_total_complexity": self.max_total_complexity,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LoopbackConfig:
        """Reconstruct and validate a LoopbackConfig from a dictionary."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for LoopbackConfig, got {type(data).__name__}")
        return cls(
            decay_lambda=data.get("decay_lambda", 0.75),
            block_size_k=data.get("block_size_k", 1),
            reader_temperature=data.get("reader_temperature", 1.0),
            rms_eps=data.get("rms_eps", 1e-6),
            max_active_deltas=data.get("max_active_deltas", 8),
            max_total_complexity=data.get("max_total_complexity", 64),
        )


class GeometricDecay:
    """Loopback geometric decay prior schedule and update-weight bound B_s (Eq. 15)."""

    @staticmethod
    def prior_weights(num_accepted: int, config: LoopbackConfig) -> tuple[float, ...]:
        """Compute c^0_{s,i} = lambda^{floor((s+1)/K) - floor(i/K)} for 0 <= i <= s."""
        m = _require_int(num_accepted, "num_accepted", min_value=0)
        if not isinstance(config, LoopbackConfig):
            raise TypeError(f"config must be a LoopbackConfig, got {type(config).__name__}")
        if m == 0:
            return ()
        lam = config.decay_lambda
        if lam == 1.0:
            return (1.0,) * m
        k_size = config.block_size_k
        head_block = m // k_size
        return tuple(float(lam ** (head_block - (idx // k_size))) for idx in range(m))

    @staticmethod
    def total_weight_bound(num_accepted: int, config: LoopbackConfig) -> float:
        """Compute B_s = sum_{i=0}^s c^0_{s,i} (returns 0.0 when num_accepted == 0)."""
        priors = GeometricDecay.prior_weights(num_accepted, config)
        if not priors:
            return 0.0
        return float(math.fsum(priors))

    @staticmethod
    def asymptotic_upper_bound(config: LoopbackConfig) -> float:
        """Return sup_{R >= 1} B_{KR - 1} = K * lambda / (1 - lambda), or inf for lambda = 1."""
        if not isinstance(config, LoopbackConfig):
            raise TypeError(f"config must be a LoopbackConfig, got {type(config).__name__}")
        if config.decay_lambda == 1.0:
            return math.inf
        return (config.block_size_k * config.decay_lambda) / (1.0 - config.decay_lambda)


class ContentPriorReader:
    """Content-prior softmax reader and complexity-budget allocator (Eq. 16)."""

    @staticmethod
    def allocate_weights(
        deltas: Sequence[DeltaRecord],
        config: LoopbackConfig,
        query: Sequence[float] | None = None,
    ) -> tuple[tuple[DeltaRecord, float], ...]:
        """Select active ACCEPTED deltas within budget and allocate weights summing to B_s."""
        if not isinstance(config, LoopbackConfig):
            raise TypeError(f"config must be a LoopbackConfig, got {type(config).__name__}")
        raw_deltas: object = deltas
        if isinstance(raw_deltas, (str, bytes, bytearray)) or not isinstance(raw_deltas, Sequence):
            raise TypeError(
                f"deltas must be a Sequence of DeltaRecord, got {type(raw_deltas).__name__}"
            )
        for idx, rec_obj in enumerate(raw_deltas):
            if not isinstance(rec_obj, DeltaRecord):
                raise TypeError(
                    f"deltas[{idx}] must be a DeltaRecord, got {type(rec_obj).__name__}"
                )

        q_vec: tuple[float, ...] = ()
        if query is not None:
            q_vec = _require_float_sequence(query, "query", min_len=1)

        accepted = [rec for rec in deltas if rec.status == DeltaStatus.ACCEPTED]
        if not accepted:
            return ()

        desc_dim = len(accepted[0].descriptor)
        if desc_dim < 1:
            raise ValueError("ACCEPTED DeltaRecord descriptor must have length >= 1")
        for rec in accepted:
            if len(rec.descriptor) != desc_dim:
                raise ValueError(
                    f"Inconsistent descriptor dimensions in ACCEPTED deltas: "
                    f"expected {desc_dim}, got {len(rec.descriptor)} on {rec.delta_id!r}"
                )
            if rec.cyclomatic_complexity < 1:
                raise ValueError(
                    f"ACCEPTED delta {rec.delta_id!r} must have cyclomatic_complexity >= 1"
                )

        if query is not None and len(q_vec) != desc_dim:
            raise ValueError(
                f"Query dimension ({len(q_vec)}) does not match descriptor dimension ({desc_dim})"
            )

        m = len(accepted)
        k_size = config.block_size_k
        head_block = m // k_size
        priors = GeometricDecay.prior_weights(m, config)
        budget_b_s = float(math.fsum(priors))

        zero_query = (query is None) or all(val == 0.0 for val in q_vec)
        if zero_query:
            z_scores = [0.0] * m
        else:
            sqrt_d = math.sqrt(float(desc_dim))
            sqrt_eps = math.sqrt(config.rms_eps)
            tau = config.reader_temperature
            q_max = max(abs(val) for val in q_vec)
            q_unit = [val / q_max for val in q_vec]
            z_scores = []
            for rec in accepted:
                phi = rec.descriptor
                max_abs = max(abs(coord) for coord in phi)
                if max_abs == 0.0:
                    k_vec = [0.0] * desc_dim
                else:
                    # Scale-invariant, overflow-proof RMS normalization across (0, DBL_MAX].
                    u_vec = [coord / max_abs for coord in phi]
                    rms_u = math.hypot(math.hypot(*u_vec) / sqrt_d, sqrt_eps / max_abs)
                    k_vec = [val / rms_u for val in u_vec]

                # Cauchy-Schwarz bounds unit_dot in [-sqrt(d), +sqrt(d)], preventing fsum overflow.
                unit_dot = math.fsum(qu * kv for qu, kv in zip(q_unit, k_vec, strict=True)) / sqrt_d
                if unit_dot == 0.0:
                    z_val = 0.0
                elif q_max > 1.0 and tau >= 1.0:
                    z_val = unit_dot * (q_max / tau)
                else:
                    z_val = (unit_dot * q_max) / tau
                if not math.isfinite(z_val) or abs(z_val) > _MAX_FINITE_LOGIT_CLAMP:
                    z_val = math.copysign(_MAX_FINITE_LOGIT_CLAMP, unit_dot)
                z_scores.append(z_val)

        log_lambda = math.log(config.decay_lambda)
        logits = [z_scores[idx] + (head_block - (idx // k_size)) * log_lambda for idx in range(m)]

        # Greedy selection by descending weight/logit, breaking ties toward more recent index i.
        ranked_indices = sorted(
            range(m),
            key=lambda idx: (logits[idx], idx),
            reverse=True,
        )
        selected_indices: list[int] = []
        used_complexity = 0
        for idx in ranked_indices:
            if len(selected_indices) >= config.max_active_deltas:
                break
            cost = accepted[idx].cyclomatic_complexity
            if used_complexity + cost <= config.max_total_complexity:
                selected_indices.append(idx)
                used_complexity += cost

        if not selected_indices:
            return ()

        # Restore chronological accepted order.
        selected_indices.sort()

        # Exact 0-ULP prior preservation when query is zero and all accepted deltas remain active.
        if zero_query and len(selected_indices) == m:
            return tuple((accepted[idx], priors[idx]) for idx in selected_indices)

        # Post-selection max-shifted log-sum-exp renormalization so sum_{i in A} c_{s,i} = B_s.
        max_logit = max(logits[idx] for idx in selected_indices)
        exp_vals = [math.exp(logits[idx] - max_logit) for idx in selected_indices]
        denom = math.fsum(exp_vals)
        return tuple(
            (accepted[idx], budget_b_s * (exp_val / denom))
            for idx, exp_val in zip(selected_indices, exp_vals, strict=True)
        )


def compute_genesis_hash(anchor: AnchorPolicy) -> str:
    """Compute domain-separated deterministic SHA-256 genesis hash binding AnchorPolicy."""
    if not isinstance(anchor, AnchorPolicy):
        raise TypeError(f"anchor must be an AnchorPolicy, got {type(anchor).__name__}")
    payload = {
        "domain": _GENESIS_DOMAIN,
        "anchor_fn_name": anchor.fn_name,
        "anchor_sha256": anchor.compute_sha256(),
        "contract": anchor.contract.to_dict(),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _validate_deactivation_target(
    rec: DeltaRecord,
    active_accepted_ids: set[str],
) -> tuple[str | None, str | None]:
    """Validate ROLLED_BACK / PRUNED target reference against currently active ACCEPTED IDs.

    Returns ``(target_id, None)`` when valid (with ``target_id`` None if no active delta
    is deactivated, e.g., standalone proposal-time ``PRUNED``), or ``(None, error_reason)``
    when the target metadata is missing, malformed, or does not match an active ACCEPTED ID.
    """
    if rec.status not in (DeltaStatus.ROLLED_BACK, DeltaStatus.PRUNED):
        return None, None
    raw_meta: object = rec.metadata
    if not isinstance(raw_meta, Mapping):
        return None, f"Record {rec.delta_id!r} metadata must be a Mapping"

    has_rb = "rollback_of" in rec.metadata
    has_tgt = "target_delta_id" in rec.metadata

    if rec.status == DeltaStatus.PRUNED and not has_rb and not has_tgt:
        return None, None

    if not has_rb and not has_tgt:
        return (
            None,
            f"ROLLED_BACK record {rec.delta_id!r} must specify metadata['rollback_of'] "
            "or metadata['target_delta_id']",
        )

    rb_val = rec.metadata.get("rollback_of")
    tgt_val = rec.metadata.get("target_delta_id")

    if has_rb and (not isinstance(rb_val, str) or not rb_val.strip()):
        return (
            None,
            f"{rec.status.value} record {rec.delta_id!r} has invalid non-empty string "
            f"rollback_of: {rb_val!r}",
        )
    if has_tgt and (not isinstance(tgt_val, str) or not tgt_val.strip()):
        return (
            None,
            f"{rec.status.value} record {rec.delta_id!r} has invalid non-empty string "
            f"target_delta_id: {tgt_val!r}",
        )
    if has_rb and has_tgt and rb_val != tgt_val:
        return (
            None,
            f"{rec.status.value} record {rec.delta_id!r} has conflicting rollback_of "
            f"({rb_val!r}) and target_delta_id ({tgt_val!r})",
        )

    target_id = rb_val if has_rb else tgt_val
    if not isinstance(target_id, str):
        return None, f"{rec.status.value} record {rec.delta_id!r} target must be a str"
    if target_id not in active_accepted_ids:
        return (
            None,
            f"{rec.status.value} record {rec.delta_id!r} references target {target_id!r}, "
            "which is not a currently active ACCEPTED delta",
        )
    return target_id, None


class DeltaLedger:
    """Append-only cryptographic ledger of pure residual policy deltas and rollbacks."""

    def __init__(
        self,
        anchor: AnchorPolicy,
        config: LoopbackConfig = LoopbackConfig(),
    ) -> None:
        if not isinstance(anchor, AnchorPolicy):
            raise TypeError(f"anchor must be an AnchorPolicy, got {type(anchor).__name__}")
        if not isinstance(config, LoopbackConfig):
            raise TypeError(f"config must be a LoopbackConfig, got {type(config).__name__}")
        if anchor.sha256 != anchor.compute_sha256():
            raise LedgerIntegrityError("AnchorPolicy sha256 does not match source_code")
        self._anchor: AnchorPolicy = anchor
        self._config: LoopbackConfig = config
        self._genesis_hash: str = compute_genesis_hash(anchor)
        self._records: list[DeltaRecord] = []
        self._record_hashes: list[str] = []
        self._head_hash: str = self._genesis_hash

    @property
    def anchor(self) -> AnchorPolicy:
        """Return immutable AnchorPolicy h_0."""
        return self._anchor

    @property
    def config(self) -> LoopbackConfig:
        """Return default LoopbackConfig associated with this ledger."""
        return self._config

    @property
    def records(self) -> tuple[DeltaRecord, ...]:
        """Return immutable chronological tuple of all recorded events."""
        return tuple(self._records)

    def genesis_hash(self) -> str:
        """Return genesis SHA-256 hash derived from AnchorPolicy and TaskContract."""
        return self._genesis_hash

    def head_hash(self) -> str:
        """Return SHA-256 hash of the latest record, or genesis_hash when empty."""
        return self._head_hash

    def accepted_deltas(self) -> tuple[DeltaRecord, ...]:
        """Return currently active ACCEPTED records after replaying ROLLED_BACK/PRUNED events."""
        active: list[DeltaRecord] = []
        for rec in self._records:
            if rec.status == DeltaStatus.ACCEPTED:
                active.append(rec)
            elif rec.status in (DeltaStatus.ROLLED_BACK, DeltaStatus.PRUNED):
                target_id = rec.metadata.get("rollback_of") or rec.metadata.get("target_delta_id")
                if isinstance(target_id, str) and target_id:
                    for idx in range(len(active) - 1, -1, -1):
                        if active[idx].delta_id == target_id:
                            active.pop(idx)
                            break
        return tuple(active)

    def active_weighted_deltas(
        self,
        query: Sequence[float] | None = None,
        *,
        config: LoopbackConfig | None = None,
    ) -> tuple[tuple[DeltaRecord, float], ...]:
        """Allocate Loopback weights across active ACCEPTED deltas."""
        effective_cfg = self._config if config is None else config
        if not isinstance(effective_cfg, LoopbackConfig):
            raise TypeError(f"config must be a LoopbackConfig, got {type(effective_cfg).__name__}")
        return ContentPriorReader.allocate_weights(
            self.accepted_deltas(),
            effective_cfg,
            query=query,
        )

    def active_complexity(
        self,
        query: Sequence[float] | None = None,
        *,
        config: LoopbackConfig | None = None,
    ) -> int:
        """Return total McCabe cyclomatic complexity across currently selected active deltas."""
        effective_cfg = self._config if config is None else config
        if not isinstance(effective_cfg, LoopbackConfig):
            raise TypeError(f"config must be a LoopbackConfig, got {type(effective_cfg).__name__}")
        return sum(
            rec.cyclomatic_complexity
            for rec, _weight in self.active_weighted_deltas(query=query, config=effective_cfg)
        )

    def remaining_complexity_budget(
        self,
        query: Sequence[float] | None = None,
        *,
        config: LoopbackConfig | None = None,
    ) -> int:
        """Return remaining cyclomatic complexity budget under config.max_total_complexity."""
        effective_cfg = self._config if config is None else config
        if not isinstance(effective_cfg, LoopbackConfig):
            raise TypeError(f"config must be a LoopbackConfig, got {type(effective_cfg).__name__}")
        return max(
            0,
            effective_cfg.max_total_complexity
            - self.active_complexity(query=query, config=effective_cfg),
        )

    def _check_integrity_error(self) -> str | None:
        """Return None when ledger is completely intact, or a descriptive error reason."""
        try:
            cfg_obj: object = self._config
            if not isinstance(cfg_obj, LoopbackConfig):
                return "Ledger config is not a LoopbackConfig"
            anchor_obj: object = self._anchor
            if not isinstance(anchor_obj, AnchorPolicy):
                return "Ledger anchor is not an AnchorPolicy"
            contract_obj: object = anchor_obj.contract
            if not isinstance(contract_obj, TaskContract):
                return "AnchorPolicy contract is not a TaskContract"
            if TaskContract.from_dict(contract_obj.to_dict()) != contract_obj:
                return "AnchorPolicy TaskContract failed validation"
            if not isinstance(anchor_obj.source_code, str) or not anchor_obj.source_code.strip():
                return "AnchorPolicy source_code must be a non-empty string"
            if not _is_safe_identifier(anchor_obj.fn_name):
                return f"AnchorPolicy fn_name {anchor_obj.fn_name!r} is invalid"
            if not _is_sha256_hex(anchor_obj.sha256):
                return "AnchorPolicy sha256 is not a valid 64-hex SHA-256 digest"
            if anchor_obj.compute_sha256() != anchor_obj.sha256:
                return "AnchorPolicy sha256 mismatch against source_code"
            if not _is_sha256_hex(self._genesis_hash):
                return "Ledger genesis_hash is not a valid 64-hex SHA-256 digest"
            if not _is_sha256_hex(self._head_hash):
                return "Ledger head_hash is not a valid 64-hex SHA-256 digest"
            expected_genesis = compute_genesis_hash(anchor_obj)
            if expected_genesis != self._genesis_hash:
                return "Ledger genesis_hash mismatch against AnchorPolicy"
            records_obj: object = self._records
            hashes_obj: object = self._record_hashes
            if not isinstance(records_obj, list) or not isinstance(hashes_obj, list):
                return "Internal ledger record storage corrupted"
            if len(self._records) != len(self._record_hashes):
                return "Internal record list length diverges from record_hashes length"

            expected_parent = expected_genesis
            seen_ids: set[str] = set()
            active_accepted_ids: set[str] = set()
            for idx, rec in enumerate(self._records):
                rec_obj: object = rec
                if not isinstance(rec_obj, DeltaRecord):
                    return f"Record at index {idx} is not a DeltaRecord"
                if not isinstance(rec_obj.delta_id, str) or not rec_obj.delta_id.strip():
                    return f"Invalid delta_id at index {idx}"
                if rec_obj.delta_id in seen_ids:
                    return f"Duplicate delta_id {rec_obj.delta_id!r} at index {idx}"
                seen_ids.add(rec_obj.delta_id)
                rec_status_obj: object = rec_obj.status
                if not isinstance(rec_status_obj, DeltaStatus):
                    return f"Invalid status on record {rec_obj.delta_id!r} at index {idx}"
                if not isinstance(rec_obj.source_code, str) or not _is_sha256_hex(rec_obj.sha256):
                    return f"Invalid source_code or sha256 on record {rec_obj.delta_id!r}"
                if rec_obj.status in _VALIDATED_CODE_STATUSES:
                    if not rec_obj.source_code.strip():
                        return f"Empty source_code on {rec_obj.status.value} record at index {idx}"
                    if not _is_safe_identifier(rec_obj.fn_name):
                        return f"Unsafe fn_name on {rec_obj.status.value} record at index {idx}"
                    if (
                        isinstance(rec_obj.cyclomatic_complexity, bool)
                        or not isinstance(rec_obj.cyclomatic_complexity, int)
                        or rec_obj.cyclomatic_complexity < 1
                    ):
                        return f"Invalid cyclomatic_complexity on record {rec_obj.delta_id!r}"
                if rec_obj.compute_source_sha256() != rec_obj.sha256:
                    return f"Source sha256 mismatch on record {rec_obj.delta_id!r} at index {idx}"
                if rec_obj.parent_hash != expected_parent:
                    return (
                        f"parent_hash chain broken at index {idx} ({rec_obj.delta_id!r}): "
                        f"expected {expected_parent}, got {rec_obj.parent_hash!r}"
                    )
                if rec_obj.status == DeltaStatus.ACCEPTED:
                    if len(rec_obj.descriptor) != anchor_obj.contract.descriptor_dim:
                        return (
                            f"Descriptor dimension mismatch on ACCEPTED record "
                            f"{rec_obj.delta_id!r}: expected {anchor_obj.contract.descriptor_dim}, "
                            f"got {len(rec_obj.descriptor)}"
                        )
                    active_accepted_ids.add(rec_obj.delta_id)
                elif rec_obj.status in (DeltaStatus.ROLLED_BACK, DeltaStatus.PRUNED):
                    deactivated_id, target_err = _validate_deactivation_target(
                        rec_obj, active_accepted_ids
                    )
                    if target_err is not None:
                        return target_err
                    if deactivated_id is not None:
                        active_accepted_ids.remove(deactivated_id)

                stored_hash_idx = self._record_hashes[idx]
                if not _is_sha256_hex(stored_hash_idx):
                    return f"Stored record hash at index {idx} is not a valid 64-hex digest"
                actual_hash = rec_obj.compute_record_hash()
                if actual_hash != stored_hash_idx:
                    return (
                        f"Record content hash mismatch at index {idx} ({rec_obj.delta_id!r}): "
                        f"expected {stored_hash_idx}, got {actual_hash}"
                    )
                expected_parent = actual_hash

            if expected_parent != self._head_hash:
                return (
                    f"Ledger head_hash mismatch: expected {expected_parent}, "
                    f"got {self._head_hash!r}"
                )
        except (LoopbackCoreError, ValueError, TypeError, AttributeError, KeyError) as exc:
            return f"Integrity validation exception: {exc}"
        return None

    def verify_integrity(self, strict: bool = False) -> bool:
        """Verify SHA-256 digests, record hashes, and parent_hash chain across the ledger.

        Returns False on tamper when strict=False, or raises LedgerIntegrityError when strict=True.
        """
        reason = self._check_integrity_error()
        if reason is not None:
            if strict:
                raise LedgerIntegrityError(reason)
            return False
        return True

    @overload
    def append(self, record: DeltaRecord) -> DeltaRecord: ...

    @overload
    def append(
        self,
        record: None = None,
        *,
        source_code: str,
        delta_id: str | None = None,
        step: int | None = None,
        fn_name: str = "delta",
        sha256: str = "",
        descriptor: Sequence[float] | None = None,
        ast_nodes: int = 0,
        cyclomatic_complexity: int = 1,
        train_score_diff: float = 0.0,
        clean_score: float = 0.0,
        robustness_score: float = 0.0,
        brittleness_gap: float = 0.0,
        status: DeltaStatus = DeltaStatus.ACCEPTED,
        created_at_utc: str | None = None,
        parent_hash: str | None = None,
        rationale: str = "",
        rejection_reason: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> DeltaRecord: ...

    def append(
        self,
        record: DeltaRecord | None = None,
        *,
        source_code: str | None = None,
        delta_id: str | None = None,
        step: int | None = None,
        fn_name: str = "delta",
        sha256: str = "",
        descriptor: Sequence[float] | None = None,
        ast_nodes: int = 0,
        cyclomatic_complexity: int = 1,
        train_score_diff: float = 0.0,
        clean_score: float = 0.0,
        robustness_score: float = 0.0,
        brittleness_gap: float = 0.0,
        status: DeltaStatus = DeltaStatus.ACCEPTED,
        created_at_utc: str | None = None,
        parent_hash: str | None = None,
        rationale: str = "",
        rejection_reason: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> DeltaRecord:
        """Append a verified or rejected DeltaRecord to the hash-chained ledger."""
        self.verify_integrity(strict=True)
        existing_ids = {rec.delta_id for rec in self._records}

        if record is not None:
            if not isinstance(record, DeltaRecord):
                raise TypeError(f"record must be a DeltaRecord, got {type(record).__name__}")
            if source_code is not None or delta_id is not None or step is not None:
                raise ValueError(
                    "Cannot pass both a DeltaRecord instance and keyword construction fields"
                )
            if record.parent_hash == "":
                built = replace(record, parent_hash=self._head_hash)
            elif record.parent_hash != self._head_hash:
                raise LedgerIntegrityError(
                    f"DeltaRecord parent_hash mismatch: expected {self._head_hash}, "
                    f"got {record.parent_hash!r}"
                )
            else:
                built = record
        else:
            if source_code is None:
                raise ValueError("append() requires either a DeltaRecord or source_code=...")
            next_index = len(self._records)
            effective_id = (
                _disambiguate_id(f"delta_{next_index:04d}", existing_ids)
                if delta_id is None
                else delta_id
            )
            effective_step = next_index if step is None else step
            effective_desc = (
                (0.0,) * self._anchor.contract.descriptor_dim
                if descriptor is None
                else tuple(_require_float_sequence(descriptor, "descriptor"))
            )
            effective_ts = _utc_now_iso() if created_at_utc is None else created_at_utc
            if parent_hash is None or parent_hash == "":
                effective_parent = self._head_hash
            elif parent_hash != self._head_hash:
                raise LedgerIntegrityError(
                    f"parent_hash mismatch: expected {self._head_hash}, got {parent_hash!r}"
                )
            else:
                effective_parent = parent_hash
            effective_meta = {} if metadata is None else dict(metadata)

            built = DeltaRecord(
                delta_id=effective_id,
                step=effective_step,
                source_code=source_code,
                fn_name=fn_name,
                sha256=sha256,
                descriptor=effective_desc,
                ast_nodes=ast_nodes,
                cyclomatic_complexity=cyclomatic_complexity,
                train_score_diff=train_score_diff,
                clean_score=clean_score,
                robustness_score=robustness_score,
                brittleness_gap=brittleness_gap,
                status=status,
                created_at_utc=effective_ts,
                parent_hash=effective_parent,
                rationale=rationale,
                rejection_reason=rejection_reason,
                metadata=effective_meta,
            )

        if (
            built.status == DeltaStatus.ACCEPTED
            and len(built.descriptor) != self._anchor.contract.descriptor_dim
        ):
            raise ContractViolationError(
                f"ACCEPTED delta descriptor dimension ({len(built.descriptor)}) must match "
                f"contract.descriptor_dim ({self._anchor.contract.descriptor_dim})"
            )

        if built.delta_id in existing_ids:
            raise LedgerIntegrityError(f"Duplicate delta_id in ledger: {built.delta_id!r}")

        if built.status in (DeltaStatus.ROLLED_BACK, DeltaStatus.PRUNED):
            active_accepted_ids = {rec.delta_id for rec in self.accepted_deltas()}
            _deactivated, target_err = _validate_deactivation_target(built, active_accepted_ids)
            if target_err is not None:
                raise LedgerIntegrityError(target_err)

        rec_hash = built.compute_record_hash()
        self._records.append(built)
        self._record_hashes.append(rec_hash)
        self._head_hash = rec_hash
        return built

    def rollback_last_accepted(self, reason: str) -> DeltaRecord | None:
        """Non-destructively append a ROLLED_BACK event deactivating the latest ACCEPTED delta."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Rollback reason must be a non-empty string")
        self.verify_integrity(strict=True)

        current_accepted = self.accepted_deltas()
        if not current_accepted:
            return None

        target = current_accepted[-1]
        next_idx = len(self._records)
        existing_ids = {rec.delta_id for rec in self._records}
        rb_id = _disambiguate_id(f"rollback_{next_idx:04d}_{target.delta_id}", existing_ids)
        base_meta = copy.deepcopy(target.metadata)
        base_meta.pop("target_delta_id", None)
        rb_meta: dict[str, Any] = {
            **base_meta,
            "rollback_of": target.delta_id,
            "rollback_target_step": target.step,
            "rollback_reason": reason,
        }
        rb_record = DeltaRecord(
            delta_id=rb_id,
            step=next_idx,
            source_code=target.source_code,
            fn_name=target.fn_name,
            sha256=target.sha256,
            descriptor=target.descriptor,
            ast_nodes=target.ast_nodes,
            cyclomatic_complexity=target.cyclomatic_complexity,
            train_score_diff=target.train_score_diff,
            clean_score=target.clean_score,
            robustness_score=target.robustness_score,
            brittleness_gap=target.brittleness_gap,
            status=DeltaStatus.ROLLED_BACK,
            created_at_utc=_utc_now_iso(),
            parent_hash=self._head_hash,
            rationale=target.rationale,
            rejection_reason=reason,
            metadata=rb_meta,
        )
        rec_hash = rb_record.compute_record_hash()
        self._records.append(rb_record)
        self._record_hashes.append(rec_hash)
        self._head_hash = rec_hash
        return rb_record

    def to_dict(self) -> dict[str, Any]:
        """Export full ledger state and cryptographic digests to a JSON-compatible dictionary."""
        self.verify_integrity(strict=True)
        return {
            "schema_version": _LEDGER_SCHEMA_VERSION,
            "anchor": self._anchor.to_dict(),
            "config": self._config.to_dict(),
            "genesis_hash": self._genesis_hash,
            "head_hash": self._head_hash,
            "records": [rec.to_dict() for rec in self._records],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize ledger to a strict UTF-8 JSON string (rejecting NaN/Inf)."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    def save(self, path: Path | str) -> None:
        """Write serialized JSON ledger to disk, creating parent directories if needed."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DeltaLedger:
        """Reconstruct a DeltaLedger from a dictionary and verify its cryptographic chain."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for DeltaLedger, got {type(data).__name__}")
        schema_version = data.get("schema_version", _LEDGER_SCHEMA_VERSION)
        if isinstance(schema_version, bool) or schema_version != _LEDGER_SCHEMA_VERSION:
            raise LedgerIntegrityError(f"Unsupported ledger schema_version: {schema_version!r}")

        stored_genesis = _require_sha256_hex(data.get("genesis_hash"), "genesis_hash")
        stored_head = _require_sha256_hex(data.get("head_hash"), "head_hash")

        raw_anchor = data.get("anchor")
        if not isinstance(raw_anchor, Mapping):
            raise LedgerIntegrityError("Serialized DeltaLedger is missing valid 'anchor' mapping")
        _require_sha256_hex(raw_anchor.get("sha256"), "anchor.sha256")

        try:
            anchor = AnchorPolicy.from_dict(raw_anchor)
            config = LoopbackConfig.from_dict(data.get("config", {}))
        except LoopbackCoreError as exc:
            raise LedgerIntegrityError(str(exc)) from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerIntegrityError(f"Invalid serialized ledger header: {exc}") from exc

        ledger = cls(anchor=anchor, config=config)

        if stored_genesis != ledger.genesis_hash():
            raise LedgerIntegrityError(
                f"Ledger genesis_hash mismatch: expected {ledger.genesis_hash()}, "
                f"got {stored_genesis!r}"
            )

        if "records" not in data:
            raise LedgerIntegrityError("Serialized DeltaLedger is missing required 'records' list")
        raw_records = data["records"]
        if isinstance(raw_records, (str, bytes, bytearray)) or not isinstance(
            raw_records, Sequence
        ):
            raise LedgerIntegrityError("Ledger 'records' must be a sequence of record mappings")

        for idx, raw_rec in enumerate(raw_records):
            if not isinstance(raw_rec, Mapping):
                raise LedgerIntegrityError(
                    f"Serialized ledger records[{idx}] must be a Mapping, "
                    f"got {type(raw_rec).__name__}"
                )
            _require_sha256_hex(raw_rec.get("record_hash"), f"records[{idx}].record_hash")
            _require_sha256_hex(raw_rec.get("parent_hash"), f"records[{idx}].parent_hash")
            try:
                rec = DeltaRecord.from_dict(raw_rec)
                ledger.append(rec)
            except LedgerIntegrityError:
                raise
            except (LoopbackCoreError, KeyError, TypeError, ValueError) as exc:
                raise LedgerIntegrityError(f"Invalid ledger record at index {idx}: {exc}") from exc

        if stored_head != ledger.head_hash():
            raise LedgerIntegrityError(
                f"Ledger head_hash mismatch: expected {ledger.head_hash()}, got {stored_head!r}"
            )

        ledger.verify_integrity(strict=True)
        return ledger

    @classmethod
    def from_json(cls, raw: str) -> DeltaLedger:
        """Deserialize and cryptographically verify a DeltaLedger from a JSON string."""
        if not isinstance(raw, str):
            raise TypeError(f"Expected JSON str, got {type(raw).__name__}")
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise LedgerIntegrityError(f"Invalid ledger JSON: {exc}") from exc
        if not isinstance(parsed, Mapping):
            raise LedgerIntegrityError("Top-level ledger JSON must be an object")
        return cls.from_dict(parsed)

    @classmethod
    def load(cls, path: Path | str) -> DeltaLedger:
        """Load and cryptographically verify a DeltaLedger from a JSON file on disk."""
        raw = Path(path).read_text(encoding="utf-8")
        return cls.from_json(raw)


def compose_raw_outputs(
    anchor_raw: Sequence[float],
    weighted_delta_outputs: Sequence[tuple[Sequence[float], float]] = (),
    *,
    contract: TaskContract | None = None,
) -> tuple[float, ...]:
    """Evaluate h(x) = h_0(x) + sum_{i in A} c_{s,i} * delta_i(x) in exact float64."""
    if contract is not None and not isinstance(contract, TaskContract):
        raise TypeError(f"contract must be TaskContract or None, got {type(contract).__name__}")
    expected_dim = contract.action_dim if contract is not None else None
    anchor_vec = _require_float_sequence(
        anchor_raw,
        "anchor_raw",
        expected_len=expected_dim,
        min_len=1,
        error_cls=ContractViolationError,
    )
    dim = len(anchor_vec)

    raw_weighted_outputs: object = weighted_delta_outputs
    if isinstance(raw_weighted_outputs, (str, bytes, bytearray)) or not isinstance(
        raw_weighted_outputs, Sequence
    ):
        raise ContractViolationError("weighted_delta_outputs must be a sequence of (vec, weight)")

    if not raw_weighted_outputs:
        return anchor_vec

    validated_deltas: list[tuple[tuple[float, ...], float]] = []
    for idx, item in enumerate(raw_weighted_outputs):
        if not isinstance(item, tuple) or len(item) != 2:
            raise ContractViolationError(
                f"weighted_delta_outputs[{idx}] must be a (delta_raw, weight) 2-tuple"
            )
        delta_raw, weight = item
        delta_vec = _require_float_sequence(
            delta_raw,
            f"delta_raw[{idx}]",
            expected_len=dim,
            error_cls=ContractViolationError,
        )
        w_val = _require_finite_float(
            weight,
            f"weight[{idx}]",
            error_cls=ContractViolationError,
        )
        validated_deltas.append((delta_vec, w_val))

    composed: list[float] = []
    for coord in range(dim):
        terms = [anchor_vec[coord]]
        for delta_vec, w_val in validated_deltas:
            try:
                prod = w_val * delta_vec[coord]
            except OverflowError as exc:
                raise ContractViolationError(
                    f"Overflow in weighted delta contribution at coordinate {coord}"
                ) from exc
            if not math.isfinite(prod):
                raise ContractViolationError(
                    f"Non-finite weighted delta contribution at coordinate {coord}"
                )
            terms.append(prod)
        try:
            total = math.fsum(terms)
        except OverflowError:
            try:
                exact_total = sum((Fraction(term) for term in terms), Fraction(0))
                total = float(exact_total)
            except OverflowError as exc:
                raise ContractViolationError(
                    f"Overflow in composed raw output at coordinate {coord}"
                ) from exc
        if not math.isfinite(total):
            raise ContractViolationError(f"Non-finite composed raw output at coordinate {coord}")
        composed.append(0.0 if total == 0.0 else total)
    return tuple(composed)


def compose_raw_policy(
    contract: TaskContract,
    anchor_fn: Callable[[Sequence[float]], Sequence[float]],
    weighted_delta_fns: Sequence[tuple[Callable[[Sequence[float]], Sequence[float]], float]] = (),
) -> Callable[[Sequence[float]], tuple[float, ...]]:
    """Compose trusted callables into raw evaluator h_0(x) + sum c_{s,i} delta_i(x)."""
    if not isinstance(contract, TaskContract):
        raise TypeError(f"contract must be a TaskContract, got {type(contract).__name__}")
    if not callable(anchor_fn):
        raise TypeError("anchor_fn must be callable")
    raw_delta_fns: object = weighted_delta_fns
    if isinstance(raw_delta_fns, (str, bytes, bytearray)) or not isinstance(
        raw_delta_fns, Sequence
    ):
        raise TypeError("weighted_delta_fns must be a sequence of (callable, weight) pairs")

    frozen_deltas: list[tuple[Callable[[Sequence[float]], Sequence[float]], float]] = []
    for idx, pair in enumerate(raw_delta_fns):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"weighted_delta_fns[{idx}] must be a (callable, weight) 2-tuple")
        fn, weight = pair
        if not callable(fn):
            raise TypeError(f"weighted_delta_fns[{idx}][0] must be callable")
        w_val = _require_finite_float(weight, f"weighted_delta_fns[{idx}][1]")
        frozen_deltas.append((fn, w_val))
    snapshot = tuple(frozen_deltas)

    def _raw_policy(obs: Sequence[float]) -> tuple[float, ...]:
        valid_obs = contract.validate_observation(obs)
        anchor_out = anchor_fn(valid_obs)
        if not snapshot:
            return compose_raw_outputs(anchor_out, (), contract=contract)
        delta_outs = tuple((delta_fn(valid_obs), w_val) for delta_fn, w_val in snapshot)
        return compose_raw_outputs(anchor_out, delta_outs, contract=contract)

    return _raw_policy


def compose_callable_policy(
    contract: TaskContract,
    anchor_fn: Callable[[Sequence[float]], Sequence[float]],
    weighted_delta_fns: Sequence[tuple[Callable[[Sequence[float]], Sequence[float]], float]] = (),
) -> Callable[[Sequence[float]], int | tuple[float, ...]]:
    """Compose trusted Python callables into a contract-validated action selector."""
    raw_policy = compose_raw_policy(contract, anchor_fn, weighted_delta_fns)

    def _action_policy(obs: Sequence[float]) -> int | tuple[float, ...]:
        return contract.select_action(raw_policy(obs))

    return _action_policy


def project_observation_query(obs: Sequence[float], descriptor_dim: int) -> tuple[float, ...]:
    """Fold an observation vector into a bounded, cliff-immune routing query via tanh."""
    valid_obs = _require_float_sequence(obs, "obs", min_len=1)
    dim = _require_int(descriptor_dim, "descriptor_dim", min_value=1)
    n_obs = len(valid_obs)
    out: list[float] = []
    for slot in range(dim):
        total = math.fsum(valid_obs[idx] for idx in range(n_obs) if idx % dim == slot)
        q_val = math.tanh(total)
        out.append(0.0 if q_val == 0.0 else q_val)
    return tuple(out)


def compose_dynamic_raw_policy(
    ledger: DeltaLedger,
    *,
    anchor_fn: Callable[[Sequence[float]], Sequence[float]],
    delta_fns: Mapping[str, Callable[[Sequence[float]], Sequence[float]]],
    config: LoopbackConfig | None = None,
    query_fn: Callable[[Sequence[float], int], Sequence[float]] | None = None,
) -> Callable[[Sequence[float]], tuple[float, ...]]:
    """Compose a state-conditioned Loopback raw policy using ContentPriorReader per call."""
    if not isinstance(ledger, DeltaLedger):
        raise TypeError(f"ledger must be a DeltaLedger, got {type(ledger).__name__}")
    if not callable(anchor_fn):
        raise TypeError("anchor_fn must be callable")
    if not isinstance(delta_fns, Mapping):
        raise TypeError(f"delta_fns must be a Mapping, got {type(delta_fns).__name__}")

    effective_cfg = ledger.config if config is None else config
    if not isinstance(effective_cfg, LoopbackConfig):
        raise TypeError(f"config must be a LoopbackConfig, got {type(effective_cfg).__name__}")

    q_fn = project_observation_query if query_fn is None else query_fn
    if not callable(q_fn):
        raise TypeError("query_fn must be callable")

    contract = ledger.anchor.contract
    accepted = ledger.accepted_deltas()
    fn_snapshot: dict[str, Callable[[Sequence[float]], Sequence[float]]] = {}
    for rec in accepted:
        fn = delta_fns.get(rec.delta_id)
        if not callable(fn):
            raise KeyError(
                f"delta_fns missing callable for accepted delta_id {rec.delta_id!r}"
            )
        fn_snapshot[rec.delta_id] = fn

    def _dynamic_raw_policy(obs: Sequence[float]) -> tuple[float, ...]:
        valid_obs = contract.validate_observation(obs)
        anchor_out = anchor_fn(valid_obs)
        if not accepted:
            return compose_raw_outputs(anchor_out, (), contract=contract)
        query_vec = q_fn(valid_obs, contract.descriptor_dim)
        weighted_pairs = ContentPriorReader.allocate_weights(
            accepted,
            effective_cfg,
            query=query_vec,
        )
        weighted_outs = tuple(
            (fn_snapshot[rec.delta_id](valid_obs), weight) for rec, weight in weighted_pairs
        )
        return compose_raw_outputs(anchor_out, weighted_outs, contract=contract)

    return _dynamic_raw_policy


def compose_dynamic_policy(
    ledger: DeltaLedger,
    *,
    anchor_fn: Callable[[Sequence[float]], Sequence[float]],
    delta_fns: Mapping[str, Callable[[Sequence[float]], Sequence[float]]],
    config: LoopbackConfig | None = None,
    query_fn: Callable[[Sequence[float], int], Sequence[float]] | None = None,
) -> Callable[[Sequence[float]], int | tuple[float, ...]]:
    """Compose a state-conditioned Loopback action policy with exact B_s mass conservation."""
    raw_policy = compose_dynamic_raw_policy(
        ledger,
        anchor_fn=anchor_fn,
        delta_fns=delta_fns,
        config=config,
        query_fn=query_fn,
    )
    contract = ledger.anchor.contract

    def _dynamic_action_policy(obs: Sequence[float]) -> int | tuple[float, ...]:
        return contract.select_action(raw_policy(obs))

    return _dynamic_action_policy

