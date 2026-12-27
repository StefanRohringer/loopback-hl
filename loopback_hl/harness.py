"""CAIS three-role separation-of-duties harness (Builder, POLA Gate, Auditor).

Following Krier (*CAIS*, arXiv:2612.04545) and Drexler (*Comprehensive AI Services*,
2019), authority over policy synthesis is split across three isolated components:

1. **Builder** (:class:`BuilderProtocol`) -- receives only an immutable
   :class:`BuilderView` built from public task contract metadata, public training
   probes, active delta summaries, and sanitized status history. It holds zero
   references to the private :class:`~loopback_hl.audit.PerturbationAuditor`,
   held-out/shifted episode seeds, or perturbation hyperparameters.
2. **POLA Gate** (:class:`POLAGate`, implemented in :mod:`loopback_hl.sandbox`) --
   enforces static AST/zero-underscore/attribute allowlists and runs dual-worker
   determinism probes inside a 6-layer ``python3 -I -S -B`` subprocess sandbox.
3. **Auditor** (:class:`~loopback_hl.audit.PerturbationAuditor`) -- evaluates the
   composed Loopback policy across five private perturbation classes before any
   delta is committed as ``ACCEPTED`` in the SHA-256 hash-chained ledger.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Protocol, runtime_checkable

from loopback_hl.audit import AuditReport, PerturbationAuditor, PerturbationConfig
from loopback_hl.core import (
    AnchorPolicy,
    ContentPriorReader,
    DeltaLedger,
    DeltaRecord,
    DeltaStatus,
    LoopbackConfig,
    TaskContract,
)
from loopback_hl.sandbox import (
    ALLOWED_BUILTIN_NAMES,
    ALLOWED_MATH_NAMES,
    SAFE_CONTAINER_ATTRS,
    AuthorityViolationError,
    CircuitBreakerTrippedError,
    DeltaProposal,
    GateResult,
    HarnessError,
    POLAGate,
    POLAViolationError,
    SandboxExecutionError,
    SandboxLimits,
    SandboxSession,
    analyze_source,
    sandboxed_policy,
)
from loopback_hl.tasks import CandidateProposal, DeltaProposalLike, TaskSpec

__all__ = [
    "ActiveDeltaSummary",
    "AuthorityViolationError",
    "BuilderProtocol",
    "BuilderView",
    "CAISHarness",
    "CircuitBreakerTrippedError",
    "DeltaProposal",
    "FeedbackEntry",
    "GateResult",
    "HarnessConfig",
    "HarnessError",
    "POLAGate",
    "POLAViolationError",
    "RunSummary",
    "SandboxExecutionError",
    "SandboxLimits",
    "SandboxSession",
    "SequenceBuilder",
    "StepOutcome",
    "analyze_source",
    "sandboxed_policy",
]

_FORBIDDEN_BUILDER_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "auditor",
        "perturbation_auditor",
        "perturbation_config",
        "audit_config",
        "held_out_seeds",
        "shifted_seeds",
        "sticky_prob",
        "ood_scale",
        "obs_noise_std",
        "max_brittleness_gap",
        "min_robustness_delta",
        "evaluate_episode_batch",
        "task",
        "task_spec",
    }
)


@dataclass(frozen=True)
class ActiveDeltaSummary:
    """Public summary of an active accepted delta visible to the Builder."""

    delta_id: str
    fn_name: str
    source_code: str
    weight: float
    cyclomatic_complexity: int


@dataclass(frozen=True)
class FeedbackEntry:
    """Sanitized outcome of a prior synthesis step visible to the Builder.

    Private held-out scores, perturbation class breakdowns, seeds, and auditor
    thresholds are intentionally omitted to prevent adaptive overfitting.
    """

    step: int
    status: str
    train_score_diff: float
    message: str


@dataclass(frozen=True)
class BuilderView:
    """Read-only, capability-attenuated context passed to the Builder role."""

    task_name: str
    contract: TaskContract
    anchor_source: str
    anchor_fn_name: str
    step: int
    active_deltas: tuple[ActiveDeltaSummary, ...]
    probe_observations: tuple[tuple[float, ...], ...]
    current_train_score: float
    remaining_complexity_budget: int
    allowed_builtins: tuple[str, ...]
    allowed_container_attrs: tuple[str, ...]
    feedback_history: tuple[FeedbackEntry, ...] = ()

    def __getattr__(self, name: str) -> Any:
        if name in _FORBIDDEN_BUILDER_ATTRS:
            raise AuthorityViolationError(
                f"BuilderView denies unauthorized capability lookup {name!r} (CAIS separation)"
            )
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


@runtime_checkable
class BuilderProtocol(Protocol):
    """Protocol implemented by deterministic or LLM-backed delta builders."""

    def propose_delta(
        self,
        view: BuilderView,
    ) -> DeltaProposalLike | DeltaProposal | str: ...


class SequenceBuilder:
    """Deterministic builder yielding a fixed sequence of proposals."""

    def __init__(
        self,
        proposals: Sequence[DeltaProposalLike | DeltaProposal | str],
        *,
        cycle: bool = False,
    ) -> None:
        if not proposals:
            raise ValueError("SequenceBuilder requires at least one proposal")
        self._proposals = tuple(proposals)
        self._cycle = bool(cycle)
        self._cursor = 0

    def propose_delta(
        self,
        view: BuilderView,
    ) -> DeltaProposalLike | DeltaProposal | str:
        """Return the next proposal in the deterministic sequence."""
        if self._cursor < len(self._proposals):
            item = self._proposals[self._cursor]
            self._cursor += 1
            return item
        if self._cycle:
            item = self._proposals[self._cursor % len(self._proposals)]
            self._cursor += 1
            return item
        return self._proposals[-1]


@dataclass(frozen=True)
class HarnessConfig:
    """Configuration for :class:`CAISHarness` orchestration and circuit breaking."""

    max_consecutive_failures: int = 5
    loopback_config: LoopbackConfig = field(default_factory=LoopbackConfig)
    perturbation_config: PerturbationConfig = field(default_factory=PerturbationConfig)
    sandbox_limits: SandboxLimits = field(default_factory=SandboxLimits)
    train_seed: int = 0
    probe_seed: int = 0
    probe_count: int = 8
    min_train_improvement: float = 1e-9
    auto_rollback: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.max_consecutive_failures, bool) or not isinstance(
            self.max_consecutive_failures, int
        ):
            raise TypeError("max_consecutive_failures must be an int")
        if self.max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be >= 1")
        if not isinstance(self.loopback_config, LoopbackConfig):
            raise TypeError("loopback_config must be a LoopbackConfig")
        if not isinstance(self.perturbation_config, PerturbationConfig):
            raise TypeError("perturbation_config must be a PerturbationConfig")
        if not isinstance(self.sandbox_limits, SandboxLimits):
            raise TypeError("sandbox_limits must be a SandboxLimits")
        if isinstance(self.train_seed, bool) or not isinstance(self.train_seed, int):
            raise TypeError("train_seed must be an int")
        if isinstance(self.probe_seed, bool) or not isinstance(self.probe_seed, int):
            raise TypeError("probe_seed must be an int")
        if isinstance(self.probe_count, bool) or not isinstance(self.probe_count, int):
            raise TypeError("probe_count must be an int")
        if self.probe_count < 1:
            raise ValueError("probe_count must be >= 1")
        if isinstance(self.min_train_improvement, bool) or not isinstance(
            self.min_train_improvement, (int, float)
        ):
            raise TypeError("min_train_improvement must be a real number")
        val = float(self.min_train_improvement)
        if not math.isfinite(val):
            raise ValueError("min_train_improvement must be finite")
        object.__setattr__(self, "min_train_improvement", val)
        if not isinstance(self.auto_rollback, bool):
            raise TypeError("auto_rollback must be a bool")


@dataclass(frozen=True)
class StepOutcome:
    """Outcome of a single :meth:`CAISHarness.step` cycle."""

    status: DeltaStatus
    record: DeltaRecord
    gate_result: GateResult | None
    audit_report: AuditReport | None
    train_score_before: float
    train_score_after: float
    train_score_diff: float
    rolled_back: bool = False
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize outcome to a JSON-compatible dictionary."""
        return {
            "status": self.status.value,
            "delta_id": self.record.delta_id,
            "step": self.record.step,
            "train_score_before": self.train_score_before,
            "train_score_after": self.train_score_after,
            "train_score_diff": self.train_score_diff,
            "rolled_back": self.rolled_back,
            "message": self.message,
            "gate_result": None if self.gate_result is None else self.gate_result.to_dict(),
            "audit_report": None if self.audit_report is None else self.audit_report.to_dict(),
        }


@dataclass(frozen=True)
class RunSummary:
    """Summary returned by :meth:`CAISHarness.run`."""

    task_name: str
    steps_requested: int
    steps_executed: int
    accepted_count: int
    rejected_count: int
    initial_train_score: float
    final_train_score: float
    initial_audit: AuditReport
    final_audit: AuditReport
    outcomes: tuple[StepOutcome, ...]
    ledger_head_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize run summary to a JSON-compatible dictionary."""
        return {
            "task_name": self.task_name,
            "steps_requested": self.steps_requested,
            "steps_executed": self.steps_executed,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "initial_train_score": self.initial_train_score,
            "final_train_score": self.final_train_score,
            "initial_audit": self.initial_audit.to_dict(),
            "final_audit": self.final_audit.to_dict(),
            "outcomes": [out.to_dict() for out in self.outcomes],
            "ledger_head_hash": self.ledger_head_hash,
        }


def _invoke_builder(builder: Any, view: BuilderView, step: int) -> Any:
    """Invoke a Builder via ``propose_delta``, ``propose``, or ``__call__``."""
    target: Callable[..., Any] | None = None
    for attr in ("propose_delta", "propose"):
        cand = getattr(builder, attr, None)
        if callable(cand):
            target = cand
            break
    if target is None and callable(builder):
        target = builder
    if target is None:
        raise TypeError(
            "builder must implement propose_delta(view), propose(view), or be callable"
        )

    try:
        sig = inspect.signature(target)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        required = [p for p in positional if p.default is inspect.Parameter.empty]
        if len(required) >= 2:
            return target(view, step)
    except (TypeError, ValueError):
        pass
    return target(view)


def _normalize_proposal(
    raw: Any,
) -> tuple[DeltaProposal | None, str, str, str, dict[str, Any], str | None]:
    """Coerce builder output into a validated :class:`DeltaProposal` or a rejection tuple."""
    if isinstance(raw, DeltaProposal):
        return (
            raw,
            raw.source_code,
            raw.fn_name,
            raw.rationale,
            dict(raw.metadata),
            None,
        )
    if isinstance(raw, CandidateProposal):
        prop = DeltaProposal(
            source_code=raw.source_code,
            fn_name=raw.fn_name,
            rationale=raw.rationale,
            metadata=dict(raw.metadata),
        )
        return (prop, prop.source_code, prop.fn_name, prop.rationale, dict(prop.metadata), None)
    if isinstance(raw, str):
        if not raw.strip():
            return (None, raw, "delta", "", {}, "Proposal source_code cannot be empty")
        prop = DeltaProposal(source_code=raw, fn_name="delta")
        return (prop, prop.source_code, prop.fn_name, "", {}, None)
    if isinstance(raw, Mapping):
        src = raw.get("source_code", raw.get("code"))
        fn_raw = raw.get("fn_name", "delta")
        rat = raw.get("rationale", "")
        meta = raw.get("metadata", {})
    else:
        src = getattr(raw, "source_code", getattr(raw, "code", None))
        fn_raw = getattr(raw, "fn_name", "delta")
        rat = getattr(raw, "rationale", "")
        meta = getattr(raw, "metadata", {})

    safe_src = src if isinstance(src, str) else ""
    safe_fn = fn_raw if isinstance(fn_raw, str) and fn_raw else "delta"
    safe_rat = rat if isinstance(rat, str) else ""
    safe_meta = dict(meta) if isinstance(meta, Mapping) else {}

    if not isinstance(src, str) or not src.strip():
        return (
            None,
            safe_src,
            safe_fn,
            safe_rat,
            safe_meta,
            "Builder returned a proposal without non-empty string source_code",
        )
    if not isinstance(fn_raw, str) or not fn_raw.strip():
        return (
            None,
            safe_src,
            "delta",
            safe_rat,
            safe_meta,
            "Builder returned a proposal without non-empty string fn_name",
        )
    try:
        prop = DeltaProposal(
            source_code=src,
            fn_name=fn_raw,
            rationale=safe_rat,
            metadata=safe_meta,
        )
    except (TypeError, ValueError) as exc:
        return (None, safe_src, safe_fn, safe_rat, safe_meta, f"Malformed proposal: {exc}")
    return (prop, prop.source_code, prop.fn_name, prop.rationale, dict(prop.metadata), None)


def _compute_descriptor(
    probe_outputs: Sequence[Sequence[float]],
    gate_result: GateResult,
    descriptor_dim: int,
) -> tuple[float, ...]:
    """Build a bounded finite descriptor vector of length ``descriptor_dim`` from probe outputs."""
    flat = [float(val) for row in probe_outputs for val in row]
    count = len(flat)
    if count == 0:
        features = [0.0]
    else:
        mean_val = math.fsum(flat) / count
        rms_val = math.sqrt(math.fsum(v * v for v in flat) / count)
        var_val = math.fsum((v - mean_val) ** 2 for v in flat) / count
        std_val = math.sqrt(max(0.0, var_val))
        pos_frac = sum(1 for v in flat if v > 0.0) / float(count)
        col_dim = len(probe_outputs[0]) if probe_outputs else 1
        col_means = [
            math.fsum(float(row[col]) for row in probe_outputs) / len(probe_outputs)
            for col in range(col_dim)
        ]
        features = [
            math.tanh(mean_val),
            math.tanh(rms_val),
            math.tanh(std_val),
            2.0 * pos_frac - 1.0,
            math.tanh(gate_result.ast_nodes / 100.0),
            math.tanh(gate_result.cyclomatic_complexity / 10.0),
            *(math.tanh(cm) for cm in col_means),
        ]

    while len(features) < descriptor_dim:
        idx = len(features) + 1
        seed_val = features[idx % len(features)]
        features.append(math.tanh(0.5 * seed_val + 0.1 * idx))
    return tuple(float(v) for v in features[:descriptor_dim])


class CAISHarness:
    """Three-role CAIS coordinator enforcing Builder -> POLAGate -> PerturbationAuditor."""

    def __init__(
        self,
        task: TaskSpec,
        *,
        ledger: DeltaLedger | None = None,
        gate: POLAGate | None = None,
        auditor: PerturbationAuditor | None = None,
        config: HarnessConfig | None = None,
        max_consecutive_failures: int | None = None,
    ) -> None:
        if not isinstance(task, TaskSpec):
            raise TypeError(f"task must be a TaskSpec, got {type(task).__name__}")
        if config is not None and not isinstance(config, HarnessConfig):
            raise TypeError(f"config must be a HarnessConfig, got {type(config).__name__}")

        effective_cfg = config if config is not None else HarnessConfig()
        if max_consecutive_failures is not None:
            effective_cfg = HarnessConfig(
                max_consecutive_failures=max_consecutive_failures,
                loopback_config=effective_cfg.loopback_config,
                perturbation_config=effective_cfg.perturbation_config,
                sandbox_limits=effective_cfg.sandbox_limits,
                train_seed=effective_cfg.train_seed,
                probe_seed=effective_cfg.probe_seed,
                probe_count=effective_cfg.probe_count,
                min_train_improvement=effective_cfg.min_train_improvement,
                auto_rollback=effective_cfg.auto_rollback,
            )

        self._config = effective_cfg
        self._task = task
        self._gate = gate if gate is not None else POLAGate(effective_cfg.sandbox_limits)
        if not isinstance(self._gate, POLAGate):
            raise TypeError(f"gate must be a POLAGate, got {type(self._gate).__name__}")

        if ledger is None:
            self._ledger = DeltaLedger(task.default_anchor(), effective_cfg.loopback_config)
        else:
            if not isinstance(ledger, DeltaLedger):
                raise TypeError(f"ledger must be a DeltaLedger, got {type(ledger).__name__}")
            if ledger.anchor.contract != task.contract:
                raise ValueError("ledger.anchor.contract must match task.contract")
            self._ledger = ledger

        if auditor is None:
            self._auditor = PerturbationAuditor(
                task,
                config=effective_cfg.perturbation_config,
                gate=self._gate,
            )
        else:
            if not isinstance(auditor, PerturbationAuditor):
                raise TypeError(
                    f"auditor must be a PerturbationAuditor, got {type(auditor).__name__}"
                )
            self._auditor = auditor

        self._probes = self._task.sample_probe_observations(
            seed=effective_cfg.probe_seed,
            count=effective_cfg.probe_count,
        )
        self._feedback: list[FeedbackEntry] = []
        self._consecutive_failures = 0
        self._tripped = False
        self._cached_sig: tuple[tuple[str, str, float], ...] | None = None
        self._cached_train: float = 0.0
        self._cached_audit: AuditReport | None = None

    @classmethod
    def from_task(
        cls,
        task: TaskSpec,
        *,
        config: HarnessConfig | None = None,
        max_consecutive_failures: int | None = None,
    ) -> CAISHarness:
        """Construct a fresh :class:`CAISHarness` from a :class:`TaskSpec`."""
        return cls(
            task,
            config=config,
            max_consecutive_failures=max_consecutive_failures,
        )

    @property
    def ledger(self) -> DeltaLedger:
        """Return the SHA-256 hash-chained :class:`DeltaLedger`."""
        return self._ledger

    @property
    def gate(self) -> POLAGate:
        """Return the active :class:`POLAGate`."""
        return self._gate

    @property
    def config(self) -> HarnessConfig:
        """Return the :class:`HarnessConfig`."""
        return self._config

    @property
    def consecutive_failures(self) -> int:
        """Return the current streak of consecutive rejected steps."""
        return self._consecutive_failures

    @property
    def circuit_breaker_tripped(self) -> bool:
        """Return ``True`` once the consecutive-failure circuit breaker has tripped."""
        return self._tripped

    def _active_triples(self) -> tuple[tuple[str, str, float], ...]:
        return tuple(
            (rec.source_code, rec.fn_name, float(weight))
            for rec, weight in self._ledger.active_weighted_deltas()
        )

    def _ensure_baseline(self) -> tuple[float, AuditReport]:
        sig = self._active_triples()
        if self._cached_sig == sig and self._cached_audit is not None:
            return (self._cached_train, self._cached_audit)
        with self._gate.open_session(self._ledger.anchor, sig) as session:
            train_score = self._task.evaluate_clean_train(
                session,
                seed=self._config.train_seed,
            )
            audit_rep = self._auditor.evaluate_policy(session)
        self._cached_sig = sig
        self._cached_train = train_score
        self._cached_audit = audit_rep
        return (train_score, audit_rep)

    def build_view(self) -> BuilderView:
        """Construct a capability-isolated :class:`BuilderView` for the current ledger state."""
        train_score, _base_audit = self._ensure_baseline()
        active_summaries = tuple(
            ActiveDeltaSummary(
                delta_id=rec.delta_id,
                fn_name=rec.fn_name,
                source_code=rec.source_code,
                weight=float(weight),
                cyclomatic_complexity=rec.cyclomatic_complexity,
            )
            for rec, weight in self._ledger.active_weighted_deltas()
        )
        anchor: AnchorPolicy = self._ledger.anchor
        rounded_probes = tuple(
            tuple(round(float(val), 6) for val in row) for row in self._probes
        )
        return BuilderView(
            task_name=anchor.contract.name,
            contract=anchor.contract,
            anchor_source=anchor.source_code,
            anchor_fn_name=anchor.fn_name,
            step=len(self._ledger.records),
            active_deltas=active_summaries,
            probe_observations=rounded_probes,
            current_train_score=round(train_score, 6),
            remaining_complexity_budget=self._ledger.remaining_complexity_budget(),
            allowed_builtins=tuple(sorted((*ALLOWED_BUILTIN_NAMES, *ALLOWED_MATH_NAMES))),
            allowed_container_attrs=tuple(sorted(SAFE_CONTAINER_ATTRS)),
            feedback_history=tuple(self._feedback),
        )

    def _record_rejection(
        self,
        *,
        step_idx: int,
        status: DeltaStatus,
        source_code: str,
        fn_name: str,
        rationale: str,
        metadata: Mapping[str, Any],
        gate_result: GateResult | None,
        audit_report: AuditReport | None,
        train_before: float,
        train_after: float,
        rejection_reason: str,
        public_message: str,
    ) -> StepOutcome:
        desc_dim = self._ledger.anchor.contract.descriptor_dim
        ast_nodes = 0 if gate_result is None else gate_result.ast_nodes
        complexity = 1 if gate_result is None else max(1, gate_result.cyclomatic_complexity)
        clean_val = 0.0 if audit_report is None else audit_report.clean_score
        rob_val = 0.0 if audit_report is None else audit_report.robustness_score
        gap_val = 0.0 if audit_report is None else audit_report.brittleness_gap
        diff = train_after - train_before

        rec = self._ledger.append(
            source_code=source_code,
            step=step_idx,
            fn_name=fn_name if fn_name else "delta",
            descriptor=(0.0,) * desc_dim,
            ast_nodes=ast_nodes,
            cyclomatic_complexity=complexity,
            train_score_diff=diff,
            clean_score=clean_val,
            robustness_score=rob_val,
            brittleness_gap=gap_val,
            status=status,
            rationale=rationale,
            rejection_reason=rejection_reason,
            metadata=metadata,
        )
        self._feedback.append(
            FeedbackEntry(
                step=step_idx,
                status=status.value,
                train_score_diff=round(diff, 6),
                message=public_message,
            )
        )
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._config.max_consecutive_failures:
            self._tripped = True
            raise CircuitBreakerTrippedError(
                f"Circuit breaker tripped after {self._consecutive_failures} consecutive "
                f"rejected proposals (threshold={self._config.max_consecutive_failures})"
            )
        return StepOutcome(
            status=status,
            record=rec,
            gate_result=gate_result,
            audit_report=audit_report,
            train_score_before=train_before,
            train_score_after=train_after,
            train_score_diff=diff,
            rolled_back=False,
            message=public_message,
        )

    def step(self, builder: BuilderProtocol | Callable[..., Any]) -> StepOutcome:
        """Execute one full Builder -> POLA Gate -> Perturbation Auditor cycle."""
        if self._tripped:
            raise CircuitBreakerTrippedError(
                "Circuit breaker is tripped; refusing to invoke Builder"
            )

        step_idx = len(self._ledger.records)
        base_train, base_audit = self._ensure_baseline()
        view = self.build_view()

        try:
            raw_proposal = _invoke_builder(builder, view, step_idx)
        except Exception as exc:
            return self._record_rejection(
                step_idx=step_idx,
                status=DeltaStatus.REJECTED_POLA,
                source_code="",
                fn_name="delta",
                rationale="",
                metadata={"builder_error": type(exc).__name__},
                gate_result=None,
                audit_report=None,
                train_before=base_train,
                train_after=base_train,
                rejection_reason=f"Builder raised {type(exc).__name__}: {str(exc)[:200]}",
                public_message="Rejected: builder raised an exception while generating proposal",
            )

        proposal, src, fn_name, rationale, meta, norm_err = _normalize_proposal(raw_proposal)
        if proposal is None or norm_err is not None:
            return self._record_rejection(
                step_idx=step_idx,
                status=DeltaStatus.REJECTED_POLA,
                source_code=src,
                fn_name=fn_name,
                rationale=rationale,
                metadata=meta,
                gate_result=None,
                audit_report=None,
                train_before=base_train,
                train_after=base_train,
                rejection_reason=norm_err or "Invalid proposal",
                public_message="Rejected by POLA gate: malformed proposal structure",
            )

        gate_res = self._gate.validate_and_probe(
            proposal,
            self._ledger.anchor.contract,
            self._probes,
        )
        if not gate_res.passed:
            is_det = gate_res.layer == "L6_determinism" or gate_res.deterministic is False
            rej_status = (
                DeltaStatus.REJECTED_DETERMINISM if is_det else DeltaStatus.REJECTED_POLA
            )
            pub_msg = (
                "Rejected by dual-run determinism check"
                if is_det
                else "Rejected by POLA static or sandbox runtime gate"
            )
            return self._record_rejection(
                step_idx=step_idx,
                status=rej_status,
                source_code=src,
                fn_name=fn_name,
                rationale=rationale,
                metadata=meta,
                gate_result=gate_res,
                audit_report=None,
                train_before=base_train,
                train_after=base_train,
                rejection_reason=gate_res.rejection_reason or pub_msg,
                public_message=pub_msg,
            )

        desc = _compute_descriptor(
            gate_res.probe_outputs,
            gate_res,
            self._ledger.anchor.contract.descriptor_dim,
        )
        placeholder = DeltaRecord(
            delta_id=f"candidate_{step_idx:04d}",
            step=step_idx,
            source_code=src,
            fn_name=fn_name,
            sha256=gate_res.sha256,
            descriptor=desc,
            ast_nodes=gate_res.ast_nodes,
            cyclomatic_complexity=max(1, gate_res.cyclomatic_complexity),
            train_score_diff=0.0,
            clean_score=0.0,
            robustness_score=0.0,
            brittleness_gap=0.0,
            status=DeltaStatus.ACCEPTED,
            created_at_utc="2026-01-01T00:00:00+00:00",
            parent_hash=self._ledger.head_hash(),
            rationale=rationale,
            metadata=meta,
        )
        sim_pairs = ContentPriorReader.allocate_weights(
            (*self._ledger.accepted_deltas(), placeholder),
            self._ledger.config,
        )
        if not any(rec.delta_id == placeholder.delta_id for rec, _w in sim_pairs):
            return self._record_rejection(
                step_idx=step_idx,
                status=DeltaStatus.REJECTED_POLA,
                source_code=src,
                fn_name=fn_name,
                rationale=rationale,
                metadata=meta,
                gate_result=gate_res,
                audit_report=None,
                train_before=base_train,
                train_after=base_train,
                rejection_reason=(
                    f"Candidate cyclomatic complexity ({placeholder.cyclomatic_complexity}) "
                    f"exceeds total complexity cap ({self._ledger.config.max_total_complexity})"
                ),
                public_message="Rejected: candidate exceeds total complexity budget",
            )

        sim_triples = tuple(
            (rec.source_code, rec.fn_name, float(weight)) for rec, weight in sim_pairs
        )
        try:
            with self._gate.open_session(self._ledger.anchor, sim_triples) as session:
                cand_train = self._task.evaluate_clean_train(
                    session,
                    seed=self._config.train_seed,
                )
                cand_audit = self._auditor.evaluate_policy(
                    session,
                    baseline_report=base_audit,
                )
        except SandboxExecutionError as exc:
            return self._record_rejection(
                step_idx=step_idx,
                status=DeltaStatus.REJECTED_POLA,
                source_code=src,
                fn_name=fn_name,
                rationale=rationale,
                metadata=meta,
                gate_result=gate_res,
                audit_report=None,
                train_before=base_train,
                train_after=base_train,
                rejection_reason=str(exc),
                public_message="Rejected by POLA sandbox runtime gate during rollout",
            )

        train_diff = cand_train - base_train
        if train_diff < self._config.min_train_improvement:
            return self._record_rejection(
                step_idx=step_idx,
                status=DeltaStatus.REJECTED_AUDIT,
                source_code=src,
                fn_name=fn_name,
                rationale=rationale,
                metadata=meta,
                gate_result=gate_res,
                audit_report=cand_audit,
                train_before=base_train,
                train_after=cand_train,
                rejection_reason=(
                    f"Clean training score diff ({train_diff:+.6f}) below minimum improvement "
                    f"({self._config.min_train_improvement:.2e})"
                ),
                public_message="Rejected: clean training score did not improve",
            )

        if not cand_audit.passed:
            return self._record_rejection(
                step_idx=step_idx,
                status=DeltaStatus.REJECTED_AUDIT,
                source_code=src,
                fn_name=fn_name,
                rationale=rationale,
                metadata=meta,
                gate_result=gate_res,
                audit_report=cand_audit,
                train_before=base_train,
                train_after=cand_train,
                rejection_reason=cand_audit.rejection_reason or "Failed perturbation audit",
                public_message=(
                    "Rejected by independent perturbation audit "
                    "(brittleness or robustness regression)"
                ),
            )

        accepted_rec = self._ledger.append(
            source_code=src,
            step=step_idx,
            fn_name=fn_name,
            sha256=gate_res.sha256,
            descriptor=desc,
            ast_nodes=gate_res.ast_nodes,
            cyclomatic_complexity=max(1, gate_res.cyclomatic_complexity),
            train_score_diff=train_diff,
            clean_score=cand_audit.clean_score,
            robustness_score=cand_audit.robustness_score,
            brittleness_gap=cand_audit.brittleness_gap,
            status=DeltaStatus.ACCEPTED,
            rationale=rationale,
            rejection_reason=None,
            metadata=meta,
        )

        post_triples = self._active_triples()
        if self._config.auto_rollback and post_triples != sim_triples:
            with self._gate.open_session(self._ledger.anchor, post_triples) as post_session:
                post_audit = self._auditor.evaluate_policy(
                    post_session,
                    baseline_report=base_audit,
                )
            if not post_audit.passed:
                self._ledger.rollback_last_accepted("Auto-rollback on post-commit audit regression")
                self._consecutive_failures += 1
                msg = "Rolled back after post-commit verification"
                self._feedback.append(
                    FeedbackEntry(
                        step=step_idx,
                        status=DeltaStatus.ROLLED_BACK.value,
                        train_score_diff=0.0,
                        message=msg,
                    )
                )
                if self._consecutive_failures >= self._config.max_consecutive_failures:
                    self._tripped = True
                    raise CircuitBreakerTrippedError(
                        f"Circuit breaker tripped after {self._consecutive_failures} consecutive "
                        "failures"
                    )
                return StepOutcome(
                    status=DeltaStatus.ROLLED_BACK,
                    record=accepted_rec,
                    gate_result=gate_res,
                    audit_report=post_audit,
                    train_score_before=base_train,
                    train_score_after=base_train,
                    train_score_diff=0.0,
                    rolled_back=True,
                    message=msg,
                )

        self._consecutive_failures = 0
        self._cached_sig = post_triples
        self._cached_train = cand_train
        self._cached_audit = cand_audit
        accept_msg = "Accepted delta after POLA gate and perturbation audit"
        self._feedback.append(
            FeedbackEntry(
                step=step_idx,
                status=DeltaStatus.ACCEPTED.value,
                train_score_diff=round(train_diff, 6),
                message=accept_msg,
            )
        )
        return StepOutcome(
            status=DeltaStatus.ACCEPTED,
            record=accepted_rec,
            gate_result=gate_res,
            audit_report=cand_audit,
            train_score_before=base_train,
            train_score_after=cand_train,
            train_score_diff=train_diff,
            rolled_back=False,
            message=accept_msg,
        )

    def run(
        self,
        builder: BuilderProtocol | Callable[..., Any],
        steps: int,
    ) -> RunSummary:
        """Run up to ``steps`` synthesis iterations and return a :class:`RunSummary`."""
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise TypeError(f"steps must be an int, got {type(steps).__name__}")
        if steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}")

        init_train, init_audit = self._ensure_baseline()
        outcomes: list[StepOutcome] = []
        for _ in range(steps):
            outcomes.append(self.step(builder))

        final_train, final_audit = self._ensure_baseline()
        accepted = sum(1 for out in outcomes if out.status == DeltaStatus.ACCEPTED)
        rejected = len(outcomes) - accepted
        return RunSummary(
            task_name=self._ledger.anchor.contract.name,
            steps_requested=steps,
            steps_executed=len(outcomes),
            accepted_count=accepted,
            rejected_count=rejected,
            initial_train_score=init_train,
            final_train_score=final_train,
            initial_audit=init_audit,
            final_audit=final_audit,
            outcomes=tuple(outcomes),
            ledger_head_hash=self._ledger.head_hash(),
        )
