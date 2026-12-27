"""Independent perturbation auditor (CAIS role 3: the Auditor).

The auditor scores a composed policy ``pi_s(x) = h0(x) + sum_i c_{s,i} * delta_i(x)``
on a *private* evaluation split that the Builder never sees. Five perturbation
classes probe the failure modes that make hand-written heuristics brittle:

* ``rounding_quantization``  -- half-integer rounding jitter on quantized sensors
* ``observation_noise``      -- additive Gaussian sensor noise
* ``sticky_dropped_actions`` -- the environment repeats the previous action
* ``seed_shift``             -- a disjoint set of episode seeds
* ``ood_starts``             -- initial states scaled out of the training range

A candidate passes when its brittleness gap (clean minus mean perturbed score)
stays under a cap and its robustness score does not regress below a baseline.
All policy code runs inside the POLA sandbox (:mod:`loopback_hl.sandbox`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loopback_hl.core import DeltaLedger
from loopback_hl.sandbox import POLAGate
from loopback_hl.tasks import TaskSpec

__all__ = [
    "AuditReport",
    "PerturbationAuditor",
    "PerturbationConfig",
    "PerturbationKind",
]

PolicyFn = Callable[[Sequence[float]], Sequence[float]]


class PerturbationKind(str, Enum):
    """The five perturbation classes of the "Anti-Seaquest" stress test."""

    ROUNDING_QUANTIZATION = "rounding_quantization"
    OBSERVATION_NOISE = "observation_noise"
    STICKY_DROPPED_ACTIONS = "sticky_dropped_actions"
    SEED_SHIFT = "seed_shift"
    OOD_STARTS = "ood_starts"


def _seed_tuple(raw: object, name: str) -> tuple[int, ...]:
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise TypeError(f"{name} must be a sequence of ints, got {type(raw).__name__}")
    seeds: list[int] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"{name}[{idx}] must be an int, got {type(item).__name__}")
        seeds.append(int(item))
    if not seeds:
        raise ValueError(f"{name} must be non-empty")
    return tuple(seeds)


def _finite(raw: object, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(raw).__name__}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val}")
    return val


@dataclass(frozen=True)
class PerturbationConfig:
    """Private audit configuration. Never exposed to the Builder.

    Attributes:
        held_out_seeds: Episode seeds for the clean and in-distribution perturbed runs.
        shifted_seeds: Disjoint episode seeds for the ``seed_shift`` class.
        obs_noise_std: Standard deviation of additive Gaussian observation noise.
        sticky_prob: Probability that the environment repeats the previous action.
        ood_scale: Multiplier applied to initial states for ``ood_starts``.
        max_brittleness_gap: Maximum allowed ``clean_score - perturbed_mean_score``.
        min_robustness_delta: Minimum allowed change in robustness versus a baseline.
    """

    held_out_seeds: tuple[int, ...] = (101, 102, 103, 104)
    shifted_seeds: tuple[int, ...] = (201, 202, 203, 204)
    obs_noise_std: float = 0.06
    sticky_prob: float = 0.25
    ood_scale: float = 1.75
    max_brittleness_gap: float = 0.20
    min_robustness_delta: float = -1e-6

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "held_out_seeds", _seed_tuple(self.held_out_seeds, "held_out_seeds")
        )
        object.__setattr__(self, "shifted_seeds", _seed_tuple(self.shifted_seeds, "shifted_seeds"))
        noise = _finite(self.obs_noise_std, "obs_noise_std")
        if noise < 0.0:
            raise ValueError(f"obs_noise_std must be >= 0.0, got {noise}")
        sticky = _finite(self.sticky_prob, "sticky_prob")
        if not 0.0 <= sticky <= 1.0:
            raise ValueError(f"sticky_prob must be in [0.0, 1.0], got {sticky}")
        ood = _finite(self.ood_scale, "ood_scale")
        if ood <= 0.0:
            raise ValueError(f"ood_scale must be > 0.0, got {ood}")
        object.__setattr__(self, "obs_noise_std", noise)
        object.__setattr__(self, "sticky_prob", sticky)
        object.__setattr__(self, "ood_scale", ood)
        object.__setattr__(
            self, "max_brittleness_gap", _finite(self.max_brittleness_gap, "max_brittleness_gap")
        )
        object.__setattr__(
            self,
            "min_robustness_delta",
            _finite(self.min_robustness_delta, "min_robustness_delta"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "held_out_seeds": list(self.held_out_seeds),
            "shifted_seeds": list(self.shifted_seeds),
            "obs_noise_std": self.obs_noise_std,
            "sticky_prob": self.sticky_prob,
            "ood_scale": self.ood_scale,
            "max_brittleness_gap": self.max_brittleness_gap,
            "min_robustness_delta": self.min_robustness_delta,
        }


@dataclass(frozen=True)
class AuditReport:
    """Result of one perturbation audit.

    ``robustness_score = 0.5 * (perturbed_mean_score + perturbed_worst_score)`` and
    ``brittleness_gap = clean_score - perturbed_mean_score``.
    """

    clean_score: float
    class_scores: dict[str, float]
    perturbed_mean_score: float
    perturbed_worst_score: float
    robustness_score: float
    brittleness_gap: float
    passed: bool
    rejection_reason: str | None = None
    baseline_robustness: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary (safe under ``allow_nan=False``)."""
        return {
            "clean_score": self.clean_score,
            "class_scores": dict(self.class_scores),
            "perturbed_mean_score": self.perturbed_mean_score,
            "perturbed_worst_score": self.perturbed_worst_score,
            "robustness_score": self.robustness_score,
            "brittleness_gap": self.brittleness_gap,
            "passed": self.passed,
            "rejection_reason": self.rejection_reason,
            "baseline_robustness": self.baseline_robustness,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuditReport:
        """Rebuild an AuditReport produced by :meth:`to_dict`."""
        scores = {str(k): float(v) for k, v in dict(data["class_scores"]).items()}
        baseline = data.get("baseline_robustness")
        return cls(
            clean_score=float(data["clean_score"]),
            class_scores=scores,
            perturbed_mean_score=float(data["perturbed_mean_score"]),
            perturbed_worst_score=float(data["perturbed_worst_score"]),
            robustness_score=float(data["robustness_score"]),
            brittleness_gap=float(data["brittleness_gap"]),
            passed=bool(data["passed"]),
            rejection_reason=(
                None if data.get("rejection_reason") is None else str(data["rejection_reason"])
            ),
            baseline_robustness=None if baseline is None else float(baseline),
            metadata=dict(data.get("metadata") or {}),
        )


class PerturbationAuditor:
    """Independent Auditor that stress-tests composed policies on a private split."""

    def __init__(
        self,
        task: TaskSpec,
        config: PerturbationConfig | None = None,
        gate: POLAGate | None = None,
    ) -> None:
        if not isinstance(task, TaskSpec):
            raise TypeError(f"task must be a TaskSpec, got {type(task).__name__}")
        if config is not None and not isinstance(config, PerturbationConfig):
            raise TypeError(f"config must be a PerturbationConfig, got {type(config).__name__}")
        if gate is not None and not isinstance(gate, POLAGate):
            raise TypeError(f"gate must be a POLAGate, got {type(gate).__name__}")
        self._task = task
        self._config = config if config is not None else PerturbationConfig()
        self._gate = gate if gate is not None else POLAGate()

    @property
    def config(self) -> PerturbationConfig:
        """Return the private perturbation configuration."""
        return self._config

    @property
    def task_name(self) -> str:
        """Return the audited task name."""
        return self._task.contract.name

    def evaluate_policy(
        self,
        policy_fn: PolicyFn,
        *,
        baseline_report: AuditReport | None = None,
    ) -> AuditReport:
        """Score an already-sandboxed raw policy callable on all five classes."""
        if not callable(policy_fn):
            raise TypeError("policy_fn must be callable")
        cfg = self._config
        task = self._task
        held = cfg.held_out_seeds
        clean = task.evaluate_episode_batch(policy_fn, held)
        scores: dict[str, float] = {
            PerturbationKind.ROUNDING_QUANTIZATION.value: task.evaluate_episode_batch(
                policy_fn, held, rounding_jitter=True
            ),
            PerturbationKind.OBSERVATION_NOISE.value: task.evaluate_episode_batch(
                policy_fn, held, obs_noise_std=cfg.obs_noise_std
            ),
            PerturbationKind.STICKY_DROPPED_ACTIONS.value: task.evaluate_episode_batch(
                policy_fn, held, sticky_action_prob=cfg.sticky_prob
            ),
            PerturbationKind.SEED_SHIFT.value: task.evaluate_episode_batch(
                policy_fn, cfg.shifted_seeds
            ),
            PerturbationKind.OOD_STARTS.value: task.evaluate_episode_batch(
                policy_fn, held, ood_scale=cfg.ood_scale
            ),
        }
        return self._summarize(clean, scores, baseline_report)

    def audit(
        self,
        ledger: DeltaLedger,
        baseline_report: AuditReport | None = None,
    ) -> AuditReport:
        """Audit the policy currently composed by ``ledger`` inside the POLA sandbox."""
        if not isinstance(ledger, DeltaLedger):
            raise TypeError(f"ledger must be a DeltaLedger, got {type(ledger).__name__}")
        if ledger.anchor.contract != self._task.contract:
            raise ValueError("ledger anchor contract does not match the audited task")
        triples = [
            (rec.source_code, rec.fn_name, float(weight))
            for rec, weight in ledger.active_weighted_deltas()
        ]
        with self._gate.open_session(ledger.anchor, triples) as session:
            return self.evaluate_policy(session, baseline_report=baseline_report)

    def _summarize(
        self,
        clean: float,
        scores: dict[str, float],
        baseline_report: AuditReport | None,
    ) -> AuditReport:
        values = list(scores.values())
        mean = math.fsum(values) / len(values)
        worst = min(values)
        robustness = 0.5 * (mean + worst)
        gap = clean - mean
        cfg = self._config
        reasons: list[str] = []
        if gap > cfg.max_brittleness_gap:
            reasons.append(
                f"brittleness gap {gap:.6f} exceeds the cap {cfg.max_brittleness_gap:.6f}"
            )
        baseline_robustness: float | None = None
        if baseline_report is not None:
            if not isinstance(baseline_report, AuditReport):
                raise TypeError(
                    f"baseline_report must be an AuditReport, got {type(baseline_report).__name__}"
                )
            baseline_robustness = baseline_report.robustness_score
            if robustness < baseline_robustness + cfg.min_robustness_delta:
                reasons.append(
                    f"robustness {robustness:.6f} regressed below the baseline "
                    f"{baseline_robustness:.6f}"
                )
        return AuditReport(
            clean_score=clean,
            class_scores=scores,
            perturbed_mean_score=mean,
            perturbed_worst_score=worst,
            robustness_score=robustness,
            brittleness_gap=gap,
            passed=not reasons,
            rejection_reason="; ".join(reasons) if reasons else None,
            baseline_robustness=baseline_robustness,
            metadata={"task": self._task.contract.name},
        )
