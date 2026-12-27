"""Tests for CAIS 3-role separation of duties, BuilderView isolation, and circuit breaker."""

from __future__ import annotations

import pytest

from loopback_hl.core import DeltaStatus
from loopback_hl.harness import (
    AuthorityViolationError,
    BuilderView,
    CAISHarness,
    CircuitBreakerTrippedError,
    DeltaProposal,
    HarnessConfig,
    SequenceBuilder,
)
from loopback_hl.tasks import get_task


def test_builder_view_exposes_zero_private_auditor_capabilities() -> None:
    spec = get_task("quantized_corridor")
    harness = CAISHarness(spec)
    seen: list[BuilderView] = []

    def _spy_builder(view: BuilderView) -> DeltaProposal:
        seen.append(view)
        return DeltaProposal("def delta(obs):\n    return [0.0 for val in obs]\n")

    harness.step(_spy_builder)
    assert len(seen) == 1
    view = seen[0]
    assert view.contract == spec.contract

    for forbidden in (
        "auditor",
        "perturbation_auditor",
        "perturbation_config",
        "held_out_seeds",
        "shifted_seeds",
        "evaluate_episode_batch",
    ):
        assert hasattr(view, forbidden) is False
        with pytest.raises(AuthorityViolationError):
            _ = getattr(view, forbidden)

    for secret in ("101, 102, 103, 104", "201, 202, 203, 204", "1.75"):
        assert secret not in repr(view)


def test_three_stage_pipeline_accepts_robust_and_rejects_brittle_and_pola() -> None:
    spec = get_task("quantized_corridor")
    demo = spec.default_candidate_proposals("loopback_demo")
    bad_pola = DeltaProposal("import os\ndef delta(obs):\n    return [0.0]\n")
    builder = SequenceBuilder([bad_pola, demo[0], demo[1]])

    harness = CAISHarness(spec, config=HarnessConfig(max_consecutive_failures=5))
    out0 = harness.step(builder)
    assert out0.status == DeltaStatus.REJECTED_POLA
    assert len(harness.ledger.accepted_deltas()) == 0

    out1 = harness.step(builder)
    assert out1.status == DeltaStatus.ACCEPTED
    assert len(harness.ledger.accepted_deltas()) == 1

    out2 = harness.step(builder)
    assert out2.status == DeltaStatus.REJECTED_AUDIT
    assert len(harness.ledger.accepted_deltas()) == 1
    assert harness.ledger.verify_integrity() is True


def test_circuit_breaker_trips_and_resets_after_accept() -> None:
    spec = get_task("quantized_corridor")
    good = spec.default_candidate_proposals("loopback_demo")[0]
    bad = DeltaProposal("import sys\ndef delta(obs):\n    return [0.0]\n")

    harness = CAISHarness(spec, max_consecutive_failures=2)
    harness.step(SequenceBuilder([bad]))
    assert harness.consecutive_failures == 1
    harness.step(SequenceBuilder([good]))
    assert harness.consecutive_failures == 0

    with pytest.raises(CircuitBreakerTrippedError):
        harness.run(SequenceBuilder([bad, bad, bad]), steps=3)
    assert harness.circuit_breaker_tripped is True
