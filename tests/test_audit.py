"""Tests for the 5-class PerturbationAuditor and AuditReport."""

from __future__ import annotations

import json

from loopback_hl.audit import (
    AuditReport,
    PerturbationAuditor,
    PerturbationConfig,
    PerturbationKind,
)
from loopback_hl.core import DeltaLedger
from loopback_hl.tasks import get_task


def test_perturbation_auditor_five_classes_and_json_roundtrip() -> None:
    spec = get_task("sticky_navigation")
    ledger = DeltaLedger(spec.default_anchor())
    auditor = PerturbationAuditor(spec)
    report = auditor.audit(ledger)

    assert set(report.class_scores.keys()) == {k.value for k in PerturbationKind}
    raw = json.dumps(report.to_dict(), allow_nan=False)
    restored = AuditReport.from_dict(json.loads(raw))
    assert restored.clean_score == report.clean_score
    assert restored.class_scores == report.class_scores
    assert restored.passed is True


def test_perturbation_auditor_rejects_rounding_cliff_and_passes_smooth_delta() -> None:
    spec = get_task("quantized_corridor")
    auditor = PerturbationAuditor(spec, PerturbationConfig())
    base_ledger = DeltaLedger(spec.default_anchor())
    base_rep = auditor.audit(base_ledger)

    props = spec.default_candidate_proposals("loopback_demo")
    robust_prop = next(p for p in props if p.metadata.get("category") == "robust")
    brittle_prop = next(p for p in props if p.metadata.get("category") == "brittle")

    rob_ledger = DeltaLedger(spec.default_anchor())
    rob_ledger.append(
        source_code=robust_prop.source_code,
        fn_name=robust_prop.fn_name,
        descriptor=(0.2,) * spec.contract.descriptor_dim,
    )
    rob_rep = auditor.audit(rob_ledger, baseline_report=base_rep)
    assert rob_rep.passed is True
    assert rob_rep.robustness_score > base_rep.robustness_score

    brit_ledger = DeltaLedger(spec.default_anchor())
    brit_ledger.append(
        source_code=brittle_prop.source_code,
        fn_name=brittle_prop.fn_name,
        descriptor=(0.2,) * spec.contract.descriptor_dim,
    )
    brit_rep = auditor.audit(brit_ledger, baseline_report=base_rep)
    assert brit_rep.passed is False
    assert brit_rep.rejection_reason is not None
