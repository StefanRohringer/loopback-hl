"""loopback-hl: Loopback depth-memory and CAIS harnesses for Heuristic Learning."""

from __future__ import annotations

from loopback_hl.core import (
    AnchorPolicy,
    ContentPriorReader,
    ContractViolationError,
    DeltaLedger,
    DeltaRecord,
    DeltaStatus,
    GeometricDecay,
    LedgerIntegrityError,
    LoopbackConfig,
    LoopbackCoreError,
    OutputMode,
    TaskContract,
    compose_callable_policy,
    compose_raw_outputs,
    compose_raw_policy,
    compute_genesis_hash,
)
from loopback_hl.tasks import (
    TASK_NAMES,
    CandidateMode,
    CandidateProposal,
    DeltaProposalLike,
    RawPolicyFn,
    TaskSpec,
    compile_trusted_policy,
    get_task,
    list_tasks,
)

__version__ = "0.1.0"

__all__ = [
    "TASK_NAMES",
    "AnchorPolicy",
    "CandidateMode",
    "CandidateProposal",
    "ContentPriorReader",
    "ContractViolationError",
    "DeltaLedger",
    "DeltaProposalLike",
    "DeltaRecord",
    "DeltaStatus",
    "GeometricDecay",
    "LedgerIntegrityError",
    "LoopbackConfig",
    "LoopbackCoreError",
    "OutputMode",
    "RawPolicyFn",
    "TaskContract",
    "TaskSpec",
    "__version__",
    "compile_trusted_policy",
    "compose_callable_policy",
    "compose_raw_outputs",
    "compose_raw_policy",
    "compute_genesis_hash",
    "get_task",
    "list_tasks",
]
