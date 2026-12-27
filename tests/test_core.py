"""Comprehensive unit and mathematical invariant test suite for Milestone M1.

Covers:
1. Package bootstrap, zero runtime dependencies, MIT license, and local-only Git state.
2. TaskContract, AnchorPolicy (a = 1 identity path), and residual policy composition.
3. LoopbackConfig and GeometricDecay invariants (Ouyang et al., arXiv:2611.07226v1, Eq. 15).
4. ContentPriorReader softmax allocation and complexity-budget pruning (Eq. 16).
5. DeltaLedger SHA-256 chain, non-destructive rollback, tamper detection, and JSON I/O.
6. Built-in TaskSpec registry, CRN determinism, train/audit disjointness, and POLA AST checks.
7. Brittle-vs-robust separation and Loopback (lambda = 0.75) vs Plain-Loop (lambda = 1.0).
"""

from __future__ import annotations

import ast
import json
import math
import random
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

import loopback_hl
import loopback_hl.core as core_mod
import loopback_hl.tasks as tasks_mod
from loopback_hl import (
    TASK_NAMES,
    AnchorPolicy,
    CandidateProposal,
    ContentPriorReader,
    ContractViolationError,
    DeltaLedger,
    DeltaProposalLike,
    DeltaRecord,
    DeltaStatus,
    GeometricDecay,
    LedgerIntegrityError,
    LoopbackConfig,
    LoopbackCoreError,
    TaskContract,
    TaskSpec,
    compile_trusted_policy,
    compose_callable_policy,
    compose_raw_outputs,
    compose_raw_policy,
    compute_genesis_hash,
    get_task,
    list_tasks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HELD_OUT_SEEDS = (101, 102, 103, 104)
SHIFTED_SEEDS = (201, 202, 203, 204)


def _sample_contract(
    *,
    output_mode: core_mod.OutputMode = "continuous",
    obs_dim: int = 4,
    action_dim: int = 2,
    descriptor_dim: int = 4,
) -> TaskContract:
    return TaskContract(
        name="unit_test_task",
        obs_dim=obs_dim,
        action_dim=action_dim,
        output_mode=output_mode,
        action_low=-1.0,
        action_high=1.0,
        descriptor_dim=descriptor_dim,
        description="Deterministic unit test task contract.",
    )


def _sample_anchor(contract: TaskContract | None = None) -> AnchorPolicy:
    effective = _sample_contract() if contract is None else contract
    zeros = ", ".join("0.1" for _ in range(effective.action_dim))
    return AnchorPolicy(
        contract=effective,
        source_code=f"def anchor_h0(obs):\n    return [{zeros}]\n",
        fn_name="anchor_h0",
    )


def _make_accepted_record(
    idx: int,
    *,
    descriptor: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    complexity: int = 2,
    status: DeltaStatus = DeltaStatus.ACCEPTED,
) -> DeltaRecord:
    return DeltaRecord(
        delta_id=f"d_{idx:03d}",
        step=idx,
        source_code=f"def delta(obs):\n    return [{float(idx + 1)}, 0.0]\n",
        fn_name="delta",
        sha256="",
        descriptor=tuple(float(v) for v in descriptor),
        ast_nodes=12,
        cyclomatic_complexity=complexity,
        train_score_diff=0.05,
        clean_score=0.80,
        robustness_score=0.76,
        brittleness_gap=0.04,
        status=status,
        created_at_utc="2026-12-26T22:00:00Z",
        parent_hash=f"parent_{idx:03d}",
        rationale=f"Stage {idx} delta",
    )


def _ast_max_depth(node: ast.AST) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(_ast_max_depth(child) for child in children)


def _cyclomatic_complexity(tree: ast.AST) -> int:
    complexity = 1
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.For, ast.While, ast.IfExp, ast.comprehension)):
            complexity += 1
        elif isinstance(node, ast.BoolOp):
            complexity += max(0, len(node.values) - 1)
    return complexity


def _evaluate_five_perturbations(
    task: TaskSpec,
    policy_fn: tasks_mod.RawPolicyFn,
    *,
    obs_noise_std: float = 0.06,
    sticky_prob: float = 0.25,
    ood_scale: float = 1.75,
) -> dict[str, float]:
    clean = task.evaluate_episode_batch(policy_fn, HELD_OUT_SEEDS)
    rounding = task.evaluate_episode_batch(policy_fn, HELD_OUT_SEEDS, rounding_jitter=True)
    noise = task.evaluate_episode_batch(policy_fn, HELD_OUT_SEEDS, obs_noise_std=obs_noise_std)
    sticky = task.evaluate_episode_batch(policy_fn, HELD_OUT_SEEDS, sticky_action_prob=sticky_prob)
    seed_shift = task.evaluate_episode_batch(policy_fn, SHIFTED_SEEDS)
    ood = task.evaluate_episode_batch(policy_fn, HELD_OUT_SEEDS, ood_scale=ood_scale)
    pert_mean = (rounding + noise + sticky + seed_shift + ood) / 5.0
    return {
        "clean": clean,
        "rounding": rounding,
        "noise": noise,
        "sticky": sticky,
        "seed_shift": seed_shift,
        "ood": ood,
        "perturbed_mean": pert_mean,
        "brittleness_gap": clean - pert_mean,
    }


# ===========================================================================
# Test Group 1: Package Bootstrap, Local-Only Git & License Compliance
# ===========================================================================


def test_package_exports_and_version() -> None:
    assert loopback_hl.__version__ == "0.1.0"
    assert (REPO_ROOT / "loopback_hl" / "py.typed").is_file()
    assert (REPO_ROOT / "loopback_hl" / "py.typed").stat().st_size == 0

    for symbol in loopback_hl.__all__:
        assert hasattr(loopback_hl, symbol), f"Missing export {symbol} on loopback_hl"
    for symbol in core_mod.__all__:
        assert hasattr(core_mod, symbol), f"Missing export {symbol} on loopback_hl.core"
    for symbol in tasks_mod.__all__:
        assert hasattr(tasks_mod, symbol), f"Missing export {symbol} on loopback_hl.tasks"


def test_pyproject_zero_runtime_dependencies_and_mit_license() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    raw_toml = pyproject_path.read_text(encoding="utf-8")
    assert 'name = "loopback-hl"' in raw_toml
    assert 'license = "MIT"' in raw_toml
    assert 'requires-python = ">=3.10"' in raw_toml
    assert "dependencies = []" in raw_toml

    if sys.version_info >= (3, 11):
        import tomllib

        parsed = tomllib.loads(raw_toml)
        project = parsed["project"]
        assert project["name"] == "loopback-hl"
        assert project["version"] == "0.1.0"
        assert project["license"] == "MIT"
        assert project["requires-python"] == ">=3.10"
        assert project["dependencies"] == []
        assert project["scripts"]["loopback-hl"] == "loopback_hl.cli:main"

    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file()
    license_text = license_path.read_text(encoding="utf-8")
    assert license_text.isascii()
    assert "MIT License" in license_text
    assert "Copyright (c) 2026 Stefan Rohringer" in license_text

    workspace_arxiv_notice = REPO_ROOT.parent / ".licenses" / "literature_search_arxiv_LICENSE.txt"
    assert workspace_arxiv_notice.is_file()
    assert not (REPO_ROOT / ".licenses").exists()


def test_local_git_repository_has_main_branch_zero_remotes_and_safe_gitignore() -> None:
    assert (REPO_ROOT / ".git").is_dir()
    git_bin = shutil.which("git")
    assert git_bin is not None

    branch = subprocess.run(
        [git_bin, "branch", "--show-current"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert branch == "main"

    remotes = subprocess.run(
        [git_bin, "remote", "-v"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert remotes == ""

    author_name = subprocess.run(
        [git_bin, "config", "--local", "--get", "user.name"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.rstrip("\r\n")
    assert author_name == "Stefan Rohringer"

    # M4 benchmark JSON and generated plot paths must remain unignored (exit code 1).
    for unignored_rel in (
        "benchmarks/results/latest_benchmark.json",
        "assets/clean_vs_perturbed.svg",
        "assets/clean_vs_perturbed.png",
    ):
        proc = subprocess.run(
            [git_bin, "check-ignore", "-q", unignored_rel],
            cwd=REPO_ROOT,
            check=False,
        )
        assert proc.returncode == 1, f"{unignored_rel} should NOT be ignored by .gitignore"

    for ignored_rel in ("__pycache__/x.pyc", ".venv/", ".mypy_cache/", "dist/"):
        proc = subprocess.run(
            [git_bin, "check-ignore", "-q", ignored_rel],
            cwd=REPO_ROOT,
            check=False,
        )
        assert proc.returncode == 0, f"{ignored_rel} SHOULD be ignored by .gitignore"


# ===========================================================================
# Test Group 2: TaskContract, AnchorPolicy & Separate Identity Path (a = 1)
# ===========================================================================


def test_task_contract_continuous_clamping_and_discrete_tie_breaking() -> None:
    cont = TaskContract(
        name="cont_task",
        obs_dim=3,
        action_dim=3,
        output_mode="continuous",
        action_low=-1.0,
        action_high=1.0,
    )
    projected = cont.project_output([-5.0, -0.0, 9.5])
    assert projected == (-1.0, 0.0, 1.0)
    assert math.copysign(1.0, projected[1]) == 1.0
    assert cont.select_action([-5.0, 0.25, 9.5]) == (-1.0, 0.25, 1.0)
    assert TaskContract.from_dict(cont.to_dict()) == cont

    disc = TaskContract(
        name="disc_task",
        obs_dim=2,
        action_dim=3,
        output_mode="discrete_logits",
    )
    assert disc.project_output([1.5, 1.5, 0.2]) == (1.5, 1.5, 0.2)
    chosen = disc.select_action([1.5, 1.5, 0.2])
    assert type(chosen) is int
    assert chosen == 0
    assert disc.select_action([0.1, 2.0, 2.0]) == 1
    assert disc.select_action([-3.0, -2.0, -1.0]) == 2


def test_task_contract_rejects_invalid_schemas_and_values() -> None:
    with pytest.raises(ContractViolationError):
        TaskContract(
            name="bad_bounds",
            obs_dim=2,
            action_dim=1,
            output_mode="continuous",
            action_low=1.0,
            action_high=-1.0,
        )
    with pytest.raises(ContractViolationError):
        TaskContract(
            name="bool_dim",
            obs_dim=True,
            action_dim=1,
            output_mode="continuous",
        )
    with pytest.raises(ValueError):
        TaskContract(name="   ", obs_dim=2, action_dim=1, output_mode="continuous")

    contract = _sample_contract(obs_dim=2, action_dim=2)
    for bad_vec in (
        [0.1],
        [0.1, 0.2, 0.3],
        [float("nan"), 0.0],
        [0.0, float("inf")],
        [True, 0.0],
        "ab",
    ):
        with pytest.raises(ContractViolationError):
            contract.project_output(bad_vec)  # type: ignore[arg-type]
        with pytest.raises(ContractViolationError):
            contract.validate_observation(bad_vec)  # type: ignore[arg-type]


def test_anchor_policy_sha256_and_separate_identity_path() -> None:
    contract = _sample_contract(obs_dim=3, action_dim=2)
    src = "def anchor_h0(obs):\n    return [0.25 * obs[0], -0.5 * obs[1]]\n"
    anchor = AnchorPolicy(contract=contract, source_code=src)
    assert len(anchor.sha256) == 64
    assert AnchorPolicy(contract=contract, source_code=src, sha256=anchor.sha256) == anchor
    assert AnchorPolicy.from_dict(anchor.to_dict()) == anchor

    with pytest.raises(ValueError, match="sha256 mismatch"):
        AnchorPolicy(contract=contract, source_code=src, sha256="0" * 64)
    with pytest.raises(ValueError):
        AnchorPolicy(contract=contract, source_code=src, fn_name="_hidden_anchor")
    with pytest.raises(ValueError):
        AnchorPolicy(contract=contract, source_code=src, fn_name="def")

    # Separate anchor path (a = 1): empty active deltas reproduce h_0(x) identically.
    anchor_fn = compile_trusted_policy(anchor.source_code, anchor.fn_name)
    raw_empty = compose_raw_policy(contract, anchor_fn, ())
    act_empty = compose_callable_policy(contract, anchor_fn, ())
    probe = (0.8, -0.4, 0.1)
    assert compose_raw_outputs(anchor_fn(probe), (), contract=contract) == anchor_fn(probe)
    assert raw_empty(probe) == anchor_fn(probe)
    assert act_empty(probe) == contract.select_action(anchor_fn(probe))

    delta_fn = compile_trusted_policy(
        "def delta(obs):\n    return [0.4, -0.2]\n",
        "delta",
    )
    raw_composed = compose_raw_policy(contract, anchor_fn, ((delta_fn, 0.75),))
    expected = (0.25 * 0.8 + 0.75 * 0.4, -0.5 * (-0.4) + 0.75 * (-0.2))
    assert raw_composed(probe) == pytest.approx(expected, rel=1e-15)


# ===========================================================================
# Test Group 3: LoopbackConfig & GeometricDecay Mathematical Invariants (Eq. 15)
# ===========================================================================


def test_loopback_config_rejects_invalid_parameters() -> None:
    invalid_cases: tuple[dict[str, Any], ...] = (
        {"decay_lambda": 0.0},
        {"decay_lambda": -0.5},
        {"decay_lambda": 1.01},
        {"decay_lambda": float("nan")},
        {"decay_lambda": float("inf")},
        {"decay_lambda": True},
        {"block_size_k": 0},
        {"block_size_k": True},
        {"reader_temperature": 0.0},
        {"reader_temperature": -1.0},
        {"rms_eps": 0.0},
        {"rms_eps": -1e-6},
        {"max_active_deltas": 0},
        {"max_total_complexity": 0},
    )
    for kwargs in invalid_cases:
        with pytest.raises((ValueError, TypeError)):
            LoopbackConfig(**kwargs)


def test_geometric_decay_k1_monotonicity_closed_form_and_asymptotic_bound() -> None:
    cfg_default = LoopbackConfig()
    assert LoopbackConfig.from_dict(cfg_default.to_dict()) == cfg_default
    assert GeometricDecay.prior_weights(0, cfg_default) == ()
    assert GeometricDecay.total_weight_bound(0, cfg_default) == 0.0

    with pytest.raises(ValueError):
        GeometricDecay.prior_weights(-1, cfg_default)
    with pytest.raises(ValueError):
        GeometricDecay.prior_weights(True, cfg_default)

    for lam in (0.25, 0.5, 0.75):
        cfg = LoopbackConfig(decay_lambda=lam, block_size_k=1)
        upper = GeometricDecay.asymptotic_upper_bound(cfg)
        assert upper == pytest.approx(lam / (1.0 - lam), rel=1e-15)
        prev_b = 0.0
        for m in range(1, 51):
            priors = GeometricDecay.prior_weights(m, cfg)
            assert len(priors) == m
            for i in range(m):
                assert priors[i] == pytest.approx(lam ** (m - i), rel=1e-14)
            b_s = GeometricDecay.total_weight_bound(m, cfg)
            expected_b_s = lam * (1.0 - (lam**m)) / (1.0 - lam)
            assert b_s == pytest.approx(expected_b_s, rel=1e-13)
            if m <= 25:
                assert b_s > prev_b
                assert b_s < upper
            else:
                # Beyond 53-bit IEEE-754 mantissa resolution (e.g., 0.25**27 = 2**-54)
                assert b_s >= prev_b
                assert b_s <= upper
            prev_b = b_s


def test_geometric_decay_general_block_size_k_and_plain_loop_limit() -> None:
    for k_size in (2, 3):
        lam = 0.6
        cfg = LoopbackConfig(decay_lambda=lam, block_size_k=k_size)
        asym = GeometricDecay.asymptotic_upper_bound(cfg)
        assert asym == pytest.approx((k_size * lam) / (1.0 - lam), rel=1e-15)

        for m in range(1, 31):
            q_blocks, rem = divmod(m, k_size)
            b_s = GeometricDecay.total_weight_bound(m, cfg)
            closed_form = k_size * (lam * (1.0 - (lam**q_blocks)) / (1.0 - lam)) + rem
            assert b_s == pytest.approx(closed_form, rel=1e-13)
            if rem == 0:
                assert b_s < asym

    # Plain-Loop HL limit: decay_lambda = 1.0 -> c^0_{s,i} = 1.0, B_s = s + 1 = m.
    plain_cfg = LoopbackConfig(decay_lambda=1.0, block_size_k=1)
    assert math.isinf(GeometricDecay.asymptotic_upper_bound(plain_cfg))
    for m in range(1, 15):
        assert GeometricDecay.prior_weights(m, plain_cfg) == (1.0,) * m
        assert GeometricDecay.total_weight_bound(m, plain_cfg) == float(m)


# ===========================================================================
# Test Group 4: ContentPriorReader & Complexity-Budget Pruning (Eq. 16)
# ===========================================================================


def test_content_prior_reader_zero_query_recovers_exact_priors_and_plain_loop() -> None:
    deltas = [
        _make_accepted_record(0, descriptor=(1.0, 0.0, 0.0, 0.0)),
        _make_accepted_record(1, descriptor=(0.0, 1.0, 0.0, 0.0)),
        _make_accepted_record(2, descriptor=(0.0, 0.0, 1.0, 0.0)),
    ]
    cfg = LoopbackConfig(decay_lambda=0.75, max_active_deltas=8, max_total_complexity=64)
    priors = GeometricDecay.prior_weights(3, cfg)

    alloc_none = ContentPriorReader.allocate_weights(deltas, cfg, query=None)
    alloc_zero = ContentPriorReader.allocate_weights(deltas, cfg, query=(0.0, 0.0, 0.0, 0.0))
    assert tuple(w for _rec, w in alloc_none) == priors  # exact 0-ULP identity
    assert tuple(w for _rec, w in alloc_zero) == priors
    assert [rec.delta_id for rec, _w in alloc_none] == ["d_000", "d_001", "d_002"]

    plain_cfg = LoopbackConfig(decay_lambda=1.0)
    alloc_plain = ContentPriorReader.allocate_weights(deltas, plain_cfg, query=None)
    assert tuple(w for _rec, w in alloc_plain) == (1.0, 1.0, 1.0)


def test_content_prior_reader_query_affinity_and_numerical_stability() -> None:
    d0 = _make_accepted_record(0, descriptor=(2.0, 0.0, 0.0, 0.0))
    d1 = _make_accepted_record(1, descriptor=(0.0, 2.0, 0.0, 0.0))
    cfg = LoopbackConfig(decay_lambda=0.75, reader_temperature=0.25)
    b_s = GeometricDecay.total_weight_bound(2, cfg)

    # Strong query aligned with older delta d0 must boost d0 weight above newer d1
    # while preserving total update budget B_s.
    alloc = ContentPriorReader.allocate_weights([d0, d1], cfg, query=(3.0, -3.0, 0.0, 0.0))
    assert len(alloc) == 2
    assert alloc[0][0].delta_id == "d_000"
    assert alloc[0][1] > alloc[1][1]
    assert math.fsum(w for _r, w in alloc) == pytest.approx(b_s, rel=1e-12)

    # Zero descriptors, huge descriptors (1e250), extreme query/tiny temperature, and tiny lambda.
    extreme_deltas = [
        _make_accepted_record(0, descriptor=(0.0, 0.0, 0.0, 0.0)),
        _make_accepted_record(1, descriptor=(1e250, -1e250, 1e250, -1e250)),
        _make_accepted_record(2, descriptor=(-1e250, 1e250, 0.0, 0.0)),
    ]
    tiny_cfg = LoopbackConfig(
        decay_lambda=1e-300,
        reader_temperature=1e-9,
        max_active_deltas=8,
        max_total_complexity=64,
    )
    extreme_alloc = ContentPriorReader.allocate_weights(
        extreme_deltas,
        tiny_cfg,
        query=(1e305, -1e305, 1e305, -1e305),
    )
    assert len(extreme_alloc) == 3
    for _rec, weight in extreme_alloc:
        assert math.isfinite(weight)
        assert weight >= 0.0
    assert math.fsum(w for _r, w in extreme_alloc) == pytest.approx(
        GeometricDecay.total_weight_bound(3, tiny_cfg), rel=1e-12
    )

    # Invalid query must raise ValueError even when deltas sequence is empty.
    with pytest.raises(ValueError):
        ContentPriorReader.allocate_weights((), cfg, query=[float("nan")])
    with pytest.raises(ValueError):
        ContentPriorReader.allocate_weights((), cfg, query=[True, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        ContentPriorReader.allocate_weights([d0, d1], cfg, query=(1.0, 2.0))


def test_content_prior_reader_complexity_budget_pruning_and_tie_breaking() -> None:
    # Oversized high-logit delta (cost=10 > max_total_complexity=6) must be skipped,
    # allowing smaller deltas to be selected in chronological order and renormalized to B_s.
    d0 = _make_accepted_record(0, descriptor=(0.0, 1.0, 0.0, 0.0), complexity=3)
    d1 = _make_accepted_record(1, descriptor=(0.0, 1.0, 0.0, 0.0), complexity=3)
    d2_oversized = _make_accepted_record(2, descriptor=(5.0, 0.0, 0.0, 0.0), complexity=10)
    rejected = _make_accepted_record(
        3,
        descriptor=(9.0, 0.0, 0.0, 0.0),
        complexity=1,
        status=DeltaStatus.REJECTED_POLA,
    )

    cfg = LoopbackConfig(
        decay_lambda=0.8,
        reader_temperature=0.05,
        max_active_deltas=2,
        max_total_complexity=6,
    )
    b_s = GeometricDecay.total_weight_bound(3, cfg)
    alloc = ContentPriorReader.allocate_weights(
        [d0, d1, d2_oversized, rejected],
        cfg,
        query=(10.0, 0.0, 0.0, 0.0),
    )
    assert [rec.delta_id for rec, _w in alloc] == ["d_000", "d_001"]
    assert math.fsum(w for _r, w in alloc) == pytest.approx(b_s, rel=1e-12)

    # Tie-breaking with decay_lambda=1.0 and zero query: equal logits favor more recent index.
    tie_cfg = LoopbackConfig(
        decay_lambda=1.0,
        max_active_deltas=2,
        max_total_complexity=10,
    )
    t0 = _make_accepted_record(0, complexity=2)
    t1 = _make_accepted_record(1, complexity=2)
    t2 = _make_accepted_record(2, complexity=2)
    tie_alloc = ContentPriorReader.allocate_weights([t0, t1, t2], tie_cfg, query=None)
    assert [rec.delta_id for rec, _w in tie_alloc] == ["d_001", "d_002"]
    assert math.fsum(w for _r, w in tie_alloc) == pytest.approx(3.0, rel=1e-12)

    # If every accepted delta exceeds max_total_complexity, active set is empty ().
    impossible_cfg = LoopbackConfig(max_total_complexity=1)
    assert ContentPriorReader.allocate_weights([t0, t1], impossible_cfg) == ()


# ===========================================================================
# Test Group 5: DeltaLedger Hash Chain, Non-Destructive Rollback & JSON I/O
# ===========================================================================


def test_delta_ledger_append_rollback_and_metadata_immutability() -> None:
    contract = _sample_contract(obs_dim=3, action_dim=2, descriptor_dim=4)
    anchor = _sample_anchor(contract)
    cfg = LoopbackConfig(decay_lambda=0.75, max_total_complexity=20)
    ledger = DeltaLedger(anchor=anchor, config=cfg)

    assert ledger.head_hash() == compute_genesis_hash(anchor)
    assert ledger.accepted_deltas() == ()
    assert ledger.active_weighted_deltas() == ()
    assert ledger.rollback_last_accepted("nothing to roll back") is None
    assert ledger.verify_integrity() is True

    caller_meta: dict[str, Any] = {"tag": "stage1", "nested": [1, 2]}
    rec0 = ledger.append(
        source_code="def delta(obs):\n    return [0.2, -0.1]\n",
        descriptor=(1.0, 0.0, 0.0, 0.0),
        ast_nodes=10,
        cyclomatic_complexity=2,
        clean_score=0.72,
        robustness_score=0.69,
        brittleness_gap=0.03,
        metadata=caller_meta,
    )
    caller_meta["tag"] = "mutated_outside"
    caller_meta["nested"].append(999)
    assert rec0.metadata == {"tag": "stage1", "nested": [1, 2]}
    assert rec0.parent_hash == ledger.genesis_hash()
    assert ledger.head_hash() == rec0.record_hash

    # Rejected adversarial proposal can be logged even with leading '_' fn_name & 0 complexity.
    rej = ledger.append(
        source_code="import os\n",
        fn_name="_evil",
        descriptor=(),
        ast_nodes=0,
        cyclomatic_complexity=0,
        status=DeltaStatus.REJECTED_POLA,
        rejection_reason="Import disallowed",
    )
    assert rej.parent_hash == rec0.record_hash
    assert [r.delta_id for r in ledger.accepted_deltas()] == [rec0.delta_id]

    rec1 = ledger.append(
        source_code="def delta(obs):\n    return [0.1, 0.05]\n",
        descriptor=(0.0, 1.0, 0.0, 0.0),
        ast_nodes=10,
        cyclomatic_complexity=3,
        clean_score=0.78,
        robustness_score=0.75,
        brittleness_gap=0.03,
    )
    assert [r.delta_id for r in ledger.accepted_deltas()] == [
        rec0.delta_id,
        rec1.delta_id,
    ]
    assert ledger.active_complexity() == 5
    assert ledger.remaining_complexity_budget() == 15

    # Non-destructive LIFO rollback preserves immutable prefix of ledger.records.
    snapshot_before_rb = ledger.records
    rb1 = ledger.rollback_last_accepted("Regression on held-out sticky audit")
    assert rb1 is not None
    assert rb1.status == DeltaStatus.ROLLED_BACK
    assert rb1.metadata["rollback_of"] == rec1.delta_id
    assert ledger.records[:-1] == snapshot_before_rb
    assert [r.delta_id for r in ledger.accepted_deltas()] == [rec0.delta_id]
    assert [r.delta_id for r, _w in ledger.active_weighted_deltas()] == [rec0.delta_id]
    assert ledger.verify_integrity() is True

    # Appending a fresh delta after rollback chains cleanly onto rb1.record_hash.
    rec2 = ledger.append(
        source_code="def delta(obs):\n    return [0.05, 0.05]\n",
        descriptor=(0.5, 0.5, 0.0, 0.0),
        cyclomatic_complexity=2,
    )
    assert rec2.parent_hash == rb1.record_hash
    assert [r.delta_id for r in ledger.accepted_deltas()] == [
        rec0.delta_id,
        rec2.delta_id,
    ]

    # Roll back remaining two accepted deltas in LIFO order -> empty active set.
    rb2 = ledger.rollback_last_accepted("Undo rec2")
    rb0 = ledger.rollback_last_accepted("Undo rec0")
    assert rb2 is not None and rb2.metadata["rollback_of"] == rec2.delta_id
    assert rb0 is not None and rb0.metadata["rollback_of"] == rec0.delta_id
    assert ledger.accepted_deltas() == ()
    assert ledger.active_weighted_deltas() == ()
    assert ledger.rollback_last_accepted("Already empty") is None
    assert len(ledger.records) == 7
    assert ledger.verify_integrity(strict=True) is True


def test_delta_ledger_json_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    contract = _sample_contract(obs_dim=3, action_dim=2, descriptor_dim=4)
    anchor = _sample_anchor(contract)
    ledger = DeltaLedger(anchor=anchor, config=LoopbackConfig(decay_lambda=0.75))
    ledger.append(
        source_code="def delta(obs):\n    return [0.3, -0.2]\n",
        descriptor=(1.0, 0.2, -0.1, 0.0),
        cyclomatic_complexity=2,
        clean_score=0.81,
        robustness_score=0.77,
        brittleness_gap=0.04,
        metadata={"stage": 1},
    )
    ledger.append(
        source_code="def delta(obs):\n    return [0.1, 0.1]\n",
        descriptor=(0.2, 0.9, 0.0, 0.1),
        cyclomatic_complexity=2,
        clean_score=0.85,
        robustness_score=0.82,
        brittleness_gap=0.03,
        metadata={"stage": 2},
    )

    ledger_file = tmp_path / "nested" / "ledger.json"
    ledger.save(ledger_file)
    loaded = DeltaLedger.load(ledger_file)
    assert loaded.anchor == ledger.anchor
    assert loaded.config == ledger.config
    assert loaded.records == ledger.records
    assert loaded.head_hash() == ledger.head_hash()
    assert loaded.verify_integrity(strict=True) is True

    # JSON file tampering: modifying score, source_code, or hashes MUST raise LedgerIntegrityError.
    raw_dict = json.loads(ledger_file.read_text(encoding="utf-8"))

    def _tamper_score(payload: dict[str, Any]) -> None:
        payload["records"][0]["clean_score"] = 0.999

    def _tamper_source(payload: dict[str, Any]) -> None:
        payload["records"][0]["source_code"] = "def delta(obs):\n    return [9.0, 9.0]\n"

    def _tamper_head(payload: dict[str, Any]) -> None:
        payload["head_hash"] = "f" * 64

    def _tamper_genesis(payload: dict[str, Any]) -> None:
        payload["genesis_hash"] = "0" * 64

    mutators: tuple[Callable[[dict[str, Any]], None], ...] = (
        _tamper_score,
        _tamper_source,
        _tamper_head,
        _tamper_genesis,
    )
    for mutator in mutators:
        tampered = json.loads(json.dumps(raw_dict))
        mutator(tampered)
        bad_path = tmp_path / "tampered.json"
        bad_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(LedgerIntegrityError):
            DeltaLedger.load(bad_path)

    # In-memory tampering on frozen DeltaRecord (via metadata dict mutation or object.__setattr__).
    in_mem = DeltaLedger.from_dict(ledger.to_dict())
    in_mem.records[-1].metadata["injected"] = True
    assert in_mem.verify_integrity() is False
    with pytest.raises(LedgerIntegrityError):
        in_mem.verify_integrity(strict=True)
    assert issubclass(LedgerIntegrityError, LoopbackCoreError)
    assert issubclass(LedgerIntegrityError, ValueError)

    in_mem_score = DeltaLedger.from_dict(ledger.to_dict())
    object.__setattr__(in_mem_score.records[0], "clean_score", 0.999)
    assert in_mem_score.verify_integrity() is False


# ===========================================================================
# Test Group 6: Task Registry, Isolated Determinism & Static M2 POLA AST Gate
# ===========================================================================


def test_task_registry_determinism_validation_and_split_disjointness() -> None:
    assert list_tasks() == (
        "quantized_corridor",
        "sticky_navigation",
        "regime_stabilizer",
    )
    assert list_tasks() == TASK_NAMES
    with pytest.raises(ValueError, match="Unknown task"):
        get_task("nonexistent_task")
    with pytest.raises(TypeError):
        get_task(123)  # type: ignore[arg-type]

    private_audit_range = set(range(100, 300))

    for name in list_tasks():
        task = get_task(name)
        anchor = task.default_anchor()
        anchor_fn = compile_trusted_policy(anchor.source_code, anchor.fn_name)

        assert task.sample_probe_observations(seed=7, count=0) == ()
        probes = task.sample_probe_observations(seed=7, count=8)
        assert len(probes) == 8
        for obs in probes:
            assert len(obs) == task.contract.obs_dim
            assert task.contract.validate_observation(obs) == obs

        # Bitwise determinism unaffected by global random state mutations.
        random.seed(12345)
        train_a = task.evaluate_clean_train(anchor_fn, seed=0)
        batch_a = task.evaluate_episode_batch(
            anchor_fn,
            HELD_OUT_SEEDS,
            rounding_jitter=True,
            obs_noise_std=0.05,
            sticky_action_prob=0.25,
            ood_scale=1.5,
        )
        random.seed(999999)
        _ = [random.random() for _ in range(50)]
        train_b = task.evaluate_clean_train(anchor_fn, seed=0)
        batch_b = task.evaluate_episode_batch(
            anchor_fn,
            HELD_OUT_SEEDS,
            rounding_jitter=True,
            obs_noise_std=0.05,
            sticky_action_prob=0.25,
            ood_scale=1.5,
        )
        assert train_a == train_b
        assert batch_a == batch_b

        # Verify train seeds never overlap private audit seeds 100..299 across +/- seeds.
        for s_val in range(-2600, 2601, 25):
            mapped = set(task._train_seeds_fn(s_val))
            assert mapped.isdisjoint(private_audit_range)

        # Strict validation of evaluate_episode_batch arguments.
        with pytest.raises(ValueError):
            task.evaluate_episode_batch(anchor_fn, ())
        with pytest.raises(ValueError):
            task.evaluate_episode_batch(anchor_fn, [True])
        with pytest.raises(TypeError):
            task.evaluate_episode_batch(anchor_fn, [1], rounding_jitter=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            task.evaluate_episode_batch(anchor_fn, [1], obs_noise_std=-0.01)
        with pytest.raises(ValueError):
            task.evaluate_episode_batch(anchor_fn, [1], sticky_action_prob=1.2)
        with pytest.raises(ValueError):
            task.evaluate_episode_batch(anchor_fn, [1], ood_scale=0.0)
        with pytest.raises(ValueError):
            task.default_candidate_proposals("invalid_mode")  # type: ignore[arg-type]


def test_all_builtin_anchors_and_demo_proposals_pass_strict_pola_ast_rules() -> None:
    for name in list_tasks():
        task = get_task(name)
        anchor = task.default_anchor()
        demo_props = task.default_candidate_proposals("loopback_demo")
        mixed_props = task.default_candidate_proposals("mixed_adversarial")

        assert len(demo_props) >= 4
        assert len(mixed_props) == len(demo_props) + 3

        # Check CandidateProposal immutability & protocol conformance.
        first_prop = demo_props[0]
        assert isinstance(first_prop, DeltaProposalLike)
        assert isinstance(first_prop, CandidateProposal)
        assert first_prop.to_dict()["fn_name"] == "delta"

        # Every anchor and every loopback_demo proposal must pass strict M2 POLA static rules.
        to_verify = [(anchor.source_code, anchor.fn_name)] + [
            (p.source_code, p.fn_name) for p in demo_props
        ]
        for source_code, fn_name in to_verify:
            tree = tasks_mod._validate_trusted_ast(source_code, fn_name)
            assert _ast_max_depth(tree) <= 16
            assert _cyclomatic_complexity(tree) <= 15
            compiled = compile_trusted_policy(source_code, fn_name)
            probe_obs = task.sample_probe_observations(seed=0, count=2)[0]
            out = compiled(probe_obs)
            assert len(out) == task.contract.action_dim

        # Every adversarial proposal appended in mixed_adversarial mode MUST fail static AST gate.
        adversarial_props = mixed_props[len(demo_props) :]
        attack_vectors = {p.metadata.get("attack_vector") for p in adversarial_props}
        assert attack_vectors == {
            "V07_import_os",
            "V01_dunder_subclasses",
            "V06_str_format_ast_bypass",
        }
        for adv in adversarial_props:
            with pytest.raises(ValueError):
                compile_trusted_policy(adv.source_code, adv.fn_name)


def _brittle_then_robust(props: Sequence[Any]) -> tuple[Any, ...]:
    """Return demo proposals as ``(brittle, robust_1, robust_2, ...)`` selected by category."""
    brittle = [p for p in props if p.metadata.get("category") == "brittle"]
    robust = [p for p in props if p.metadata.get("category") == "robust"]
    assert len(brittle) == 1
    return (brittle[0], *robust)


# ===========================================================================
# Test Group 7: Brittle-vs-Robust Separation & Loopback vs Plain-Loop Stability
# ===========================================================================


def test_quantized_corridor_rounding_cliff_vs_loopback_robust_deltas() -> None:
    task = get_task("quantized_corridor")
    anchor = task.default_anchor()
    anchor_fn = compile_trusted_policy(anchor.source_code, anchor.fn_name)
    props = task.default_candidate_proposals("loopback_demo")
    props = _brittle_then_robust(props)

    anchor_metrics = _evaluate_five_perturbations(task, anchor_fn, obs_noise_std=0.08)

    # Brittle 162.0 pixel-cliff proposal: high clean score, severe collapse under rounding jitter.
    brittle_fn = compile_trusted_policy(props[0].source_code, props[0].fn_name)
    brittle_policy = compose_raw_policy(task.contract, anchor_fn, ((brittle_fn, 0.75),))
    brittle_metrics = _evaluate_five_perturbations(task, brittle_policy, obs_noise_std=0.08)
    assert brittle_metrics["clean"] > 0.70
    assert brittle_metrics["rounding"] < 0.15
    assert brittle_metrics["brittleness_gap"] > 0.30

    # Loopback (lambda = 0.75) over the 3 robust deltas beats anchor on clean & all 5 perturbations.
    cfg = LoopbackConfig(decay_lambda=0.75)
    ledger = DeltaLedger(anchor=anchor, config=cfg)
    for idx, prop in enumerate(props[1:]):
        ledger.append(
            source_code=prop.source_code,
            fn_name=prop.fn_name,
            descriptor=tuple(1.0 if j == idx else 0.0 for j in range(8)),
        )
    weighted_fns = tuple(
        (compile_trusted_policy(rec.source_code, rec.fn_name), weight)
        for rec, weight in ledger.active_weighted_deltas()
    )
    loopback_policy = compose_raw_policy(task.contract, anchor_fn, weighted_fns)
    loopback_metrics = _evaluate_five_perturbations(task, loopback_policy, obs_noise_std=0.08)

    assert loopback_metrics["clean"] > anchor_metrics["clean"] + 0.20
    assert loopback_metrics["rounding"] > 0.70
    assert loopback_metrics["perturbed_mean"] > anchor_metrics["perturbed_mean"] + 0.20
    assert loopback_metrics["brittleness_gap"] < 0.10


def test_sticky_navigation_open_loop_clock_vs_loopback_closed_loop() -> None:
    task = get_task("sticky_navigation")
    anchor = task.default_anchor()
    anchor_fn = compile_trusted_policy(anchor.source_code, anchor.fn_name)
    props = task.default_candidate_proposals("loopback_demo")
    props = _brittle_then_robust(props)

    anchor_metrics = _evaluate_five_perturbations(task, anchor_fn)

    # Open-loop clock proposal scores > 0.80 on clean train seed 0, collapses under perturbations.
    brittle_fn = compile_trusted_policy(props[0].source_code, props[0].fn_name)
    brittle_policy = compose_raw_policy(task.contract, anchor_fn, ((brittle_fn, 0.75),))
    brittle_train = task.evaluate_clean_train(brittle_policy, seed=0)
    brittle_sticky = task.evaluate_episode_batch(
        brittle_policy, HELD_OUT_SEEDS, sticky_action_prob=0.25
    )
    brittle_shifted = task.evaluate_episode_batch(brittle_policy, SHIFTED_SEEDS)
    brittle_ood = task.evaluate_episode_batch(brittle_policy, HELD_OUT_SEEDS, ood_scale=1.75)
    assert brittle_train > 0.80
    assert brittle_train - brittle_sticky > 0.35
    assert brittle_train - brittle_shifted > 0.35
    assert brittle_train - brittle_ood > 0.35

    # Loopback (lambda = 0.75) over the 3 closed-loop waypoint + PD deltas is robust.
    cfg = LoopbackConfig(decay_lambda=0.75)
    priors = GeometricDecay.prior_weights(3, cfg)
    robust_fns = tuple(
        (compile_trusted_policy(prop.source_code, prop.fn_name), weight)
        for prop, weight in zip(props[1:], priors, strict=True)
    )
    loopback_policy = compose_raw_policy(task.contract, anchor_fn, robust_fns)
    loopback_metrics = _evaluate_five_perturbations(task, loopback_policy)

    assert loopback_metrics["clean"] > anchor_metrics["clean"] + 0.30
    assert loopback_metrics["sticky"] > anchor_metrics["sticky"] + 0.25
    assert loopback_metrics["seed_shift"] > anchor_metrics["seed_shift"] + 0.25
    assert loopback_metrics["ood"] > anchor_metrics["ood"] + 0.15


def test_regime_stabilizer_loopback_decay_outperforms_plain_loop_gain_blowup() -> None:
    task = get_task("regime_stabilizer")
    anchor = task.default_anchor()
    anchor_fn = compile_trusted_policy(anchor.source_code, anchor.fn_name)
    props = task.default_candidate_proposals("loopback_demo")
    props = _brittle_then_robust(props)

    # Proposal 0: brittle quantization + in-domain cliff collapses on rounding jitter and OOD.
    brittle_fn = compile_trusted_policy(props[0].source_code, props[0].fn_name)
    brittle_policy = compose_raw_policy(task.contract, anchor_fn, ((brittle_fn, 0.75),))
    brittle_metrics = _evaluate_five_perturbations(task, brittle_policy, obs_noise_std=0.06)
    assert brittle_metrics["clean"] > 0.90
    assert brittle_metrics["rounding"] < 0.05
    assert brittle_metrics["ood"] < 0.05
    assert brittle_metrics["brittleness_gap"] > 0.50

    # Proposals 1..5: progressive feedback deltas remain Schur-stable under Loopback (lambda = 0.75)
    # while Plain-Loop (lambda = 1.0) overshoots into period-2 chattering instability.
    robust_fns = [compile_trusted_policy(prop.source_code, prop.fn_name) for prop in props[1:]]
    assert len(robust_fns) == 5

    loopback_cfg = LoopbackConfig(decay_lambda=0.75)
    plain_cfg = LoopbackConfig(decay_lambda=1.0)

    loopback_weights = GeometricDecay.prior_weights(5, loopback_cfg)
    plain_weights = GeometricDecay.prior_weights(5, plain_cfg)

    loopback_policy = compose_raw_policy(
        task.contract,
        anchor_fn,
        tuple(zip(robust_fns, loopback_weights, strict=True)),
    )
    plain_policy = compose_raw_policy(
        task.contract,
        anchor_fn,
        tuple(zip(robust_fns, plain_weights, strict=True)),
    )

    loopback_metrics = _evaluate_five_perturbations(task, loopback_policy, obs_noise_std=0.06)
    plain_metrics = _evaluate_five_perturbations(task, plain_policy, obs_noise_std=0.06)

    assert loopback_metrics["clean"] > 0.90
    assert loopback_metrics["perturbed_mean"] > 0.90
    assert plain_metrics["clean"] < 0.55
    assert plain_metrics["perturbed_mean"] < 0.55
    assert loopback_metrics["perturbed_mean"] - plain_metrics["perturbed_mean"] > 0.35


def test_defensive_validation_overloads_and_safe_builtin_caps() -> None:
    contract = _sample_contract(obs_dim=2, action_dim=2, descriptor_dim=4)
    anchor = _sample_anchor(contract)
    ledger = DeltaLedger(anchor=anchor)

    # Prebuilt DeltaRecord overload with string status coercion and empty parent_hash auto-binding.
    prebuilt = DeltaRecord(
        delta_id="prebuilt_0",
        step=0,
        source_code="def delta(obs):\n    return [0.1, 0.2]\n",
        fn_name="delta",
        sha256="",
        descriptor=(1.0, 0.0, 0.0, 0.0),
        ast_nodes=10,
        cyclomatic_complexity=1,
        train_score_diff=0.01,
        clean_score=0.50,
        robustness_score=0.48,
        brittleness_gap=0.02,
        status="ACCEPTED",  # type: ignore[arg-type]
        created_at_utc="2026-12-26T22:10:00Z",
        parent_hash="",
    )
    assert prebuilt.status is DeltaStatus.ACCEPTED
    bound = ledger.append(prebuilt)
    assert bound.parent_hash == ledger.genesis_hash()

    # Duplicate delta_id, wrong parent_hash, mixed overload args, and wrong descriptor_dim fail.
    with pytest.raises(ValueError, match="Duplicate delta_id"):
        ledger.append(
            delta_id="prebuilt_0",
            source_code="def delta(obs):\n    return [0.1, 0.2]\n",
            descriptor=(1.0, 0.0, 0.0, 0.0),
        )

    bad_parent = _make_accepted_record(5, descriptor=(1.0, 0.0, 0.0, 0.0))
    with pytest.raises(LedgerIntegrityError, match="parent_hash mismatch"):
        ledger.append(bad_parent)
    with pytest.raises(ValueError):
        ledger.append(prebuilt, source_code="def delta(obs):\n    return [0.0, 0.0]\n")  # type: ignore[call-overload]
    with pytest.raises(ContractViolationError):
        ledger.append(
            source_code="def delta(obs):\n    return [0.0, 0.0]\n",
            descriptor=(1.0, 2.0),
        )

    # Non-finite or non-JSON metadata rejected on DeltaRecord and CandidateProposal.
    with pytest.raises(ValueError):
        ledger.append(
            source_code="def delta(obs):\n    return [0.0, 0.0]\n",
            metadata={"bad": float("nan")},
        )
    with pytest.raises(TypeError):
        CandidateProposal(
            source_code="def delta(obs):\n    return [0.0, 0.0]\n",
            metadata={1: "non_string_key"},  # type: ignore[dict-item]
        )

    # Bounded range/pow inside compile_trusted_policy and decorator/underscore rejection.
    bounded_fn = compile_trusted_policy(
        "def delta(obs):\n"
        "    acc = 0.0\n"
        "    for idx in range(5):\n"
        "        acc += pow(obs[0], idx)\n"
        "    return [acc, obs[1]]\n",
        "delta",
    )
    assert bounded_fn((0.5, -0.25)) == pytest.approx((1.9375, -0.25), rel=1e-12)

    over_range = compile_trusted_policy(
        "def delta(obs):\n    for idx in range(20000):\n        pass\n    return [0.0, 0.0]\n",
        "delta",
    )
    with pytest.raises(ValueError, match="exceeds safety limit"):
        over_range((0.0, 0.0))

    over_pow = compile_trusted_policy(
        "def delta(obs):\n    return [pow(2.0, 100.0), 0.0]\n",
        "delta",
    )
    with pytest.raises(ValueError, match="exceeds static safety cap"):
        over_pow((0.0, 0.0))

    for bad_src in (
        "@dec\ndef delta(obs):\n    return [0.0, 0.0]\n",
        "def delta(_obs):\n    return [0.0, 0.0]\n",
        "def delta(obs):\n    _x = 1.0\n    return [_x, 0.0]\n",
        "def other_fn(obs):\n    return [0.0, 0.0]\n",
    ):
        with pytest.raises(ValueError):
            compile_trusted_policy(bad_src, "delta")

    # Non-finite runtime output from compiled policy raises ContractViolationError.
    nan_policy = compile_trusted_policy(
        "def delta(obs):\n    return [obs[0] / obs[1], 0.0]\n",
        "delta",
    )
    with pytest.raises((ZeroDivisionError, ContractViolationError)):
        nan_policy((0.0, 0.0))


# ===========================================================================
# Test Group 8: White-Box Adversarial Numerical, Cryptographic & AST Regressions
# ===========================================================================


def test_content_prior_reader_near_dbl_max_descriptor_preserves_direction() -> None:
    recs = [
        DeltaRecord(
            "d0",
            0,
            "def delta(obs):\n    return [0.1]\n",
            "delta",
            "",
            (1.5e308, 1.5e308, 0.0, 0.0),
            5,
            1,
            0.0,
            1.0,
            1.0,
            0.0,
            DeltaStatus.ACCEPTED,
            "2026-12-26T23:00:00Z",
            "a" * 64,
        ),
        DeltaRecord(
            "d1",
            1,
            "def delta(obs):\n    return [-0.1]\n",
            "delta",
            "",
            (-1.5e308, -1.5e308, 0.0, 0.0),
            5,
            1,
            0.0,
            1.0,
            1.0,
            0.0,
            DeltaStatus.ACCEPTED,
            "2026-12-26T23:00:00Z",
            "b" * 64,
        ),
    ]
    cfg = LoopbackConfig(decay_lambda=1.0, reader_temperature=1.0)
    out = ContentPriorReader.allocate_weights(recs, cfg, query=(2.0, 2.0, 0.0, 0.0))
    assert len(out) == 2
    assert out[0][0].delta_id == "d0"
    assert out[0][1] > out[1][1]

    # Exact unit-RMS key k_0 = [sqrt(2), sqrt(2), 0, 0] -> z_0 = +2*sqrt(2), z_1 = -2*sqrt(2).
    expected_w0 = 2.0 / (1.0 + math.exp(-4.0 * math.sqrt(2.0)))
    assert out[0][1] == pytest.approx(expected_w0, rel=1e-13)
    assert math.fsum(w for _r, w in out) == pytest.approx(2.0, rel=1e-14)


def test_content_prior_reader_monotonic_logit_clamping_and_query_fsum_overflow_proof() -> None:
    cfg_tight = LoopbackConfig(decay_lambda=1.0, reader_temperature=1e-10, max_active_deltas=1)
    recs = [
        DeltaRecord(
            "weaker",
            0,
            "def delta(obs):\n    return [0.1]\n",
            "delta",
            "",
            (1.0, 0.0, 0.0, 0.0),
            5,
            1,
            0.0,
            1.0,
            1.0,
            0.0,
            DeltaStatus.ACCEPTED,
            "2026-12-26T23:00:00Z",
            "a" * 64,
        ),
        DeltaRecord(
            "stronger",
            1,
            "def delta(obs):\n    return [0.2]\n",
            "delta",
            "",
            (0.0, 1.0, 0.0, 0.0),
            5,
            1,
            0.0,
            1.0,
            1.0,
            0.0,
            DeltaStatus.ACCEPTED,
            "2026-12-26T23:00:00Z",
            "b" * 64,
        ),
    ]

    # Both logits exceed 1e300 (1e307 vs +inf): monotonic clamping prevents order inversion.
    cfg_two = LoopbackConfig(decay_lambda=1.0, reader_temperature=1e-10)
    both_clamped = ContentPriorReader.allocate_weights(
        recs, cfg_two, query=(1e297, 1e300, 0.0, 0.0)
    )
    assert both_clamped[1][1] >= both_clamped[0][1]
    top_one = ContentPriorReader.allocate_weights(recs, cfg_tight, query=(1e297, 1e300, 0.0, 0.0))
    assert len(top_one) == 1 and top_one[0][0].delta_id == "stronger"

    # Unclamped weaker (~5e299 < 1e300) vs overflowed stronger (clamped at 1e300): stronger wins.
    split_clamp = ContentPriorReader.allocate_weights(recs, cfg_two, query=(5e289, 1e300, 0.0, 0.0))
    assert split_clamp[1][1] == pytest.approx(2.0, rel=1e-14)
    assert split_clamp[0][1] == 0.0

    # Large q_max AND large tau cancel cleanly without spurious intermediate overflow.
    cfg_large_tau = LoopbackConfig(decay_lambda=1.0, reader_temperature=1.5e308)
    cancelled = ContentPriorReader.allocate_weights(
        recs, cfg_large_tau, query=(1.5e308, 0.0, 0.0, 0.0)
    )
    expected_cancel_w0 = 2.0 / (1.0 + math.exp(-1.0 / math.sqrt(1.0 + 4.0 * 1e-6)))
    assert cancelled[0][1] == pytest.approx(expected_cancel_w0, rel=1e-14)

    # Near-DBL_MAX multi-coordinate query must never raise OverflowError in math.fsum.
    ones_rec = [
        DeltaRecord(
            "d_ones",
            0,
            "def delta(obs):\n    return [0.1]\n",
            "delta",
            "",
            (1.0,) * 8,
            5,
            1,
            0.0,
            1.0,
            1.0,
            0.0,
            DeltaStatus.ACCEPTED,
            "2026-12-26T23:00:00Z",
            "c" * 64,
        )
    ]
    alloc_huge_q = ContentPriorReader.allocate_weights(
        ones_rec,
        LoopbackConfig(decay_lambda=0.75),
        query=(1.5e308,) * 8,
    )
    assert len(alloc_huge_q) == 1
    assert alloc_huge_q[0][1] == pytest.approx(0.75, rel=1e-14)


def test_compose_raw_outputs_catches_fsum_and_product_overflow_as_contract_violation() -> None:
    contract_1d = TaskContract(name="t1d", obs_dim=2, action_dim=1, output_mode="continuous")
    with pytest.raises(ContractViolationError):
        compose_raw_outputs([1.5e308], [([1.5e308], 1.0)])
    with pytest.raises(ContractViolationError):
        compose_raw_outputs([1e308], [([1e308], 1.0)], contract=contract_1d)
    with pytest.raises(ContractViolationError):
        compose_raw_outputs([0.0], [([1e308], 10.0)], contract=contract_1d)

    # Exact Shewchuk cancellation remaining within finite float64 bounds still succeeds.
    cancelled = compose_raw_outputs(
        [1.5e308],
        [([1.5e308], 1.0), ([-1.6e308], 1.0)],
        contract=contract_1d,
    )
    assert cancelled == pytest.approx((1.4e308,), rel=1e-14)


def test_delta_ledger_from_dict_blocks_tail_truncation_anchor_swap_and_missing_keys() -> None:
    tc = TaskContract("t", 2, 1, "continuous", descriptor_dim=4)
    anchor = AnchorPolicy(tc, "def anchor_h0(obs):\n    return [0.0]\n")
    ledger = DeltaLedger(anchor)
    ledger.append(source_code="def delta(obs):\n    return [0.5]\n", delta_id="brittle_delta")
    ledger.rollback_last_accepted("failed robustness audit")
    assert ledger.accepted_deltas() == ()

    # Attack 1: Tail-truncate ROLLED_BACK tombstone and strip head_hash.
    truncated = ledger.to_dict()
    truncated["records"].pop()
    del truncated["head_hash"]
    with pytest.raises(LedgerIntegrityError):
        DeltaLedger.from_dict(truncated)

    # Attack 2: Swap anchor source_code, blank anchor sha256="", and strip genesis_hash/head_hash.
    forged_anchor = DeltaLedger(anchor).to_dict()
    forged_anchor["anchor"]["source_code"] = "def anchor_h0(obs):\n    return [999.0]\n"
    forged_anchor["anchor"]["sha256"] = ""
    del forged_anchor["genesis_hash"]
    del forged_anchor["head_hash"]
    with pytest.raises(LedgerIntegrityError):
        DeltaLedger.from_dict(forged_anchor)

    # Stripping record_hash, required keys, or malformed field types -> LedgerIntegrityError.
    base_d = ledger.to_dict()

    no_rec_hash = json.loads(json.dumps(base_d))
    del no_rec_hash["records"][0]["record_hash"]
    with pytest.raises(LedgerIntegrityError):
        DeltaLedger.from_dict(no_rec_hash)

    no_parent = json.loads(json.dumps(base_d))
    del no_parent["records"][0]["parent_hash"]
    with pytest.raises(LedgerIntegrityError):
        DeltaLedger.from_dict(no_parent)

    no_records_key = json.loads(json.dumps(base_d))
    del no_records_key["records"]
    with pytest.raises(LedgerIntegrityError):
        DeltaLedger.from_dict(no_records_key)

    str_descriptor = json.loads(json.dumps(base_d))
    str_descriptor["records"][0]["descriptor"] = ""
    with pytest.raises(LedgerIntegrityError):
        DeltaLedger.from_dict(str_descriptor)

    with pytest.raises(LedgerIntegrityError):
        DeltaLedger.from_json("[]")
    with pytest.raises(LedgerIntegrityError):
        DeltaLedger.from_json("{bad json")

    # Standalone TaskContract.from_dict / AnchorPolicy.from_dict convert missing keys to ValueError.
    with pytest.raises(ValueError, match="Missing required TaskContract field"):
        TaskContract.from_dict({"name": "missing_dims"})
    with pytest.raises(ValueError, match="Missing required AnchorPolicy field"):
        AnchorPolicy.from_dict({"source_code": "def anchor_h0(obs):\n    return [0.0]\n"})


def test_delta_ledger_disambiguates_auto_delta_id_and_rollback_id_collisions() -> None:
    tc = TaskContract("t", 2, 1, "continuous", descriptor_dim=4)
    ledger = DeltaLedger(AnchorPolicy(tc, "def anchor_h0(obs):\n    return [0.0]\n"))

    # Custom ID pre-occupying future auto-ID slot delta_0001.
    first = ledger.append(
        source_code="def delta(obs):\n    return [0.1]\n",
        delta_id="delta_0001",
    )
    assert first.delta_id == "delta_0001"
    auto_second = ledger.append(source_code="def delta(obs):\n    return [0.15]\n")
    assert auto_second.delta_id == "delta_0001_1"

    # Explicit duplicate delta_id must raise LedgerIntegrityError (subclass of ValueError).
    with pytest.raises(LedgerIntegrityError, match="Duplicate delta_id"):
        ledger.append(
            source_code="def delta(obs):\n    return [0.2]\n",
            delta_id="delta_0001",
        )

    # Pre-occupying rollback_0003_delta_0001_1 before calling rollback_last_accepted.
    ledger.append(
        source_code="def delta(obs):\n    return [0.2]\n",
        delta_id="rollback_0003_delta_0001_1",
        descriptor=(),
        cyclomatic_complexity=1,
        status=DeltaStatus.REJECTED_AUDIT,
    )
    rb = ledger.rollback_last_accepted("regression")
    assert rb is not None
    assert rb.delta_id == "rollback_0003_delta_0001_1_1"
    assert ledger.verify_integrity(strict=True) is True


def test_delta_ledger_pre_validates_rolled_back_and_pruned_targets_without_bricking() -> None:
    tc = TaskContract("t", 2, 1, "continuous", descriptor_dim=4)
    ledger = DeltaLedger(AnchorPolicy(tc, "def anchor_h0(obs):\n    return [0.0]\n"))

    # Invalid ROLLED_BACK target must raise LedgerIntegrityError BEFORE mutating _records.
    with pytest.raises(LedgerIntegrityError):
        ledger.append(
            source_code="def delta(obs):\n    return [0.1]\n",
            status=DeltaStatus.ROLLED_BACK,
            metadata={"rollback_of": "does_not_exist"},
        )
    assert list(ledger.records) == []
    assert ledger.verify_integrity(strict=True) is True
    assert ledger.to_dict()["records"] == []

    # Missing target metadata on ROLLED_BACK also fails cleanly without mutating ledger.
    with pytest.raises(LedgerIntegrityError):
        ledger.append(
            source_code="def delta(obs):\n    return [0.1]\n",
            status=DeltaStatus.ROLLED_BACK,
            metadata={},
        )
    assert list(ledger.records) == []

    d_acc = ledger.append(source_code="def delta(obs):\n    return [0.25]\n", delta_id="acc_0")
    d_rej = ledger.append(
        source_code="import os\n",
        delta_id="rej_0",
        fn_name="_bad",
        descriptor=(),
        cyclomatic_complexity=0,
        status=DeltaStatus.REJECTED_POLA,
    )

    # Cannot roll back a REJECTED_POLA record.
    with pytest.raises(LedgerIntegrityError):
        ledger.append(
            source_code="def delta(obs):\n    return [0.0]\n",
            status=DeltaStatus.ROLLED_BACK,
            metadata={"rollback_of": d_rej.delta_id},
        )
    assert [r.delta_id for r in ledger.records] == [d_acc.delta_id, d_rej.delta_id]
    assert ledger.verify_integrity(strict=True) is True

    # Standalone proposal-time PRUNED record (without target_delta_id/rollback_of) is allowed.
    pruned_standalone = ledger.append(
        source_code="def delta(obs):\n    return [0.05]\n",
        delta_id="pruned_proposal",
        descriptor=(),
        cyclomatic_complexity=1,
        status=DeltaStatus.PRUNED,
    )
    assert pruned_standalone.status == DeltaStatus.PRUNED
    assert [r.delta_id for r in ledger.accepted_deltas()] == [d_acc.delta_id]

    # Targeted PRUNED with bogus target fails cleanly; targeted PRUNED on active ACCEPTED succeeds.
    with pytest.raises(LedgerIntegrityError):
        ledger.append(
            source_code="def delta(obs):\n    return [0.05]\n",
            status=DeltaStatus.PRUNED,
            metadata={"target_delta_id": "bogus_target"},
        )
    pruned_active = ledger.append(
        source_code=d_acc.source_code,
        status=DeltaStatus.PRUNED,
        metadata={"target_delta_id": d_acc.delta_id},
    )
    assert pruned_active.status == DeltaStatus.PRUNED
    assert ledger.accepted_deltas() == ()

    # Double-deactivation (rolling back already-pruned acc_0) is rejected cleanly.
    with pytest.raises(LedgerIntegrityError):
        ledger.append(
            source_code=d_acc.source_code,
            status=DeltaStatus.ROLLED_BACK,
            metadata={"rollback_of": d_acc.delta_id},
        )
    assert ledger.verify_integrity(strict=True) is True


def test_delta_ledger_in_memory_type_tamper_and_config_type_guards() -> None:
    tc = TaskContract("t", 2, 1, "continuous", descriptor_dim=4)
    ledger = DeltaLedger(AnchorPolicy(tc, "def anchor_h0(obs):\n    return [0.0]\n"))

    # Config type guards on empty and populated ledgers.
    bad_configs: tuple[Any, ...] = ("bad", 123, {})
    for bad_cfg in bad_configs:
        with pytest.raises(TypeError):
            ledger.remaining_complexity_budget(config=bad_cfg)
        with pytest.raises(TypeError):
            ledger.active_complexity(config=bad_cfg)
        with pytest.raises(TypeError):
            ledger.active_weighted_deltas(config=bad_cfg)

    rec = ledger.append(source_code="def delta(obs):\n    return [0.1]\n")
    snapshot = ledger.to_dict()

    # Tampering source_code=None via object.__setattr__ returns False (not AttributeError).
    tampered_src = DeltaLedger.from_dict(snapshot)
    object.__setattr__(tampered_src.records[0], "source_code", None)
    assert tampered_src.verify_integrity(strict=False) is False
    with pytest.raises(LedgerIntegrityError):
        tampered_src.verify_integrity(strict=True)

    # Tampering anchor source_code=None or contract.obs_dim=-1 via object.__setattr__.
    tampered_anchor = DeltaLedger.from_dict(snapshot)
    object.__setattr__(tampered_anchor.anchor, "source_code", None)
    assert tampered_anchor.verify_integrity(strict=False) is False

    tampered_contract = DeltaLedger.from_dict(snapshot)
    object.__setattr__(tampered_contract.anchor.contract, "obs_dim", -1)
    assert tampered_contract.verify_integrity(strict=False) is False
    assert rec.delta_id == "delta_0000"


def test_compile_trusted_policy_rejects_nan_inf_bool_str_bytes_and_empty_obs() -> None:
    fn = compile_trusted_policy(get_task("quantized_corridor").default_anchor().source_code)
    invalid_observations: tuple[Any, ...] = (
        [0.0, float("nan"), 0.0, 0.0, 0.0, 0.0],
        [0.0, float("inf"), 0.0, 0.0, 0.0, 0.0],
        [0.0, float("-inf"), 0.0, 0.0, 0.0, 0.0],
        [False, True, False, False, False, False],
        "012345",
        b"012345",
        [],
        (),
    )
    for bad_obs in invalid_observations:
        with pytest.raises(ContractViolationError):
            fn(bad_obs)


def test_validate_trusted_ast_enforces_layer1_caps_entrypoint_arity_and_pow_shift_bounds() -> None:
    # Valid bounded static Pow / LShift / RShift compile and evaluate accurately.
    valid_ops = compile_trusted_policy(
        "def delta(obs):\n"
        "    sq = obs[0] ** 2\n"
        "    inv = 2.0 ** -2\n"
        "    mask = float((1 << 4) + (16 >> 2))\n"
        "    return [sq + inv + mask]\n",
        "delta",
    )
    assert valid_ops((3.0,)) == pytest.approx((9.0 + 0.25 + 20.0,), rel=1e-14)

    # Disallowed unbounded or dynamic Pow / LShift / RShift (both BinOp and AugAssign).
    bad_pow_shift_sources = (
        "def delta(obs):\n    return [float(2 ** 100)]\n",
        "def delta(obs):\n    return [float(2 ** -65)]\n",
        "def delta(obs):\n    n = 4\n    return [float(2 ** n)]\n",
        "def delta(obs):\n    x = 2.0\n    x **= 100\n    return [x]\n",
        "def delta(obs):\n    return [float(1 << 100)]\n",
        "def delta(obs):\n    return [float(1 >> 100)]\n",
        "def delta(obs):\n    return [float(1 << -1)]\n",
        "def delta(obs):\n    return [float(1 << 1.5)]\n",
        "def delta(obs):\n    s = 2\n    return [float(1 << s)]\n",
        "def delta(obs):\n    x = 1\n    x <<= 65\n    return [float(x)]\n",
    )
    for src in bad_pow_shift_sources:
        with pytest.raises(ValueError):
            compile_trusted_policy(src, "delta")

    # Layer-1 caps: >200 lines, >500 AST nodes, >16 AST depth, >15 cyclomatic complexity, >4 defs.
    too_many_lines = "def delta(obs):\n" + "    x = 1.0\n" * 205 + "    return [x]\n"
    too_many_nodes = "def delta(obs):\n    return [" + " + ".join("1.0" for _ in range(260)) + "]\n"
    too_deep_ast = "def delta(obs):\n    return [" + "(" * 16 + "obs[0]" + " + 1.0)" * 16 + "]\n"
    too_complex = (
        "def delta(obs):\n    x = obs[0]\n"
        + "".join(f"    if x > {idx}:\n        x += 0.1\n" for idx in range(16))
        + "    return [x]\n"
    )
    too_many_defs = (
        "".join(f"def h{idx}(v):\n    return v\n" for idx in range(4))
        + "def delta(obs):\n    return [h0(obs[0])]\n"
    )
    for capped_src in (
        too_many_lines,
        too_many_nodes,
        too_deep_ast,
        too_complex,
        too_many_defs,
    ):
        with pytest.raises(ValueError):
            compile_trusted_policy(capped_src, "delta")

    # Top-level 1-arg signature & anti-spoofing rules.
    bad_entrypoint_sources = (
        "def delta():\n    return [0.0]\n",
        "def delta(obs, extra):\n    return [0.0]\n",
        "def delta(obs=1.0):\n    return [0.0]\n",
        "def delta(*obs):\n    return [0.0]\n",
        "def delta(**obs):\n    return [0.0]\n",
        "def delta(obs, /):\n    return [0.0]\n",
        "def delta(*, obs):\n    return [0.0]\n",
        "def outer(obs):\n    def delta(x):\n        return [x[0]]\n    return delta(obs)\n",
        "def delta(obs):\n    return [0.0]\ndelta = abs\n",
    )
    for bad_ep in bad_entrypoint_sources:
        with pytest.raises(ValueError):
            compile_trusted_policy(bad_ep, "delta")
