"""Tests for zero-token policy compiler, unified CLI, and offline LLM adapter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from loopback_hl.cli import main as cli_main
from loopback_hl.compiler import compile_policy, verify_compiled_file
from loopback_hl.core import DeltaLedger
from loopback_hl.harness import CAISHarness, SequenceBuilder
from loopback_hl.tasks import get_task


def test_compile_policy_standalone_self_test_and_predict_and_tamper_detection(
    tmp_path: Path,
) -> None:
    spec = get_task("quantized_corridor")
    harness = CAISHarness(spec)
    props = spec.default_candidate_proposals("loopback_demo")
    harness.run(SequenceBuilder(props), steps=3)

    out_py = tmp_path / "standalone_policy.py"
    artifact = compile_policy(harness.ledger.anchor, harness.ledger, output_path=out_py)
    assert out_py.is_file()
    assert len(artifact.active_delta_ids) >= 1
    assert verify_compiled_file(out_py) is True

    probe = list(spec.sample_probe_observations(seed=2, count=1)[0])
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(out_py), "--predict", json.dumps(probe)],
        env={"LC_ALL": "C.UTF-8", "PYTHONPATH": ""},
        capture_output=True,
        text=True,
        timeout=10.0,
        check=True,
    )
    pred = json.loads(proc.stdout)
    assert len(pred["raw"]) == spec.contract.action_dim
    assert isinstance(pred["action"], int)

    # Appending tampered code invalidates embedded body SHA-256
    tampered_py = tmp_path / "tampered_policy.py"
    tampered_py.write_text(
        out_py.read_text(encoding="utf-8") + "\ndef anchor_h0(obs):\n    return [999.0] * 3\n",
        encoding="utf-8",
    )
    assert verify_compiled_file(tampered_py) is False


def test_cli_pipeline_run_inspect_audit_compile_and_verify_security(
    tmp_path: Path,
    capsys: object,
) -> None:
    ledger_path = tmp_path / "ledger.json"
    compiled_path = tmp_path / "policy.py"
    recompiled_path = tmp_path / "policy_recompiled.py"

    assert cli_main(["list-tasks", "--json"]) == 0
    assert (
        cli_main(
            [
                "run",
                "--task",
                "sticky_navigation",
                "--steps",
                "3",
                "--seed",
                "0",
                "--decay-lambda",
                "0.75",
                "--ledger-out",
                str(ledger_path),
                "--compile-out",
                str(compiled_path),
                "--json",
            ]
        )
        == 0
    )
    assert ledger_path.is_file()
    assert compiled_path.is_file()
    assert DeltaLedger.load(ledger_path).verify_integrity() is True
    assert verify_compiled_file(compiled_path) is True

    assert cli_main(["inspect", "--ledger", str(ledger_path), "--json"]) == 0
    assert cli_main(["audit", "--ledger", str(ledger_path), "--json"]) == 0
    assert (
        cli_main(
            [
                "compile",
                "--ledger",
                str(ledger_path),
                "--out",
                str(recompiled_path),
                "--decay-lambda",
                "0.6",
                "--json",
            ]
        )
        == 0
    )
    assert verify_compiled_file(recompiled_path) is True
    assert cli_main(["verify-security", "--json"]) == 0
    _ = capsys


def test_offline_with_llm_adapter_example_runs_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples" / "with_llm_adapter.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=True,
    )
    assert "Standalone compiled policy self-test passed" in proc.stdout
