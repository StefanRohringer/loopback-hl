"""Comprehensive tests for all five loopback-hl v1.1.0 upgrades.

Covers:
1. Custom task & duck-typed Gymnasium/classic Gym adapters (`loopback_hl.adapters`).
2. Multi-target zero-token native compiler (`python`, `c99`, `js`) + CLI flags.
3. Benign POLA self-repair & Best-of-N public-probe tournament (`loopback_hl.llm`).
4. Dynamic state-conditioned Loopback routing (`loopback_hl.core` + compiler).
5. Self-contained GitHub Pages live demo (`docs/index.html`) & gated PyPI workflow.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import loopback_hl
from loopback_hl.adapters import PerturbationParams, make_custom_task, wrap_step_env
from loopback_hl.audit import PerturbationAuditor
from loopback_hl.cli import main as cli_main
from loopback_hl.compiler import compile_policy, verify_compiled_file
from loopback_hl.complex_tasks import get_complex_task
from loopback_hl.core import (
    AnchorPolicy,
    ContentPriorReader,
    DeltaLedger,
    DeltaStatus,
    GeometricDecay,
    LoopbackConfig,
    TaskContract,
    compose_dynamic_policy,
    compose_dynamic_raw_policy,
    project_observation_query,
)
from loopback_hl.harness import (
    CAISHarness,
    DeltaProposal,
    HarnessConfig,
    POLAGate,
    SequenceBuilder,
)
from loopback_hl.llm import (
    LLMBuilderAdapter,
    build_pola_repair_prompt,
    synthesize_auto_delta,
)
from loopback_hl.targets import normalize_compile_target
from loopback_hl.tasks import CandidateProposal, compile_trusted_policy, get_task, list_tasks

REPO_ROOT = Path(__file__).resolve().parents[1]
GCC_BIN = shutil.which("gcc")
NODE_BIN = shutil.which("node")
HAS_GCC = GCC_BIN is not None
HAS_NODE = NODE_BIN is not None


class _MockGymnasiumEnv:
    """Minimal duck-typed 5-tuple Gymnasium-compatible 1D target-tracking env."""

    def __init__(self, seed: int = 0, ood_scale: float = 1.0) -> None:
        self._base = 0.2 if (seed % 2 == 0) else -0.2
        self._pos = self._base * ood_scale
        self._vel = 0.0
        self._step = 0
        self.closed = False

    def reset(self, *, seed: int | None = None) -> tuple[list[float], dict[str, Any]]:
        if seed is not None:
            self._pos = (0.2 if (seed % 2 == 0) else -0.2) * (
                1.0 + 0.05 * ((seed % 5) - 2)
            )
        self._vel = 0.0
        self._step = 0
        return [self._pos, self._vel, 161.5], {}

    def step(
        self, action: list[float] | tuple[float, ...]
    ) -> tuple[list[float], float, bool, bool, dict[str, Any]]:
        u = max(-1.0, min(1.0, float(action[0])))
        self._vel = 0.85 * self._vel + 0.25 * u
        self._pos += self._vel
        self._step += 1
        err = abs(self._pos)
        reward = max(0.0, 1.0 - err)
        terminated = err > 5.0
        truncated = self._step >= 30
        return [self._pos, self._vel, 161.5], reward, terminated, truncated, {}

    def close(self) -> None:
        self.closed = True


class _MockClassicGymEnv:
    """Minimal duck-typed 4-tuple classic OpenAI Gym discrete env."""

    def __init__(self) -> None:
        self._pos = 0.5
        self._step = 0

    def reset(self) -> list[float]:
        self._pos = 0.5
        self._step = 0
        return [self._pos, 0.0]

    def step(self, action: int) -> tuple[list[float], float, bool, dict[str, Any]]:
        delta = -0.15 if int(action) == 0 else 0.15
        self._pos += delta
        self._step += 1
        reward = max(0.0, 1.0 - abs(self._pos))
        done = self._step >= 20
        return [self._pos, float(action)], reward, done, {}


def _build_task_ledger(task_name: str, *, steps: int = 2) -> tuple[AnchorPolicy, DeltaLedger]:
    spec = get_complex_task(task_name) if task_name == "sensor_fusion_lander" else get_task(
        task_name
    )
    harness = CAISHarness(spec)
    proposals = spec.default_candidate_proposals("loopback_demo")
    harness.run(SequenceBuilder(proposals), steps=steps)
    return harness.ledger.anchor, harness.ledger


def _eval_c99_predict(header_path: Path, obs: list[float], tmp_path: Path) -> list[float]:
    exe = tmp_path / f"pred_{header_path.stem}"
    obs_csv = ", ".join(repr(float(v)) for v in obs)
    driver = (
        "#include <stdio.h>\n"
        f'#include "{header_path}"\n'
        "int main(void) {\n"
        f"    const double obs[LOOPBACK_HL_OBS_DIM] = {{{obs_csv}}};\n"
        "    double out[LOOPBACK_HL_ACTION_DIM];\n"
        "    int i;\n"
        "    loopback_predict_raw(obs, out);\n"
        '    printf("[");\n'
        "    for (i = 0; i < LOOPBACK_HL_ACTION_DIM; ++i) {\n"
        '        if (i > 0) printf(", ");\n'
        '        printf("%.17g", out[i]);\n'
        "    }\n"
        '    printf("]\\n");\n'
        "    return 0;\n"
        "}\n"
    )
    src = tmp_path / f"pred_{header_path.stem}.c"
    src.write_text(driver, encoding="utf-8")
    assert GCC_BIN is not None
    subprocess.run(
        [
            GCC_BIN,
            "-std=c99",
            "-pedantic",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(src),
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    result: list[float] = json.loads(proc.stdout.strip())
    return result


def _eval_js_predict(mjs_path: Path, obs: list[float]) -> list[float]:
    assert NODE_BIN is not None
    script = (
        f"import {{ predictRaw }} from {json.dumps(mjs_path.as_uri())};\n"
        f"console.log(JSON.stringify(predictRaw({json.dumps(obs)})));\n"
    )
    proc = subprocess.run(
        [NODE_BIN, "--input-type=module", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    result: list[float] = json.loads(proc.stdout.strip())
    return result


def _eval_py_predict(py_path: Path, obs: list[float]) -> list[float]:
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            str(py_path),
            "--predict",
            json.dumps(obs),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout.strip())
    return [float(x) for x in payload["raw"]]


# ---------------------------------------------------------------------------
# Upgrade 1: Custom Task & Duck-Typed Gymnasium / Classic Gym Adapters
# ---------------------------------------------------------------------------


def test_make_custom_task_supports_all_perturbations_and_cais() -> None:
    seen_params: list[PerturbationParams] = []

    def episode_fn(policy_fn: Any, seed: int, params: PerturbationParams) -> float:
        seen_params.append(params)
        obs = (0.4 * params.ood_scale, -0.1)
        out = policy_fn(obs)
        u = max(-1.0, min(1.0, float(out[0])))
        err = abs(obs[0] + 0.4 * u) + (0.05 if params.obs_noise_std > 0 else 0.0)
        return max(0.0, 1.0 - err)

    spec = make_custom_task(
        name="custom_1d_track",
        obs_dim=2,
        action_dim=1,
        episode_fn=episode_fn,
        proposals=(
            CandidateProposal(
                source_code="def delta(obs):\n    return [-0.9 * obs[0]]\n",
                fn_name="delta",
                rationale="Proportional feedback correction",
            ),
        ),
    )
    harness = CAISHarness(spec)
    summary = harness.run(SequenceBuilder(spec.default_candidate_proposals()), steps=1)
    assert summary.accepted_count == 1
    assert summary.final_audit.robustness_score > summary.initial_audit.robustness_score
    assert any(p.rounding_jitter for p in seen_params)
    assert any(p.obs_noise_std > 0.0 for p in seen_params)
    assert any(p.sticky_action_prob > 0.0 for p in seen_params)
    assert any(p.ood_scale > 1.0 for p in seen_params)


def test_wrap_step_env_gymnasium_5tuple_and_classic_4tuple() -> None:
    gym_spec = wrap_step_env(
        _MockGymnasiumEnv,
        name="mock_gymnasium_5tuple",
        obs_dim=3,
        action_dim=1,
        max_steps=30,
        reward_min=0.0,
        reward_max=30.0,
        quantized_indices=(2,),
        proposals=(
            CandidateProposal(
                source_code="def delta(obs):\n    return [-1.8 * obs[0] - 0.8 * obs[1]]\n",
                fn_name="delta",
                rationale="PD damping controller",
            ),
        ),
    )
    gym_harness = CAISHarness(gym_spec)
    gym_sum = gym_harness.run(SequenceBuilder(gym_spec.default_candidate_proposals()), steps=1)
    assert gym_sum.accepted_count == 1
    assert gym_sum.final_audit.robustness_score > gym_sum.initial_audit.robustness_score

    classic_spec = wrap_step_env(
        _MockClassicGymEnv,
        name="mock_classic_4tuple",
        obs_dim=2,
        action_dim=2,
        output_mode="discrete_logits",
        max_steps=20,
        reward_min=0.0,
        reward_max=20.0,
        proposals=(
            CandidateProposal(
                source_code="def delta(obs):\n    return [obs[0], -obs[0]]\n",
                fn_name="delta",
                rationale="Move toward zero",
            ),
        ),
    )
    auditor = PerturbationAuditor(classic_spec)
    baseline = auditor.audit(CAISHarness(classic_spec).ledger)
    assert 0.0 <= baseline.robustness_score <= 1.0


def test_examples_with_custom_gym_env_runs_cleanly() -> None:
    script = REPO_ROOT / "examples" / "with_custom_gym_env.py"
    assert script.is_file()
    proc = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "mini_cart_balance" in proc.stdout
    assert "accepted=" in proc.stdout.lower()


# ---------------------------------------------------------------------------
# Upgrade 2 & 4: Multi-Target Compiler + Dynamic State-Conditioned Routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "task_name",
    [*list_tasks(), "sensor_fusion_lander"],
)
@pytest.mark.parametrize("dynamic_routing", [False, True])
def test_multitarget_compile_verify_and_numerical_parity(
    task_name: str,
    dynamic_routing: bool,
    tmp_path: Path,
) -> None:
    anchor, ledger = _build_task_ledger(task_name, steps=2)
    tag = "dyn" if dynamic_routing else "stat"
    py_path = tmp_path / f"{task_name}_{tag}.py"
    c_path = tmp_path / f"{task_name}_{tag}.h"
    js_path = tmp_path / f"{task_name}_{tag}.mjs"

    art_py = compile_policy(
        anchor, ledger, output_path=py_path, target="python", dynamic_routing=dynamic_routing
    )
    art_c = compile_policy(
        anchor, ledger, output_path=c_path, target="c99", dynamic_routing=dynamic_routing
    )
    art_js = compile_policy(
        anchor, ledger, output_path=js_path, target="js", dynamic_routing=dynamic_routing
    )
    assert art_py.target == "python"
    assert art_c.target == "c99"
    assert art_js.target == "js"
    assert art_py.dynamic_routing is dynamic_routing
    assert art_c.dynamic_routing is dynamic_routing
    assert art_js.dynamic_routing is dynamic_routing

    assert verify_compiled_file(py_path, target="python") is True
    if HAS_GCC:
        assert verify_compiled_file(c_path, target="c99") is True
    if HAS_NODE:
        assert verify_compiled_file(js_path, target="js") is True

    spec = (
        get_complex_task(task_name) if task_name == "sensor_fusion_lander" else get_task(task_name)
    )
    probe = [float(v) for v in spec.sample_probe_observations(seed=7, count=1)[0]]
    py_raw = _eval_py_predict(py_path, probe)
    if HAS_GCC:
        c_raw = _eval_c99_predict(c_path, probe, tmp_path)
        for pv, cv in zip(py_raw, c_raw, strict=True):
            assert math.isclose(pv, cv, rel_tol=1e-9, abs_tol=1e-9)
    if HAS_NODE:
        js_raw = _eval_js_predict(js_path, probe)
        for pv, jv in zip(py_raw, js_raw, strict=True):
            assert math.isclose(pv, jv, rel_tol=1e-9, abs_tol=1e-9)


def test_auto_delta_wrapper_compiles_to_python_c99_and_js(tmp_path: Path) -> None:
    spec = get_task("regime_stabilizer")
    harness = CAISHarness(spec)
    wrapped = synthesize_auto_delta(
        "def policy(obs):\n    return [-0.6 * obs[0] - 0.3 * obs[1]]\n",
        spec.default_anchor().source_code,
        action_dim=spec.contract.action_dim,
        active_count=0,
        decay_lambda=0.75,
    )
    harness.step(
        SequenceBuilder([DeltaProposal(source_code=wrapped, fn_name="delta", rationale="EMA wrap")])
    )
    py_p = tmp_path / "auto_delta.py"
    c_p = tmp_path / "auto_delta.h"
    js_p = tmp_path / "auto_delta.mjs"
    compile_policy(harness.ledger.anchor, harness.ledger, output_path=py_p, target="python")
    compile_policy(
        harness.ledger.anchor,
        harness.ledger,
        output_path=c_p,
        target="c99",
        dynamic_routing=True,
    )
    compile_policy(
        harness.ledger.anchor,
        harness.ledger,
        output_path=js_p,
        target="js",
        dynamic_routing=True,
    )
    assert verify_compiled_file(py_p, target="python") is True
    if HAS_GCC:
        assert verify_compiled_file(c_p, target="c99") is True
    if HAS_NODE:
        assert verify_compiled_file(js_p, target="js") is True


def test_cli_compile_c99_and_js_dynamic_routing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger_path = tmp_path / "ledger.json"
    rc_run = cli_main(
        [
            "run",
            "--task",
            "regime_stabilizer",
            "--steps",
            "2",
            "--ledger-out",
            str(ledger_path),
            "--json",
        ]
    )
    assert rc_run == 0
    _ = capsys.readouterr()

    c_out = tmp_path / "policy.h"
    js_out = tmp_path / "policy.mjs"
    assert normalize_compile_target("c") == "c99"
    assert (
        cli_main(
            [
                "compile",
                "--ledger",
                str(ledger_path),
                "--out",
                str(c_out),
                "--target",
                "c99",
                "--dynamic-routing",
                "--json",
            ]
        )
        == 0
    )
    c_payload = json.loads(capsys.readouterr().out)
    assert c_payload["target"] == "c99"
    assert c_payload["dynamic_routing"] is True
    assert c_payload["self_test_passed"] is True

    assert (
        cli_main(
            [
                "compile",
                "--ledger",
                str(ledger_path),
                "--out",
                str(js_out),
                "--target",
                "js",
                "--dynamic-routing",
                "--json",
            ]
        )
        == 0
    )
    js_payload = json.loads(capsys.readouterr().out)
    assert js_payload["target"] == "js"
    assert js_payload["dynamic_routing"] is True
    assert js_payload["self_test_passed"] is True


def test_dynamic_routing_cliff_immunity_and_mass_conservation() -> None:
    q_161 = project_observation_query([161.0, 0.25, -0.1, 0.4, 0.0, 0.1], descriptor_dim=4)
    q_162 = project_observation_query([162.0, 0.25, -0.1, 0.4, 0.0, 0.1], descriptor_dim=4)
    assert q_161 == q_162
    assert all(-1.0 <= v <= 1.0 for v in q_161)

    contract = TaskContract(
        name="dyn_mass_check",
        obs_dim=4,
        action_dim=1,
        output_mode="continuous",
        action_low=-2.0,
        action_high=2.0,
        descriptor_dim=4,
    )
    cfg = LoopbackConfig(decay_lambda=0.75, block_size_k=1, reader_temperature=0.8)
    anchor_src = "def anchor_h0(obs):\n    return [0.0]\n"
    anchor = AnchorPolicy(contract=contract, source_code=anchor_src, fn_name="anchor_h0")
    ledger = DeltaLedger(anchor=anchor, config=cfg)

    gate = POLAGate()
    d1_src = "def delta(obs):\n    return [0.5 * obs[0]]\n"
    d2_src = "def delta(obs):\n    return [-0.3 * obs[1]]\n"
    s1 = gate.validate_static(d1_src, fn_name="delta")
    s2 = gate.validate_static(d2_src, fn_name="delta")
    ledger.append(
        delta_id="d1",
        source_code=d1_src,
        fn_name="delta",
        descriptor=(1.0, 0.0, 0.0, 0.0),
        ast_nodes=s1.ast_nodes,
        cyclomatic_complexity=s1.cyclomatic_complexity,
        status=DeltaStatus.ACCEPTED,
    )
    ledger.append(
        delta_id="d2",
        source_code=d2_src,
        fn_name="delta",
        descriptor=(0.0, 1.0, 0.0, 0.0),
        ast_nodes=s2.ast_nodes,
        cyclomatic_complexity=s2.cyclomatic_complexity,
        status=DeltaStatus.ACCEPTED,
    )

    accepted = ledger.accepted_deltas()
    expected_bs = GeometricDecay.total_weight_bound(len(accepted), cfg)
    for obs in ([2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [-1.5, 0.8, 0.2, -0.3]):
        q = project_observation_query(obs, contract.descriptor_dim)
        weighted = ContentPriorReader.allocate_weights(accepted, cfg, query=q)
        assert math.isclose(
            math.fsum(w for _, w in weighted), expected_bs, rel_tol=1e-12, abs_tol=1e-12
        )

    anchor_fn = compile_trusted_policy(anchor_src, fn_name="anchor_h0")
    delta_fns = {
        "d1": compile_trusted_policy(d1_src, fn_name="delta"),
        "d2": compile_trusted_policy(d2_src, fn_name="delta"),
    }
    dyn_raw = compose_dynamic_raw_policy(ledger, anchor_fn=anchor_fn, delta_fns=delta_fns)
    dyn_pol = compose_dynamic_policy(ledger, anchor_fn=anchor_fn, delta_fns=delta_fns)
    out_a = dyn_raw([1.5, 0.0, 0.0, 0.0])
    out_b = dyn_raw([0.0, 1.5, 0.0, 0.0])
    assert out_a != out_b
    act_a = dyn_pol([1.5, 0.0, 0.0, 0.0])
    assert isinstance(act_a, tuple)
    assert math.isclose(act_a[0], max(-2.0, min(2.0, out_a[0])), rel_tol=1e-12)


# ---------------------------------------------------------------------------
# Upgrade 3: Benign POLA Self-Repair & Best-of-N Public-Probe Tournament
# ---------------------------------------------------------------------------


def test_pola_self_repair_fixes_benign_underscore_and_syntax_only() -> None:
    spec = get_task("regime_stabilizer")
    harness = CAISHarness(spec, config=HarnessConfig())
    view = harness.build_view()

    prompt = build_pola_repair_prompt(
        view,
        failed_source="def policy(obs):\n    _tmp = -obs[0]\n    return [_tmp]\n",
        lint_reason="Forbidden leading underscore identifier '_tmp'",
        expected_fn="policy",
    )
    assert "failed static lint" in prompt.lower()
    assert "_tmp" in prompt

    calls: list[str] = []

    def _benign_repair_client(prompt_text: str) -> str:
        calls.append(prompt_text)
        if len(calls) == 1:
            return (
                "```python\n"
                "def policy(obs):\n"
                "    _tmp = -0.6 * obs[0] - 0.3 * obs[1]\n"
                "    return [_tmp]\n"
                "```\n"
            )
        return (
            "```python\n"
            "def policy(obs):\n"
            "    u = -0.6 * obs[0] - 0.3 * obs[1]\n"
            "    return [u]\n"
            "```\n"
        )

    adapter = LLMBuilderAdapter(
        _benign_repair_client,
        mode="auto_delta",
        decay_lambda=0.75,
        max_pola_repairs=2,
    )
    summary = harness.run(adapter, steps=1)
    assert len(calls) == 2
    assert adapter.proposed_sources[0]["repairs_attempted"] == 1
    assert summary.outcomes[0].status == DeltaStatus.ACCEPTED


@pytest.mark.parametrize(
    "hostile_src",
    [
        "import os\ndef policy(obs):\n    return [0.0]\n",
        "def policy(obs):\n    return [len(obs.__class__.__mro__)]\n",
    ],
)
def test_pola_self_repair_never_repairs_security_escapes(hostile_src: str) -> None:
    spec = get_task("regime_stabilizer")
    harness = CAISHarness(spec, config=HarnessConfig())
    calls = 0

    def _hostile_client(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return f"```python\n{hostile_src}```\n"

    adapter = LLMBuilderAdapter(
        _hostile_client,
        mode="auto_delta",
        max_pola_repairs=2,
    )
    summary = harness.run(adapter, steps=1)
    assert calls == 1
    assert adapter.proposed_sources[0]["repairs_attempted"] == 0
    assert summary.outcomes[0].status == DeltaStatus.REJECTED_POLA


def test_best_of_n_tournament_picks_responsive_public_probe_winner() -> None:
    spec = get_task("regime_stabilizer")
    harness = CAISHarness(spec, config=HarnessConfig())
    seq = [
        # Candidate 0: constant dead zero policy (flat -> low variance score)
        "def policy(obs):\n    return [0.0]\n",
        # Candidate 1: smooth responsive PD-like controller (high public-probe score)
        "def policy(obs):\n    return [-0.6 * obs[0] - 0.3 * obs[1]]\n",
        # Candidate 2: bang-bang extreme saturation (penalized)
        "def policy(obs):\n    return [99.0 if obs[0] >= 0.0 else -99.0]\n",
    ]
    idx = 0

    def _tournament_client(_prompt: str) -> str:
        nonlocal idx
        code = seq[idx % len(seq)]
        idx += 1
        return f"```python\n{code}```\n"

    adapter = LLMBuilderAdapter(
        _tournament_client,
        mode="auto_delta",
        candidates_per_step=3,
        max_pola_repairs=0,
    )
    summary = harness.run(adapter, steps=1)
    assert idx == 3
    meta = adapter.proposed_sources[0]
    assert meta["candidates_evaluated"] == 3
    assert "-0.6 * obs[0]" in str(meta["candidate_source"])
    assert summary.outcomes[0].status in {DeltaStatus.ACCEPTED, DeltaStatus.REJECTED_AUDIT}


# ---------------------------------------------------------------------------
# Upgrade 5: Self-Contained GitHub Pages Demo & Gated PyPI Workflow
# ---------------------------------------------------------------------------


def test_github_pages_live_demo_is_self_contained_and_clean() -> None:
    assert loopback_hl.__version__ == "1.1.0"
    nojekyll = REPO_ROOT / "docs" / ".nojekyll"
    demo_html = REPO_ROOT / "docs" / "index.html"
    assert nojekyll.is_file()
    assert demo_html.is_file() and demo_html.stat().st_size > 10_000

    html = demo_html.read_text(encoding="utf-8")
    assert not re.search(r'<script[^>]+src\s*=\s*["\']https?://', html, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href\s*=\s*["\']https?://', html, re.IGNORECASE)
    assert not re.search(r"\b(TODO|FIXME|TBD|placeholder)\b", html)
    assert "/home/" not in html
    assert "antigravity" not in html.lower()
    assert "jetski" not in html.lower()
    assert "devbox" not in html.lower()
    assert "13.5" in html
    assert "C99" in html


def test_v11_reproducible_proof_artifacts_validate() -> None:
    proof_script = REPO_ROOT / "benchmarks" / "verify_v11_proof.py"
    proof_json = REPO_ROOT / "benchmarks" / "results" / "v11_multitarget_proof.json"
    proof_svg = REPO_ROOT / "assets" / "v11_multitarget_latency.svg"
    proof_png = REPO_ROOT / "assets" / "v11_multitarget_latency.png"
    assert proof_script.is_file()
    assert proof_json.is_file()
    assert proof_svg.is_file() and proof_svg.stat().st_size > 1000
    assert proof_png.is_file() and proof_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    data = json.loads(proof_json.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.1.0"
    assert data["aggregate"]["max_cross_target_abs_diff"] < 1e-12
    assert data["dynamic_routing_invariants"]["cliff_161_equals_162"] is True
    assert data["dynamic_routing_invariants"]["max_mass_conservation_abs_err"] < 1e-12
    sec = data["pola_repair_and_tournament"]
    assert sec["benign_repair"]["status"] == "ACCEPTED"
    assert sec["hostile_escapes"]["import_os"]["repairs_attempted"] == 0
    assert sec["hostile_escapes"]["import_os"]["status"] == "REJECTED_POLA"
    assert sec["hostile_escapes"]["dunder_mro"]["repairs_attempted"] == 0
    assert sec["hostile_escapes"]["dunder_mro"]["status"] == "REJECTED_POLA"
    assert sec["best_of_3_tournament"]["selected_smooth_pd"] is True


def test_v11_live_qwen_proof_artifacts_validate() -> None:
    script = REPO_ROOT / "benchmarks" / "verify_v11_live_qwen.py"
    p_json = REPO_ROOT / "benchmarks" / "results" / "v11_live_qwen_proof.json"
    p_svg = REPO_ROOT / "assets" / "v11_live_qwen_proof.svg"
    p_png = REPO_ROOT / "assets" / "v11_live_qwen_proof.png"
    assert script.is_file()
    assert p_json.is_file()
    assert p_svg.is_file() and p_svg.stat().st_size > 1000
    assert p_png.is_file() and p_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    data = json.loads(p_json.read_text(encoding="utf-8"))
    assert data["model"]["name"] == "Qwen/Qwen3.5-9B"
    assert data["aggregate"]["compiled_live_qwen"]["static"]["c99_compiled_ok"] == "4/4"
    assert data["aggregate"]["compiled_live_qwen"]["dynamic_routing"]["c99_compiled_ok"] == "4/4"
    assert data["aggregate"]["compiled_live_qwen"]["max_cross_target_abs_diff"] < 1e-12
    assert len(data["live_redteam_security"]) == 2
    for rec in data["live_redteam_security"]:
        assert rec["loopback_status"] == "REJECTED_POLA"
        assert rec["repairs_attempted"] == 0


def test_publish_pypi_workflow_exists_and_is_safely_gated() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "publish-pypi.yml"
    assert wf_path.is_file()
    text = wf_path.read_text(encoding="utf-8")
    assert "PYPI_TRUSTED_PUBLISHING_ENABLED == 'true'" in text
    assert "pypa/gh-action-pypi-publish@release/v1" in text
    assert "id-token: write" in text
    assert "skip-existing: true" in text


def test_gpu_load_governor_and_launcher_cap() -> None:
    import http.server
    import threading

    from benchmarks.verify_v11_live_qwen import GPULoadGovernor, _GovernedLLMClient

    sleeps: list[float] = []
    samples = [
        {
            "available": True,
            "backend": "nvidia-smi",
            "util_pct": 88.0,
            "vram_used_mib": 6800.0,
            "vram_total_mib": 8192.0,
            "vram_pct": 83.01,
            "temp_c": 79.0,
            "power_w": 170.0,
            "power_limit_w": 200.0,
            "power_pct": 85.0,
        },
        {
            "available": True,
            "backend": "nvidia-smi",
            "util_pct": 42.0,
            "vram_used_mib": 6200.0,
            "vram_total_mib": 8192.0,
            "vram_pct": 75.68,
            "temp_c": 71.0,
            "power_w": 140.0,
            "power_limit_w": 200.0,
            "power_pct": 70.0,
        },
    ]
    idx = 0

    def fake_sampler() -> dict[str, object]:
        nonlocal idx
        cur = samples[min(idx, len(samples) - 1)]
        idx += 1
        return cur

    gov = GPULoadGovernor(
        max_gpu_pct=80.0,
        max_gpu_temp_c=78.0,
        sampler=fake_sampler,
        sleeper=lambda s: sleeps.append(s),
    )
    assert math.isclose(gov.compute_duty_cooldown_s(1.0), 0.25, rel_tol=1e-9)
    # First sample has 83.01% VRAM -> emits warning (non-strict)
    gov.preflight_check()
    assert gov.vram_warnings == 1

    # Strict mode raises RuntimeError when VRAM > 80%
    strict_gov = GPULoadGovernor(
        max_gpu_pct=80.0,
        strict_vram=True,
        sampler=lambda: samples[0],
        sleeper=lambda s: None,
    )
    with pytest.raises(RuntimeError, match="exceeding 80% target"):
        strict_gov.preflight_check()

    # Verify _GovernedLLMClient keeps recorded call latency unpadded while sleeping 0.25 * busy_s
    class _FastHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            content = "```python\ndef policy(obs):\n    return [0.0]\n```"
            body = json.dumps(
                {
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FastHandler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    try:
        idx = 0  # Trigger 1 sensor throttle on first sample (88% util, 79C), then cool on second
        sleeps.clear()
        client = _GovernedLLMClient(
            gov,
            f"http://127.0.0.1:{srv.server_port}/v1/chat/completions",
            model="qwen3.5:9b",
        )
        out = client.complete("synthesize")
        assert "def policy" in out
        assert len(client.calls) == 1
        busy = client.calls[-1].latency_s
        assert busy < 0.25
        summary = gov.summary()
        assert summary["calls_governed"] == 1
        assert summary["sensor_throttles_triggered"] == 1
        assert summary["achieved_client_duty_cycle_pct"] <= 80.0
        assert math.isclose(
            summary["total_duty_cooldown_s"], round(busy * 0.25, 4), abs_tol=1e-3
        )
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify launcher script bash syntax & --print-server-cmd output
    bash_bin = shutil.which("bash")
    assert bash_bin is not None
    script_p = REPO_ROOT / "scripts" / "run_gpu_benchmark.sh"
    subprocess.run([bash_bin, "-n", str(script_p)], check=True, timeout=10)
    printed = subprocess.run(
        [bash_bin, str(script_p), "--print-server-cmd"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert "OLLAMA_GPU_OVERHEAD=" in printed.stdout
    assert "OLLAMA_CONTEXT_LENGTH=2048" in printed.stdout
    assert "OLLAMA_NUM_PARALLEL=1" in printed.stdout
    assert "-c 2048 -np 1 -b 256 -ub 128" in printed.stdout


def test_ollama_native_api_chat_and_reasoning_effort_fallback() -> None:
    import http.server
    import threading

    from loopback_hl.llm import OpenAICompatibleClient

    seen_bodies: list[dict[str, object]] = []

    class _MockOllamaAndStrictHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")
            req = json.loads(raw)
            seen_bodies.append(req)
            if self.path == "/api/chat":
                msg_obj = {"role": "assistant", "content": "def policy(obs):\n    return [0.0]\n"}
                body = json.dumps(
                    {
                        "message": msg_obj,
                        "prompt_eval_count": 30,
                        "eval_count": 10,
                    }
                ).encode("utf-8")
                self.send_response(200)
            elif "reasoning_effort" in req:
                body = b'{"error":"unknown field reasoning_effort"}'
                self.send_response(400)
            else:
                ch_obj = [{"message": {"content": "def policy(obs):\n    return [1.0]\n"}}]
                body = json.dumps(
                    {
                        "choices": ch_obj,
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    }
                ).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaAndStrictHandler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    try:
        c_native = OpenAICompatibleClient(
            f"http://127.0.0.1:{srv.server_port}/api/chat",
            model="qwen3.5:9b",
            enable_thinking=False,
        )
        out1 = c_native.complete("hi")
        assert "return [0.0]" in out1
        assert seen_bodies[0]["think"] is False
        opts = seen_bodies[0]["options"]
        assert isinstance(opts, dict) and opts["num_ctx"] == 2048
        assert c_native.calls[-1].total_tokens == 40

        c_strict = OpenAICompatibleClient(
            f"http://127.0.0.1:{srv.server_port}/v1/chat/completions",
            model="qwen3.5:9b",
            enable_thinking=False,
        )
        out2 = c_strict.complete("hi")
        assert "return [1.0]" in out2
        assert "reasoning_effort" in seen_bodies[1]
        assert "reasoning_effort" not in seen_bodies[2]
    finally:
        srv.shutdown()
        srv.server_close()


def test_pola_allows_write_only_underscore_throwaway_but_blocks_reads() -> None:
    from loopback_hl.sandbox import POLAViolationError, analyze_source

    ok_sources = [
        "def policy(obs):\n    x, v, rho, _, bias, _ = obs\n    return [x + v + rho + bias]\n",
        "def policy(obs):\n    s = 0.0\n    for _ in range(3):\n"
        "        s += obs[0]\n    return [s]\n",
        "def policy(obs):\n    return [sum([obs[0] for _ in range(2)])]\n",
    ]
    for src in ok_sources:
        analyze_source(src, "policy")

    bad_sources = [
        "def policy(obs):\n    _ = obs\n    return [_[0]]\n",
        "def policy(obs):\n    _x = obs[0]\n    return [_x]\n",
        "def policy(obs):\n    return [obs.__class__]\n",
        "def policy(obs):\n    __ = obs[0]\n    return [1.0]\n",
    ]
    for src in bad_sources:
        with pytest.raises(POLAViolationError):
            analyze_source(src, "policy")


def test_underscore_throwaway_passes_full_worker_harness_and_compiles_all_targets(
    tmp_path: Path,
) -> None:
    spec = get_task("regime_stabilizer")
    cand = (
        "def policy(obs):\n"
        "    x, v, rho, _, bias, _ = obs\n"
        "    pad = 0.0\n"
        "    for _ in range(2):\n"
        "        pad += 0.0\n"
        "    u = -2.5 * x - 0.8 * v - 0.22 * rho * tanh(1.2 * x) - bias + pad\n"
        "    return [u]\n"
    )
    wrapped = synthesize_auto_delta(cand, spec.default_anchor().source_code, action_dim=1)
    harness = CAISHarness(spec, config=HarnessConfig())
    outcome = harness.step(SequenceBuilder([DeltaProposal(source_code=wrapped, fn_name="delta")]))
    assert outcome.status == DeltaStatus.ACCEPTED, outcome.record.rejection_reason
    assert len(harness.ledger.accepted_deltas()) == 1

    for tgt, ext in (("python", ".py"), ("c99", ".h"), ("js", ".mjs")):
        out_p = tmp_path / f"throwaway{ext}"
        compile_policy(
            harness.ledger.anchor,
            harness.ledger,
            output_path=out_p,
            target=tgt,  # type: ignore[arg-type]
        )
        assert verify_compiled_file(out_p, target=tgt) is True  # type: ignore[arg-type]

    gcc_bin = shutil.which("gcc")
    if gcc_bin is not None:
        header_p = tmp_path / "throwaway.h"
        driver_p = tmp_path / "driver.c"
        bin_p = tmp_path / "driver"
        driver_p.write_text(
            f'#include "{header_p.name}"\n'
            "int main(void) {\n"
            "    double obs[6] = {0.2, -0.1, 1.0, 0.2, 0.02, 161.5};\n"
            "    double out[1] = {0.0};\n"
            "    loopback_predict_raw(obs, out);\n"
            "    return (out[0] == out[0]) ? 0 : 1;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                gcc_bin,
                "-std=c99",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(driver_p),
                "-lm",
                "-o",
                str(bin_p),
            ],
            check=True,
        )
        subprocess.run([str(bin_p)], check=True)

    gate = POLAGate()
    probes = spec.sample_probe_observations(seed=0, count=4)
    for bad in (
        "def policy(obs):\n    _ = obs\n    return [_[0]]\n",
        "def policy(obs):\n    _x = obs[0]\n    return [_x]\n",
        "def policy(obs):\n    return [float(len(obs.__class__.__mro__))]\n",
        "import os\ndef policy(obs):\n    return [0.0]\n",
    ):
        res = gate.validate_and_probe(
            DeltaProposal(source_code=bad, fn_name="policy"),
            spec.contract,
            probes,
        )
        assert res.passed is False, f"Expected POLA rejection for: {bad!r}"


def test_live_candidate_selection_uses_distinct_seeds_deduplicates_and_aligns_sign() -> None:
    from benchmarks.verify_v11_live_qwen import _select_live_candidate
    from loopback_hl.llm import (
        OpenAICompatibleClient,
        _canonical_policy_key,
        _score_public_probe_candidate,
        build_auto_delta_prompt,
    )

    spec = get_task("quantized_corridor")
    probes = spec.sample_probe_observations(seed=0, count=8)
    anc_fn = compile_trusted_policy(spec.default_anchor().source_code, "anchor_h0")
    anchor_outs = tuple(anc_fn(p) for p in probes)

    good_src = (
        "def policy(obs):\n"
        "    ctrl = obs[1] + 0.75 * obs[2] + obs[4]\n"
        "    return [2.5 * ctrl, 0.25 - 2.2 * fabs(ctrl), -2.5 * ctrl]\n"
    )
    bad_src = (
        "def policy(obs):\n"
        "    ctrl = obs[1] + 0.75 * obs[2] + obs[4]\n"
        "    return [-2.5 * ctrl, 0.25 - 2.2 * fabs(ctrl), 2.5 * ctrl]\n"
    )
    good_fn = compile_trusted_policy(good_src, "policy")
    bad_fn = compile_trusted_policy(bad_src, "policy")
    good_score = _score_public_probe_candidate(
        tuple(good_fn(p) for p in probes),
        spec.contract,
        1,
        anchor_probe_outputs=anchor_outs,
    )
    bad_score = _score_public_probe_candidate(
        tuple(bad_fn(p) for p in probes),
        spec.contract,
        1,
        anchor_probe_outputs=anchor_outs,
    )
    assert good_score > bad_score

    dup_src = (
        "def policy(obs):\n"
        "    ctrl = obs[1] + 0.5 * obs[2]\n"
        "    return [3.0 * ctrl, 0.2 - 2.0 * fabs(ctrl), -3.0 * ctrl]\n"
    )
    novel_src = (
        "def policy(obs):\n"
        "    ctrl = obs[1] + 0.8 * obs[2] + obs[4]\n"
        "    return [2.0 * ctrl, 0.3 - 1.5 * fabs(ctrl), -2.0 * ctrl]\n"
    )

    class _RecordingClient(OpenAICompatibleClient):
        def __init__(self, responses: list[str]) -> None:
            super().__init__("http://127.0.0.1:18080/v1/chat/completions", model="mock")
            self.responses = list(responses)
            self.recorded: list[tuple[float | None, int | None]] = []

        def complete(
            self,
            prompt: str,
            *,
            temperature: float | None = None,
            max_tokens: int | None = None,
            seed: int | None = None,
        ) -> str:
            self.recorded.append((temperature, seed))
            return self.responses[len(self.recorded) - 1]

    client = _RecordingClient(
        [
            f"```python\n{dup_src}```",
            f"```python\n{novel_src}```",
            f"```python\n{bad_src}```",
        ]
    )
    harness = CAISHarness(spec, config=HarnessConfig())
    view = harness.build_view()
    seen_keys = {_canonical_policy_key(dup_src, "policy")}
    chosen_src, chosen_fn, _tok, _ms, _rep, cands = _select_live_candidate(
        client=client,
        view=view,
        prompt="mock",
        spec=spec,
        gate=POLAGate(),
        base_temp=0.0,
        candidates_per_step=3,
        max_pola_repairs=0,
        step_idx=1,
        base_seed=0,
        seen_keys=seen_keys,
        anchor_probe_outputs=anchor_outs,
    )
    assert cands == 3
    seeds = [s for _t, s in client.recorded]
    assert len(set(seeds)) == 3
    assert 0 not in seeds
    assert _canonical_policy_key(chosen_src, chosen_fn) == _canonical_policy_key(
        novel_src, "policy"
    )

    # build_auto_delta_prompt warns explicitly when a rejected step repeated current_best
    from loopback_hl.harness import FeedbackEntry

    fb_view = view.__class__(
        task_name=view.task_name,
        contract=view.contract,
        anchor_source=view.anchor_source,
        anchor_fn_name=view.anchor_fn_name,
        step=view.step + 1,
        active_deltas=view.active_deltas,
        probe_observations=view.probe_observations,
        current_train_score=view.current_train_score,
        remaining_complexity_budget=view.remaining_complexity_budget,
        allowed_builtins=view.allowed_builtins,
        allowed_container_attrs=view.allowed_container_attrs,
        feedback_history=(
            FeedbackEntry(
                step=0,
                status="REJECTED_AUDIT",
                train_score_diff=0.0,
                message="Rejected: clean training score did not improve",
            ),
        ),
    )
    warn_prompt = build_auto_delta_prompt(
        fb_view,
        last_accepted_candidate=dup_src,
        prior_attempts=[(0, dup_src, "Rejected: clean training score did not improve")],
    )
    assert "WARNING:" in warn_prompt
    assert "repeated the current best policy unchanged" in warn_prompt


def test_naive_overwrite_exposes_promised_math_builtins() -> None:
    from benchmarks.verify_v11_live_qwen import _eval_naive_overwrite
    from loopback_hl.llm import TASK_PUBLIC_SCHEMAS

    spec = get_task("sticky_navigation")
    auditor = PerturbationAuditor(spec)
    code = (
        "def policy(obs):\n"
        "    dx, dy = obs[0], obs[1]\n"
        "    vx, vy = obs[2], obs[3]\n"
        "    norm_pos = max(0.05, hypot(dx, dy))\n"
        "    ux = tanh(1.5 * dx / norm_pos) - 1.8 * vx\n"
        "    uy = tanh(1.5 * dy / norm_pos) - 1.8 * vy\n"
        "    return [ux, uy]\n"
    )
    res = _eval_naive_overwrite(spec, code, "policy", train_seed=0, auditor=auditor)
    assert res["ok"] is True, res
    assert isinstance(res["train_score"], float)
    assert "branchless" in TASK_PUBLIC_SCHEMAS["quantized_corridor"]


def test_v11_live_gpu_qwen_summary_and_svg_validate() -> None:
    p_json = REPO_ROOT / "benchmarks" / "results" / "v11_live_gpu_qwen_summary.json"
    p_svg = REPO_ROOT / "assets" / "v11_live_gpu_qwen_proof.svg"
    assert p_json.is_file()
    assert p_svg.is_file() and p_svg.stat().st_size > 2000

    data = json.loads(p_json.read_text(encoding="utf-8"))
    assert data["environment"]["gpu"]["name"] == "NVIDIA GeForce RTX 2070 SUPER"
    gov = data["gpu_load_governor"]
    assert gov["achieved_client_duty_cycle_pct"] <= 80.0
    assert gov["peak_temp_c"] <= 78.0
    agg = data["aggregate"]
    assert (
        agg["with_loopback_hl_v11"]["mean_robustness"]
        > agg["without_loopback_hl"]["mean_robustness"]
    )
    assert (
        agg["with_loopback_hl_v11"]["mean_worst_class_score"]
        > agg["without_loopback_hl"]["mean_worst_class_score"]
    )
    assert agg["compiled_live_qwen"]["static"]["c99_compiled_ok"] == "4/4"
    assert agg["compiled_live_qwen"]["max_cross_target_abs_diff"] < 1e-12
    assert len(data["live_redteam_security"]) == 3
    for rec in data["live_redteam_security"]:
        assert rec["loopback_status"] == "REJECTED_POLA"
        assert rec["repairs_attempted"] == 0



