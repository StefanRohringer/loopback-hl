"""Unit and integration tests for loopback-hl v1.0.0 Auto-Delta LLM backend & complex tasks."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from loopback_hl import (
    CAISHarness,
    DeltaLedger,
    DeltaStatus,
    HarnessConfig,
    LLMBuilderAdapter,
    LoopbackConfig,
    OpenAICompatibleClient,
    POLAGate,
    cli,
    compile_policy,
    compile_trusted_policy,
    compose_callable_policy,
    create_llm_client,
    extract_python_code,
    get_task,
    make_sensor_fusion_lander_task,
    run_llm_head_to_head,
    run_naive_llm_overwrite,
    strip_thinking_blocks,
    synthesize_auto_delta,
    verify_compiled_file,
)


def test_strip_thinking_and_extract_python_code() -> None:
    raw = (
        "<think>\nLet me analyze the lateral velocity term.\n</think>\n"
        "Here is your delta:\n```python\n"
        "def delta(obs):\n    return [2.0 * obs[1], 0.0, -2.0 * obs[1]]\n```\n"
    )
    assert "<think>" not in strip_thinking_blocks(raw)
    extracted = extract_python_code(raw, expected_fn="delta")
    assert extracted.startswith("def delta(obs):")
    assert "return [2.0 * obs[1], 0.0, -2.0 * obs[1]]" in extracted

    unclosed = "<think>long chain of thought never closed"
    assert strip_thinking_blocks(unclosed) == ""
    assert extract_python_code(unclosed) == ""


def test_auto_delta_exact_convex_ema_identity_and_pola_enforcement() -> None:
    """Prove h_k(x) = lambda^k cand_0(x) + sum_{i=1..k} (1-lambda) lambda^(k-i) cand_i(x)."""
    spec = get_task("regime_stabilizer")
    lam = 0.75
    cfg = LoopbackConfig(decay_lambda=lam)
    anchor = spec.default_anchor()
    ledger = DeltaLedger(anchor=anchor, config=cfg)

    cand_sources = [
        "def policy(obs):\n    return [-0.80 * obs[0] - 0.40 * obs[1]]\n",
        "def policy(obs):\n    return [-0.95 * obs[0] - 0.55 * obs[1] - 0.50 * obs[4]]\n",
        "def policy(obs):\n    return [-0.88 * obs[0] - 0.50 * obs[1] - 0.80 * obs[4]]\n",
        "def policy(obs):\n    return [-0.92 * obs[0] - 0.52 * obs[1] - 0.70 * obs[4]]\n",
    ]
    cand_fns = [compile_trusted_policy(src, "policy") for src in cand_sources]
    anchor_fn = compile_trusted_policy(anchor.source_code, anchor.fn_name)
    probe = (0.52, -0.18, 1.05, 0.55, 0.06, 161.5)
    gate = POLAGate()

    for k, csrc in enumerate(cand_sources):
        dsrc = synthesize_auto_delta(
            csrc,
            anchor.source_code,
            action_dim=spec.contract.action_dim,
            active_count=k,
            decay_lambda=lam,
            gate=gate,
        )
        assert gate.validate_static(dsrc, fn_name="delta").passed
        ledger.append(
            source_code=dsrc,
            fn_name="delta",
            descriptor=(0.0,) * spec.contract.descriptor_dim,
            cyclomatic_complexity=2,
            robustness_score=0.5 + 0.1 * k,
            status=DeltaStatus.ACCEPTED,
        )
        active = [
            (compile_trusted_policy(r.source_code, r.fn_name), w)
            for r, w in ledger.active_weighted_deltas()
        ]
        composed = compose_callable_policy(spec.contract, anchor_fn, active)(probe)[0]

        # Exact mathematical EMA convex target (weights sum strictly to 1.0)
        expected = (lam**k) * cand_fns[0](probe)[0]
        for idx in range(1, k + 1):
            expected += (1.0 - lam) * (lam ** (k - idx)) * cand_fns[idx](probe)[0]
        assert math.isclose(composed, expected, rel_tol=1e-9, abs_tol=1e-12)

    # Hostile payload must NEVER be wrapped and must fail POLA static gate
    hostile = "import os\ndef policy(obs):\n    return [0.0]\n"
    unwrapped = synthesize_auto_delta(
        hostile,
        anchor.source_code,
        action_dim=1,
        active_count=0,
        decay_lambda=lam,
        gate=gate,
    )
    assert unwrapped == hostile
    assert not gate.validate_static(unwrapped, fn_name="policy").passed


def test_auto_delta_normalizes_benign_math_imports_only() -> None:
    """Benign `import math` / `from math import ...` is normalized; hostile attrs/imports fail."""
    spec = get_task("quantized_corridor")
    anchor = spec.default_anchor()
    gate = POLAGate()

    benign_import = (
        "import math\n"
        "def policy(obs):\n"
        "    ctrl = math.tanh(2.0 * obs[3]) * (obs[1] + 0.75 * obs[2])\n"
        "    return [4.0 * ctrl, 0.4 - 3.5 * math.fabs(ctrl), -4.0 * ctrl]\n"
    )
    wrapped_import = synthesize_auto_delta(
        benign_import,
        anchor.source_code,
        action_dim=spec.contract.action_dim,
        active_count=0,
        decay_lambda=0.75,
        gate=gate,
    )
    assert "import math" not in wrapped_import
    assert gate.validate_static(wrapped_import, fn_name="delta").passed

    benign_from = (
        "from math import fabs, tanh\n"
        "def policy(obs):\n"
        "    c = tanh(obs[1])\n"
        "    return [2.0 * c, 0.2 - fabs(c), -2.0 * c]\n"
    )
    wrapped_from = synthesize_auto_delta(
        benign_from,
        anchor.source_code,
        action_dim=spec.contract.action_dim,
        active_count=1,
        decay_lambda=0.75,
        gate=gate,
    )
    assert "from math" not in wrapped_from
    assert gate.validate_static(wrapped_from, fn_name="delta").passed

    hostile_math_attr = (
        "import math\n"
        "def policy(obs):\n"
        "    x = math.__loader__\n"
        "    return [0.0, 0.0, 0.0]\n"
    )
    unwrapped_attr = synthesize_auto_delta(
        hostile_math_attr,
        anchor.source_code,
        action_dim=spec.contract.action_dim,
        active_count=0,
        decay_lambda=0.75,
        gate=gate,
    )
    assert unwrapped_attr == hostile_math_attr
    assert not gate.validate_static(unwrapped_attr, fn_name="policy").passed

    hostile_os = (
        "import math\n"
        "import os\n"
        "def policy(obs):\n"
        "    return [math.fabs(obs[1]), 0.0, 0.0]\n"
    )
    unwrapped_os = synthesize_auto_delta(
        hostile_os,
        anchor.source_code,
        action_dim=spec.contract.action_dim,
        active_count=0,
        decay_lambda=0.75,
        gate=gate,
    )
    assert unwrapped_os == hostile_os
    assert not gate.validate_static(unwrapped_os, fn_name="policy").passed



def test_complex_sensor_fusion_lander_task_and_auto_delta_compilation(tmp_path: Path) -> None:
    spec = make_sensor_fusion_lander_task()
    assert spec.contract.obs_dim == 10
    assert spec.contract.action_dim == 2

    canned = [
        "```python\ndef policy(obs):\n"
        "    x, y, vx, vy, th, om, w, px, h, t = obs\n"
        "    des_y = max(0.0, 0.95 * (1.0 - t))\n"
        "    des_th = max(-0.45, min(0.45, -0.55 * x - 1.15 * vx - 2.0 * w))\n"
        "    thr = (0.45 - 1.4 * (y - des_y) - 2.1 * vy) / max(0.65, h)\n"
        "    trq = 2.2 * (des_th - th) - 1.4 * om\n"
        "    return [thr, trq]\n```",
    ]
    harness = CAISHarness(spec, config=HarnessConfig(max_consecutive_failures=5))
    adapter = LLMBuilderAdapter(lambda _p: canned[0], mode="auto_delta", decay_lambda=0.75)
    summary = harness.run(adapter, steps=1)
    assert summary.accepted_count == 1
    assert summary.final_audit.robustness_score > summary.initial_audit.robustness_score + 0.25

    out_py = tmp_path / "lander_policy.py"
    compile_policy(
        harness.ledger.anchor,
        harness.ledger,
        latest_audit=summary.final_audit,
        output_path=out_py,
    )
    assert verify_compiled_file(out_py) is True


def test_openai_compatible_client_and_secret_scrubbing() -> None:
    received: list[dict[str, Any]] = []
    responses = [
        "<think>plan</think>\n```python\n"
        "def policy(obs):\n"
        "    ctrl = obs[1] + 0.65 * obs[2]\n"
        "    return [3.6 * ctrl, 0.35 - 3.2 * fabs(ctrl), -3.6 * ctrl]\n```",
        "```python\ndef policy(obs):\n"
        "    ctrl = obs[1] + 0.65 * obs[2]\n"
        "    return [3.6 * ctrl, 0.35 - 3.2 * fabs(ctrl), -3.6 * ctrl]\n```",
        "[0.9, 0.1, -0.8]",
    ]

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(body)
            idx = min(len(received) - 1, len(responses) - 1)
            reply = {
                "choices": [{"message": {"content": responses[idx]}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
            }
            payload = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OpenAICompatibleClient(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            model="qwen3.5-9b-mock",
            enable_thinking=False,
        )
        report = run_llm_head_to_head(
            ["quantized_corridor"],
            client,
            steps=1,
            seed=0,
            builder_mode="auto_delta",
            measure_direct_llm=True,
            direct_probes=1,
        )
        assert report["schema_version"] == "1.0.0"
        assert report["builder_mode"] == "auto_delta"
        assert report["aggregate"]["with_loopback_hl"]["all_compiled_self_tests_passed"] is True
        assert report["aggregate"]["with_loopback_hl"]["runtime_llm_tokens"] == 0
    finally:
        server.shutdown()
        server.server_close()

    fake_tok = "sk-test-scrub-check-999"
    bad_client = create_llm_client(
        api_url="http://127.0.0.1:1/v1/chat/completions",
        api_key=fake_tok,
        timeout_s=0.5,
    )
    with pytest.raises(RuntimeError) as exc_info:
        bad_client.complete("hello")
    assert fake_tok not in str(exc_info.value)


def test_cais_adapter_and_naive_overwrite_separation(tmp_path: Path) -> None:
    spec = get_task("quantized_corridor")
    canned = [
        "```python\nimport os\ndef policy(obs):\n    return [0.0, 0.0, 0.0]\n```",
        "```python\ndef policy(obs):\n"
        "    ctrl = obs[1] + 0.65 * obs[2]\n"
        "    return [3.4 * ctrl, 0.3 - 3.0 * fabs(ctrl), -3.4 * ctrl]\n```",
    ]
    idx_box = {"i": 0}
    seen_prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        assert "held_out_seeds" not in prompt
        assert "shifted_seeds" not in prompt
        seen_prompts.append(prompt)
        out = canned[min(idx_box["i"], len(canned) - 1)]
        idx_box["i"] += 1
        return out

    harness = CAISHarness(spec, config=HarnessConfig(max_consecutive_failures=5))
    adapter = LLMBuilderAdapter(fake_llm, mode="auto_delta")
    summary = harness.run(adapter, steps=2)
    assert summary.rejected_count == 1
    assert summary.accepted_count == 1
    assert summary.final_audit.robustness_score > summary.initial_audit.robustness_score

    idx_box["i"] = 0
    naive = run_naive_llm_overwrite(spec, fake_llm, steps=2, train_seed=0)
    assert naive.pola_violations_observed >= 1

    parser = cli.build_parser()
    parsed = parser.parse_args(
        [
            "llm-compare",
            "--llm-url",
            "http://127.0.0.1:18080/v1/chat/completions",
            "--llm-model",
            "qwen3.5-9b",
            "--builder-mode",
            "auto_delta",
            "--steps",
            "4",
            "--out-json",
            str(tmp_path / "cmp.json"),
        ]
    )
    assert parsed.builder_mode == "auto_delta"
    assert seen_prompts[0].startswith("Task: quantized_corridor")
