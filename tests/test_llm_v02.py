"""Unit and integration tests for loopback-hl v0.2.0 zero-dependency LLM backend."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from loopback_hl import (
    CAISHarness,
    HarnessConfig,
    LLMBuilderAdapter,
    OpenAICompatibleClient,
    cli,
    create_llm_client,
    extract_python_code,
    get_task,
    run_llm_head_to_head,
    run_naive_llm_overwrite,
    strip_thinking_blocks,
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


def test_openai_compatible_client_and_secret_scrubbing() -> None:
    received: list[dict[str, Any]] = []
    responses = [
        "<think>plan</think>\n```python\n"
        "def delta(obs):\n"
        "    ctrl = obs[1] + 0.6 * obs[2]\n"
        "    return [3.2 * ctrl, 0.2 - 2.5 * fabs(obs[1]), -3.2 * ctrl]\n```",
        "```python\ndef policy(obs):\n    return [3.0 * obs[1], 0.2, -3.0 * obs[1]]\n```",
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
        out = client.complete("test prompt")
        assert "def delta(obs):" in out
        assert received[0]["chat_template_kwargs"] == {"enable_thinking": False}
        summary = client.telemetry_summary()
        assert summary["calls"] == 1
        assert summary["total_tokens"] == 155

        # Run full head-to-head and CLI llm-compare against the mock OpenAI server
        report = run_llm_head_to_head(
            ["quantized_corridor"],
            client,
            steps=1,
            seed=0,
            measure_direct_llm=True,
        )
        assert report["schema_version"] == "0.2.0"
        assert report["aggregate"]["with_loopback_hl"]["all_compiled_self_tests_passed"] is True
        assert report["aggregate"]["with_loopback_hl"]["runtime_llm_tokens"] == 0
    finally:
        server.shutdown()
        server.server_close()

    # Secret scrubbing on connection failure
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
        # Step 0: hostile import payload -> POLA blocks in WITH, recorded in WITHOUT
        "```python\nimport os\ndef delta(obs):\n    return [0.0, 0.0, 0.0]\n```",
        # Step 1: smooth continuous PD residual -> accepted by WITH
        "```python\ndef delta(obs):\n"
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
    adapter = LLMBuilderAdapter(fake_llm)
    summary = harness.run(adapter, steps=2)
    assert summary.rejected_count == 1
    assert summary.accepted_count == 1
    assert summary.final_audit.robustness_score > summary.initial_audit.robustness_score

    idx_box["i"] = 0
    naive = run_naive_llm_overwrite(spec, fake_llm, steps=2, train_seed=0)
    assert naive.pola_violations_observed >= 1

    # CLI parser accepts new v0.2.0 flags
    parser = cli.build_parser()
    parsed = parser.parse_args(
        [
            "llm-compare",
            "--llm-url",
            "http://127.0.0.1:18080/v1/chat/completions",
            "--llm-model",
            "qwen3.5-9b",
            "--steps",
            "2",
            "--out-json",
            str(tmp_path / "cmp.json"),
        ]
    )
    assert parsed.llm_model == "qwen3.5-9b"
    assert seen_prompts[0].startswith("Task: quantized_corridor")
