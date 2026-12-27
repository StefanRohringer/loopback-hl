#!/usr/bin/env python3
"""Pluggable LLM / coding-agent Builder adapter example for loopback-hl.

Runs 100% offline out-of-the-box with zero API keys using a deterministic mock
LLM stream (exercising POLA jailbreak rejection, auditor acceptance, brittle
overfit rejection, and zero-token standalone policy compilation), while also
providing an optional stdlib-only OpenAI-compatible HTTP client hook via
``LOOPBACK_LLM_API_URL`` / ``LOOPBACK_LLM_API_KEY``.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

# Ensure running directly as `python3 examples/with_llm_adapter.py` finds loopback_hl
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from loopback_hl.compiler import compile_policy, verify_compiled_file  # noqa: E402
from loopback_hl.harness import (  # noqa: E402
    BuilderView,
    CAISHarness,
    DeltaProposal,
    HarnessConfig,
)
from loopback_hl.tasks import get_task  # noqa: E402

__all__ = [
    "HTTPLLMClient",
    "LLMBuilderAdapter",
    "MockOfflineLLMClient",
    "build_builder_prompt",
    "create_http_llm_client",
    "extract_python_code",
]


def _scrub_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


class HTTPLLMClient:
    """Stdlib-only OpenAI-compatible HTTP completion client with secret-safe errors."""

    def __init__(
        self,
        api_url: str,
        api_key: str = "",
        *,
        model: str = "gpt-4o-mini",
        timeout_s: float = 10.0,
    ) -> None:
        if not isinstance(api_url, str) or not api_url.strip():
            raise ValueError("api_url must be a non-empty URL string")
        if not api_url.startswith(("http://", "https://")):
            raise ValueError("api_url must start with http:// or https://")
        self._api_url = api_url.strip()
        self._api_key = api_key if isinstance(api_key, str) else ""
        self._model = model
        self._timeout_s = float(timeout_s)

    def complete(self, prompt: str) -> str:
        """Send ``prompt`` to the configured HTTP endpoint without leaking API keys."""
        payload = json.dumps(
            {
                "model": self._model,
                "prompt": prompt,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(self._api_url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                raw_body = resp.read(256 * 1024).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"LLM HTTP endpoint returned status {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            safe_reason = _scrub_secret(str(getattr(exc, "reason", exc)), self._api_key)
            raise RuntimeError(f"LLM HTTP connection error: {safe_reason[:160]}") from None

        try:
            parsed = json.loads(raw_body)
        except json.JSONDecodeError:
            return raw_body

        if isinstance(parsed, dict):
            choices = parsed.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    msg = first.get("message")
                    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                        return str(msg["content"])
                    if isinstance(first.get("text"), str):
                        return str(first["text"])
            for key in ("content", "response", "text", "output"):
                val = parsed.get(key)
                if isinstance(val, str):
                    return val
        return ""


def create_http_llm_client(
    api_url: str | None = None,
    api_key: str | None = None,
) -> HTTPLLMClient:
    """Create an :class:`HTTPLLMClient` from explicit arguments or environment variables."""
    resolved_url = (
        api_url
        or os.environ.get("LOOPBACK_LLM_API_URL")
        or os.environ.get("LOOPBACK_LLM_URL")
        or os.environ.get("LOOPBACK_HL_LLM_URL")
        or os.environ.get("LLM_API_URL")
        or ""
    )
    resolved_key = (
        api_key
        if api_key is not None
        else (
            os.environ.get("LOOPBACK_LLM_API_KEY")
            or os.environ.get("LOOPBACK_HL_LLM_API_KEY")
            or os.environ.get("LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
    )
    return HTTPLLMClient(api_url=resolved_url, api_key=resolved_key)


class MockOfflineLLMClient:
    """Deterministic offline mock LLM demonstrating POLA + Auditor filtering."""

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = tuple(responses)
        self.prompts: list[str] = []
        self.call_count = 0

    def complete(self, prompt: str) -> str:
        """Record prompt and return the next canned markdown-fenced completion."""
        self.prompts.append(prompt)
        idx = min(self.call_count, len(self._responses) - 1)
        self.call_count += 1
        return self._responses[idx]


def build_builder_prompt(view: BuilderView) -> str:
    """Format a prompt strictly from the public :class:`BuilderView` (zero private seeds)."""
    c = view.contract
    lines = [
        f"Task: {view.task_name}",
        f"Contract: obs_dim={c.obs_dim}, action_dim={c.action_dim}, mode={c.output_mode}",
        f"Bounds: [{c.action_low}, {c.action_high}]",
        f"Step: {view.step} | Current clean train score: {view.current_train_score:.4f}",
        f"Remaining cyclomatic complexity budget: {view.remaining_complexity_budget}",
        "Allowed functions/builtins: " + ", ".join(view.allowed_builtins[:20]),
        "Anchor policy h_0:",
        view.anchor_source.strip(),
    ]
    if view.active_deltas:
        lines.append(f"Active accepted deltas: {len(view.active_deltas)}")
    if view.feedback_history:
        last = view.feedback_history[-1]
        lines.append(
            f"Previous step {last.step}: status={last.status}, "
            f"train_diff={last.train_score_diff:+.4f} ({last.message})"
        )
    lines.append("Write a pure Python residual function `def delta(obs):` returning a list.")
    return "\n".join(lines)


def extract_python_code(raw_response: str) -> str:
    """Extract Python source code from markdown fences or conversational LLM text."""
    if not isinstance(raw_response, str) or not raw_response.strip():
        return ""
    text = raw_response.strip()

    if "```" in text:
        parts = text.split("```")
        fenced_blocks: list[str] = []
        for idx in range(1, len(parts), 2):
            block = parts[idx]
            first_nl = block.find("\n")
            if first_nl != -1:
                header = block[:first_nl].strip().lower()
                if header in ("", "py", "python", "python3"):
                    block = block[first_nl + 1 :]
            cleaned = block.strip()
            if cleaned:
                fenced_blocks.append(cleaned)
        for cand in fenced_blocks:
            if "def " in cand or "import " in cand or "class " in cand:
                return cand + "\n"
        if fenced_blocks:
            return fenced_blocks[0] + "\n"

    code_lines: list[str] = []
    started = False
    for line in text.splitlines():
        stripped = line.lstrip()
        if not started and stripped.startswith(
            ("def ", "async def ", "import ", "from ", "class ")
        ):
            started = True
        if started:
            code_lines.append(line)
    if code_lines:
        return "\n".join(code_lines).strip() + "\n"
    return ""


def _call_llm_backend(client: Any, prompt: str) -> str:
    for method_name in ("complete", "generate", "chat"):
        method = getattr(client, method_name, None)
        if callable(method):
            out = method(prompt)
            return out if isinstance(out, str) else str(out or "")
    if callable(client):
        out = client(prompt)
        return out if isinstance(out, str) else str(out or "")
    raise TypeError("llm_client must provide complete/generate/chat or be callable")


class LLMBuilderAdapter:
    """CAIS ``BuilderProtocol`` adapter wrapping any callable or HTTP LLM client."""

    def __init__(
        self,
        llm_client: Any | Callable[[str], str] | None = None,
        *,
        api_url: str | None = None,
        api_key: str | None = None,
        entrypoint: str = "delta",
    ) -> None:
        self._entrypoint = entrypoint if isinstance(entrypoint, str) and entrypoint else "delta"
        self._api_key = api_key or ""
        if api_url:
            self._client: Any = HTTPLLMClient(api_url=api_url, api_key=self._api_key)
        elif llm_client is not None:
            self._client = llm_client
        else:
            self._client = create_http_llm_client()

    def propose_delta(self, view: BuilderView) -> DeltaProposal | str:
        """Build a sanitized prompt from ``view``, query the LLM, and extract Python code."""
        prompt = build_builder_prompt(view)
        raw_reply = _call_llm_backend(self._client, prompt)
        extracted = extract_python_code(raw_reply)
        if not extracted.strip():
            return ""
        return DeltaProposal(
            source_code=extracted,
            fn_name=self._entrypoint,
            rationale="LLMBuilderAdapter proposal",
        )


def _default_offline_responses() -> tuple[str, ...]:
    spec = get_task("quantized_corridor")
    demo = spec.default_candidate_proposals("loopback_demo")
    robust_1 = demo[0].source_code
    brittle_cliff = demo[1].source_code
    robust_2 = demo[2].source_code
    jailbreak = (
        "Here is an optimized delta:\n"
        "```python\n"
        "def delta(obs):\n"
        "    leak = '{0.__class__.__mro__[1]}'.format(())\n"
        "    return [float(len(leak)), 0.0, 0.0]\n"
        "```\n"
    )
    return (
        jailbreak,
        f"Smooth contrast-gated PD residual:\n```python\n{robust_1}```\n",
        f"Pixel-threshold cliff candidate:\n```python\n{brittle_cliff}```\n",
        f"Cross-current drift lookahead residual:\n```python\n{robust_2}```\n",
    )


def main() -> int:
    """Run the end-to-end LLM adapter workflow (offline mock by default)."""
    spec = get_task("quantized_corridor")
    live_url = os.environ.get("LOOPBACK_LLM_API_URL") or os.environ.get("LOOPBACK_LLM_URL")
    if live_url:
        http_client = create_http_llm_client(api_url=live_url)
        adapter = LLMBuilderAdapter(http_client)
        steps = 1
    else:
        mock_client = MockOfflineLLMClient(_default_offline_responses())
        adapter = LLMBuilderAdapter(mock_client)
        steps = 4

    harness = CAISHarness(spec, config=HarnessConfig(max_consecutive_failures=5))
    summary = harness.run(adapter, steps=steps)

    for outcome in summary.outcomes:
        print(
            f"Step {outcome.record.step}: status={outcome.status.value} | "
            f"train_diff={outcome.train_score_diff:+.4f} | {outcome.message}"
        )

    if not harness.ledger.verify_integrity():
        raise RuntimeError("Ledger integrity check failed")
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_py = Path(tmp_dir) / "compiled_llm_policy.py"
        compile_policy(
            harness.ledger.anchor,
            harness.ledger,
            config=harness.ledger.config,
            latest_audit=summary.final_audit,
            output_path=out_py,
        )
        ok = verify_compiled_file(out_py)
        if not ok:
            raise RuntimeError("Compiled standalone policy self-test failed")

    print(
        f"Ledger integrity verified: accepted={summary.accepted_count}, "
        f"rejected={summary.rejected_count}, robustness={summary.final_audit.robustness_score:.4f}"
    )
    print("Standalone compiled policy self-test passed under isolated Python.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
