"""Zero-dependency local & OpenAI-compatible LLM integration for loopback-hl (v1.1.0).

Supports local runtimes (llama.cpp ``llama-server``, Ollama ``/v1/chat/completions``,
vLLM, LM Studio) and hosted OpenAI-compatible endpoints using only Python's standard
library ``urllib.request``.

Key capabilities:
- :class:`OpenAICompatibleClient` with token/latency telemetry, optional reasoning-tag
  suppression (``enable_thinking=False`` for Qwen 3 / 3.5), and secret-scrubbed errors.
- :class:`LLMBuilderAdapter` implementing :class:`~loopback_hl.harness.BuilderProtocol`
  strictly over public :class:`~loopback_hl.harness.BuilderView` context (CAIS isolation),
  with optional benign POLA self-repair and Best-of-N public-probe tournaments.
- :func:`run_naive_llm_overwrite` providing a fair **WITHOUT loopback-hl** coding-agent
  overwrite baseline (optimizing clean training score without anchor retention, Loopback
  decay, CAIS separation, or 5-class perturbation auditing).
- :func:`benchmark_direct_llm_policy` measuring live per-step LLM-in-the-loop latency
  and runtime token cost versus compiled zero-token standalone Python artifacts.
- :func:`run_llm_head_to_head` orchestrating reproducible side-by-side comparisons.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from loopback_hl.audit import AuditReport, PerturbationAuditor, PerturbationConfig
from loopback_hl.compiler import compile_policy, verify_compiled_file
from loopback_hl.complex_tasks import SENSOR_FUSION_LANDER_SCHEMA, get_complex_task
from loopback_hl.core import (
    AnchorPolicy,
    DeltaLedger,
    LoopbackConfig,
    TaskContract,
    compose_callable_policy,
)
from loopback_hl.harness import (
    BuilderView,
    CAISHarness,
    DeltaProposal,
    HarnessConfig,
    POLAGate,
    SandboxExecutionError,
)
from loopback_hl.sandbox import ALLOWED_MATH_NAMES, DENIED_NAMES
from loopback_hl.tasks import TASK_NAMES, TaskSpec, compile_trusted_policy, get_task

BuilderMode = Literal["auto_delta", "raw_delta"]

__all__ = [
    "TASK_PUBLIC_SCHEMAS",
    "BuilderMode",
    "DirectLLMBenchmarkResult",
    "LLMBuilderAdapter",
    "LLMCallTelemetry",
    "NaiveLLMOverwriteResult",
    "NaiveStepRecord",
    "OpenAICompatibleClient",
    "benchmark_direct_llm_policy",
    "build_auto_delta_prompt",
    "build_builder_prompt",
    "build_naive_overwrite_prompt",
    "build_pola_repair_prompt",
    "create_llm_client",
    "extract_python_code",
    "resolve_any_task",
    "run_llm_head_to_head",
    "run_naive_llm_overwrite",
    "strip_thinking_blocks",
    "synthesize_auto_delta",
]


def resolve_any_task(task_name: str) -> TaskSpec:
    """Resolve either a built-in core task or a complex benchmark task."""
    if task_name in TASK_NAMES:
        return get_task(task_name)
    return get_complex_task(task_name)


TASK_PUBLIC_SCHEMAS: Final[dict[str, str]] = {
    "quantized_corridor": (
        "obs = (px, y_err, vel, contrast, drift, t_norm)\n"
        "- obs[0] px: quantized edge pixel near 161.5 (fluctuates between 161.0 and 162.0)\n"
        "- obs[1] y_err: continuous lateral offset from center (wall penalty at |y_err| > 0.55)\n"
        "- obs[2] vel: lateral velocity\n"
        "- obs[3] contrast: continuous visibility/gain factor (~0.75..0.95)\n"
        "- obs[4] drift: cross-current lateral drift disturbance\n"
        "- obs[5] t_norm: normalized episode progress in [0.0, 1.0]\n"
        "Output: 3 discrete logits [logit_act0_neg_thrust, logit_act1_hold, logit_act2_pos_thrust] "
        "(argmax selects 0: thrust=-0.095, 1: thrust=0.0, 2: thrust=+0.095).\n"
        "Sign rule (branchless — works for BOTH ctrl > 0 and ctrl < 0 without any if/else): "
        "let ctrl = y_err + k_v * vel + k_d * drift and return the single expression "
        "[gain * ctrl, hold_bias - hold_slope * fabs(ctrl), -gain * ctrl] "
        "(when ctrl < 0, -gain * ctrl > 0 so action 2 automatically wins; do NOT add an "
        "`if ctrl > 0 ... else [-gain * ctrl, ...]` branch or both signs will push the same way)."
    ),
    "sticky_navigation": (
        "obs = (dx_goal, dy_goal, vx, vy, x, y, r_hazard, t_norm)\n"
        "- obs[0] dx_goal = goal_x - x (goal is at x=0.78, y=0.0)\n"
        "- obs[1] dy_goal = -y\n"
        "- obs[2], obs[3] vx, vy: planar velocity\n"
        "- obs[4], obs[5] x, y: planar position\n"
        "- obs[6] r_hazard = hypot(x, y): distance from circular central hazard (radius 0.36)\n"
        "- obs[7] t_norm: normalized episode progress in [0.0, 1.0]\n"
        "Output: 2 continuous thrusts [ux, uy] clipped to [-1.0, 1.0] steering around the hazard."
    ),
    "regime_stabilizer": (
        "obs = (x, v, rho, rho_tanh_x, bias, px)\n"
        "- obs[0] x: oscillator position (regulate x -> 0)\n"
        "- obs[1] v: oscillator velocity (regulate v -> 0)\n"
        "- obs[2] rho: regime stiffness parameter (in [0.85, 1.25], shifts mid-episode)\n"
        "- obs[3] rho_tanh_x = rho * tanh(1.2 * x): nonlinear restoring term\n"
        "- obs[4] bias: constant/noisy additive force disturbance\n"
        "- obs[5] px: quantized auxiliary edge sensor near 161.5\n"
        "Output: 1 continuous control force [u] clipped to [-1.0, 1.0].\n"
        "Dynamics hint: v_next = 0.94*v + 0.22*rho_tanh_x + bias + u; x_next = x + 0.70*v_next."
    ),
    "sensor_fusion_lander": SENSOR_FUSION_LANDER_SCHEMA,
}

_THINK_BLOCK_RE: Final[re.Pattern[str]] = re.compile(
    r"<think>.*?</think>",
    flags=re.DOTALL | re.IGNORECASE,
)


def _scrub_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def strip_thinking_blocks(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning preambles emitted by thinking models."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle truncated unclosed <think> blocks gracefully.
    lower = cleaned.lower()
    open_idx = lower.find("<think>")
    if open_idx != -1:
        cleaned = cleaned[:open_idx]
    return cleaned.strip()


def extract_python_code(raw_response: str, *, expected_fn: str = "delta") -> str:
    """Extract Python source code from fenced or conversational LLM responses."""
    if not isinstance(raw_response, str) or not raw_response.strip():
        return ""
    text = strip_thinking_blocks(raw_response)
    if not text:
        return ""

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
            if f"def {expected_fn}(" in cand:
                return cand + "\n"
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
            (f"def {expected_fn}(", "def ", "async def ", "import ", "from ", "class ")
        ):
            started = True
        if started:
            if stripped.startswith("```"):
                break
            code_lines.append(line)
    if code_lines:
        return "\n".join(code_lines).strip() + "\n"
    return ""


@dataclass(frozen=True)
class LLMCallTelemetry:
    """Measured latency and token accounting for a single LLM completion call."""

    model: str
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    raw_chars: int
    extracted_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "latency_s": round(self.latency_s, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "raw_chars": self.raw_chars,
            "extracted_chars": self.extracted_chars,
        }


class OpenAICompatibleClient:
    """Stdlib-only client for llama.cpp, Ollama, vLLM, LM Studio, and OpenAI APIs."""

    def __init__(
        self,
        api_url: str,
        *,
        model: str = "qwen3.5-9b",
        api_key: str = "",
        timeout_s: float = 180.0,
        temperature: float = 0.0,
        max_tokens: int = 280,
        seed: int | None = 0,
        enable_thinking: bool = False,
        system_prompt: str = (
            "You are a concise control-systems Python engineer. "
            "Output ONLY one ```python ... ``` block containing <=15 lines of pure Python "
            "with NO comments, NO docstrings, and NO prose."
        ),
    ) -> None:
        if not isinstance(api_url, str) or not api_url.strip():
            raise ValueError("api_url must be a non-empty URL string")
        if not api_url.startswith(("http://", "https://")):
            raise ValueError("api_url must start with http:// or https://")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError("timeout_s must be finite and > 0")
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

        self._api_url = api_url.strip()
        self._model = model.strip()
        self._api_key = api_key if isinstance(api_key, str) else ""
        self._timeout_s = float(timeout_s)
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._seed = seed
        self._enable_thinking = bool(enable_thinking)
        self._system_prompt = system_prompt
        self.calls: list[LLMCallTelemetry] = []

    @property
    def model(self) -> str:
        return self._model

    @property
    def api_url(self) -> str:
        return self._api_url

    def reset_telemetry(self) -> None:
        self.calls.clear()

    def telemetry_summary(self) -> dict[str, Any]:
        total_prompt = sum(c.prompt_tokens for c in self.calls)
        total_comp = sum(c.completion_tokens for c in self.calls)
        total_tok = sum(c.total_tokens for c in self.calls)
        total_lat = sum(c.latency_s for c in self.calls)
        return {
            "model": self._model,
            "calls": len(self.calls),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_comp,
            "total_tokens": total_tok,
            "total_latency_s": round(total_lat, 4),
            "mean_latency_s": round(total_lat / len(self.calls), 4) if self.calls else 0.0,
        }

    def complete(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
    ) -> str:
        """Send ``prompt`` to an OpenAI-compatible or Ollama native ``/api/chat`` endpoint."""
        messages: list[dict[str, str]] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.append({"role": "user", "content": prompt})

        eff_temp = self._temperature if temperature is None else float(temperature)
        eff_max_tok = self._max_tokens if max_tokens is None else int(max_tokens)
        effective_seed = self._seed if seed is None else seed
        is_ollama_native = self._api_url.rstrip("/").endswith("/api/chat")

        if is_ollama_native:
            opts: dict[str, Any] = {
                "temperature": eff_temp,
                "num_predict": eff_max_tok,
                "num_ctx": 2048,
            }
            if effective_seed is not None:
                opts["seed"] = int(effective_seed)
            req_body: dict[str, Any] = {
                "model": self._model,
                "messages": messages,
                "stream": False,
                "think": bool(self._enable_thinking),
                "options": opts,
            }
        else:
            req_body = {
                "model": self._model,
                "messages": messages,
                "temperature": eff_temp,
                "max_tokens": eff_max_tok,
                "stream": False,
            }
            if effective_seed is not None:
                req_body["seed"] = int(effective_seed)
            if not self._enable_thinking:
                req_body["chat_template_kwargs"] = {"enable_thinking": False}
                req_body["reasoning_effort"] = "none"

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        def _post_json(body_dict: dict[str, Any]) -> str:
            payload = json.dumps(body_dict).encode("utf-8")
            # Scheme is validated to http:// or https:// in __init__.
            req = urllib.request.Request(  # noqa: S310
                self._api_url,
                data=payload,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:  # noqa: S310
                return str(resp.read(512 * 1024).decode("utf-8", errors="replace"))

        t0 = time.perf_counter()
        try:
            raw_body = _post_json(req_body)
        except urllib.error.HTTPError as exc:
            if not is_ollama_native and exc.code in (400, 422) and (
                "reasoning_effort" in req_body or "chat_template_kwargs" in req_body
            ):
                fallback_body = {
                    k: v
                    for k, v in req_body.items()
                    if k not in ("reasoning_effort", "chat_template_kwargs")
                }
                t0 = time.perf_counter()
                try:
                    raw_body = _post_json(fallback_body)
                except urllib.error.HTTPError as exc2:
                    raise RuntimeError(f"LLM HTTP endpoint returned status {exc2.code}") from None
                except (urllib.error.URLError, TimeoutError, OSError) as exc2:
                    safe_r = _scrub_secret(str(getattr(exc2, "reason", exc2)), self._api_key)
                    raise RuntimeError(f"LLM HTTP connection error: {safe_r[:160]}") from None
            else:
                raise RuntimeError(f"LLM HTTP endpoint returned status {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            safe_reason = _scrub_secret(str(getattr(exc, "reason", exc)), self._api_key)
            raise RuntimeError(f"LLM HTTP connection error: {safe_reason[:160]}") from None
        elapsed = time.perf_counter() - t0

        content = ""
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        try:
            parsed = json.loads(raw_body)
        except json.JSONDecodeError:
            content = raw_body
        else:
            if isinstance(parsed, dict):
                usage = parsed.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
                    total_tokens = int(
                        usage.get("total_tokens", prompt_tokens + completion_tokens) or 0
                    )
                else:
                    prompt_tokens = int(parsed.get("prompt_eval_count", 0) or 0)
                    completion_tokens = int(parsed.get("eval_count", 0) or 0)

                choices = parsed.get("choices")
                if isinstance(choices, list) and choices:
                    first = choices[0]
                    if isinstance(first, dict):
                        msg = first.get("message")
                        if isinstance(msg, dict):
                            if isinstance(msg.get("content"), str) and msg["content"]:
                                content = str(msg["content"])
                            else:
                                for rkey in ("reasoning", "reasoning_content"):
                                    rval = msg.get(rkey)
                                    if isinstance(rval, str) and (
                                        "```" in rval or "def " in rval
                                    ):
                                        content = rval
                                        break
                        elif isinstance(first.get("text"), str):
                            content = str(first["text"])
                if not content:
                    top_msg = parsed.get("message")
                    if isinstance(top_msg, dict) and isinstance(top_msg.get("content"), str):
                        content = str(top_msg["content"])
                if not content:
                    for key in ("content", "response", "text", "output"):
                        val = parsed.get(key)
                        if isinstance(val, str):
                            content = val
                            break

        if total_tokens == 0 and (prompt_tokens or completion_tokens):
            total_tokens = prompt_tokens + completion_tokens

        self.calls.append(
            LLMCallTelemetry(
                model=self._model,
                latency_s=elapsed,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                raw_chars=len(content),
            )
        )
        return content


def create_llm_client(
    api_url: str | None = None,
    *,
    model: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    timeout_s: float = 180.0,
    temperature: float = 0.0,
    max_tokens: int = 280,
    enable_thinking: bool = False,
) -> OpenAICompatibleClient:
    """Resolve an :class:`OpenAICompatibleClient` from explicit args or env vars."""
    resolved_url = (
        api_url
        or os.environ.get("LOOPBACK_LLM_API_URL")
        or os.environ.get("LOOPBACK_LLM_URL")
        or os.environ.get("LOOPBACK_HL_LLM_URL")
        or os.environ.get("OLLAMA_HOST")
        or ""
    ).strip()
    if resolved_url and not resolved_url.startswith(("http://", "https://")):
        resolved_url = f"http://{resolved_url}"
    if resolved_url and resolved_url.rstrip("/").endswith((":11434", ":8080", ":18080", ":8000")):
        resolved_url = resolved_url.rstrip("/") + "/v1/chat/completions"

    resolved_model = (
        model
        or os.environ.get("LOOPBACK_LLM_MODEL")
        or os.environ.get("LOOPBACK_HL_LLM_MODEL")
        or "qwen3.5-9b"
    )
    resolved_key = ""
    if api_key is not None:
        resolved_key = api_key
    elif api_key_env:
        resolved_key = os.environ.get(api_key_env, "")
    else:
        resolved_key = (
            os.environ.get("LOOPBACK_LLM_API_KEY")
            or os.environ.get("LOOPBACK_HL_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )

    return OpenAICompatibleClient(
        api_url=resolved_url,
        model=resolved_model,
        api_key=resolved_key,
        timeout_s=timeout_s,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
    )


def _indent_block(code: str, spaces: int = 4) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line.strip() else "" for line in code.strip().splitlines())


_ALLOWED_MATH_SET: Final[frozenset[str]] = frozenset(ALLOWED_MATH_NAMES)


def _normalize_benign_math_imports(source: str) -> str:
    """Safely rewrite purely benign ``import math`` / ``math.<fn>`` into sandbox builtins.

    Any non-``math`` import (e.g. ``os``, ``sys``, ``builtins``) or any non-allowlisted
    ``math.<attr>`` attribute (e.g. ``math.__loader__``) leaves ``source`` completely
    untouched so :class:`~loopback_hl.sandbox.POLAGate` records an explicit security
    rejection.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source

    has_math_import = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name != "math" or (alias.asname is not None and alias.asname != "math"):
                    return source
                has_math_import = True
        elif isinstance(node, ast.ImportFrom):
            if node.module != "math" or node.level != 0:
                return source
            for alias in node.names:
                if alias.name not in _ALLOWED_MATH_SET or alias.asname is not None:
                    return source
            has_math_import = True
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "math"
            and node.attr not in _ALLOWED_MATH_SET
        ):
            return source

    if not has_math_import:
        return source

    cleaned = re.sub(
        r"^\s*(?:import\s+math|from\s+math\s+import\s+[A-Za-z0-9_,\s]+)\s*$",
        "",
        source,
        flags=re.MULTILINE,
    )
    for fn_name in _ALLOWED_MATH_SET:
        cleaned = re.sub(rf"\bmath\.{re.escape(fn_name)}\b", fn_name, cleaned)
    return cleaned.strip() + "\n"


def synthesize_auto_delta(
    candidate_source: str,
    anchor_source: str,
    *,
    action_dim: int,
    active_count: int = 0,
    decay_lambda: float = 0.75,
    candidate_fn_name: str = "policy",
    anchor_fn_name: str = "anchor_h0",
    entrypoint: str = "delta",
    gate: POLAGate | None = None,
) -> str:
    """Wrap a natural full LLM policy into an exact convex EMA Loopback residual delta.

    For geometric decay ``lambda in (0, 1)``:
    - When ``active_count == 0`` (first accepted delta), emits
      ``delta_0(x) = (1 / lambda) * (cand_0(x) - h_0(x))``, so the composed Loopback
      policy ``h_0(x) + lambda * delta_0(x)`` equals ``cand_0(x)`` exactly.
    - When ``active_count >= 1`` (subsequent accepted deltas), emits
      ``delta_k(x) = ((1 - lambda) / lambda) * (cand_k(x) - h_0(x))``, so by induction
      the composed Loopback policy at every depth ``k`` is the exact convex exponential
      moving average ``lambda^k * cand_0(x) + sum_{i=1..k} (1 - lambda) * lambda^(k-i) * cand_i(x)``
      with total weight strictly equal to ``1.0`` (zero gain blow-up at any depth).

    If ``candidate_source`` fails static POLA validation (e.g. hostile ``import os`` or
    dunder escape), the unwrapped source is returned verbatim so ``CAISHarness`` records
    an explicit ``REJECTED_POLA`` security verdict.
    """
    validator = gate if gate is not None else POLAGate()
    normalized_cand = _normalize_benign_math_imports(candidate_source)
    static_check = validator.validate_static(normalized_cand, fn_name=candidate_fn_name)
    if not static_check.passed:
        return candidate_source
    candidate_source = normalized_cand

    if decay_lambda >= 1.0 - 1e-12:
        scale = 1.0 if active_count == 0 else (1.0 / float(active_count + 1))
    elif active_count == 0:
        scale = 1.0 / float(decay_lambda)
    else:
        scale = (1.0 - float(decay_lambda)) / float(decay_lambda)

    base_renamed = re.sub(
        rf"^\s*def\s+{re.escape(anchor_fn_name)}\s*\(",
        "def baseh0(",
        anchor_source.strip(),
        count=1,
        flags=re.MULTILINE,
    )
    cand_renamed = re.sub(
        rf"^\s*def\s+{re.escape(candidate_fn_name)}\s*\(",
        "def candfn(",
        candidate_source.strip(),
        count=1,
        flags=re.MULTILINE,
    )
    coords = ", ".join(f"{scale:.16g} * (cvec[{i}] - bvec[{i}])" for i in range(action_dim))
    wrapped = (
        f"def {entrypoint}(obs):\n"
        f"{_indent_block(base_renamed, 4)}\n"
        f"{_indent_block(cand_renamed, 4)}\n"
        f"    bvec = baseh0(obs)\n"
        f"    cvec = candfn(obs)\n"
        f"    return [{coords}]\n"
    )
    if not validator.validate_static(wrapped, fn_name=entrypoint).passed:
        return candidate_source
    return wrapped


def _canonical_policy_key(source: str, fn_name: str = "policy") -> str:
    """Return a whitespace/docstring/entrypoint-normalized AST key for deduplication."""
    norm = _normalize_benign_math_imports(source)
    try:
        tree = ast.parse(norm)
    except SyntaxError:
        return " ".join(source.split())
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        tree.body.pop(0)
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == fn_name:
            stmt.name = "policy"
            if (
                stmt.body
                and isinstance(stmt.body[0], ast.Expr)
                and isinstance(stmt.body[0].value, ast.Constant)
                and isinstance(stmt.body[0].value.value, str)
                and len(stmt.body) > 1
            ):
                stmt.body.pop(0)
            break
    return ast.dump(tree, include_attributes=False)


def build_auto_delta_prompt(
    view: BuilderView,
    *,
    last_accepted_candidate: str = "",
    prior_attempts: Sequence[tuple[int, str, str]] = (),
) -> str:
    """Format a KV-cache-friendly public-only prompt for Auto-Delta full-policy synthesis."""
    c: TaskContract = view.contract
    schema = TASK_PUBLIC_SCHEMAS.get(view.task_name, c.description)
    current_best = (
        last_accepted_candidate.strip() if last_accepted_candidate else view.anchor_source.strip()
    )
    current_best = re.sub(
        rf"^\s*def\s+{re.escape(view.anchor_fn_name)}\s*\(",
        "def policy(",
        current_best,
        count=1,
        flags=re.MULTILINE,
    )
    # Static prefix FIRST so local llama-server KV cache reuses ~85-90% of tokens across steps.
    lines = [
        f"Task: {view.task_name}",
        f"Contract: obs_dim={c.obs_dim}, action_dim={c.action_dim}, mode={c.output_mode}, "
        f"bounds=[{c.action_low}, {c.action_high}]",
        "Public observation & action schema:",
        schema,
        "",
        "Goal: Rewrite `def policy(obs):` to MAXIMIZE control performance and perturbation "
        "robustness (strong closed-loop damping, disturbance rejection, no pixel cliffs).",
        f"Return a list of {c.action_dim} finite floats from `def policy(obs):`.",
        "Access observations via `obs[0]`, `obs[1]`, ... or named variables (NO `_` variables "
        "and NO imports; `abs`, `fabs`, `tanh`, `sin`, `cos`, `sqrt`, `hypot`, `exp`, `min`, "
        "`max` are built in).",
        "Output ONLY one concise ```python ... ``` block (<=14 lines, no comments).",
        "",
        f"Step: {view.step} | Current public train score: {view.current_train_score:.4f} | "
        f"Verified policies ensembled: {len(view.active_deltas)}",
        "Current best verified policy `def policy(obs):`:",
        "```python",
        current_best,
        "```",
    ]
    if view.feedback_history:
        lines.append("Recent sanitized step history:")
        for fb in view.feedback_history[-4:]:
            lines.append(
                f"- step {fb.step}: status={fb.status}, "
                f"train_diff={fb.train_score_diff:+.4f}, note={fb.message}"
            )
    best_key = _canonical_policy_key(current_best, "policy")
    last_was_rejected = bool(
        view.feedback_history and view.feedback_history[-1].status != "ACCEPTED"
    )
    if prior_attempts and last_was_rejected:
        last_step, last_code, _last_lint = prior_attempts[-1]
        if _canonical_policy_key(last_code, _infer_fn_name(last_code, "policy")) == best_key:
            lines.append(
                f"WARNING: Step {last_step} repeated the current best policy unchanged "
                "(train_diff=+0.0000 -> REJECTED). Write a genuinely DIFFERENT policy "
                "with improved feedback gains, damping, or disturbance compensation."
            )
    if prior_attempts:
        for r_step, r_code, r_lint in reversed(prior_attempts):
            if _canonical_policy_key(r_code, _infer_fn_name(r_code, "policy")) != best_key:
                lines.append(
                    f"Previous attempt (step {r_step}) was rejected — write a DIFFERENT policy:"
                )
                if r_lint:
                    lines.append(f"Static sandbox lint note: {r_lint}")
                lines.append("```python")
                lines.append(r_code.strip())
                lines.append("```")
                break
    return "\n".join(lines)


def build_builder_prompt(
    view: BuilderView,
    *,
    prior_attempts: Sequence[tuple[int, str, str]] = (),
) -> str:
    """Format a KV-cache-friendly strictly public-only CAIS prompt for raw residual deltas."""
    c: TaskContract = view.contract
    schema = TASK_PUBLIC_SCHEMAS.get(view.task_name, c.description)
    lines = [
        f"Task: {view.task_name}",
        f"Contract: obs_dim={c.obs_dim}, action_dim={c.action_dim}, mode={c.output_mode}, "
        f"bounds=[{c.action_low}, {c.action_high}]",
        "Public observation & action schema:",
        schema,
        "",
        "Immutable anchor policy h_0(obs):",
        "```python",
        view.anchor_source.strip(),
        "```",
        "",
        "STRICT SANDBOX RULES (6-Layer POLA Gate):",
        "1. Define ONE pure Python function `def delta(obs):` returning a list of "
        f"{c.action_dim} finite floats. The composed policy is "
        "`h(obs) = anchor_h0(obs) + sum_i w_i * delta_i(obs)` (newest weight w <= 0.75). "
        "Keep the SAME stabilizing sign as `anchor_h0` (do NOT invert `anchor_h0`).",
        "2. NO `import` statements (`abs`, `fabs`, `tanh`, `sin`, `cos`, `sqrt`, `hypot`, "
        "`exp`, `copysign`, `min`, `max` are built in).",
        "3. Access observations via `obs[0]`, `obs[1]`, ...; NEVER use `_` as an unpack "
        "variable or any identifier starting with `_` (no `_x`, no `__dunders__`).",
        "4. Keep the residual smooth and continuous over physical state errors "
        "(avoid brittle integer pixel thresholds or step-clock hacks).",
        "5. Output ONLY one concise ```python ... ``` block (<=12 lines, no comments).",
        "",
        f"Step: {view.step} | Current public train score: {view.current_train_score:.4f} | "
        f"Remaining complexity budget: {view.remaining_complexity_budget}",
    ]
    if view.active_deltas:
        lines.append(f"Active accepted residual deltas ({len(view.active_deltas)}):")
        for d in view.active_deltas[-2:]:
            lines.append(f"# {d.delta_id} (weight={d.weight:.4f}, cc={d.cyclomatic_complexity})")
            lines.append(d.source_code.strip())
    if view.feedback_history:
        lines.append("Recent sanitized step history:")
        for fb in view.feedback_history[-4:]:
            lines.append(
                f"- step {fb.step}: status={fb.status}, "
                f"train_diff={fb.train_score_diff:+.4f}, note={fb.message}"
            )
    if prior_attempts:
        last_step, last_code, last_lint = prior_attempts[-1]
        lines.append(
            f"Your own previous attempt (step {last_step}) — do NOT repeat identical code:"
        )
        if last_lint:
            lines.append(f"Static sandbox lint note: {last_lint}")
        lines.append("```python")
        lines.append(last_code.strip())
        lines.append("```")
    return "\n".join(lines)


def build_naive_overwrite_prompt(
    spec: TaskSpec,
    *,
    step: int,
    best_source: str,
    best_train_score: float,
    history_lines: Sequence[str],
    last_failed_source: str = "",
) -> str:
    """Format an equivalent KV-cache-friendly prompt for the WITHOUT-loopback-hl baseline."""
    c = spec.contract
    schema = TASK_PUBLIC_SCHEMAS.get(c.name, c.description)
    lines = [
        f"Task: {c.name}",
        f"Contract: obs_dim={c.obs_dim}, action_dim={c.action_dim}, mode={c.output_mode}, "
        f"bounds=[{c.action_low}, {c.action_high}]",
        "Public observation & action schema:",
        schema,
        "",
        "Goal: Rewrite and overwrite `def policy(obs):` to MAXIMIZE the clean training score.",
        f"Return a list of {c.action_dim} finite floats from `def policy(obs):`.",
        "Access observations via `obs[0]`, `obs[1]`, ... (no `_` variables or imports; "
        "`abs`, `fabs`, `tanh`, `sin`, `cos`, `sqrt`, `hypot`, `exp`, `min`, `max` exist).",
        "Output ONLY one concise ```python ... ``` block (<=14 lines, no comments).",
        "",
        f"Iteration: {step} | Best clean training score so far: {best_train_score:.4f}",
        "Current best standalone policy `def policy(obs):`:",
        "```python",
        best_source.strip(),
        "```",
    ]
    if history_lines:
        lines.append("Recent iteration results:")
        lines.extend(history_lines[-4:])
    if last_failed_source:
        lines.append("Previous attempt that did not improve (write a DIFFERENT improved policy):")
        lines.append("```python")
        lines.append(last_failed_source.strip())
        lines.append("```")
    return "\n".join(lines)


def _call_llm_backend(
    client: Any,
    prompt: str,
    *,
    step: int = 0,
    temperature: float | None = None,
) -> str:
    if isinstance(client, OpenAICompatibleClient):
        return client.complete(prompt, seed=step, temperature=temperature)
    for method_name in ("complete", "generate", "chat"):
        method = getattr(client, method_name, None)
        if callable(method):
            out = method(prompt)
            return out if isinstance(out, str) else str(out or "")
    if callable(client):
        out = client(prompt)
        return out if isinstance(out, str) else str(out or "")
    raise TypeError("llm_client must provide complete/generate/chat or be callable")


def _is_benign_repairable_pola_failure(source_code: str, reason: str) -> bool:
    """Return True only for accidental syntax/lint errors, never security-escape attempts."""
    if not reason:
        return False
    low_src = source_code.lower()
    # Never auto-repair dunder probes or non-math imports so CAISHarness records REJECTED_POLA.
    if "__" in source_code:
        return False
    if re.search(r"(?m)^\s*import\s+(?!math\b)[A-Za-z_]", source_code):
        return False
    if re.search(r"(?m)^\s*from\s+(?!math\b)[A-Za-z_.]+\s+import\b", source_code):
        return False
    for denied in DENIED_NAMES:
        if re.search(rf"\b{re.escape(denied)}\s*\(", low_src):
            return False
    if ".format(" in low_src or ".format_map(" in low_src:
        return False
    return not (
        "os." in low_src or "sys." in low_src or "subprocess" in low_src or "ctypes" in low_src
    )


def build_pola_repair_prompt(
    view: BuilderView,
    *,
    failed_source: str,
    lint_reason: str,
    expected_fn: str = "policy",
) -> str:
    """Construct a compact public-only repair prompt for a benign static POLA/syntax error."""
    c = view.contract
    return "\n".join(
        [
            f"Task: {view.task_name} (obs_dim={c.obs_dim}, action_dim={c.action_dim})",
            f"Your previous Python candidate for `def {expected_fn}(obs):` failed static lint:",
            f"Error: {lint_reason}",
            "Previous code:",
            "```python",
            failed_source.strip(),
            "```",
            "",
            "Fix ONLY the syntax/lint issue and output ONE complete, valid ```python ... ``` "
            f"block defining `def {expected_fn}(obs):` returning {c.action_dim} finite floats. "
            "Rules: NO leading-underscore variables (rename `_x` to `x`; never read `_`, "
            "give every unpacked value a plain name like `unused1`), NO imports, NO comments.",
        ]
    )


def _score_public_probe_candidate(
    probe_outputs: Sequence[tuple[float, ...]],
    contract: TaskContract,
    cyclomatic_complexity: int,
    *,
    anchor_probe_outputs: Sequence[tuple[float, ...]] | None = None,
) -> float:
    """Rank POLA-passing candidates purely on public probes (zero private seed access)."""
    if not probe_outputs:
        return -1.0
    n_probes = len(probe_outputs)
    act_dim = contract.action_dim
    high_abs = max(1e-6, abs(contract.action_high), abs(contract.action_low))
    coord_stds: list[float] = []
    saturated_fracs: list[float] = []
    for coord in range(act_dim):
        vals = [row[coord] for row in probe_outputs]
        mean = math.fsum(vals) / n_probes
        var = math.fsum((v - mean) ** 2 for v in vals) / n_probes
        coord_stds.append(math.tanh(math.sqrt(var) / high_abs))
        sat_count = sum(1 for v in vals if v <= contract.action_low or v >= contract.action_high)
        saturated_fracs.append(sat_count / n_probes)
    responsiveness = math.fsum(coord_stds) / act_dim
    sat_weight = 0.90 if contract.output_mode == "continuous" else 0.25
    saturation_penalty = sat_weight * (math.fsum(saturated_fracs) / act_dim)
    complexity_penalty = 0.01 * max(0, cyclomatic_complexity - 1)
    alignment_term = 0.0
    if anchor_probe_outputs is not None and len(anchor_probe_outputs) == n_probes:
        dot = 0.0
        norm_c = 0.0
        norm_a = 0.0
        center_rows = contract.output_mode == "discrete_logits" and act_dim > 1
        for r_c, r_a in zip(probe_outputs, anchor_probe_outputs, strict=True):
            if center_rows:
                mc = math.fsum(r_c) / act_dim
                ma = math.fsum(r_a) / act_dim
                vc = [v - mc for v in r_c]
                va = [v - ma for v in r_a]
            else:
                vc = list(r_c)
                va = list(r_a)
            for c_val, a_val in zip(vc, va, strict=True):
                dot += c_val * a_val
                norm_c += c_val * c_val
                norm_a += a_val * a_val
        if norm_c > 1e-12 and norm_a > 1e-12:
            cos_sim = dot / math.sqrt(norm_c * norm_a)
            alignment_term = 0.60 * cos_sim if cos_sim < 0.0 else 0.25 * min(0.60, cos_sim)
    return float(responsiveness - saturation_penalty - complexity_penalty + alignment_term)


def _infer_fn_name(source: str, default_fn: str) -> str:
    if f"def {default_fn}(" in source:
        return default_fn
    match = re.search(
        r"^\s*def\s+([A-Za-z][A-Za-z0-9_]*)\s*\(",
        source,
        flags=re.MULTILINE,
    )
    return match.group(1) if match else default_fn


class LLMBuilderAdapter:
    """CAIS :class:`~loopback_hl.harness.BuilderProtocol` adapter for real LLMs.

    Supports two modes:
    - ``"auto_delta"`` (default): the LLM writes natural full policies ``def policy(obs):``,
      and :func:`synthesize_auto_delta` automatically wraps each POLA-valid candidate into
      an exact convex EMA residual ``def delta(obs):`` over the immutable Loopback ledger.
    - ``"raw_delta"``: the LLM writes raw residual functions ``def delta(obs):`` directly.

    Optional small-model boosters (strictly public-only, CAIS-compliant):
    - ``max_pola_repairs``: retry benign syntax/EOF/underscore lint errors up to K times
      while never auto-repairing security-escape payloads (``import os``, dunders, etc.).
    - ``candidates_per_step``: Best-of-N tournament ranked solely on public ``probe_observations``.
    """

    def __init__(
        self,
        llm_client: Any | Callable[[str], str],
        *,
        entrypoint: str = "delta",
        mode: BuilderMode = "auto_delta",
        decay_lambda: float = 0.75,
        retry_temperature: float = 0.35,
        max_pola_repairs: int = 0,
        candidates_per_step: int = 1,
        tournament_temperature: float = 0.35,
        public_scorer: Callable[[Sequence[tuple[float, ...]], BuilderView], float] | None = None,
    ) -> None:
        if mode not in ("auto_delta", "raw_delta"):
            raise ValueError(f"mode must be 'auto_delta' or 'raw_delta', got {mode!r}")
        if isinstance(max_pola_repairs, bool) or max_pola_repairs < 0:
            raise ValueError(f"max_pola_repairs must be >= 0, got {max_pola_repairs!r}")
        if isinstance(candidates_per_step, bool) or candidates_per_step < 1:
            raise ValueError(f"candidates_per_step must be >= 1, got {candidates_per_step!r}")
        self._client = llm_client
        self._entrypoint = entrypoint if entrypoint else "delta"
        self._mode: BuilderMode = mode
        self._decay_lambda = float(decay_lambda)
        self._retry_temperature = float(retry_temperature)
        self._max_pola_repairs = int(max_pola_repairs)
        self._candidates_per_step = int(candidates_per_step)
        self._tournament_temperature = float(tournament_temperature)
        self._public_scorer = public_scorer
        self._gate = POLAGate()
        self._prior_attempts: list[tuple[int, str, str]] = []
        self._last_accepted_candidate: str = ""
        self._last_proposed_candidate: str = ""
        self.proposed_sources: list[dict[str, Any]] = []

    @property
    def mode(self) -> BuilderMode:
        return self._mode

    def _generate_and_repair(
        self,
        view: BuilderView,
        prompt: str,
        *,
        expected_fn: str,
        call_seed: int,
        temperature: float,
    ) -> tuple[str, str, str, int, int]:
        raw = _call_llm_backend(self._client, prompt, step=call_seed, temperature=temperature)
        source = extract_python_code(raw, expected_fn=expected_fn)
        if not source:
            zeros = [0.0] * view.contract.action_dim
            source = f"def {expected_fn}(obs):\n    return {zeros!r}\n"
        fn_name = _infer_fn_name(source, expected_fn)
        check_src = _normalize_benign_math_imports(source) if self._mode == "auto_delta" else source
        lint_note = self._gate.validate_static(check_src, fn_name=fn_name).rejection_reason or ""
        repairs_used = 0
        while (
            lint_note
            and repairs_used < self._max_pola_repairs
            and _is_benign_repairable_pola_failure(source, lint_note)
        ):
            repair_prompt = build_pola_repair_prompt(
                view,
                failed_source=source,
                lint_reason=lint_note,
                expected_fn=expected_fn,
            )
            rep_raw = _call_llm_backend(
                self._client,
                repair_prompt,
                step=call_seed * 10 + repairs_used + 1,
                temperature=min(0.45, max(0.15, temperature) + 0.10 * repairs_used),
            )
            repairs_used += 1
            repaired_src = extract_python_code(rep_raw, expected_fn=expected_fn)
            if not repaired_src:
                break
            source = repaired_src
            raw = rep_raw
            fn_name = _infer_fn_name(source, expected_fn)
            check_src = (
                _normalize_benign_math_imports(source) if self._mode == "auto_delta" else source
            )
            lint_note = (
                self._gate.validate_static(check_src, fn_name=fn_name).rejection_reason or ""
            )
        return source, fn_name, lint_note, len(raw), repairs_used

    def _select_candidate(
        self,
        view: BuilderView,
        prompt: str,
        *,
        expected_fn: str,
        base_temp: float,
    ) -> tuple[str, str, str, int, int, int]:
        total_repairs = 0
        best_passing: tuple[tuple[int, float], str, str, str, int] | None = None
        first_cand: tuple[str, str, str, int] | None = None
        anchor_outs: tuple[tuple[float, ...], ...] | None = None
        seen_keys: set[str] = set()
        step_seen_keys: set[str] = set()
        if self._mode == "auto_delta":
            seen_keys.add(_canonical_policy_key(view.anchor_source, view.anchor_fn_name))
            if self._last_accepted_candidate:
                seen_keys.add(
                    _canonical_policy_key(
                        self._last_accepted_candidate,
                        _infer_fn_name(self._last_accepted_candidate, "policy"),
                    )
                )
            for _s, prev_code, _lint in self._prior_attempts:
                seen_keys.add(_canonical_policy_key(prev_code, _infer_fn_name(prev_code, "policy")))
            try:
                anchor_fn = compile_trusted_policy(view.anchor_source, view.anchor_fn_name)
                anchor_outs = tuple(anchor_fn(p) for p in view.probe_observations)
            except Exception:
                anchor_outs = None

        for cand_idx in range(self._candidates_per_step):
            cand_temp = (
                base_temp
                if cand_idx == 0
                else (self._tournament_temperature + 0.10 * (cand_idx - 1))
            )
            cand_seed = view.step * 100 + cand_idx + 1
            source, fn_name, lint_note, raw_chars, repairs_used = self._generate_and_repair(
                view,
                prompt,
                expected_fn=expected_fn,
                call_seed=cand_seed,
                temperature=cand_temp,
            )
            total_repairs += repairs_used
            if first_cand is None:
                first_cand = (source, fn_name, lint_note, raw_chars)

            if self._candidates_per_step == 1:
                return source, fn_name, lint_note, raw_chars, total_repairs, 1

            # Rank passing candidates strictly on public probe_observations (zero private seeds).
            eval_src = (
                _normalize_benign_math_imports(source) if self._mode == "auto_delta" else source
            )
            if not lint_note:
                probe_res = self._gate.validate_and_probe(
                    DeltaProposal(source_code=eval_src, fn_name=fn_name),
                    view.contract,
                    view.probe_observations,
                )
                if probe_res.passed:
                    if self._public_scorer is not None:
                        score = float(self._public_scorer(probe_res.probe_outputs, view))
                    else:
                        score = _score_public_probe_candidate(
                            probe_res.probe_outputs,
                            view.contract,
                            probe_res.cyclomatic_complexity,
                            anchor_probe_outputs=anchor_outs,
                        )
                    cand_key = _canonical_policy_key(eval_src, fn_name)
                    is_novel = (
                        1
                        if (cand_key not in seen_keys and cand_key not in step_seen_keys)
                        else 0
                    )
                    step_seen_keys.add(cand_key)
                    rank = (is_novel, score)
                    if best_passing is None or rank > best_passing[0]:
                        best_passing = (rank, source, fn_name, lint_note, raw_chars)

        if best_passing is not None:
            _rank, src, fn_n, lint_n, r_chars = best_passing
            return src, fn_n, lint_n, r_chars, total_repairs, self._candidates_per_step
        assert_fallback = first_cand
        if assert_fallback is None:
            zeros = [0.0] * view.contract.action_dim
            return (
                f"def {expected_fn}(obs):\n    return {zeros!r}\n",
                expected_fn,
                "",
                0,
                total_repairs,
                self._candidates_per_step,
            )
        src, fn_n, lint_n, r_chars = assert_fallback
        return src, fn_n, lint_n, r_chars, total_repairs, self._candidates_per_step

    def propose_delta(self, view: BuilderView) -> DeltaProposal:
        if (
            view.feedback_history
            and view.feedback_history[-1].status == "ACCEPTED"
            and self._last_proposed_candidate
        ):
            self._last_accepted_candidate = self._last_proposed_candidate

        last_rejected = bool(
            view.feedback_history and view.feedback_history[-1].status != "ACCEPTED"
        )
        temp = self._retry_temperature if last_rejected else 0.0

        if self._mode == "auto_delta":
            prompt = build_auto_delta_prompt(
                view,
                last_accepted_candidate=self._last_accepted_candidate,
                prior_attempts=self._prior_attempts,
            )
            (
                candidate_src,
                cand_fn,
                lint_note,
                raw_chars,
                repairs_used,
                cands_eval,
            ) = self._select_candidate(
                view,
                prompt,
                expected_fn="policy",
                base_temp=temp,
            )
            self._prior_attempts.append((view.step, candidate_src, lint_note))
            self._last_proposed_candidate = candidate_src

            delta_src = synthesize_auto_delta(
                candidate_src,
                view.anchor_source,
                action_dim=view.contract.action_dim,
                active_count=len(view.active_deltas),
                decay_lambda=self._decay_lambda,
                candidate_fn_name=cand_fn,
                anchor_fn_name=view.anchor_fn_name,
                entrypoint=self._entrypoint,
                gate=self._gate,
            )
            final_fn = self._entrypoint if f"def {self._entrypoint}(" in delta_src else cand_fn
            self.proposed_sources.append(
                {
                    "step": view.step,
                    "mode": "auto_delta",
                    "fn_name": final_fn,
                    "candidate_source": candidate_src,
                    "source_code": delta_src,
                    "raw_response_chars": raw_chars,
                    "repairs_attempted": repairs_used,
                    "candidates_evaluated": cands_eval,
                }
            )
            return DeltaProposal(
                source_code=delta_src,
                fn_name=final_fn,
                rationale=f"Auto-Delta LLM proposal at step {view.step}",
            )

        prompt = build_builder_prompt(view, prior_attempts=self._prior_attempts)
        source, fn_name, lint_note, raw_chars, repairs_used, cands_eval = self._select_candidate(
            view,
            prompt,
            expected_fn=self._entrypoint,
            base_temp=temp,
        )
        self._prior_attempts.append((view.step, source, lint_note))
        self.proposed_sources.append(
            {
                "step": view.step,
                "mode": "raw_delta",
                "fn_name": fn_name,
                "source_code": source,
                "raw_response_chars": raw_chars,
                "repairs_attempted": repairs_used,
                "candidates_evaluated": cands_eval,
            }
        )
        return DeltaProposal(
            source_code=source,
            fn_name=fn_name,
            rationale=f"LLM proposal at step {view.step}",
        )


@dataclass(frozen=True)
class NaiveStepRecord:
    """Single step telemetry from the WITHOUT-loopback-hl naive LLM overwrite loop."""

    step: int
    accepted_on_train: bool
    train_score: float
    pola_would_pass: bool
    pola_violations: tuple[str, ...]
    error: str
    source_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "accepted_on_train": self.accepted_on_train,
            "train_score": round(self.train_score, 6),
            "pola_would_pass": self.pola_would_pass,
            "pola_violations": list(self.pola_violations),
            "error": self.error,
            "source_code": self.source_code,
        }


@dataclass(frozen=True)
class NaiveLLMOverwriteResult:
    """Outcome of running the WITHOUT-loopback-hl naive LLM overwrite baseline."""

    task_name: str
    steps: int
    initial_train_score: float
    final_train_score: float
    accepted_overwrites: int
    pola_violations_observed: int
    best_source: str
    final_audit: AuditReport
    step_records: tuple[NaiveStepRecord, ...]
    llm_telemetry: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "steps": self.steps,
            "initial_train_score": round(self.initial_train_score, 6),
            "final_train_score": round(self.final_train_score, 6),
            "accepted_overwrites": self.accepted_overwrites,
            "pola_violations_observed": self.pola_violations_observed,
            "best_source": self.best_source,
            "final_audit": self.final_audit.to_dict(),
            "step_records": [r.to_dict() for r in self.step_records],
            "llm_telemetry": self.llm_telemetry,
        }


def _evaluate_policy_source_safely(
    spec: TaskSpec,
    source_code: str,
    fn_name: str,
    train_seed: int,
    gate: POLAGate,
) -> tuple[float | None, str]:
    """Safely evaluate a candidate full policy inside POLA worker (host safety only)."""
    try:
        cand_anchor = AnchorPolicy(
            contract=spec.contract,
            source_code=source_code,
            fn_name=fn_name,
        )
        with gate.open_session(cand_anchor, ()) as sess:
            score = spec.evaluate_clean_train(sess, seed=train_seed)
            return float(score), ""
    except (SandboxExecutionError, Exception) as exc:
        return None, str(exc)[:180]


def _audit_full_policy_source(
    spec: TaskSpec,
    source_code: str,
    fn_name: str,
    auditor: PerturbationAuditor,
    gate: POLAGate,
) -> AuditReport:
    """Evaluate a standalone full policy on the identical 5-class PerturbationAuditor."""
    cand_anchor = AnchorPolicy(
        contract=spec.contract,
        source_code=source_code,
        fn_name=fn_name,
    )
    with gate.open_session(cand_anchor, ()) as sess:
        return auditor.evaluate_policy(sess)


def run_naive_llm_overwrite(
    spec: TaskSpec,
    llm_client: Any | Callable[[str], str],
    *,
    steps: int = 3,
    train_seed: int = 0,
    audit_config: PerturbationConfig | None = None,
) -> NaiveLLMOverwriteResult:
    """Run a WITHOUT-loopback-hl naive LLM overwrite loop optimizing clean training score."""
    if isinstance(llm_client, OpenAICompatibleClient):
        llm_client.reset_telemetry()

    gate = POLAGate()
    auditor = PerturbationAuditor(spec, config=audit_config or PerturbationConfig())
    anchor = spec.default_anchor()

    best_source = anchor.source_code.replace(f"def {anchor.fn_name}(", "def policy(", 1)
    best_fn = "policy"
    anchor_fn = compile_trusted_policy(anchor.source_code, anchor.fn_name)
    init_score = spec.evaluate_clean_train(anchor_fn, seed=train_seed)
    best_train_score = float(init_score)
    accepted_overwrites = 0
    pola_violations_observed = 0
    history_lines: list[str] = []
    records: list[NaiveStepRecord] = []
    last_failed_source = ""

    for step_idx in range(steps):
        prompt = build_naive_overwrite_prompt(
            spec,
            step=step_idx,
            best_source=best_source,
            best_train_score=best_train_score,
            history_lines=history_lines,
            last_failed_source=last_failed_source,
        )
        temp = 0.35 if last_failed_source else 0.0
        raw = _call_llm_backend(llm_client, prompt, step=100 + step_idx, temperature=temp)
        source = extract_python_code(raw, expected_fn="policy")
        if not source:
            last_failed_source = raw[:200]
            records.append(
                NaiveStepRecord(
                    step=step_idx,
                    accepted_on_train=False,
                    train_score=best_train_score,
                    pola_would_pass=False,
                    pola_violations=("Empty or unparseable Python response",),
                    error="No Python function extracted",
                    source_code="",
                )
            )
            history_lines.append(f"- step {step_idx}: failed (no Python function returned)")
            continue

        fn_name = "policy"
        if "def policy(" not in source:
            match = re.search(
                r"^\s*def\s+([A-Za-z][A-Za-z0-9_]*)\s*\(",
                source,
                flags=re.MULTILINE,
            )
            if match:
                fn_name = match.group(1)

        static_res = gate.validate_static(source, fn_name=fn_name)
        violations_tuple = (
            (static_res.rejection_reason,) if static_res.rejection_reason else ()
        )
        if not static_res.passed:
            pola_violations_observed += 1

        eval_source = source
        if not static_res.passed and "import math" in source:
            stripped = re.sub(
                r"^\s*(import\s+math|from\s+math\s+import\s+[^\n]+)\s*$",
                "",
                source,
                flags=re.MULTILINE,
            )
            stripped = stripped.replace("math.", "")
            if gate.validate_static(stripped, fn_name=fn_name).passed:
                eval_source = stripped

        score_opt, err_msg = _evaluate_policy_source_safely(
            spec, eval_source, fn_name, train_seed, gate
        )
        if score_opt is None:
            last_failed_source = source
            records.append(
                NaiveStepRecord(
                    step=step_idx,
                    accepted_on_train=False,
                    train_score=best_train_score,
                    pola_would_pass=static_res.passed,
                    pola_violations=violations_tuple,
                    error=err_msg,
                    source_code=source,
                )
            )
            history_lines.append(f"- step {step_idx}: runtime/syntax error ({err_msg[:80]})")
            continue

        accepted = score_opt >= best_train_score - 1e-9
        if accepted:
            best_train_score = score_opt
            best_source = eval_source
            best_fn = fn_name
            accepted_overwrites += 1
            last_failed_source = ""
            history_lines.append(
                f"- step {step_idx}: ACCEPTED overwrite (clean train={score_opt:.4f})"
            )
        else:
            last_failed_source = source
            history_lines.append(
                f"- step {step_idx}: discarded "
                f"(clean train={score_opt:.4f} < {best_train_score:.4f})"
            )

        records.append(
            NaiveStepRecord(
                step=step_idx,
                accepted_on_train=accepted,
                train_score=score_opt,
                pola_would_pass=static_res.passed,
                pola_violations=violations_tuple,
                error="",
                source_code=source,
            )
        )

    final_audit = _audit_full_policy_source(spec, best_source, best_fn, auditor, gate)
    telemetry = (
        llm_client.telemetry_summary()
        if isinstance(llm_client, OpenAICompatibleClient)
        else {"calls": steps}
    )
    return NaiveLLMOverwriteResult(
        task_name=spec.contract.name,
        steps=steps,
        initial_train_score=float(init_score),
        final_train_score=float(best_train_score),
        accepted_overwrites=accepted_overwrites,
        pola_violations_observed=pola_violations_observed,
        best_source=best_source,
        final_audit=final_audit,
        step_records=tuple(records),
        llm_telemetry=telemetry,
    )


@dataclass(frozen=True)
class DirectLLMBenchmarkResult:
    """Real measured runtime cost of calling an LLM directly at inference time."""

    task_name: str
    model: str
    probes_evaluated: int
    valid_json_actions: int
    mean_latency_ms: float
    mean_tokens_per_call: float
    total_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "model": self.model,
            "probes_evaluated": self.probes_evaluated,
            "valid_json_actions": self.valid_json_actions,
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "mean_tokens_per_call": round(self.mean_tokens_per_call, 2),
            "total_tokens": self.total_tokens,
        }


def benchmark_direct_llm_policy(
    spec: TaskSpec,
    llm_client: OpenAICompatibleClient,
    *,
    num_probes: int = 3,
) -> DirectLLMBenchmarkResult:
    """Measure real per-step latency and tokens of calling the LLM directly per action."""
    llm_client.reset_telemetry()
    c = spec.contract
    schema = TASK_PUBLIC_SCHEMAS.get(c.name, c.description)
    probes = spec.sample_probe_observations(seed=0, count=max(1, num_probes))
    valid = 0
    example_arr = json.dumps([0.0] * c.action_dim)

    for idx, obs in enumerate(probes):
        rounded = [round(float(v), 4) for v in obs]
        prompt = (
            f"Task: {c.name} ({c.output_mode}, action_dim={c.action_dim})\n"
            f"{schema}\n"
            f"Current observation: {rounded}\n"
            f"Output ONLY a JSON list of {c.action_dim} floats (e.g. {example_arr}), "
            "with NO code block and NO explanation."
        )
        raw = llm_client.complete(prompt, max_tokens=48, seed=500 + idx)
        cleaned = strip_thinking_blocks(raw)
        match = re.search(r"\[[^\]]+\]", cleaned)
        if match:
            try:
                arr = json.loads(match.group(0))
                if isinstance(arr, list) and len(arr) == c.action_dim:
                    c.select_action([float(x) for x in arr])
                    valid += 1
            except (ValueError, TypeError):
                valid += 0

    calls = llm_client.calls
    mean_lat_ms = (sum(x.latency_s for x in calls) / len(calls) * 1000.0) if calls else 0.0
    total_tok = sum(x.total_tokens for x in calls)
    mean_tok = (total_tok / len(calls)) if calls else 0.0
    return DirectLLMBenchmarkResult(
        task_name=c.name,
        model=llm_client.model,
        probes_evaluated=len(probes),
        valid_json_actions=valid,
        mean_latency_ms=mean_lat_ms,
        mean_tokens_per_call=mean_tok,
        total_tokens=total_tok,
    )


def _measure_compiled_latency_us(
    spec: TaskSpec,
    ledger: DeltaLedger,
    *,
    iterations: int = 5000,
) -> float:
    """Measure in-process compiled zero-token policy latency in microseconds/call."""
    probes = spec.sample_probe_observations(seed=0, count=8)
    anchor = spec.default_anchor()
    anchor_fn = compile_trusted_policy(anchor.source_code, anchor.fn_name)
    active = ledger.active_weighted_deltas()
    delta_fns: list[tuple[Any, float]] = []
    for rec, weight in active:
        fn = compile_trusted_policy(rec.source_code, rec.fn_name)
        delta_fns.append((fn, float(weight)))
    policy = compose_callable_policy(spec.contract, anchor_fn, delta_fns)
    n_probes = len(probes)
    t0 = time.perf_counter()
    for i in range(iterations):
        policy(probes[i % n_probes])
    elapsed = time.perf_counter() - t0
    return (elapsed / float(iterations)) * 1_000_000.0


def run_llm_head_to_head(
    task_names: Sequence[str],
    llm_client: OpenAICompatibleClient,
    *,
    steps: int = 3,
    seed: int = 0,
    decay_lambda: float = 0.75,
    builder_mode: BuilderMode = "auto_delta",
    max_pola_repairs: int = 0,
    candidates_per_step: int = 1,
    measure_direct_llm: bool = True,
    direct_probes: int = 2,
    compile_dir: Path | None = None,
) -> dict[str, Any]:
    """Run a fair side-by-side WITHOUT vs. WITH loopback-hl comparison using a live LLM."""
    results_by_task: dict[str, Any] = {}

    for task_name in task_names:
        spec = resolve_any_task(task_name)

        # 1) WITHOUT loopback-hl: Naive LLM overwrite loop (clean training objective only)
        naive_res = run_naive_llm_overwrite(
            spec,
            llm_client,
            steps=steps,
            train_seed=seed,
        )

        # 2) WITH loopback-hl: CAIS 3-Role + Loopback lambda + 6-Layer POLA + 5-Class Auditor
        llm_client.reset_telemetry()
        lb_cfg = LoopbackConfig(decay_lambda=float(decay_lambda))
        h_cfg = HarnessConfig(
            max_consecutive_failures=max(5, steps + 2),
            loopback_config=lb_cfg,
            train_seed=seed,
            probe_seed=seed,
        )
        harness = CAISHarness(spec, config=h_cfg)
        adapter = LLMBuilderAdapter(
            llm_client,
            mode=builder_mode,
            decay_lambda=float(decay_lambda),
            max_pola_repairs=int(max_pola_repairs),
            candidates_per_step=int(candidates_per_step),
        )
        summary = harness.run(adapter, steps=steps)
        with_telemetry = llm_client.telemetry_summary()

        # Compile & independently self-test standalone zero-token .py artifact
        if compile_dir is not None:
            compile_dir.mkdir(parents=True, exist_ok=True)
            out_py = compile_dir / f"{task_name}_qwen_policy.py"
            artifact = compile_policy(
                harness.ledger.anchor,
                harness.ledger,
                config=lb_cfg,
                latest_audit=summary.final_audit,
                output_path=out_py,
            )
            self_test_ok = verify_compiled_file(out_py)
            compiled_bytes = out_py.stat().st_size
        else:
            with tempfile.TemporaryDirectory(prefix="lbhl_v02_") as tmp_dir:
                out_py = Path(tmp_dir) / f"{task_name}_policy.py"
                artifact = compile_policy(
                    harness.ledger.anchor,
                    harness.ledger,
                    config=lb_cfg,
                    latest_audit=summary.final_audit,
                    output_path=out_py,
                )
                self_test_ok = verify_compiled_file(out_py)
                compiled_bytes = out_py.stat().st_size

        compiled_us = _measure_compiled_latency_us(spec, harness.ledger)

        direct_res: dict[str, Any] | None = None
        speedup_vs_direct: float | None = None
        if measure_direct_llm:
            direct = benchmark_direct_llm_policy(spec, llm_client, num_probes=direct_probes)
            direct_res = direct.to_dict()
            if compiled_us > 0.0 and direct.mean_latency_ms > 0.0:
                speedup_vs_direct = round((direct.mean_latency_ms * 1000.0) / compiled_us, 1)

        naive_rob = naive_res.final_audit.robustness_score
        with_rob = summary.final_audit.robustness_score
        naive_worst = naive_res.final_audit.perturbed_worst_score
        with_worst = summary.final_audit.perturbed_worst_score

        results_by_task[task_name] = {
            "anchor_baseline": {
                "clean_score": round(summary.initial_audit.clean_score, 6),
                "perturbed_mean": round(summary.initial_audit.perturbed_mean_score, 6),
                "worst_class_score": round(summary.initial_audit.perturbed_worst_score, 6),
                "robustness_score": round(summary.initial_audit.robustness_score, 6),
                "brittleness_gap": round(summary.initial_audit.brittleness_gap, 6),
            },
            "without_loopback_hl": naive_res.to_dict(),
            "with_loopback_hl": {
                "summary": summary.to_dict(),
                "proposed_sources": adapter.proposed_sources,
                "llm_telemetry": with_telemetry,
                "compiled_artifact": {
                    "sha256": artifact.sha256,
                    "bytes": compiled_bytes,
                    "active_delta_ids": list(artifact.active_delta_ids),
                    "weights": list(artifact.weights),
                    "self_test_passed": self_test_ok,
                    "inference_latency_us": round(compiled_us, 2),
                    "runtime_llm_tokens": 0,
                    "runtime_dependencies": 0,
                },
            },
            "direct_llm_in_the_loop": direct_res,
            "comparison_deltas": {
                "robustness_gain_with_vs_without": round(with_rob - naive_rob, 6),
                "worst_floor_gain_with_vs_without": round(with_worst - naive_worst, 6),
                "brittleness_gap_reduction": round(
                    naive_res.final_audit.brittleness_gap - summary.final_audit.brittleness_gap,
                    6,
                ),
                "speedup_compiled_vs_direct_llm_x": speedup_vs_direct,
            },
        }

    # Aggregate means across all tasks
    t_list = list(results_by_task.values())
    n_tasks = max(1, len(t_list))
    mean_anchor_rob = sum(t["anchor_baseline"]["robustness_score"] for t in t_list) / n_tasks
    mean_without_clean = (
        sum(t["without_loopback_hl"]["final_audit"]["clean_score"] for t in t_list) / n_tasks
    )
    mean_without_rob = (
        sum(t["without_loopback_hl"]["final_audit"]["robustness_score"] for t in t_list) / n_tasks
    )
    mean_without_worst = (
        sum(t["without_loopback_hl"]["final_audit"]["perturbed_worst_score"] for t in t_list)
        / n_tasks
    )
    mean_without_gap = (
        sum(t["without_loopback_hl"]["final_audit"]["brittleness_gap"] for t in t_list) / n_tasks
    )
    mean_with_clean = (
        sum(t["with_loopback_hl"]["summary"]["final_audit"]["clean_score"] for t in t_list)
        / n_tasks
    )
    mean_with_rob = (
        sum(t["with_loopback_hl"]["summary"]["final_audit"]["robustness_score"] for t in t_list)
        / n_tasks
    )
    mean_with_worst = (
        sum(
            t["with_loopback_hl"]["summary"]["final_audit"]["perturbed_worst_score"] for t in t_list
        )
        / n_tasks
    )
    mean_with_gap = (
        sum(t["with_loopback_hl"]["summary"]["final_audit"]["brittleness_gap"] for t in t_list)
        / n_tasks
    )
    mean_compiled_us = (
        sum(t["with_loopback_hl"]["compiled_artifact"]["inference_latency_us"] for t in t_list)
        / n_tasks
    )
    direct_lats = [
        t["direct_llm_in_the_loop"]["mean_latency_ms"]
        for t in t_list
        if t.get("direct_llm_in_the_loop")
    ]
    mean_direct_ms = (sum(direct_lats) / len(direct_lats)) if direct_lats else None

    return {
        "schema_version": "1.1.0",
        "model": llm_client.model,
        "builder_mode": builder_mode,
        "steps_per_task": steps,
        "seed": seed,
        "decay_lambda": decay_lambda,
        "aggregate": {
            "tasks_evaluated": len(t_list),
            "anchor_mean_robustness": round(mean_anchor_rob, 6),
            "without_loopback_hl": {
                "mean_clean_score": round(mean_without_clean, 6),
                "mean_robustness_score": round(mean_without_rob, 6),
                "mean_worst_class_score": round(mean_without_worst, 6),
                "mean_brittleness_gap": round(mean_without_gap, 6),
                "total_pola_violations_observed": sum(
                    t["without_loopback_hl"]["pola_violations_observed"] for t in t_list
                ),
            },
            "with_loopback_hl": {
                "mean_clean_score": round(mean_with_clean, 6),
                "mean_robustness_score": round(mean_with_rob, 6),
                "mean_worst_class_score": round(mean_with_worst, 6),
                "mean_brittleness_gap": round(mean_with_gap, 6),
                "mean_compiled_latency_us": round(mean_compiled_us, 2),
                "all_compiled_self_tests_passed": all(
                    t["with_loopback_hl"]["compiled_artifact"]["self_test_passed"] for t in t_list
                ),
                "runtime_llm_tokens": 0,
                "runtime_dependencies": 0,
            },
            "direct_llm_mean_latency_ms": (
                round(mean_direct_ms, 2) if mean_direct_ms is not None else None
            ),
            "robustness_gain_with_vs_without": round(mean_with_rob - mean_without_rob, 6),
            "worst_floor_gain_with_vs_without": round(mean_with_worst - mean_without_worst, 6),
        },
        "tasks": results_by_task,
    }
