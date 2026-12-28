"""Example: Wrap a Gymnasium-style environment in 5 lines and compile to Py / C99 / JS.

Run directly with zero third-party dependencies:
    python3 examples/with_custom_gym_env.py
"""

from __future__ import annotations

import math
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure running directly as `python3 examples/with_custom_gym_env.py` finds loopback_hl
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from loopback_hl import (  # noqa: E402
    CAISHarness,
    CandidateProposal,
    HarnessConfig,
    SequenceBuilder,
    compile_policy,
    verify_compiled_file,
    wrap_step_env,
)


class MiniCartBalanceEnv:
    """Minimal pure-stdlib Gymnasium-compatible 5-tuple cart balancing environment."""

    def __init__(self, seed: int = 0, ood_scale: float = 1.0) -> None:
        self._rng = random.Random(seed)
        self._ood_scale = ood_scale
        self._pos = 0.0
        self._vel = 0.0
        self._steps = 0
        self._sensor_px = 162.0

    def reset(self, *, seed: int | None = None) -> tuple[list[float], dict[str, Any]]:
        if seed is not None:
            self._rng = random.Random(seed)
        self._pos = self._ood_scale * self._rng.uniform(-0.35, 0.35)
        self._vel = self._ood_scale * self._rng.uniform(-0.12, 0.12)
        self._steps = 0
        # Half-integer edge sensor: rounds to 162.0 when clean, flips 161 <-> 162 under jitter.
        self._sensor_px = 162.0
        return [self._pos, self._vel, self._sensor_px], {}

    def step(
        self, action: list[float]
    ) -> tuple[list[float], float, bool, bool, dict[str, Any]]:
        force = max(-1.0, min(1.0, float(action[0])))
        self._vel = 0.94 * self._vel + 0.18 * force + 0.02 * math.sin(0.25 * self._steps)
        self._pos += self._vel
        self._steps += 1
        err = abs(self._pos)
        reward = max(0.0, 1.0 - 0.65 * err - 0.15 * abs(self._vel))
        terminated = err > 1.8
        truncated = self._steps >= 40
        return [self._pos, self._vel, self._sensor_px], reward, terminated, truncated, {}


def main() -> int:
    anchor_src = "def anchor_h0(obs):\n    return [-0.35 * obs[0] - 0.20 * obs[1]]\n"
    proposals = (
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    if obs[2] >= 162.0:\n"
                "        return [-1.8 * obs[0] - 1.2 * obs[1]]\n"
                "    return [2.5]\n"
            ),
            fn_name="delta",
            rationale="Brittle pixel-cliff threshold shortcut (should be rejected by auditor)",
        ),
        CandidateProposal(
            source_code="def delta(obs):\n    return [-1.45 * obs[0] - 1.55 * obs[1]]\n",
            fn_name="delta",
            rationale="Smooth PD residual damping independent of quantized sensor_px",
        ),
        CandidateProposal(
            source_code="def delta(obs):\n    return [-0.70 * obs[0] - 0.95 * obs[1]]\n",
            fn_name="delta",
            rationale="Gentle secondary damping refinement",
        ),
    )

    # 5-line adapter wrapping any Gymnasium / classic Gym reset()/step() environment.
    task = wrap_step_env(
        MiniCartBalanceEnv,
        name="mini_cart_balance",
        obs_dim=3,
        action_dim=1,
        max_steps=40,
        reward_min=0.0,
        reward_max=40.0,
        quantized_indices=(2,),
        anchor_source=anchor_src,
        proposals=proposals,
    )

    harness = CAISHarness(task, config=HarnessConfig(max_consecutive_failures=5))
    summary = harness.run(SequenceBuilder(proposals), steps=len(proposals))
    print(
        f"Custom Env [{summary.task_name}]: accepted={summary.accepted_count}, "
        f"rejected={summary.rejected_count}, "
        f"robustness {summary.initial_audit.robustness_score:.4f} -> "
        f"{summary.final_audit.robustness_score:.4f}"
    )

    with tempfile.TemporaryDirectory(prefix="lbhl_custom_env_") as td:
        out_dir = Path(td)
        for target, filename in (
            ("python", "cart_policy.py"),
            ("c99", "cart_policy.h"),
            ("js", "cart_policy.mjs"),
        ):
            dest = out_dir / filename
            artifact = compile_policy(
                harness.ledger.anchor,
                harness.ledger,
                latest_audit=summary.final_audit,
                target=target,
                dynamic_routing=True,
                output_path=dest,
            )
            ok = verify_compiled_file(dest)
            print(
                f"  Target={target:<6} file={filename:<16} "
                f"bytes={dest.stat().st_size:<6} sha256={artifact.sha256[:12]} self_test={ok}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
