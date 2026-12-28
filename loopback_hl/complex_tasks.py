"""Complex custom control benchmarks demonstrating loopback-hl on harder domains (v1.1.0).

Provides :func:`make_sensor_fusion_lander_task` — a 10-dimensional nonlinear 2D rocket
precision landing environment combining:
- Gravity + coupled horizontal/vertical/angular dynamics (tilt theta, angular rate omega),
- Sinusoidal cross-wind gusts and mid-descent engine thrust degradation (regime shift),
- Quantized radar-altitude edge sensor at 161.5 (flipping 161.0 <-> 162.0 under 0.5-LSB
  rounding jitter),
- 25% sticky gimbal/throttle valves, noisy IMU readings, shifted seeds, and 1.55x OOD
  entry angles/positions.

Built with 100% pure Python 3.10+ standard library and compatible with
:class:`~loopback_hl.harness.CAISHarness`, :class:`~loopback_hl.audit.PerturbationAuditor`,
and :func:`~loopback_hl.compiler.compile_policy`.
"""

from __future__ import annotations

import math
import random
from typing import Final

from loopback_hl.core import ContractViolationError, TaskContract
from loopback_hl.tasks import CandidateMode, CandidateProposal, RawPolicyFn, TaskSpec

__all__ = [
    "COMPLEX_TASK_NAMES",
    "SENSOR_FUSION_LANDER_SCHEMA",
    "get_complex_task",
    "make_sensor_fusion_lander_task",
]

COMPLEX_TASK_NAMES: Final[tuple[str, ...]] = ("sensor_fusion_lander",)

SENSOR_FUSION_LANDER_SCHEMA: Final[str] = (
    "obs = (x, y_alt, vx, vy, theta, omega, wind_est, radar_px, thrust_health, t_norm)\n"
    "- obs[0] x: horizontal offset from landing pad at x=0.0 (keep x -> 0)\n"
    "- obs[1] y_alt: altitude above pad (starts ~1.0, land softly at y_alt -> 0)\n"
    "- obs[2] vx: horizontal velocity (damp vx -> 0)\n"
    "- obs[3] vy: vertical velocity (negative = descending; keep touchdown |vy| tiny)\n"
    "- obs[4] theta: rocket tilt angle in radians (keep upright theta -> 0)\n"
    "- obs[5] omega: angular velocity (damp omega -> 0)\n"
    "- obs[6] wind_est: estimated lateral wind force\n"
    "- obs[7] radar_px: quantized radar sensor near 161.5 (may flip 161.0 <-> 162.0)\n"
    "- obs[8] thrust_health: main engine efficiency in [0.72, 1.0] (drops mid-descent)\n"
    "- obs[9] t_norm: normalized descent progress in [0.0, 1.0]\n"
    "Output: 2 continuous controls [main_throttle, torque_gimbal] clipped to [-1.0, 1.0].\n"
    "Physics: eff_thrust = 0.5*(main_throttle+1.0)*0.135*thrust_health (hover is ~-0.18 at "
    "health=1.0; target glidepath is des_y=max(0.0, 0.95*(1.0-t_norm))); positive torque "
    "increases omega/theta, and positive theta accelerates x positively "
    "(so x>0 needs negative theta)."
)

_LANDER_CONTRACT: Final[TaskContract] = TaskContract(
    name="sensor_fusion_lander",
    obs_dim=10,
    action_dim=2,
    output_mode="continuous",
    action_low=-1.0,
    action_high=1.0,
    descriptor_dim=8,
    description=(
        "Complex 10-D nonlinear 2D precision rocket lander with wind shear, mid-descent "
        "engine degradation, 25% sticky thrusters, and a quantized radar rounding cliff."
    ),
)

_LANDER_ANCHOR: Final[str] = (
    "def anchor_h0(obs):\n"
    "    throttle = 0.35 - 0.60 * obs[3] - 0.10 * obs[1]\n"
    "    torque = -0.35 * obs[4] - 0.25 * obs[5]\n"
    "    return [throttle, torque]\n"
)


def _lander_rngs(seed: int) -> tuple[random.Random, random.Random, random.Random, random.Random]:
    return (
        random.Random((seed + 1) * 1009 + 17),
        random.Random((seed + 1) * 2027 + 31),
        random.Random((seed + 1) * 3037 + 47),
        random.Random((seed + 1) * 4049 + 61),
    )


def _sample_lander_probes(seed: int, count: int) -> tuple[tuple[float, ...], ...]:
    rng = random.Random(seed + 771)
    px_choices = (161.0, 161.5, 162.0)
    probes: list[tuple[float, ...]] = []
    denom = float(max(1, count))
    for idx in range(count):
        probes.append(
            (
                rng.uniform(-0.8, 0.8),
                rng.uniform(0.05, 1.1),
                rng.uniform(-0.25, 0.25),
                rng.uniform(-0.35, 0.1),
                rng.uniform(-0.35, 0.35),
                rng.uniform(-0.25, 0.25),
                rng.uniform(-0.04, 0.04),
                px_choices[idx % 3],
                rng.uniform(0.72, 1.0),
                idx / denom,
            )
        )
    return tuple(probes)


def _eval_lander_batch(
    policy_fn: RawPolicyFn,
    seeds: tuple[int, ...],
    rounding_jitter: bool,
    obs_noise_std: float,
    sticky_action_prob: float,
    ood_scale: float,
) -> float:
    horizon = 40
    gravity = 0.055
    scores: list[float] = []

    for seed in seeds:
        init_rng, noise_rng, sticky_rng, jitter_rng = _lander_rngs(seed)
        sgn = 1.0 if init_rng.random() >= 0.5 else -1.0
        x_pos = ood_scale * sgn * init_rng.uniform(0.32, 0.58)
        y_alt = max(0.35, min(1.8, 0.95 + (ood_scale - 1.0) * 0.35 + init_rng.uniform(-0.08, 0.08)))
        vx = ood_scale * init_rng.uniform(-0.09, 0.09)
        vy = -0.06 - init_rng.uniform(0.0, 0.06)
        theta = ood_scale * init_rng.uniform(-0.18, 0.18)
        omega = ood_scale * init_rng.uniform(-0.08, 0.08)
        wind_amp = init_rng.uniform(-0.028, 0.028)
        wind_phase = init_rng.uniform(0.0, 2.0 * math.pi)
        health_post = init_rng.uniform(0.72, 0.84)

        prev_thr = 0.0
        prev_trq = 0.0
        step_rewards = 0.0
        crash_pen = 0.0

        for step_idx in range(horizon):
            t_norm = step_idx / float(horizon)
            wind = wind_amp * math.sin(0.22 * step_idx + wind_phase)
            health = 1.0 if step_idx < 18 else health_post

            raw_px = 161.5 + (noise_rng.gauss(0.0, obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            if rounding_jitter:
                px = float(
                    math.ceil(raw_px - 0.5)
                    if jitter_rng.random() < 0.85
                    else math.floor(raw_px + 0.5)
                )
            else:
                px = float(math.floor(raw_px + 0.5))

            nx = x_pos + (noise_rng.gauss(0.0, obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            ny = y_alt + (noise_rng.gauss(0.0, obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            nvx = vx + (noise_rng.gauss(0.0, 0.5 * obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            nvy = vy + (noise_rng.gauss(0.0, 0.5 * obs_noise_std) if obs_noise_std > 0.0 else 0.0)
            nth = theta + (
                noise_rng.gauss(0.0, 0.5 * obs_noise_std) if obs_noise_std > 0.0 else 0.0
            )
            nom = omega + (
                noise_rng.gauss(0.0, 0.5 * obs_noise_std) if obs_noise_std > 0.0 else 0.0
            )
            nwind = wind + (
                noise_rng.gauss(0.0, 0.25 * obs_noise_std) if obs_noise_std > 0.0 else 0.0
            )
            if rounding_jitter:
                nx = round(nx * 32.0) / 32.0
                ny = round(ny * 32.0) / 32.0
                nth = round(nth * 32.0) / 32.0

            obs = (nx, ny, nvx, nvy, nth, nom, nwind, px, health, t_norm)
            selected = _LANDER_CONTRACT.select_action(policy_fn(obs))
            if not isinstance(selected, tuple) or len(selected) != 2:
                raise ContractViolationError("Expected 2D continuous lander control tuple")
            cmd_thr, cmd_trq = selected[0], selected[1]

            if (
                step_idx > 0
                and sticky_action_prob > 0.0
                and sticky_rng.random() < sticky_action_prob
            ):
                thr, trq = prev_thr, prev_trq
            else:
                thr, trq = cmd_thr, cmd_trq
            prev_thr, prev_trq = thr, trq

            eff_thrust = max(0.0, 0.5 * (thr + 1.0)) * 0.135 * health
            ax = eff_thrust * math.sin(theta) + wind
            ay = eff_thrust * math.cos(theta) - gravity
            vx = 0.94 * vx + ax
            vy = 0.94 * vy + ay
            x_pos = max(-2.5, min(2.5, x_pos + 0.65 * vx))
            y_alt = max(0.0, min(2.5, y_alt + 0.65 * vy))
            omega = 0.86 * omega + 0.14 * trq - 0.04 * wind
            theta = max(-1.2, min(1.2, theta + 0.55 * omega))

            if abs(theta) > 0.85 or abs(x_pos) > 1.5:
                crash_pen += 0.04
            target_y = max(0.0, 0.95 * (1.0 - t_norm))
            err = (
                2.2 * x_pos * x_pos
                + 1.6 * (y_alt - target_y) * (y_alt - target_y)
                + 1.4 * vx * vx
                + 1.4 * vy * vy
                + 2.4 * theta * theta
                + 0.7 * omega * omega
                + 0.04 * (thr * thr + trq * trq)
            )
            step_rewards += math.exp(-err)

        touchdown = math.exp(
            -(3.0 * x_pos * x_pos + 2.5 * y_alt * y_alt + 2.5 * vy * vy + 3.0 * theta * theta)
        )
        ep_score = max(0.0, 0.65 * (step_rewards / float(horizon)) + 0.35 * touchdown - crash_pen)
        scores.append(ep_score)

    return float(math.fsum(scores) / len(scores))


def _lander_proposals(mode: CandidateMode) -> tuple[CandidateProposal, ...]:
    _ = mode
    return (
        CandidateProposal(
            source_code=(
                "def delta(obs):\n"
                "    x, y, vx, vy, th, om, w, px, h, t = obs\n"
                "    des_y = max(0.0, 0.95 * (1.0 - t))\n"
                "    des_th = max(-0.45, min(0.45, -0.55 * x - 1.15 * vx - 2.0 * w))\n"
                "    thr = (0.45 - 1.4 * (y - des_y) - 2.1 * vy) / max(0.65, h)\n"
                "    trq = 2.2 * (des_th - th) - 1.4 * om\n"
                "    return [thr - (0.35 - 0.60 * vy - 0.10 * y), trq - (-0.35 * th - 0.25 * om)]\n"
            ),
            fn_name="delta",
            rationale="Cascaded attitude + altitude PD lander compensator with wind feedforward",
        ),
    )


def _lander_train_seeds(seed: int) -> tuple[int, ...]:
    base = seed * 1000
    return (base, base + 1, base + 2, base + 3)


def make_sensor_fusion_lander_task() -> TaskSpec:
    """Construct the complex 10-D ``sensor_fusion_lander`` benchmark :class:`TaskSpec`."""
    return TaskSpec(
        contract=_LANDER_CONTRACT,
        _anchor_source=_LANDER_ANCHOR,
        _probe_sampler=_sample_lander_probes,
        _episode_evaluator=_eval_lander_batch,
        _proposal_factory=_lander_proposals,
        _train_seeds_fn=_lander_train_seeds,
    )


def get_complex_task(name: str) -> TaskSpec:
    """Return a complex benchmark task by name (supports ``sensor_fusion_lander``)."""
    if name == "sensor_fusion_lander":
        return make_sensor_fusion_lander_task()
    raise KeyError(f"Unknown complex task: {name!r}")
