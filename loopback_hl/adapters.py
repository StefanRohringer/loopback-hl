"""5-line custom task and duck-typed Gymnasium / OpenAI Gym environment adapters.

Zero third-party dependencies: supports both Farama Gymnasium (``reset(seed=...) ->
(obs, info)``, ``step(action) -> (obs, reward, terminated, truncated, info)``) and
classic OpenAI Gym (``reset() -> obs``, ``step(action) -> (obs, reward, done, info)``)
purely by duck typing, automatically wrapping any user simulation with all 5
perturbation classes used by :class:`~loopback_hl.audit.PerturbationAuditor`.
"""

from __future__ import annotations

import inspect
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from loopback_hl.core import OutputMode, TaskContract
from loopback_hl.tasks import (
    CandidateMode,
    CandidateProposal,
    RawPolicyFn,
    TaskSpec,
    compile_trusted_policy,
)

__all__ = [
    "PerturbationParams",
    "StepEnvProtocol",
    "make_custom_task",
    "wrap_step_env",
]


@dataclass(frozen=True)
class PerturbationParams:
    """Perturbation knobs supplied to custom episode evaluators."""

    rounding_jitter: bool = False
    obs_noise_std: float = 0.0
    sticky_action_prob: float = 0.0
    ood_scale: float = 1.0


@runtime_checkable
class StepEnvProtocol(Protocol):
    """Minimal duck-typed interface for Gymnasium / classic Gym environments."""

    def reset(self, *, seed: int | None = None) -> Any: ...

    def step(self, action: Any) -> Any: ...


def _default_anchor_source(action_dim: int) -> str:
    zeros = ", ".join("0.0" for _ in range(action_dim))
    return f"def anchor_h0(obs):\n    return [{zeros}]\n"


def _make_seed_rngs(seed: int) -> tuple[random.Random, random.Random, random.Random]:
    base = int(seed)
    return (
        random.Random((base + 1) * 1013 + 7),
        random.Random((base + 1) * 2029 + 19),
        random.Random((base + 1) * 3041 + 31),
    )


def _extract_reset_obs(reset_result: Any, obs_dim: int) -> list[float]:
    raw_obs = reset_result
    if (
        isinstance(reset_result, tuple)
        and len(reset_result) == 2
        and isinstance(reset_result[1], dict)
    ):
        raw_obs = reset_result[0]
    try:
        seq = list(raw_obs)
    except TypeError as exc:
        raise ValueError(f"Environment reset() returned non-sequence obs: {raw_obs!r}") from exc
    if len(seq) != obs_dim:
        raise ValueError(f"Expected obs_dim={obs_dim} from reset(), got {len(seq)}")
    vals: list[float] = []
    for item in seq:
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite observation from reset(): {fval!r}")
        vals.append(0.0 if fval == 0.0 else fval)
    return vals


def _unpack_step_result(step_result: Any, obs_dim: int) -> tuple[list[float], float, bool]:
    if not isinstance(step_result, tuple):
        raise ValueError(f"Environment step() must return a 4- or 5-tuple, got {type(step_result)}")
    if len(step_result) == 5:
        raw_obs, reward, terminated, truncated, _info = step_result
        done = bool(terminated) or bool(truncated)
    elif len(step_result) == 4:
        raw_obs, reward, done_raw, _info = step_result
        done = bool(done_raw)
    else:
        raise ValueError(f"Expected 4-tuple or 5-tuple from step(), got len={len(step_result)}")

    try:
        seq = list(raw_obs)
    except TypeError as exc:
        raise ValueError(f"Environment step() returned non-sequence obs: {raw_obs!r}") from exc
    if len(seq) != obs_dim:
        raise ValueError(f"Expected obs_dim={obs_dim} from step(), got {len(seq)}")
    obs_vals: list[float] = []
    for item in seq:
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite observation from step(): {fval!r}")
        obs_vals.append(0.0 if fval == 0.0 else fval)
    rew_val = float(reward)
    if not math.isfinite(rew_val):
        raise ValueError(f"Non-finite reward from step(): {rew_val!r}")
    return obs_vals, rew_val, done


def _call_env_factory(
    env_factory: Callable[..., Any],
    seed: int,
    ood_scale: float,
) -> tuple[Any, bool]:
    """Instantiate env via (seed, ood_scale) when accepted, otherwise ()."""
    accepts_two = False
    try:
        sig = inspect.signature(env_factory)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        accepts_two = has_varargs or len(positional) >= 2
    except (TypeError, ValueError):
        accepts_two = False

    if accepts_two:
        return env_factory(seed, ood_scale), True
    return env_factory(), False


def _reset_env(env: Any, seed: int) -> Any:
    try:
        return env.reset(seed=seed)
    except TypeError:
        return env.reset()


def _perturb_obs(
    obs: list[float],
    *,
    rounding_jitter: bool,
    obs_noise_std: float,
    quantized_set: frozenset[int],
    jitter_rng: random.Random,
    noise_rng: random.Random,
) -> tuple[float, ...]:
    out: list[float] = []
    for idx, val in enumerate(obs):
        cur = val
        if rounding_jitter:
            if quantized_set:
                if idx in quantized_set:
                    if jitter_rng.random() < 0.5:
                        cur = float(math.floor(cur + 0.5))
                    else:
                        cur = float(math.ceil(cur - 0.5))
            else:
                cur += 0.005 if jitter_rng.random() < 0.5 else -0.005
        if obs_noise_std > 0.0:
            cur += noise_rng.gauss(0.0, obs_noise_std)
        out.append(0.0 if cur == 0.0 else cur)
    return tuple(out)


def _normalize_reward_score(total_reward: float, reward_min: float, reward_max: float) -> float:
    span = reward_max - reward_min
    score = (total_reward - reward_min) / span
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return float(score)


def make_custom_task(
    *,
    name: str,
    obs_dim: int,
    action_dim: int,
    episode_fn: Callable[[RawPolicyFn, int, PerturbationParams], float],
    anchor_source: str | None = None,
    probe_sampler: Callable[[int, int], Sequence[Sequence[float]]] | None = None,
    output_mode: OutputMode = "continuous",
    action_low: float = -1.0,
    action_high: float = 1.0,
    descriptor_dim: int = 8,
    description: str = "",
    train_seeds: Sequence[int] = (0, 1, 2, 3),
    proposals: Sequence[CandidateProposal] = (),
) -> TaskSpec:
    """Create a CAIS-compatible :class:`TaskSpec` from any Python episode function."""
    if not callable(episode_fn):
        raise TypeError("episode_fn must be callable")

    contract = TaskContract(
        name=name,
        obs_dim=obs_dim,
        action_dim=action_dim,
        output_mode=output_mode,
        action_low=action_low,
        action_high=action_high,
        descriptor_dim=descriptor_dim,
        description=description or f"Custom loopback-hl task {name}",
    )
    resolved_anchor = (
        _default_anchor_source(contract.action_dim) if anchor_source is None else anchor_source
    )
    # Validate anchor syntax & POLA compliance up front.
    compile_trusted_policy(resolved_anchor, fn_name="anchor_h0")

    frozen_train_seeds = tuple(int(s) for s in train_seeds)
    if not frozen_train_seeds:
        raise ValueError("train_seeds must contain at least one integer seed")
    frozen_proposals = tuple(proposals)

    def _sample_probes(seed: int, count: int) -> tuple[tuple[float, ...], ...]:
        if probe_sampler is not None:
            raw_rows = probe_sampler(seed, count)
            return tuple(contract.validate_observation(row) for row in raw_rows)
        rng = random.Random(seed + 911)
        rows = [
            tuple(rng.uniform(-1.0, 1.0) for _ in range(contract.obs_dim))
            for _ in range(count)
        ]
        return tuple(contract.validate_observation(row) for row in rows)

    def _eval_batch(
        policy_fn: RawPolicyFn,
        seeds: tuple[int, ...],
        rounding_jitter: bool,
        obs_noise_std: float,
        sticky_action_prob: float,
        ood_scale: float,
    ) -> float:
        if not seeds:
            return 0.0
        params = PerturbationParams(
            rounding_jitter=rounding_jitter,
            obs_noise_std=obs_noise_std,
            sticky_action_prob=sticky_action_prob,
            ood_scale=ood_scale,
        )
        scores: list[float] = []
        for s in seeds:
            val = float(episode_fn(policy_fn, s, params))
            if not math.isfinite(val):
                raise ValueError(f"episode_fn returned non-finite score {val!r} for seed {s}")
            scores.append(val)
        return float(math.fsum(scores) / len(scores))

    def _proposal_factory(_mode: CandidateMode) -> tuple[CandidateProposal, ...]:
        if frozen_proposals:
            return frozen_proposals
        zeros = ", ".join("0.0" for _ in range(contract.action_dim))
        return (
            CandidateProposal(
                source_code=f"def delta(obs):\n    return [{zeros}]\n",
                fn_name="delta",
                rationale="Identity residual placeholder",
            ),
        )

    def _train_seeds_fn(seed: int) -> tuple[int, ...]:
        return tuple(s + int(seed) for s in frozen_train_seeds)

    return TaskSpec(
        contract=contract,
        _anchor_source=resolved_anchor,
        _probe_sampler=_sample_probes,
        _episode_evaluator=_eval_batch,
        _proposal_factory=_proposal_factory,
        _train_seeds_fn=_train_seeds_fn,
    )


def wrap_step_env(
    env_factory: Callable[..., Any],
    *,
    name: str,
    obs_dim: int,
    action_dim: int,
    max_steps: int = 200,
    reward_min: float = 0.0,
    reward_max: float = 100.0,
    quantized_indices: Sequence[int] = (),
    anchor_source: str | None = None,
    output_mode: OutputMode = "continuous",
    action_low: float = -1.0,
    action_high: float = 1.0,
    descriptor_dim: int = 8,
    description: str = "",
    train_seeds: Sequence[int] = (0, 1, 2, 3),
    proposals: Sequence[CandidateProposal] = (),
) -> TaskSpec:
    """Wrap any Gymnasium or classic OpenAI Gym env factory into a perturbed :class:`TaskSpec`."""
    if not callable(env_factory):
        raise TypeError("env_factory must be callable")
    if isinstance(max_steps, bool) or max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps!r}")
    r_min = float(reward_min)
    r_max = float(reward_max)
    if not (math.isfinite(r_min) and math.isfinite(r_max)) or r_max <= r_min:
        raise ValueError("reward_max must be finite and strictly greater than reward_min")
    q_set = frozenset(int(i) for i in quantized_indices)
    for idx in q_set:
        if idx < 0 or idx >= obs_dim:
            raise ValueError(f"quantized_indices entry {idx} out of range [0, {obs_dim})")

    resolved_anchor = _default_anchor_source(action_dim) if anchor_source is None else anchor_source
    anchor_fn = compile_trusted_policy(resolved_anchor, fn_name="anchor_h0")
    contract_probe = TaskContract(
        name=name,
        obs_dim=obs_dim,
        action_dim=action_dim,
        output_mode=output_mode,
        action_low=action_low,
        action_high=action_high,
        descriptor_dim=descriptor_dim,
        description=description or f"Wrapped step environment {name}",
    )

    def _run_episode(policy_fn: RawPolicyFn, seed: int, params: PerturbationParams) -> float:
        noise_rng, sticky_rng, jitter_rng = _make_seed_rngs(seed)
        env, factory_used_ood = _call_env_factory(env_factory, seed, params.ood_scale)
        obs = _extract_reset_obs(_reset_env(env, seed), obs_dim)
        if not factory_used_ood and params.ood_scale != 1.0:
            obs = [
                0.0 if (v * params.ood_scale) == 0.0 else (v * params.ood_scale) for v in obs
            ]

        total_reward = 0.0
        prev_action: int | list[float] | None = None
        for _step_idx in range(max_steps):
            obs_in = _perturb_obs(
                obs,
                rounding_jitter=params.rounding_jitter,
                obs_noise_std=params.obs_noise_std,
                quantized_set=q_set,
                jitter_rng=jitter_rng,
                noise_rng=noise_rng,
            )
            if prev_action is not None and params.sticky_action_prob > 0.0:
                if sticky_rng.random() < params.sticky_action_prob:
                    action_to_send: Any = (
                        prev_action if isinstance(prev_action, int) else list(prev_action)
                    )
                else:
                    raw_out = policy_fn(obs_in)
                    selected = contract_probe.select_action(raw_out)
                    action_to_send = selected if isinstance(selected, int) else list(selected)
            else:
                raw_out = policy_fn(obs_in)
                selected = contract_probe.select_action(raw_out)
                action_to_send = selected if isinstance(selected, int) else list(selected)

            prev_action = (
                action_to_send if isinstance(action_to_send, int) else list(action_to_send)
            )
            obs, reward, done = _unpack_step_result(env.step(action_to_send), obs_dim)
            total_reward += reward
            if done:
                break

        close_fn = getattr(env, "close", None)
        if callable(close_fn):
            close_fn()
        return _normalize_reward_score(total_reward, r_min, r_max)

    def _probe_sampler(seed: int, count: int) -> tuple[tuple[float, ...], ...]:
        collected: list[tuple[float, ...]] = []
        ep_seed = int(seed)
        attempts = 0
        while len(collected) < count and attempts < count + 16:
            env, _ = _call_env_factory(env_factory, ep_seed, 1.0)
            obs = _extract_reset_obs(_reset_env(env, ep_seed), obs_dim)
            collected.append(tuple(obs))
            for _ in range(min(max_steps, count - len(collected) + 1)):
                if len(collected) >= count:
                    break
                selected = contract_probe.select_action(anchor_fn(obs))
                act_val: Any = selected if isinstance(selected, int) else list(selected)
                obs, _rew, done = _unpack_step_result(env.step(act_val), obs_dim)
                collected.append(tuple(obs))
                if done:
                    break
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                close_fn()
            ep_seed += 1
            attempts += 1
        while len(collected) < count:
            collected.append(collected[-1] if collected else (0.0,) * obs_dim)
        return tuple(collected[:count])

    return make_custom_task(
        name=name,
        obs_dim=obs_dim,
        action_dim=action_dim,
        episode_fn=_run_episode,
        anchor_source=resolved_anchor,
        probe_sampler=_probe_sampler,
        output_mode=output_mode,
        action_low=action_low,
        action_high=action_high,
        descriptor_dim=descriptor_dim,
        description=description or f"Wrapped Gymnasium/Gym step environment {name}",
        train_seeds=train_seeds,
        proposals=proposals,
    )
