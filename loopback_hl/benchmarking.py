"""Reproducible multi-seed benchmark engine and pure-stdlib SVG/PNG chart renderer.

Evaluates five canonical policy synthesis baselines across all three built-in
control tasks and five perturbation classes, using only the Python standard
library (ElementTree/XML for vector SVGs and RFC 2083 ``struct``/``zlib`` for
raster PNG charts).
"""

from __future__ import annotations

import json
import math
import random
import statistics
import struct
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final
from xml.sax.saxutils import escape as xml_escape

from loopback_hl.audit import AuditReport, PerturbationAuditor, PerturbationConfig, PerturbationKind
from loopback_hl.core import (
    ContentPriorReader,
    DeltaLedger,
    DeltaRecord,
    DeltaStatus,
    LoopbackConfig,
    compose_raw_policy,
)
from loopback_hl.sandbox import POLAGate
from loopback_hl.tasks import (
    DeltaProposalLike,
    RawPolicyFn,
    TaskSpec,
    compile_trusted_policy,
    get_task,
    list_tasks,
)

__all__ = [
    "BENCHMARK_METHODS",
    "METHOD_LABELS",
    "execute_benchmark_suite",
    "render_all_charts",
    "render_clean_vs_perturbed_png",
    "render_clean_vs_perturbed_svg",
    "render_iteration_stability_png",
    "render_iteration_stability_svg",
    "render_perturbation_breakdown_png",
    "render_perturbation_breakdown_svg",
]

BENCHMARK_METHODS: Final[tuple[str, ...]] = (
    "anchor",
    "linear_mlp",
    "naive_hl",
    "plain_loop_hl",
    "loopback_hl",
)

METHOD_LABELS: Final[dict[str, str]] = {
    "anchor": "Anchor h0",
    "linear_mlp": "Linear/MLP",
    "naive_hl": "Naive HL",
    "plain_loop_hl": "Plain-Loop HL (lambda=1.0)",
    "loopback_hl": "Loopback-HL (lambda=0.75)",
}

METHOD_COLORS_HEX: Final[dict[str, str]] = {
    "anchor": "#64748B",
    "linear_mlp": "#8B5CF6",
    "naive_hl": "#EF4444",
    "plain_loop_hl": "#F59E0B",
    "loopback_hl": "#0EA5E9",
}

METHOD_COLORS_RGB: Final[dict[str, tuple[int, int, int]]] = {
    "anchor": (100, 116, 139),
    "linear_mlp": (139, 92, 246),
    "naive_hl": (239, 68, 68),
    "plain_loop_hl": (245, 158, 11),
    "loopback_hl": (14, 165, 233),
}

PERTURBATION_DISPLAY: Final[tuple[tuple[str, str], ...]] = (
    (PerturbationKind.ROUNDING_QUANTIZATION.value, "Rounding Quantization"),
    (PerturbationKind.OBSERVATION_NOISE.value, "Observation Noise"),
    (PerturbationKind.STICKY_DROPPED_ACTIONS.value, "Sticky Actions"),
    (PerturbationKind.SEED_SHIFT.value, "Seed Shift"),
    (PerturbationKind.OOD_STARTS.value, "OOD Starts"),
)


def _audit_config_for_seed(seed: int) -> PerturbationConfig:
    if seed == 0:
        return PerturbationConfig()
    held = tuple(101 + 4 * seed + j for j in range(4))
    shifted = tuple(201 + 4 * seed + j for j in range(4))
    return PerturbationConfig(held_out_seeds=held, shifted_seeds=shifted)


def _ordered_proposals_for_seed(
    proposals: Sequence[DeltaProposalLike],
    seed: int,
) -> tuple[DeltaProposalLike, ...]:
    if seed == 0 or len(proposals) <= 2:
        return tuple(proposals)
    items = list(proposals)
    rng = random.Random(7919 + seed * 101)
    tail = items[1:]
    rng.shuffle(tail)
    return (items[0], *tail)


def _fit_clean_split_linear_mlp(
    spec: TaskSpec,
    anchor_fn: RawPolicyFn,
    seed: int,
    steps: int,
) -> tuple[RawPolicyFn, list[RawPolicyFn]]:
    """Fit a compact tanh feature policy strictly on clean training episodes."""
    obs_dim = spec.contract.obs_dim
    act_dim = spec.contract.action_dim
    feat_dim = 1 + 2 * obs_dim
    rng = random.Random(4242 + seed * 137)

    best_weights = [[0.0] * feat_dim for _ in range(act_dim)]

    def _make_policy(weights: list[list[float]]) -> RawPolicyFn:
        frozen = tuple(tuple(row) for row in weights)

        def _pol(obs: Sequence[float]) -> tuple[float, ...]:
            base = anchor_fn(obs)
            feats = [1.0, *(float(x) for x in obs), *(math.tanh(float(x)) for x in obs)]
            out: list[float] = []
            for a_idx in range(act_dim):
                w_row = frozen[a_idx]
                delta_val = math.fsum(w_row[k] * feats[k] for k in range(feat_dim))
                out.append(base[a_idx] + delta_val)
            return tuple(out)

        return _pol

    best_pol = _make_policy(best_weights)
    best_train = spec.evaluate_clean_train(best_pol, seed=seed)
    trajectory: list[RawPolicyFn] = [anchor_fn]

    trials_per_step = 6
    for step_idx in range(steps):
        scale = 0.22 / math.sqrt(float(step_idx + 1))
        for _trial in range(trials_per_step):
            cand_w = [
                [w + rng.gauss(0.0, scale) for w in row]
                for row in best_weights
            ]
            cand_pol = _make_policy(cand_w)
            cand_train = spec.evaluate_clean_train(cand_pol, seed=seed)
            if cand_train > best_train + 1e-9:
                best_weights = cand_w
                best_pol = cand_pol
                best_train = cand_train
        trajectory.append(best_pol)

    return best_pol, trajectory


def _run_naive_overwrite_hl(
    spec: TaskSpec,
    anchor_fn: RawPolicyFn,
    proposals: Sequence[DeltaProposalLike],
    compiled_map: Mapping[str, RawPolicyFn],
    seed: int,
    steps: int,
) -> tuple[RawPolicyFn, list[RawPolicyFn]]:
    """Naive Overwrite HL: replaces the entire policy whenever clean train score improves."""
    current_pol = anchor_fn
    current_train = spec.evaluate_clean_train(current_pol, seed=seed)
    trajectory: list[RawPolicyFn] = [anchor_fn]

    ordered = _ordered_proposals_for_seed(proposals, seed)
    for step_idx in range(steps):
        prop = ordered[step_idx % len(ordered)]
        cand_fn = compiled_map[prop.source_code]
        cand_train = spec.evaluate_clean_train(cand_fn, seed=seed)
        if cand_train > current_train + 1e-9:
            current_pol = cand_fn
            current_train = cand_train
        trajectory.append(current_pol)
    return current_pol, trajectory


def _run_plain_loop_hl(
    spec: TaskSpec,
    anchor_fn: RawPolicyFn,
    proposals: Sequence[DeltaProposalLike],
    compiled_map: Mapping[str, RawPolicyFn],
    seed: int,
    steps: int,
) -> tuple[RawPolicyFn, list[RawPolicyFn]]:
    """Plain-Loop HL (lambda=1.0): unweighted residual accumulation on clean train split."""
    accepted_fns: list[tuple[RawPolicyFn, float]] = []
    current_pol = anchor_fn
    current_train = spec.evaluate_clean_train(current_pol, seed=seed)
    trajectory: list[RawPolicyFn] = [anchor_fn]

    ordered = _ordered_proposals_for_seed(proposals, seed)
    for step_idx in range(steps):
        prop = ordered[step_idx % len(ordered)]
        cand_pairs = (*accepted_fns, (compiled_map[prop.source_code], 1.0))
        cand_pol = compose_raw_policy(spec.contract, anchor_fn, cand_pairs)
        cand_train = spec.evaluate_clean_train(cand_pol, seed=seed)
        if cand_train > current_train + 1e-9:
            accepted_fns.append((compiled_map[prop.source_code], 1.0))
            current_pol = cand_pol
            current_train = cand_train
        trajectory.append(current_pol)
    return current_pol, trajectory


def _descriptor_for_fn(
    fn: RawPolicyFn,
    probes: Sequence[Sequence[float]],
    ast_nodes: int,
    complexity: int,
    desc_dim: int,
) -> tuple[float, ...]:
    rows = [fn(p) for p in probes]
    flat = [float(v) for r in rows for v in r]
    mean_v = math.fsum(flat) / max(1, len(flat))
    rms_v = math.sqrt(math.fsum(v * v for v in flat) / max(1, len(flat)))
    feats = [
        math.tanh(mean_v),
        math.tanh(rms_v),
        math.tanh(ast_nodes / 100.0),
        math.tanh(complexity / 10.0),
    ]
    while len(feats) < desc_dim:
        idx = len(feats) + 1
        feats.append(math.tanh(0.5 * feats[idx % len(feats)] + 0.1 * idx))
    return tuple(feats[:desc_dim])


def _run_loopback_hl(
    spec: TaskSpec,
    anchor_fn: RawPolicyFn,
    proposals: Sequence[DeltaProposalLike],
    compiled_map: Mapping[str, RawPolicyFn],
    static_stats: Mapping[str, tuple[int, int, str]],
    auditor: PerturbationAuditor,
    seed: int,
    steps: int,
) -> tuple[RawPolicyFn, list[RawPolicyFn], AuditReport]:
    """Loopback-HL (lambda=0.75): anchor + geometric decay + CAIS perturbation auditor."""
    lb_cfg = LoopbackConfig(decay_lambda=0.75)
    ledger = DeltaLedger(spec.default_anchor(), lb_cfg)
    probes = spec.sample_probe_observations(seed=seed, count=6)

    current_pol = anchor_fn
    current_train = spec.evaluate_clean_train(current_pol, seed=seed)
    current_audit = auditor.evaluate_policy(current_pol)
    trajectory: list[RawPolicyFn] = [anchor_fn]

    ordered = _ordered_proposals_for_seed(proposals, seed)
    for step_idx in range(steps):
        prop = ordered[step_idx % len(ordered)]
        ast_nodes, complexity, sha = static_stats[prop.source_code]
        desc = _descriptor_for_fn(
            compiled_map[prop.source_code],
            probes,
            ast_nodes,
            complexity,
            spec.contract.descriptor_dim,
        )
        placeholder = DeltaRecord(
            delta_id=f"cand_{step_idx:04d}",
            step=step_idx,
            source_code=prop.source_code,
            fn_name=prop.fn_name,
            sha256=sha,
            descriptor=desc,
            ast_nodes=ast_nodes,
            cyclomatic_complexity=max(1, complexity),
            train_score_diff=0.0,
            clean_score=0.0,
            robustness_score=0.0,
            brittleness_gap=0.0,
            status=DeltaStatus.ACCEPTED,
            created_at_utc="2026-01-01T00:00:00+00:00",
            parent_hash=ledger.head_hash(),
            rationale=prop.rationale,
        )
        sim_pairs = ContentPriorReader.allocate_weights(
            (*ledger.accepted_deltas(), placeholder),
            lb_cfg,
        )
        if any(r.delta_id == placeholder.delta_id for r, _w in sim_pairs):
            wfns = tuple((compiled_map[r.source_code], float(w)) for r, w in sim_pairs)
            cand_pol = compose_raw_policy(spec.contract, anchor_fn, wfns)
            cand_train = spec.evaluate_clean_train(cand_pol, seed=seed)
            if cand_train - current_train >= 1e-9:
                cand_audit = auditor.evaluate_policy(cand_pol, baseline_report=current_audit)
                if cand_audit.passed:
                    ledger.append(
                        source_code=prop.source_code,
                        step=step_idx,
                        fn_name=prop.fn_name,
                        sha256=sha,
                        descriptor=desc,
                        ast_nodes=ast_nodes,
                        cyclomatic_complexity=max(1, complexity),
                        train_score_diff=cand_train - current_train,
                        clean_score=cand_audit.clean_score,
                        robustness_score=cand_audit.robustness_score,
                        brittleness_gap=cand_audit.brittleness_gap,
                        status=DeltaStatus.ACCEPTED,
                        rationale=prop.rationale,
                    )
                    current_pol = cand_pol
                    current_train = cand_train
                    current_audit = cand_audit
        trajectory.append(current_pol)

    return current_pol, trajectory, current_audit


def _aggregate_reports(reports: Sequence[AuditReport], seeds: Sequence[int]) -> dict[str, Any]:
    clean_vals = [r.clean_score for r in reports]
    rob_vals = [r.robustness_score for r in reports]
    pert_vals = [r.perturbed_mean_score for r in reports]
    worst_vals = [r.perturbed_worst_score for r in reports]
    gap_vals = [r.brittleness_gap for r in reports]

    class_means: dict[str, float] = {}
    for kind in PerturbationKind:
        k = kind.value
        class_means[k] = round(float(statistics.fmean(r.class_scores[k] for r in reports)), 6)

    def _std(vals: Sequence[float]) -> float:
        return round(float(statistics.pstdev(vals)) if len(vals) > 1 else 0.0, 6)

    return {
        "clean_mean": round(float(statistics.fmean(clean_vals)), 6),
        "clean_std": _std(clean_vals),
        "robustness_mean": round(float(statistics.fmean(rob_vals)), 6),
        "robustness_std": _std(rob_vals),
        "perturbed_mean": round(float(statistics.fmean(pert_vals)), 6),
        "perturbed_worst_mean": round(float(statistics.fmean(worst_vals)), 6),
        "brittleness_gap_mean": round(float(statistics.fmean(gap_vals)), 6),
        "brittleness_gap_std": _std(gap_vals),
        "class_scores_mean": class_means,
        "per_seed": [
            {
                "seed": int(s),
                "clean_score": round(r.clean_score, 6),
                "robustness_score": round(r.robustness_score, 6),
                "perturbed_mean_score": round(r.perturbed_mean_score, 6),
                "perturbed_worst_score": round(r.perturbed_worst_score, 6),
                "brittleness_gap": round(r.brittleness_gap, 6),
                "class_scores": {ck: round(cv, 6) for ck, cv in r.class_scores.items()},
            }
            for s, r in zip(seeds, reports, strict=True)
        ],
    }


# ---------------------------------------------------------------------------
# Pure-stdlib SVG chart renderers
# ---------------------------------------------------------------------------


def _svg_header(width: int, height: int, title: str, desc: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f"  <title>{xml_escape(title)}</title>",
        f"  <desc>{xml_escape(desc)}</desc>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#FAFBFD"/>',
        f'  <rect x="12" y="12" width="{width - 24}" height="{height - 24}" rx="10" '
        'fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>',
        f'  <text x="{width // 2}" y="44" text-anchor="middle" font-family="sans-serif" '
        f'font-size="18" font-weight="bold" fill="#0F172A">{xml_escape(title)}</text>',
        f'  <text x="{width // 2}" y="66" text-anchor="middle" font-family="sans-serif" '
        f'font-size="12" fill="#475569">{xml_escape(desc)}</text>',
    ]


def render_clean_vs_perturbed_svg(results: Mapping[str, Any]) -> bytes:
    """Render grouped bar chart of Clean vs Perturbed Robustness across methods."""
    width, height = 880, 500
    overall = results["overall_methods"]
    lines = _svg_header(
        width,
        height,
        "Loopback-HL Benchmark: Clean Score vs. Perturbed Robustness",
        "Mean across all 3 control tasks and seeds (higher score and smaller gap are better)",
    )

    plot_x0, plot_y0, plot_w, plot_h = 90, 110, 740, 290
    for tick_idx in range(6):
        val = tick_idx * 0.2
        y = plot_y0 + plot_h - val * plot_h
        lines.append(
            f'  <line x1="{plot_x0}" y1="{y:.1f}" x2="{plot_x0 + plot_w}" y2="{y:.1f}" '
            'stroke="#E2E8F0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{plot_x0 - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#475569">{val:.1f}</text>'
        )

    lines.append(
        f'  <line x1="{plot_x0}" y1="{plot_y0}" x2="{plot_x0}" y2="{plot_y0 + plot_h}" '
        'stroke="#334155" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <line x1="{plot_x0}" y1="{plot_y0 + plot_h}" x2="{plot_x0 + plot_w}" '
        f'y2="{plot_y0 + plot_h}" stroke="#334155" stroke-width="1.5"/>'
    )

    group_w = plot_w / len(BENCHMARK_METHODS)
    bar_w = 36.0
    for idx, mkey in enumerate(BENCHMARK_METHODS):
        cell = overall[mkey]
        clean_v = max(0.0, min(1.0, float(cell["clean_mean"])))
        rob_v = max(0.0, min(1.0, float(cell["robustness_mean"])))
        gap_v = float(cell["brittleness_gap_mean"])
        cx = plot_x0 + (idx + 0.5) * group_w

        ch = clean_v * plot_h
        rh = rob_v * plot_h
        cy = plot_y0 + plot_h - ch
        ry = plot_y0 + plot_h - rh
        color = METHOD_COLORS_HEX[mkey]

        lines.append(
            f'  <rect x="{cx - bar_w - 3:.1f}" y="{cy:.1f}" width="{bar_w:.1f}" '
            f'height="{max(2.0, ch):.1f}" fill="#94A3B8" rx="3"/>'
        )
        lines.append(
            f'  <rect x="{cx + 3:.1f}" y="{ry:.1f}" width="{bar_w:.1f}" '
            f'height="{max(2.0, rh):.1f}" fill="{color}" rx="3"/>'
        )
        lines.append(
            f'  <text x="{cx - bar_w / 2 - 3:.1f}" y="{cy - 6:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" fill="#475569">{clean_v:.2f}</text>'
        )
        lines.append(
            f'  <text x="{cx + bar_w / 2 + 3:.1f}" y="{ry - 6:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" font-weight="bold" fill="#0F172A">'
            f"{rob_v:.2f}</text>"
        )
        short_lbl = METHOD_LABELS[mkey].split(" (")[0]
        lines.append(
            f'  <text x="{cx:.1f}" y="{plot_y0 + plot_h + 22}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12" font-weight="bold" fill="#1E293B">'
            f"{xml_escape(short_lbl)}</text>"
        )
        lines.append(
            f'  <text x="{cx:.1f}" y="{plot_y0 + plot_h + 39}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" fill="#64748B">'
            f"gap {gap_v:+.2f}</text>"
        )

    # Legend
    lines.append('  <rect x="270" y="458" width="14" height="14" fill="#94A3B8" rx="2"/>')
    lines.append(
        '  <text x="290" y="469" font-family="sans-serif" font-size="12" fill="#334155">'
        "Clean Held-Out Score</text>"
    )
    lines.append('  <rect x="460" y="458" width="14" height="14" fill="#0EA5E9" rx="2"/>')
    lines.append(
        '  <text x="480" y="469" font-family="sans-serif" font-size="12" fill="#334155">'
        "Perturbed Robustness Score</text>"
    )
    lines.append("</svg>\n")
    return "\n".join(lines).encode("utf-8")


def render_iteration_stability_svg(results: Mapping[str, Any]) -> bytes:
    """Render multi-step iteration stability curves across synthesis steps."""
    width, height = 880, 500
    curves: Mapping[str, Sequence[float]] = results["iteration_curves"]
    num_pts = len(next(iter(curves.values())))
    lines = _svg_header(
        width,
        height,
        "Iteration Stability: Loopback-HL Geometric Decay vs. Plain-Loop & Naive HL",
        "Mean Perturbed Robustness Score at each synthesis step across tasks and seeds",
    )

    plot_x0, plot_y0, plot_w, plot_h = 90, 110, 730, 290
    for tick_idx in range(6):
        val = tick_idx * 0.2
        y = plot_y0 + plot_h - val * plot_h
        lines.append(
            f'  <line x1="{plot_x0}" y1="{y:.1f}" x2="{plot_x0 + plot_w}" y2="{y:.1f}" '
            'stroke="#E2E8F0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{plot_x0 - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#475569">{val:.1f}</text>'
        )

    lines.append(
        f'  <line x1="{plot_x0}" y1="{plot_y0}" x2="{plot_x0}" y2="{plot_y0 + plot_h}" '
        'stroke="#334155" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <line x1="{plot_x0}" y1="{plot_y0 + plot_h}" x2="{plot_x0 + plot_w}" '
        f'y2="{plot_y0 + plot_h}" stroke="#334155" stroke-width="1.5"/>'
    )

    denom = max(1, num_pts - 1)
    for step_i in range(num_pts):
        x = plot_x0 + (step_i / float(denom)) * plot_w
        lines.append(
            f'  <text x="{x:.1f}" y="{plot_y0 + plot_h + 22}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11" fill="#334155">Step {step_i}</text>'
        )

    for mkey in BENCHMARK_METHODS:
        pts_vals = curves[mkey]
        color = METHOD_COLORS_HEX[mkey]
        coords: list[str] = []
        for step_i, val in enumerate(pts_vals):
            clamped = max(0.0, min(1.0, float(val)))
            x = plot_x0 + (step_i / float(denom)) * plot_w
            y = plot_y0 + plot_h - clamped * plot_h
            coords.append(f"{x:.1f},{y:.1f}")
        stroke_w = "3.2" if mkey == "loopback_hl" else "2.2"
        lines.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="{stroke_w}" '
            f'points="{" ".join(coords)}"/>'
        )
        for step_i, val in enumerate(pts_vals):
            clamped = max(0.0, min(1.0, float(val)))
            x = plot_x0 + (step_i / float(denom)) * plot_w
            y = plot_y0 + plot_h - clamped * plot_h
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{color}"/>')

    legend_x = 65
    for mkey in BENCHMARK_METHODS:
        color = METHOD_COLORS_HEX[mkey]
        lbl = METHOD_LABELS[mkey]
        lines.append(
            f'  <rect x="{legend_x}" y="454" width="14" height="14" fill="{color}" rx="2"/>'
        )
        lines.append(
            f'  <text x="{legend_x + 19}" y="465" font-family="sans-serif" '
            f'font-size="11" fill="#1E293B">{xml_escape(lbl)}</text>'
        )
        legend_x += 160 if "lambda" not in lbl else 195

    lines.append("</svg>\n")
    return "\n".join(lines).encode("utf-8")


def render_perturbation_breakdown_svg(results: Mapping[str, Any]) -> bytes:
    """Render 5-class perturbation breakdown chart across all five audit classes."""
    width, height = 880, 500
    overall = results["overall_methods"]
    shown_methods = ("anchor", "naive_hl", "plain_loop_hl", "loopback_hl")
    lines = _svg_header(
        width,
        height,
        "Five-Class Perturbation Breakdown Across Control & Shift Regimes",
        "Mean held-out score under Rounding Quantization, Noise, Sticky Actions, Seed Shift & OOD",
    )

    plot_x0, plot_y0, plot_w, plot_h = 85, 110, 750, 290
    for tick_idx in range(6):
        val = tick_idx * 0.2
        y = plot_y0 + plot_h - val * plot_h
        lines.append(
            f'  <line x1="{plot_x0}" y1="{y:.1f}" x2="{plot_x0 + plot_w}" y2="{y:.1f}" '
            'stroke="#E2E8F0" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{plot_x0 - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#475569">{val:.1f}</text>'
        )

    lines.append(
        f'  <line x1="{plot_x0}" y1="{plot_y0}" x2="{plot_x0}" y2="{plot_y0 + plot_h}" '
        'stroke="#334155" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <line x1="{plot_x0}" y1="{plot_y0 + plot_h}" x2="{plot_x0 + plot_w}" '
        f'y2="{plot_y0 + plot_h}" stroke="#334155" stroke-width="1.5"/>'
    )

    group_w = plot_w / len(PERTURBATION_DISPLAY)
    bar_w = 24.0
    for g_idx, (p_key, p_label) in enumerate(PERTURBATION_DISPLAY):
        gx = plot_x0 + (g_idx + 0.5) * group_w
        start_x = gx - (len(shown_methods) * bar_w) / 2.0
        for m_idx, mkey in enumerate(shown_methods):
            score = float(overall[mkey]["class_scores_mean"][p_key])
            clamped = max(0.0, min(1.0, score))
            bh = clamped * plot_h
            bx = start_x + m_idx * bar_w
            by = plot_y0 + plot_h - bh
            lines.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 3:.1f}" '
                f'height="{max(2.0, bh):.1f}" fill="{METHOD_COLORS_HEX[mkey]}" rx="2"/>'
            )
        lines.append(
            f'  <text x="{gx:.1f}" y="{plot_y0 + plot_h + 23}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11" font-weight="bold" fill="#1E293B">'
            f"{xml_escape(p_label)}</text>"
        )

    legend_x = 95
    for mkey in shown_methods:
        lbl = METHOD_LABELS[mkey]
        lines.append(
            f'  <rect x="{legend_x}" y="454" width="14" height="14" '
            f'fill="{METHOD_COLORS_HEX[mkey]}" rx="2"/>'
        )
        lines.append(
            f'  <text x="{legend_x + 19}" y="465" font-family="sans-serif" '
            f'font-size="11" fill="#1E293B">{xml_escape(lbl)}</text>'
        )
        legend_x += 185

    lines.append("</svg>\n")
    return "\n".join(lines).encode("utf-8")


# ---------------------------------------------------------------------------
# Pure-stdlib RFC 2083 PNG rasterizer (zero Pillow/Matplotlib dependency)
# ---------------------------------------------------------------------------

_FONT_5X7: Final[dict[str, tuple[int, ...]]] = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "-": (0, 0, 0, 31, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 12, 12),
    ":": (0, 12, 12, 0, 12, 12, 0),
    "/": (1, 2, 4, 8, 16, 0, 0),
    "(": (6, 8, 16, 16, 16, 8, 6),
    ")": (12, 2, 1, 1, 1, 2, 12),
    "=": (0, 0, 31, 0, 31, 0, 0),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 6, 8, 16, 31),
    "3": (31, 2, 4, 6, 1, 17, 14),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (28, 18, 17, 17, 17, 18, 28),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 15),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 27, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "Z": (31, 1, 2, 4, 8, 16, 31),
}


class _RasterCanvas:
    """Fast pure-Python 24-bit RGB canvas with RFC 2083 PNG encoder."""

    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (250, 251, 253)) -> None:
        self.width = width
        self.height = height
        self._stride = width * 3
        self._buf = bytearray(bytes(bg) * (width * height))

    def fill_rect(
        self,
        x0: int,
        y0: int,
        w: int,
        h: int,
        rgb: tuple[int, int, int],
    ) -> None:
        cx0 = max(0, x0)
        cy0 = max(0, y0)
        cx1 = min(self.width, x0 + w)
        cy1 = min(self.height, y0 + h)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        span = cx1 - cx0
        row_bytes = bytes(rgb) * span
        s = self._stride
        start_off = cx0 * 3
        end_off = cx1 * 3
        for y in range(cy0, cy1):
            base = y * s
            self._buf[base + start_off : base + end_off] = row_bytes

    def stroke_rect(
        self,
        x0: int,
        y0: int,
        w: int,
        h: int,
        rgb: tuple[int, int, int],
        thickness: int = 1,
    ) -> None:
        self.fill_rect(x0, y0, w, thickness, rgb)
        self.fill_rect(x0, y0 + h - thickness, w, thickness, rgb)
        self.fill_rect(x0, y0, thickness, h, rgb)
        self.fill_rect(x0 + w - thickness, y0, thickness, h, rgb)

    def draw_line(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        rgb: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        cx, cy = x0, y0
        half = max(0, thickness // 2)
        while True:
            self.fill_rect(cx - half, cy - half, thickness, thickness, rgb)
            if cx == x1 and cy == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                cx += sx
            if e2 <= dx:
                err += dx
                cy += sy

    def draw_text(
        self,
        x: int,
        y: int,
        text: str,
        rgb: tuple[int, int, int],
        scale: int = 2,
    ) -> None:
        cursor = x
        for ch in text.upper():
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for row_idx, mask in enumerate(glyph):
                if mask == 0:
                    continue
                for col_idx in range(5):
                    if mask & (1 << (4 - col_idx)):
                        self.fill_rect(
                            cursor + col_idx * scale,
                            y + row_idx * scale,
                            scale,
                            scale,
                            rgb,
                        )
            cursor += 6 * scale

    def to_png_bytes(self) -> bytes:
        def _chunk(tag: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
            return struct.pack(">I4s", len(payload), tag) + payload + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        raw_scanlines = bytearray()
        s = self._stride
        for y in range(self.height):
            raw_scanlines.append(0)
            off = y * s
            raw_scanlines.extend(self._buf[off : off + s])
        compressed = zlib.compress(bytes(raw_scanlines), level=6)
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", compressed)
            + _chunk(b"IEND", b"")
        )


def _init_chart_canvas(title: str) -> tuple[_RasterCanvas, int, int, int, int]:
    canvas = _RasterCanvas(880, 500)
    canvas.fill_rect(12, 12, 856, 476, (255, 255, 255))
    canvas.stroke_rect(12, 12, 856, 476, (203, 213, 225), thickness=2)
    tx = max(30, (880 - len(title) * 12) // 2)
    canvas.draw_text(tx, 34, title, (15, 23, 42), scale=2)

    px, py, pw, ph = 90, 95, 735, 300
    for tick in range(6):
        val = tick * 0.2
        gy = int(py + ph - val * ph)
        canvas.fill_rect(px, gy, pw, 1, (226, 232, 240))
        canvas.draw_text(px - 42, gy - 6, f"{val:.1f}", (71, 85, 105), scale=2)
    canvas.fill_rect(px, py, 2, ph, (51, 65, 85))
    canvas.fill_rect(px, py + ph, pw, 2, (51, 65, 85))
    return canvas, px, py, pw, ph


def render_clean_vs_perturbed_png(results: Mapping[str, Any]) -> bytes:
    """Render RFC 2083 PNG grouped bar chart of Clean vs Perturbed Robustness."""
    canvas, px, py, pw, ph = _init_chart_canvas("LOOPBACK-HL CLEAN VS ROBUSTNESS")
    overall = results["overall_methods"]
    gw = pw / len(BENCHMARK_METHODS)
    bw = 34
    short_names = ("ANCHOR", "LIN/MLP", "NAIVE", "PLAIN", "LOOPBACK")

    for idx, mkey in enumerate(BENCHMARK_METHODS):
        cell = overall[mkey]
        clean_v = max(0.0, min(1.0, float(cell["clean_mean"])))
        rob_v = max(0.0, min(1.0, float(cell["robustness_mean"])))
        cx = int(px + (idx + 0.5) * gw)
        ch = max(3, int(clean_v * ph))
        rh = max(3, int(rob_v * ph))
        canvas.fill_rect(cx - bw - 3, py + ph - ch, bw, ch, (148, 163, 184))
        canvas.fill_rect(cx + 3, py + ph - rh, bw, rh, METHOD_COLORS_RGB[mkey])
        lbl = short_names[idx]
        canvas.draw_text(cx - len(lbl) * 6, py + ph + 16, lbl, (30, 41, 59), scale=2)

    canvas.fill_rect(220, 448, 16, 16, (148, 163, 184))
    canvas.draw_text(244, 449, "CLEAN SCORE", (51, 65, 85), scale=2)
    canvas.fill_rect(470, 448, 16, 16, METHOD_COLORS_RGB["loopback_hl"])
    canvas.draw_text(494, 449, "ROBUSTNESS SCORE", (51, 65, 85), scale=2)
    return canvas.to_png_bytes()


def render_iteration_stability_png(results: Mapping[str, Any]) -> bytes:
    """Render RFC 2083 PNG multi-line trajectory chart across synthesis steps."""
    canvas, px, py, pw, ph = _init_chart_canvas("ITERATION STABILITY ACROSS STEPS")
    curves: Mapping[str, Sequence[float]] = results["iteration_curves"]
    num_pts = len(next(iter(curves.values())))
    denom = max(1, num_pts - 1)

    for step_i in range(num_pts):
        sx = int(px + (step_i / float(denom)) * pw)
        canvas.draw_text(sx - 12, py + ph + 16, f"S{step_i}", (51, 65, 85), scale=2)

    for mkey in BENCHMARK_METHODS:
        vals = curves[mkey]
        rgb = METHOD_COLORS_RGB[mkey]
        thick = 4 if mkey == "loopback_hl" else 2
        prev_pt: tuple[int, int] | None = None
        for step_i, val in enumerate(vals):
            clamped = max(0.0, min(1.0, float(val)))
            sx = int(px + (step_i / float(denom)) * pw)
            sy = int(py + ph - clamped * ph)
            if prev_pt is not None:
                canvas.draw_line(prev_pt[0], prev_pt[1], sx, sy, rgb, thickness=thick)
            canvas.fill_rect(sx - 4, sy - 4, 9, 9, rgb)
            prev_pt = (sx, sy)

    lx = 60
    for mkey, lbl in (
        ("anchor", "ANCHOR"),
        ("linear_mlp", "LIN/MLP"),
        ("naive_hl", "NAIVE"),
        ("plain_loop_hl", "PLAIN"),
        ("loopback_hl", "LOOPBACK"),
    ):
        canvas.fill_rect(lx, 448, 14, 14, METHOD_COLORS_RGB[mkey])
        canvas.draw_text(lx + 20, 449, lbl, (30, 41, 59), scale=2)
        lx += 160
    return canvas.to_png_bytes()


def render_perturbation_breakdown_png(results: Mapping[str, Any]) -> bytes:
    """Render RFC 2083 PNG 5-class perturbation breakdown chart."""
    canvas, px, py, pw, ph = _init_chart_canvas("5-CLASS PERTURBATION BREAKDOWN")
    overall = results["overall_methods"]
    shown = ("anchor", "naive_hl", "plain_loop_hl", "loopback_hl")
    short_p = ("ROUND", "NOISE", "STICKY", "SHIFT", "OOD")
    gw = pw / len(PERTURBATION_DISPLAY)
    bw = 24

    for g_idx, (p_key, _p_lbl) in enumerate(PERTURBATION_DISPLAY):
        gx = int(px + (g_idx + 0.5) * gw)
        sx0 = gx - (len(shown) * bw) // 2
        for m_idx, mkey in enumerate(shown):
            score = max(0.0, min(1.0, float(overall[mkey]["class_scores_mean"][p_key])))
            bh = max(3, int(score * ph))
            canvas.fill_rect(
                sx0 + m_idx * bw,
                py + ph - bh,
                bw - 3,
                bh,
                METHOD_COLORS_RGB[mkey],
            )
        lbl = short_p[g_idx]
        canvas.draw_text(gx - len(lbl) * 6, py + ph + 16, lbl, (30, 41, 59), scale=2)

    lx = 100
    for mkey, lbl in (
        ("anchor", "ANCHOR"),
        ("naive_hl", "NAIVE"),
        ("plain_loop_hl", "PLAIN-LOOP"),
        ("loopback_hl", "LOOPBACK-HL"),
    ):
        canvas.fill_rect(lx, 448, 14, 14, METHOD_COLORS_RGB[mkey])
        canvas.draw_text(lx + 20, 449, lbl, (30, 41, 59), scale=2)
        lx += 185
    return canvas.to_png_bytes()


def render_all_charts(results: Mapping[str, Any], plots_dir: Path) -> dict[str, str]:
    """Write all three SVG + PNG chart pairs into ``plots_dir``."""
    if plots_dir.exists() and not plots_dir.is_dir():
        raise NotADirectoryError(f"--plots-dir path exists and is not a directory: {plots_dir}")
    plots_dir.mkdir(parents=True, exist_ok=True)

    chart_payloads: tuple[tuple[str, bytes, bytes], ...] = (
        (
            "clean_vs_perturbed",
            render_clean_vs_perturbed_svg(results),
            render_clean_vs_perturbed_png(results),
        ),
        (
            "iteration_stability",
            render_iteration_stability_svg(results),
            render_iteration_stability_png(results),
        ),
        (
            "perturbation_breakdown",
            render_perturbation_breakdown_svg(results),
            render_perturbation_breakdown_png(results),
        ),
    )
    written: dict[str, str] = {}
    for stem, svg_bytes, png_bytes in chart_payloads:
        svg_path = plots_dir / f"{stem}.svg"
        png_path = plots_dir / f"{stem}.png"
        svg_path.write_bytes(svg_bytes)
        png_path.write_bytes(png_bytes)
        written[f"{stem}_svg"] = str(svg_path)
        written[f"{stem}_png"] = str(png_path)
    return written


def execute_benchmark_suite(
    *,
    num_seeds: int = 5,
    steps: int = 5,
    out_json: Path | str | None = None,
    plots_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute deterministic multi-seed benchmark across all tasks and 5 baselines."""
    if isinstance(num_seeds, bool) or not isinstance(num_seeds, int) or num_seeds < 1:
        raise ValueError(f"num_seeds must be an integer >= 1, got {num_seeds!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be an integer >= 1, got {steps!r}")

    resolved_json = None if out_json is None else Path(out_json)
    resolved_plots = None if plots_dir is None else Path(plots_dir)
    if resolved_json is not None and resolved_json.exists() and resolved_json.is_dir():
        raise IsADirectoryError(f"--out-json path is an existing directory: {resolved_json}")
    if resolved_plots is not None and resolved_plots.exists() and not resolved_plots.is_dir():
        raise NotADirectoryError(f"--plots-dir path is not a directory: {resolved_plots}")

    seeds = list(range(num_seeds))
    gate = POLAGate()
    task_names = list_tasks()

    tasks_out: dict[str, dict[str, Any]] = {}
    step_accum: dict[str, list[list[float]]] = {
        m: [[] for _ in range(steps + 1)] for m in BENCHMARK_METHODS
    }

    for tname in task_names:
        spec = get_task(tname)
        anchor = spec.default_anchor()
        anchor_check = gate.validate_static(anchor.source_code, anchor.fn_name, 1)
        if not anchor_check.passed:
            raise RuntimeError(f"Anchor for {tname} failed static POLA check")
        anchor_fn = compile_trusted_policy(anchor.source_code, anchor.fn_name)

        demo_props = spec.default_candidate_proposals("loopback_demo")
        compiled_map: dict[str, RawPolicyFn] = {}
        static_stats: dict[str, tuple[int, int, str]] = {}
        for prop in demo_props:
            st = gate.validate_static(prop.source_code, prop.fn_name, 1)
            if not st.passed:
                raise RuntimeError(f"Built-in proposal failed static POLA check on {tname}")
            compiled_map[prop.source_code] = compile_trusted_policy(prop.source_code, prop.fn_name)
            static_stats[prop.source_code] = (st.ast_nodes, st.cyclomatic_complexity, st.sha256)

        # Verify sandboxed worker parity on anchor once per task
        probe0 = spec.sample_probe_observations(seed=0, count=1)
        _ = gate.evaluate_batch_sandboxed(anchor, (), probe0)

        per_method_reports: dict[str, list[AuditReport]] = {m: [] for m in BENCHMARK_METHODS}

        for s_val in seeds:
            p_cfg = _audit_config_for_seed(s_val)
            auditor = PerturbationAuditor(spec, config=p_cfg, gate=gate)

            # 1. Fixed Anchor h_0
            rep_anchor = auditor.evaluate_policy(anchor_fn)
            per_method_reports["anchor"].append(rep_anchor)
            for st_i in range(steps + 1):
                step_accum["anchor"][st_i].append(rep_anchor.robustness_score)

            # 2. Clean-split Linear/MLP baseline
            lin_pol, lin_traj = _fit_clean_split_linear_mlp(spec, anchor_fn, s_val, steps)
            per_method_reports["linear_mlp"].append(auditor.evaluate_policy(lin_pol))
            for st_i, t_pol in enumerate(lin_traj):
                step_accum["linear_mlp"][st_i].append(
                    auditor.evaluate_policy(t_pol).robustness_score
                )

            # 3. Naive Overwrite HL
            naive_pol, naive_traj = _run_naive_overwrite_hl(
                spec, anchor_fn, demo_props, compiled_map, s_val, steps
            )
            per_method_reports["naive_hl"].append(auditor.evaluate_policy(naive_pol))
            for st_i, t_pol in enumerate(naive_traj):
                step_accum["naive_hl"][st_i].append(
                    auditor.evaluate_policy(t_pol).robustness_score
                )

            # 4. Plain-Loop HL (lambda = 1.0)
            plain_pol, plain_traj = _run_plain_loop_hl(
                spec, anchor_fn, demo_props, compiled_map, s_val, steps
            )
            per_method_reports["plain_loop_hl"].append(auditor.evaluate_policy(plain_pol))
            for st_i, t_pol in enumerate(plain_traj):
                step_accum["plain_loop_hl"][st_i].append(
                    auditor.evaluate_policy(t_pol).robustness_score
                )

            # 5. Loopback-HL (lambda = 0.75 + CAIS Perturbation Auditor)
            _lb_pol, lb_traj, lb_rep = _run_loopback_hl(
                spec,
                anchor_fn,
                demo_props,
                compiled_map,
                static_stats,
                auditor,
                s_val,
                steps,
            )
            per_method_reports["loopback_hl"].append(lb_rep)
            for st_i, t_pol in enumerate(lb_traj):
                step_accum["loopback_hl"][st_i].append(
                    auditor.evaluate_policy(t_pol).robustness_score
                )

        tasks_out[tname] = {
            mkey: _aggregate_reports(per_method_reports[mkey], seeds)
            for mkey in BENCHMARK_METHODS
        }

    overall_methods: dict[str, dict[str, Any]] = {}
    for mkey in BENCHMARK_METHODS:
        c_mean = statistics.fmean(tasks_out[t][mkey]["clean_mean"] for t in task_names)
        r_mean = statistics.fmean(tasks_out[t][mkey]["robustness_mean"] for t in task_names)
        p_mean = statistics.fmean(tasks_out[t][mkey]["perturbed_mean"] for t in task_names)
        g_mean = statistics.fmean(tasks_out[t][mkey]["brittleness_gap_mean"] for t in task_names)
        cls_agg = {
            kind.value: round(
                float(
                    statistics.fmean(
                        tasks_out[t][mkey]["class_scores_mean"][kind.value] for t in task_names
                    )
                ),
                6,
            )
            for kind in PerturbationKind
        }
        overall_methods[mkey] = {
            "label": METHOD_LABELS[mkey],
            "clean_mean": round(float(c_mean), 6),
            "robustness_mean": round(float(r_mean), 6),
            "perturbed_mean": round(float(p_mean), 6),
            "brittleness_gap_mean": round(float(g_mean), 6),
            "class_scores_mean": cls_agg,
        }

    iteration_curves: dict[str, list[float]] = {
        mkey: [round(float(statistics.fmean(vals)), 6) for vals in step_accum[mkey]]
        for mkey in BENCHMARK_METHODS
    }

    result_payload: dict[str, Any] = {
        "generator": "loopback-hl",
        "version": "0.2.0",
        "num_seeds": num_seeds,
        "seeds": seeds,
        "steps": steps,
        "perturbation_classes": [k.value for k in PerturbationKind],
        "methods": list(BENCHMARK_METHODS),
        "tasks": tasks_out,
        "overall_methods": overall_methods,
        "iteration_curves": iteration_curves,
    }

    if resolved_json is not None:
        resolved_json.parent.mkdir(parents=True, exist_ok=True)
        resolved_json.write_text(
            json.dumps(result_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    if resolved_plots is not None:
        render_all_charts(result_payload, resolved_plots)

    return result_payload
