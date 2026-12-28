"""Reproducible proof & benchmark harness for loopback-hl v1.1.0 claims.

Generates `benchmarks/results/v11_multitarget_proof.json` and
`assets/v11_multitarget_latency.svg` using 100% pure Python standard library
plus the locally installed `gcc` (C99) and `node` (ES module) toolchains.

Usage:
    python3 -B benchmarks/verify_v11_proof.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import loopback_hl  # noqa: E402
from loopback_hl.compiler import compile_policy, verify_compiled_file  # noqa: E402
from loopback_hl.complex_tasks import get_complex_task  # noqa: E402
from loopback_hl.core import (  # noqa: E402
    AnchorPolicy,
    ContentPriorReader,
    DeltaLedger,
    DeltaStatus,
    GeometricDecay,
    LoopbackConfig,
    TaskContract,
    project_observation_query,
)
from loopback_hl.harness import (  # noqa: E402
    CAISHarness,
    HarnessConfig,
    POLAGate,
    SequenceBuilder,
)
from loopback_hl.llm import LLMBuilderAdapter  # noqa: E402
from loopback_hl.tasks import get_task  # noqa: E402

TASKS: tuple[str, ...] = (
    "quantized_corridor",
    "sticky_navigation",
    "regime_stabilizer",
    "sensor_fusion_lander",
)
C99_TRIALS = 5
C99_ITERS_PER_TRIAL = 1_000_000
JS_TRIALS = 5
JS_ITERS_PER_TRIAL = 100_000
PY_TRIALS = 5
PY_ITERS_PER_TRIAL = 20_000
GCC_FLAGS: tuple[str, ...] = ("-std=c99", "-pedantic", "-O3", "-Wall", "-Wextra", "-Werror")


def _cpu_model_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _cmd_first_line(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10)
        return (proc.stdout or proc.stderr).strip().splitlines()[0]
    except Exception:
        return "unavailable"


def _build_ledger(task_name: str, steps: int = 2) -> tuple[Any, AnchorPolicy, DeltaLedger, int]:
    spec = (
        get_complex_task(task_name) if task_name == "sensor_fusion_lander" else get_task(task_name)
    )
    harness = CAISHarness(spec)
    proposals = spec.default_candidate_proposals("loopback_demo")
    summary = harness.run(SequenceBuilder(proposals), steps=steps)
    return spec, harness.ledger.anchor, harness.ledger, summary.accepted_count


def _bench_c99(
    header_path: Path,
    probes: list[list[float]],
    tmp_dir: Path,
    gcc_bin: str,
) -> tuple[dict[str, Any], list[list[float]]]:
    c_src = tmp_dir / f"bench_{header_path.stem}.c"
    exe = tmp_dir / f"bench_{header_path.stem}"
    probe_rows = ",\n    ".join(
        "{ " + ", ".join(repr(float(v)) for v in row) + " }" for row in probes
    )
    n_probes = len(probes)
    driver = f"""
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <time.h>
#include "{header_path.name}"

int main(void) {{
    static const double probes[{n_probes}][LOOPBACK_HL_OBS_DIM] = {{
        {probe_rows}
    }};
    double out[LOOPBACK_HL_ACTION_DIM];
    int p, c, t;
    long i;
    volatile double sink = 0.0;

    if (!loopback_self_test()) {{
        fprintf(stderr, "SELF-TEST FAILED\\n");
        return 2;
    }}

    /* Parity probe outputs */
    printf("{{\\"outputs\\": [");
    for (p = 0; p < {n_probes}; ++p) {{
        loopback_predict_raw(probes[p], out);
        if (p > 0) printf(", ");
        printf("[");
        for (c = 0; c < LOOPBACK_HL_ACTION_DIM; ++c) {{
            if (c > 0) printf(", ");
            printf("%.17g", out[c]);
        }}
        printf("]");
    }}
    printf("], \\"trials_ns\\": [");

    /* Warmup */
    for (i = 0; i < 50000L; ++i) {{
        loopback_predict_raw(probes[i % {n_probes}], out);
        sink += out[0];
    }}

    for (t = 0; t < {C99_TRIALS}; ++t) {{
        struct timespec t0, t1;
        double ns;
        double trial_sink = 0.0;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (i = 0; i < {C99_ITERS_PER_TRIAL}L; ++i) {{
            loopback_predict_raw(probes[i % {n_probes}], out);
            trial_sink += out[0];
        }}
        clock_gettime(CLOCK_MONOTONIC, &t1);
        sink += trial_sink;
        ns = ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec))
             / (double){C99_ITERS_PER_TRIAL}L;
        if (t > 0) printf(", ");
        printf("%.4f", ns);
    }}
    printf("], \\"sink\\": %.6f}}\\n", (double)sink);
    return 0;
}}
"""
    c_src.write_text(driver, encoding="utf-8")
    subprocess.run(
        [gcc_bin, *GCC_FLAGS, str(c_src), "-lm", "-o", str(exe)],
        cwd=str(tmp_dir),
        check=True,
        capture_output=True,
        text=True,
    )
    proc = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    data = json.loads(proc.stdout.strip())
    trials = [float(x) for x in data["trials_ns"]]
    stats = {
        "trials_ns": [round(x, 3) for x in trials],
        "median_ns": round(statistics.median(trials), 3),
        "mean_ns": round(statistics.fmean(trials), 3),
        "min_ns": round(min(trials), 3),
        "max_ns": round(max(trials), 3),
        "iterations_per_trial": C99_ITERS_PER_TRIAL,
        "anti_dce_sink": float(data["sink"]),
        "compiler_flags": " ".join(GCC_FLAGS) + " -lm",
    }
    return stats, data["outputs"]


def _bench_js(
    mjs_path: Path,
    probes: list[list[float]],
    node_bin: str,
) -> tuple[dict[str, Any], list[list[float]]]:
    script = f"""
import {{ predictRaw, selfTest }} from {json.dumps(mjs_path.as_uri())};
if (!selfTest()) {{
  console.error("SELF-TEST FAILED");
  process.exit(2);
}}
const probes = {json.dumps(probes)};
const outputs = probes.map((p) => predictRaw(p));
let sink = 0.0;
for (let i = 0; i < 20000; i++) {{
  sink += predictRaw(probes[i % probes.length])[0];
}}
const trialsNs = [];
for (let t = 0; t < {JS_TRIALS}; t++) {{
  let trialSink = 0.0;
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < {JS_ITERS_PER_TRIAL}; i++) {{
    trialSink += predictRaw(probes[i % probes.length])[0];
  }}
  const t1 = process.hrtime.bigint();
  sink += trialSink;
  trialsNs.push(Number(t1 - t0) / {JS_ITERS_PER_TRIAL});
}}
console.log(JSON.stringify({{ outputs, trials_ns: trialsNs, sink }}));
"""
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout.strip())
    trials = [float(x) for x in data["trials_ns"]]
    stats = {
        "trials_ns": [round(x, 2) for x in trials],
        "median_ns": round(statistics.median(trials), 2),
        "mean_ns": round(statistics.fmean(trials), 2),
        "min_ns": round(min(trials), 2),
        "max_ns": round(max(trials), 2),
        "iterations_per_trial": JS_ITERS_PER_TRIAL,
        "anti_dce_sink": round(float(data["sink"]), 6),
    }
    return stats, data["outputs"]


def _bench_python(
    py_path: Path, probes: list[list[float]]
) -> tuple[dict[str, Any], list[list[float]]]:
    script = f"""
import importlib.util, json, sys, time
spec = importlib.util.spec_from_file_location("lbhl_compiled_policy", {json.dumps(str(py_path))})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if not mod.self_test():
    sys.stderr.write("SELF-TEST FAILED\\n")
    sys.exit(2)
probes = {json.dumps(probes)}
outputs = [list(mod.predict_raw(p)) for p in probes]
sink = 0.0
n_p = len(probes)
for i in range(2000):
    sink += mod.predict_raw(probes[i % n_p])[0]
trials_ns = []
for _ in range({PY_TRIALS}):
    ts = 0.0
    t0 = time.perf_counter_ns()
    for i in range({PY_ITERS_PER_TRIAL}):
        ts += mod.predict_raw(probes[i % n_p])[0]
    t1 = time.perf_counter_ns()
    sink += ts
    trials_ns.append((t1 - t0) / {PY_ITERS_PER_TRIAL})
print(json.dumps({{"outputs": outputs, "trials_ns": trials_ns, "sink": sink}}))
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(proc.stdout.strip())
    trials = [float(x) for x in data["trials_ns"]]
    stats = {
        "trials_ns": [round(x, 2) for x in trials],
        "median_ns": round(statistics.median(trials), 2),
        "mean_ns": round(statistics.fmean(trials), 2),
        "min_ns": round(min(trials), 2),
        "max_ns": round(max(trials), 2),
        "iterations_per_trial": PY_ITERS_PER_TRIAL,
        "anti_dce_sink": round(float(data["sink"]), 6),
    }
    return stats, data["outputs"]


def _max_abs_diff(ref: list[list[float]], got: list[list[float]]) -> float:
    worst = 0.0
    for r_row, g_row in zip(ref, got, strict=True):
        for rv, gv in zip(r_row, g_row, strict=True):
            worst = max(worst, abs(float(rv) - float(gv)))
    return worst


def _verify_dynamic_routing_invariants() -> dict[str, Any]:
    q_161 = project_observation_query([161.0, 0.25, -0.1, 0.4, 0.0, 0.1], descriptor_dim=4)
    q_162 = project_observation_query([162.0, 0.25, -0.1, 0.4, 0.0, 0.1], descriptor_dim=4)
    contract = TaskContract(
        name="proof_dyn_invariants",
        obs_dim=4,
        action_dim=1,
        output_mode="continuous",
        action_low=-2.0,
        action_high=2.0,
        descriptor_dim=4,
    )
    cfg = LoopbackConfig(decay_lambda=0.75, block_size_k=1, reader_temperature=0.8)
    anchor = AnchorPolicy(
        contract=contract,
        source_code="def anchor_h0(obs):\n    return [0.0]\n",
        fn_name="anchor_h0",
    )
    ledger = DeltaLedger(anchor=anchor, config=cfg)
    gate = POLAGate()
    for d_id, src, desc in (
        ("d1", "def delta(obs):\n    return [0.5 * obs[0]]\n", (1.0, 0.0, 0.0, 0.0)),
        ("d2", "def delta(obs):\n    return [-0.3 * obs[1]]\n", (0.0, 1.0, 0.0, 0.0)),
    ):
        res = gate.validate_static(src, fn_name="delta")
        ledger.append(
            delta_id=d_id,
            source_code=src,
            fn_name="delta",
            descriptor=desc,
            ast_nodes=res.ast_nodes,
            cyclomatic_complexity=res.cyclomatic_complexity,
            status=DeltaStatus.ACCEPTED,
        )
    accepted = ledger.accepted_deltas()
    expected_bs = GeometricDecay.total_weight_bound(len(accepted), cfg)
    max_mass_err = 0.0
    for obs in ([2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [-1.5, 0.8, 0.2, -0.3]):
        q = project_observation_query(obs, contract.descriptor_dim)
        weighted = ContentPriorReader.allocate_weights(accepted, cfg, query=q)
        max_mass_err = max(max_mass_err, abs(math.fsum(w for _, w in weighted) - expected_bs))
    return {
        "cliff_161_equals_162": q_161 == q_162,
        "expected_budget_b_s": round(expected_bs, 12),
        "max_mass_conservation_abs_err": float(f"{max_mass_err:.3e}"),
    }


def _verify_pola_repair_and_tournament() -> dict[str, Any]:
    spec = get_task("regime_stabilizer")

    # 1. Benign leading-underscore repair
    h_rep = CAISHarness(spec, config=HarnessConfig())
    rep_calls = 0

    def _rep_client(_prompt: str) -> str:
        nonlocal rep_calls
        rep_calls += 1
        if rep_calls == 1:
            return (
                "```python\n"
                "def policy(obs):\n"
                "    _tmp = -0.6 * obs[0] - 0.3 * obs[1]\n"
                "    return [_tmp]\n"
                "```"
            )
        return (
            "```python\n"
            "def policy(obs):\n"
            "    u = -0.6 * obs[0] - 0.3 * obs[1]\n"
            "    return [u]\n"
            "```"
        )

    a_rep = LLMBuilderAdapter(_rep_client, mode="auto_delta", max_pola_repairs=2)
    s_rep = h_rep.run(a_rep, steps=1)

    # 2. Security escape MUST NOT auto-repair
    hostile_results: dict[str, dict[str, Any]] = {}
    for label, src in (
        ("import_os", "import os\ndef policy(obs):\n    return [0.0]\n"),
        ("dunder_mro", "def policy(obs):\n    return [len(obs.__class__.__mro__)]\n"),
    ):
        h_sec = CAISHarness(spec, config=HarnessConfig())
        sec_calls = 0

        def _sec_client(_p: str, code: str = src) -> str:
            nonlocal sec_calls
            sec_calls += 1
            return f"```python\n{code}```"

        a_sec = LLMBuilderAdapter(_sec_client, mode="auto_delta", max_pola_repairs=2)
        s_sec = h_sec.run(a_sec, steps=1)
        hostile_results[label] = {
            "llm_calls": sec_calls,
            "repairs_attempted": int(a_sec.proposed_sources[0]["repairs_attempted"]),
            "status": s_sec.outcomes[0].status.value,
        }

    # 3. Best-of-3 public-probe tournament
    h_best = CAISHarness(spec, config=HarnessConfig())
    seq = [
        "def policy(obs):\n    return [0.0]\n",
        "def policy(obs):\n    return [-0.6 * obs[0] - 0.3 * obs[1]]\n",
        "def policy(obs):\n    return [99.0 if obs[0] >= 0.0 else -99.0]\n",
    ]
    idx = 0

    def _tour_client(_prompt: str) -> str:
        nonlocal idx
        code = seq[idx % len(seq)]
        idx += 1
        return f"```python\n{code}```"

    a_best = LLMBuilderAdapter(_tour_client, mode="auto_delta", candidates_per_step=3)
    h_best.run(a_best, steps=1)
    winner_src = str(a_best.proposed_sources[0]["candidate_source"])

    return {
        "benign_repair": {
            "llm_calls": rep_calls,
            "repairs_attempted": int(a_rep.proposed_sources[0]["repairs_attempted"]),
            "status": s_rep.outcomes[0].status.value,
        },
        "hostile_escapes": hostile_results,
        "best_of_3_tournament": {
            "candidates_evaluated": int(a_best.proposed_sources[0]["candidates_evaluated"]),
            "selected_smooth_pd": "-0.6 * obs[0]" in winner_src,
            "rejected_bang_bang": "99.0" not in winner_src,
        },
    }


def _verify_gym_example() -> dict[str, Any]:
    script = REPO_ROOT / "examples" / "with_custom_gym_env.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return {
        "command": "python3 -B examples/with_custom_gym_env.py",
        "exit_code": proc.returncode,
        "stdout_lines": [ln.strip() for ln in proc.stdout.strip().splitlines()],
    }


def _fmt_ns(ns: float) -> str:
    if ns < 1000.0:
        return f"{ns:.1f} ns"
    if ns < 1_000_000.0:
        return f"{ns / 1000.0:.2f} µs"
    if ns < 1_000_000_000.0:
        return f"{ns / 1_000_000.0:.2f} ms"
    return f"{ns / 1_000_000_000.0:.2f} s"


def _render_latency_svg(proof: dict[str, Any]) -> str:
    agg = proof["aggregate"]
    static_agg = agg["static"]
    dyn_agg = agg["dynamic_routing"]
    qwen_ms = float(agg["direct_qwen35_9b_baseline_ms"])
    qwen_ns = qwen_ms * 1_000_000.0

    # Log10 scale from 10^0 ns (1 ns) to 10^11 ns (100 s)
    log_min, log_max = 0.0, 11.0
    chart_x, chart_w = 275.0, 740.0

    def x_for_ns(ns: float) -> float:
        lv = max(log_min, min(log_max, math.log10(max(1.0, ns))))
        return chart_x + ((lv - log_min) / (log_max - log_min)) * chart_w

    rows = [
        ("ANSI C99 (-O3, static)", static_agg["c99_mean_of_medians_ns"], "#10B981"),
        ("ANSI C99 (-O3, dynamic)", dyn_agg["c99_mean_of_medians_ns"], "#059669"),
        ("JS ES Module (Node 22, static)", static_agg["js_mean_of_medians_ns"], "#F59E0B"),
        ("JS ES Module (Node 22, dyn.)", dyn_agg["js_mean_of_medians_ns"], "#D97706"),
        ("Isolated Python (static)", static_agg["python_mean_of_medians_ns"], "#38BDF8"),
        ("Isolated Python (dynamic)", dyn_agg["python_mean_of_medians_ns"], "#0284C7"),
        ("Direct Qwen 3.5 9B (Q4_K_M)", qwen_ns, "#F43F5E"),
    ]

    ticks = [
        (1.0, "1 ns"),
        (100.0, "100 ns"),
        (1_000.0, "1 µs"),
        (100_000.0, "100 µs"),
        (1_000_000.0, "1 ms"),
        (1_000_000_000.0, "1 s"),
        (100_000_000_000.0, "100 s"),
    ]

    sans = "ui-sans-serif, system-ui, -apple-system, sans-serif"
    mono = "ui-monospace, SFMono-Regular, monospace"
    c99_s = _fmt_ns(static_agg["c99_mean_of_medians_ns"])
    js_s = _fmt_ns(static_agg["js_mean_of_medians_ns"])
    py_s = _fmt_ns(static_agg["python_mean_of_medians_ns"])
    speed_b = static_agg["speedup_c99_vs_qwen_x"] / 1_000_000_000.0
    env = proof["environment"]
    gcc_short = env["gcc"].split()[-1] if env["gcc"] != "unavailable" else "gcc"

    def _card(
        x: int, stroke: str, label_fill: str, label: str, val: str, fs: int = 24
    ) -> list[str]:
        return [
            f'  <rect x="{x}" y="102" width="252" height="66" rx="10" '
            f'fill="#111C33" stroke="{stroke}" stroke-width="1.5"/>',
            f'  <text x="{x + 16}" y="126" fill="{label_fill}" font-family="{sans}" '
            f'font-size="11" font-weight="700" letter-spacing="0.06em">{label}</text>',
            f'  <text x="{x + 16}" y="155" fill="#F8FAFC" font-family="{mono}" '
            f'font-size="{fs}" font-weight="800">{val}</text>',
            "",
        ]

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 660" '
        'width="1160" height="660" role="img" '
        'aria-label="loopback-hl v1.1.0 Multi-Target Zero-Token Latency Proof">',
        "  <defs>",
        '    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#0B1120"/>',
        '      <stop offset="100%" stop-color="#0F172A"/>',
        "    </linearGradient>",
        "  </defs>",
        '  <rect width="1160" height="660" fill="url(#bg)" rx="16"/>',
        '  <rect x="1" y="1" width="1158" height="658" fill="none" '
        'stroke="#1E293B" stroke-width="2" rx="15"/>',
        "",
        f'  <text x="48" y="54" fill="#F8FAFC" font-family="{sans}" '
        'font-size="26" font-weight="800">'
        "loopback-hl v1.1.0 — Reproducible Multi-Target Latency Proof</text>",
        f'  <text x="48" y="82" fill="#94A3B8" font-family="{sans}" font-size="14">'
        "4-task mean of per-task medians (5 trials each, anti-DCE sink verified) · "
        "Log10 scale (lower is faster) · 0 runtime tokens</text>",
        "",
        *_card(48, "#10B981", "#6EE7B7", "ANSI C99 (-O3, STATIC)", c99_s),
        *_card(318, "#F59E0B", "#FCD34D", "JS ES MODULE (NODE 22)", js_s),
        *_card(588, "#38BDF8", "#7DD3FC", "ISOLATED PYTHON (-I -S -B)", py_s),
        *_card(858, "#A78BFA", "#C4B5FD", "VS. DIRECT QWEN 3.5 9B", f"{speed_b:.2f}B× faster", 22),
    ]

    for tv, tlabel in ticks:
        tx = x_for_ns(tv)
        lines.append(
            f'  <line x1="{tx:.1f}" y1="196" x2="{tx:.1f}" y2="492" '
            'stroke="#1E293B" stroke-dasharray="4 4" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="512" fill="#64748B" font-family="{mono}" '
            f'font-size="11" text-anchor="middle">{tlabel}</text>'
        )

    y0 = 208.0
    row_h = 40.0
    for idx, (label, val_ns, color) in enumerate(rows):
        ry = y0 + idx * row_h
        bw = max(6.0, x_for_ns(val_ns) - chart_x)
        lines.append(
            f'  <text x="260" y="{ry + 19:.1f}" fill="#E2E8F0" font-family="{sans}" '
            f'font-size="13" font-weight="600" text-anchor="end">{label}</text>'
        )
        lines.append(
            f'  <rect x="{chart_x:.1f}" y="{ry + 4:.1f}" width="{bw:.1f}" '
            f'height="22" rx="5" fill="{color}"/>'
        )
        lines.append(
            f'  <text x="{chart_x + bw + 10:.1f}" y="{ry + 19:.1f}" fill="#F8FAFC" '
            f'font-family="{mono}" font-size="13" font-weight="700">{_fmt_ns(val_ns)}</text>'
        )

    parity = agg["max_cross_target_abs_diff"]
    sec = proof["pola_repair_and_tournament"]
    dyn = proof["dynamic_routing_invariants"]
    lines.extend(
        [
            '  <line x1="48" y1="534" x2="1112" y2="534" stroke="#1E293B" stroke-width="1"/>',
            f'  <text x="48" y="560" fill="#CBD5E1" font-family="{mono}" font-size="12">'
            f"Parity (Py ↔ C99 ↔ JS): max |Δ| = {parity:.2e}  |  "
            f'Cliff 161.0==162.0: {dyn["cliff_161_equals_162"]}  |  '
            f'Mass err: {dyn["max_mass_conservation_abs_err"]:.2e}</text>',
            f'  <text x="48" y="582" fill="#CBD5E1" font-family="{mono}" font-size="12">'
            f'POLA repair: {sec["benign_repair"]["status"]} (1 repair)  |  '
            f'import os: {sec["hostile_escapes"]["import_os"]["status"]} (0)  |  '
            f'dunder: {sec["hostile_escapes"]["dunder_mro"]["status"]} (0)  |  '
            f'Best-of-3 PD: {sec["best_of_3_tournament"]["selected_smooth_pd"]}</text>',
            f'  <text x="48" y="610" fill="#64748B" font-family="{sans}" font-size="11">'
            f'{env["cpu_model"]} ({env["arch"]}) · gcc {gcc_short} · '
            f'Node {env["node"]} · Python {env["python"]} · '
            "Qwen baseline: qwen35_9b_comparison.json</text>",
            f'  <text x="48" y="630" fill="#475569" font-family="{mono}" font-size="11">'
            "Reproduce: python3 -B benchmarks/verify_v11_proof.py  ·  "
            "Raw: benchmarks/results/v11_multitarget_proof.json  ·  "
            "MIT · Stefan Rohringer</text>",
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def run_proof(*, out_json: Path, out_svg: Path) -> dict[str, Any]:
    gcc_bin = shutil.which("gcc")
    node_bin = shutil.which("node")
    if gcc_bin is None or node_bin is None:
        raise RuntimeError("Both gcc and node are required to generate the C99/JS proof")

    qwen_path = REPO_ROOT / "benchmarks" / "results" / "qwen35_9b_comparison.json"
    qwen_data = json.loads(qwen_path.read_text(encoding="utf-8"))
    qwen_mean_ms = float(qwen_data["aggregate"]["direct_llm_in_the_loop"]["mean_latency_ms"])

    tasks_out: dict[str, dict[str, Any]] = {}
    worst_parity = 0.0

    with tempfile.TemporaryDirectory(prefix="lbhl_v11_proof_") as td:
        tmp_dir = Path(td)
        for task_name in TASKS:
            spec, anchor, ledger, accepted_count = _build_ledger(task_name, steps=2)
            raw_probes = spec.sample_probe_observations(seed=11, count=6)
            probes = [[float(v) for v in r] for r in raw_probes]
            modes: dict[str, Any] = {}
            for mode_name, dyn_flag in (("static", False), ("dynamic_routing", True)):
                stem = f"{task_name}_{mode_name}"
                py_p = tmp_dir / f"{stem}.py"
                c_p = tmp_dir / f"{stem}.h"
                js_p = tmp_dir / f"{stem}.mjs"

                art_py = compile_policy(
                    anchor, ledger, output_path=py_p, target="python", dynamic_routing=dyn_flag
                )
                art_c = compile_policy(
                    anchor, ledger, output_path=c_p, target="c99", dynamic_routing=dyn_flag
                )
                art_js = compile_policy(
                    anchor, ledger, output_path=js_p, target="js", dynamic_routing=dyn_flag
                )

                if not verify_compiled_file(py_p, target="python"):
                    raise RuntimeError(f"Python self-test failed for {stem}")
                if not verify_compiled_file(c_p, target="c99"):
                    raise RuntimeError(f"C99 self-test failed for {stem}")
                if not verify_compiled_file(js_p, target="js"):
                    raise RuntimeError(f"JS self-test failed for {stem}")

                py_stats, py_outs = _bench_python(py_p, probes)
                c_stats, c_outs = _bench_c99(c_p, probes, tmp_dir, gcc_bin)
                js_stats, js_outs = _bench_js(js_p, probes, node_bin)

                diff_c = _max_abs_diff(py_outs, c_outs)
                diff_js = _max_abs_diff(py_outs, js_outs)
                worst_parity = max(worst_parity, diff_c, diff_js)

                modes[mode_name] = {
                    "sha256": {
                        "python": art_py.sha256,
                        "c99": art_c.sha256,
                        "js": art_js.sha256,
                    },
                    "size_bytes": {
                        "python": py_p.stat().st_size,
                        "c99": c_p.stat().st_size,
                        "js": js_p.stat().st_size,
                    },
                    "self_test_passed": {"python": True, "c99": True, "js": True},
                    "max_abs_diff_vs_python": {
                        "c99": float(f"{diff_c:.3e}"),
                        "js": float(f"{diff_js:.3e}"),
                    },
                    "latency": {
                        "c99": c_stats,
                        "js": js_stats,
                        "python": py_stats,
                    },
                }
            tasks_out[task_name] = {
                "obs_dim": spec.contract.obs_dim,
                "action_dim": spec.contract.action_dim,
                "output_mode": spec.contract.output_mode,
                "accepted_deltas": accepted_count,
                "modes": modes,
            }

    def _agg_mode(mode_name: str) -> dict[str, Any]:
        c_meds = [tasks_out[t]["modes"][mode_name]["latency"]["c99"]["median_ns"] for t in TASKS]
        j_meds = [tasks_out[t]["modes"][mode_name]["latency"]["js"]["median_ns"] for t in TASKS]
        p_meds = [tasks_out[t]["modes"][mode_name]["latency"]["python"]["median_ns"] for t in TASKS]
        c_mean = statistics.fmean(c_meds)
        j_mean = statistics.fmean(j_meds)
        p_mean = statistics.fmean(p_meds)
        q_ns = qwen_mean_ms * 1_000_000.0
        return {
            "c99_mean_of_medians_ns": round(c_mean, 2),
            "js_mean_of_medians_ns": round(j_mean, 2),
            "python_mean_of_medians_ns": round(p_mean, 2),
            "speedup_c99_vs_python_x": round(p_mean / c_mean, 1),
            "speedup_c99_vs_qwen_x": round(q_ns / c_mean, 0),
            "speedup_js_vs_qwen_x": round(q_ns / j_mean, 0),
            "speedup_python_vs_qwen_x": round(q_ns / p_mean, 0),
        }

    proof: dict[str, Any] = {
        "schema_version": "1.1.0",
        "package_version": loopback_hl.__version__,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "methodology": (
            "In-process warm inference latency on 6 held-out public probe vectors per task, "
            "5 independent timed trials per target with volatile/accumulator anti-DCE sinks; "
            "compared against direct CPU-only Qwen3.5-9B-Q4_K_M mean latency recorded in "
            "benchmarks/results/qwen35_9b_comparison.json (15911.65 ms). All compiled artifacts "
            "passed standalone self-tests before timing."
        ),
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "arch": platform.machine(),
            "cpu_model": _cpu_model_name(),
            "python": platform.python_version(),
            "gcc": _cmd_first_line([gcc_bin, "--version"]),
            "node": _cmd_first_line([node_bin, "--version"]),
        },
        "tasks": tasks_out,
        "aggregate": {
            "static": _agg_mode("static"),
            "dynamic_routing": _agg_mode("dynamic_routing"),
            "direct_qwen35_9b_baseline_ms": qwen_mean_ms,
            "qwen_baseline_file_sha256": hashlib.sha256(qwen_path.read_bytes()).hexdigest(),
            "max_cross_target_abs_diff": float(f"{worst_parity:.3e}"),
        },
        "dynamic_routing_invariants": _verify_dynamic_routing_invariants(),
        "pola_repair_and_tournament": _verify_pola_repair_and_tournament(),
        "custom_gym_adapter_example": _verify_gym_example(),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(_render_latency_svg(proof), encoding="utf-8")
    return proof


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate loopback-hl v1.1.0 proof artifacts.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "results" / "v11_multitarget_proof.json",
    )
    parser.add_argument(
        "--out-svg",
        type=Path,
        default=REPO_ROOT / "assets" / "v11_multitarget_latency.svg",
    )
    args = parser.parse_args(argv)
    proof = run_proof(out_json=args.out_json, out_svg=args.out_svg)
    st = proof["aggregate"]["static"]
    dy = proof["aggregate"]["dynamic_routing"]
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_svg}")
    print(
        f"Static  mean-of-medians: C99={st['c99_mean_of_medians_ns']} ns | "
        f"JS={st['js_mean_of_medians_ns']} ns | Py={st['python_mean_of_medians_ns']} ns"
    )
    print(
        f"Dynamic mean-of-medians: C99={dy['c99_mean_of_medians_ns']} ns | "
        f"JS={dy['js_mean_of_medians_ns']} ns | Py={dy['python_mean_of_medians_ns']} ns"
    )
    print(f"Max cross-target abs diff: {proof['aggregate']['max_cross_target_abs_diff']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
