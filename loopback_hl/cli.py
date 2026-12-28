"""Unified command-line interface for loopback-hl (``python3 -m loopback_hl`` / ``loopback-hl``)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from loopback_hl import __version__
from loopback_hl.audit import PerturbationAuditor, PerturbationConfig
from loopback_hl.compiler import compile_policy, verify_compiled_file
from loopback_hl.core import DeltaLedger, GeometricDecay, LoopbackConfig
from loopback_hl.harness import (
    BuilderProtocol,
    CAISHarness,
    DeltaProposal,
    HarnessConfig,
    POLAGate,
    SequenceBuilder,
)
from loopback_hl.llm import (
    BuilderMode,
    LLMBuilderAdapter,
    create_llm_client,
    resolve_any_task,
    run_llm_head_to_head,
)
from loopback_hl.targets import normalize_compile_target
from loopback_hl.tasks import get_task, list_tasks

__all__ = ["build_parser", "main"]


def _emit_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, allow_nan=False), flush=True)


def _cmd_list_tasks(args: argparse.Namespace) -> int:
    items: list[dict[str, Any]] = []
    for name in list_tasks():
        spec = get_task(name)
        c = spec.contract
        items.append(
            {
                "name": c.name,
                "obs_dim": c.obs_dim,
                "action_dim": c.action_dim,
                "output_mode": c.output_mode,
                "descriptor_dim": c.descriptor_dim,
                "description": c.description,
            }
        )
    if args.json:
        _emit_json({"tasks": items})
    else:
        for item in items:
            print(
                f"{item['name']} (obs_dim={item['obs_dim']}, "
                f"action_dim={item['action_dim']}, mode={item['output_mode']}): "
                f"{item['description']}"
            )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.steps < 0:
        raise ValueError(f"--steps must be >= 0, got {args.steps}")
    if not math.isfinite(args.decay_lambda) or not (0.0 < args.decay_lambda <= 1.0):
        raise ValueError(f"--decay-lambda must be in (0.0, 1.0], got {args.decay_lambda}")

    spec = resolve_any_task(args.task)
    lb_cfg = LoopbackConfig(decay_lambda=float(args.decay_lambda))
    h_cfg = HarnessConfig(
        max_consecutive_failures=max(5, args.steps + 1),
        loopback_config=lb_cfg,
        train_seed=int(args.seed),
        probe_seed=int(args.seed),
    )
    harness = CAISHarness(spec, config=h_cfg)
    llm_telemetry: dict[str, Any] | None = None
    builder: BuilderProtocol
    if getattr(args, "llm_url", None):
        client = create_llm_client(
            api_url=str(args.llm_url),
            model=getattr(args, "llm_model", None),
            api_key_env=getattr(args, "llm_api_key_env", None),
            timeout_s=float(getattr(args, "llm_timeout", 180.0)),
            enable_thinking=bool(getattr(args, "enable_thinking", False)),
        )
        bmode: BuilderMode = (
            "raw_delta"
            if getattr(args, "builder_mode", "auto_delta") == "raw_delta"
            else "auto_delta"
        )
        builder = LLMBuilderAdapter(
            client,
            mode=bmode,
            decay_lambda=float(args.decay_lambda),
            max_pola_repairs=int(getattr(args, "pola_repairs", 0)),
            candidates_per_step=int(getattr(args, "candidates", 1)),
        )
        summary = harness.run(builder, steps=int(args.steps))
        llm_telemetry = client.telemetry_summary()
    else:
        proposals = spec.default_candidate_proposals("loopback_demo")
        builder = SequenceBuilder(proposals, cycle=True)
        summary = harness.run(builder, steps=int(args.steps))

    ledger_out_str: str | None = None
    if args.ledger_out:
        ledger_path = Path(args.ledger_out)
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        harness.ledger.save(ledger_path)
        ledger_out_str = str(ledger_path)

    compile_out_str: str | None = None
    compiled_verified: bool | None = None
    if args.compile_out:
        comp_path = Path(args.compile_out)
        compile_policy(
            harness.ledger.anchor,
            harness.ledger,
            config=lb_cfg,
            latest_audit=summary.final_audit,
            output_path=comp_path,
            target=getattr(args, "target", "python"),
            dynamic_routing=bool(getattr(args, "dynamic_routing", False)),
        )
        compile_out_str = str(comp_path)
        compiled_verified = verify_compiled_file(
            comp_path,
            target=getattr(args, "target", "python"),
        )

    payload = summary.to_dict()
    payload["seed"] = int(args.seed)
    payload["decay_lambda"] = float(args.decay_lambda)
    payload["ledger_out"] = ledger_out_str
    payload["compile_out"] = compile_out_str
    payload["compiled_self_test"] = compiled_verified
    if llm_telemetry is not None:
        payload["llm_telemetry"] = llm_telemetry

    if args.json:
        _emit_json(payload)
    else:
        print(
            f"Task: {summary.task_name} | steps={summary.steps_executed} | "
            f"accepted={summary.accepted_count} | rejected={summary.rejected_count}"
        )
        print(
            f"Train score: {summary.initial_train_score:.4f} -> {summary.final_train_score:.4f} | "
            f"Robustness: {summary.initial_audit.robustness_score:.4f} -> "
            f"{summary.final_audit.robustness_score:.4f}"
        )
        if llm_telemetry is not None:
            print(
                f"LLM: {llm_telemetry['model']} | calls={llm_telemetry['calls']} | "
                f"tokens={llm_telemetry['total_tokens']} | "
                f"mean_latency={llm_telemetry['mean_latency_s']:.2f}s"
            )
        if ledger_out_str:
            print(f"Saved verified ledger: {ledger_out_str}")
        if compile_out_str:
            print(f"Compiled standalone policy: {compile_out_str}")
    return 0


def _load_verified_ledger(path_str: str) -> DeltaLedger:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Ledger file does not exist: {path}")
    ledger = DeltaLedger.load(path)
    if not ledger.verify_integrity(strict=True):
        raise ValueError(f"Ledger integrity check failed for {path}")
    return ledger


def _cmd_audit(args: argparse.Namespace) -> int:
    ledger = _load_verified_ledger(args.ledger)
    task_name = args.task if args.task else ledger.anchor.contract.name
    spec = get_task(task_name)

    seed_offset = int(args.seed) * 1000
    if seed_offset == 0:
        p_cfg = PerturbationConfig()
    else:
        p_cfg = PerturbationConfig(
            held_out_seeds=tuple(101 + i + seed_offset for i in range(4)),
            shifted_seeds=tuple(201 + i + seed_offset for i in range(4)),
        )
    auditor = PerturbationAuditor(spec, config=p_cfg)
    report = auditor.audit(ledger)
    payload = {
        "task_name": task_name,
        "ledger_head_hash": ledger.head_hash(),
        "accepted_deltas": len(ledger.accepted_deltas()),
        **report.to_dict(),
    }
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"Audit [{task_name}] passed={report.passed} "
            f"clean={report.clean_score:.4f} robustness={report.robustness_score:.4f} "
            f"gap={report.brittleness_gap:.4f}"
        )
        for k, v in report.class_scores.items():
            print(f"  {k}: {v:.4f}")
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    ledger = _load_verified_ledger(args.ledger)
    cfg = ledger.config
    if args.decay_lambda is not None:
        lam = float(args.decay_lambda)
        if not math.isfinite(lam) or not (0.0 < lam <= 1.0):
            raise ValueError(f"--decay-lambda must be in (0.0, 1.0], got {lam}")
        cfg = LoopbackConfig(
            decay_lambda=lam,
            block_size_k=cfg.block_size_k,
            reader_temperature=cfg.reader_temperature,
            rms_eps=cfg.rms_eps,
            max_active_deltas=cfg.max_active_deltas,
            max_total_complexity=cfg.max_total_complexity,
        )
    out_path = Path(args.out)
    target_canon = normalize_compile_target(str(getattr(args, "target", "python")))
    dyn_opt = bool(getattr(args, "dynamic_routing", False))
    artifact = compile_policy(
        ledger.anchor,
        ledger,
        config=cfg,
        output_path=out_path,
        target=target_canon,
        dynamic_routing=dyn_opt,
    )
    self_test_ok = verify_compiled_file(out_path, target=target_canon)
    if not self_test_ok:
        raise RuntimeError(f"Compiled policy self-test failed for {out_path}")

    payload = {
        "ok": True,
        "output_path": str(out_path),
        "target": artifact.target,
        "dynamic_routing": artifact.dynamic_routing,
        "sha256": artifact.sha256,
        "decay_lambda": cfg.decay_lambda,
        "active_delta_ids": list(artifact.active_delta_ids),
        "weights": list(artifact.weights),
        "self_test_passed": self_test_ok,
    }
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"Compiled {len(artifact.active_delta_ids)} active deltas "
            f"(target={artifact.target}, dynamic={artifact.dynamic_routing}, "
            f"lambda={cfg.decay_lambda}) -> {out_path} [sha256={artifact.sha256[:16]}...]"
        )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    ledger = _load_verified_ledger(args.ledger)
    active = ledger.active_weighted_deltas()
    accepted = ledger.accepted_deltas()
    weight_bound = GeometricDecay.total_weight_bound(len(accepted), ledger.config)
    payload = {
        "ok": True,
        "integrity": True,
        "task_name": ledger.anchor.contract.name,
        "anchor_fn_name": ledger.anchor.fn_name,
        "anchor_sha256": ledger.anchor.sha256,
        "genesis_hash": ledger.genesis_hash(),
        "head_hash": ledger.head_hash(),
        "decay_lambda": ledger.config.decay_lambda,
        "total_records": len(ledger.records),
        "accepted_count": len(accepted),
        "active_count": len(active),
        "total_weight_bound": weight_bound,
        "active_complexity": ledger.active_complexity(),
        "remaining_complexity_budget": ledger.remaining_complexity_budget(),
        "active_deltas": [
            {
                "delta_id": rec.delta_id,
                "step": rec.step,
                "fn_name": rec.fn_name,
                "sha256": rec.sha256,
                "weight": float(w),
                "cyclomatic_complexity": rec.cyclomatic_complexity,
                "robustness_score": rec.robustness_score,
            }
            for rec, w in active
        ],
    }
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"Ledger [{payload['task_name']}] integrity=OK records={payload['total_records']} "
            f"accepted={payload['accepted_count']} active={payload['active_count']} "
            f"head={ledger.head_hash()[:16]}..."
        )
        print(f"Anchor SHA-256: {payload['anchor_sha256']}")
    return 0


def _cmd_verify_security(args: argparse.Namespace) -> int:
    gate = POLAGate()
    selftest = gate.sandbox_selftest()
    spec = get_task("quantized_corridor")
    probes = spec.sample_probe_observations(seed=0, count=2)

    attack_checks = {
        "dunder_subclasses_blocked": not gate.validate_static(
            "def delta(obs):\n    return [float(len(().__class__.__subclasses__()))]\n"
        ).passed,
        "str_format_blocked": not gate.validate_static(
            "def delta(obs):\n    return [float(len('{0.__class__}'.format(())))]\n"
        ).passed,
        "import_blocked": not gate.validate_static(
            "import os\ndef delta(obs):\n    return [0.0]\n"
        ).passed,
        "determinism_dual_run_ok": gate.validate_and_probe(
            DeltaProposal("def delta(obs):\n    return [0.0 for val in obs]\n"),
            spec.contract,
            probes,
        ).passed,
    }
    worker_ok = bool(
        selftest.get("layers", {}).get("rlimits")
        and selftest.get("layers", {}).get("audit_hook")
        and selftest.get("probes", {}).get("environment_empty")
        and selftest.get("probes", {}).get("open_denied")
    )
    all_passed = all(attack_checks.values()) and worker_ok
    payload = {
        "passed": all_passed,
        "ok": all_passed,
        "all_passed": all_passed,
        "verified": all_passed,
        "layers": {
            "L1_static_caps": True,
            "L2_ast_allowlist": True,
            "L3_attenuated_builtins_and_audithook": bool(
                selftest.get("layers", {}).get("audit_hook")
            ),
            "L4_isolated_subprocess": bool(
                selftest.get("probes", {}).get("environment_empty")
            ),
            "L5_os_containment": selftest.get("layers", {}),
            "L6_dual_run_determinism": attack_checks["determinism_dual_run_ok"],
        },
        "worker_probes": selftest.get("probes", {}),
        "static_and_probe_checks": attack_checks,
    }
    if args.json:
        _emit_json(payload)
    else:
        status_word = "PASSED" if all_passed else "FAILED"
        print(f"POLA 6-Layer Security Verification: {status_word}")
        for k, v in payload["static_and_probe_checks"].items():
            print(f"  {k}: {v}")
        for k, v in payload["worker_probes"].items():
            print(f"  worker.{k}: {v}")
    return 0 if all_passed else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    if args.seeds < 1:
        raise ValueError(f"--seeds must be >= 1, got {args.seeds}")
    if args.steps < 1:
        raise ValueError(f"--steps must be >= 1, got {args.steps}")

    from loopback_hl.benchmarking import execute_benchmark_suite

    out_json_path = Path(args.out_json) if args.out_json else None
    plots_dir_path = Path(args.plots_dir) if args.plots_dir else None
    result = execute_benchmark_suite(
        num_seeds=int(args.seeds),
        steps=int(args.steps),
        out_json=out_json_path,
        plots_dir=plots_dir_path,
    )
    if args.json:
        _emit_json(result)
    else:
        print(
            f"Completed benchmark suite: seeds={args.seeds}, steps={args.steps}, "
            f"tasks={len(result.get('tasks', {}))}"
        )
        if out_json_path is not None:
            print(f"Wrote JSON: {out_json_path}")
        if plots_dir_path is not None:
            print(f"Wrote SVG/PNG charts: {plots_dir_path}")
    return 0


def _cmd_llm_compare(args: argparse.Namespace) -> int:
    if args.steps < 1:
        raise ValueError(f"--steps must be >= 1, got {args.steps}")
    if not math.isfinite(args.decay_lambda) or not (0.0 < args.decay_lambda <= 1.0):
        raise ValueError(f"--decay-lambda must be in (0.0, 1.0], got {args.decay_lambda}")

    task_names = [t.strip() for t in str(args.tasks).split(",") if t.strip()]
    if not task_names:
        task_names = list(list_tasks())

    client = create_llm_client(
        api_url=str(args.llm_url),
        model=args.llm_model,
        api_key_env=args.llm_api_key_env,
        timeout_s=float(args.llm_timeout),
        enable_thinking=bool(args.enable_thinking),
    )
    compile_dir = Path(args.compile_dir) if args.compile_dir else None
    bmode: BuilderMode = (
        "raw_delta" if getattr(args, "builder_mode", "auto_delta") == "raw_delta" else "auto_delta"
    )
    report = run_llm_head_to_head(
        task_names,
        client,
        steps=int(args.steps),
        seed=int(args.seed),
        decay_lambda=float(args.decay_lambda),
        builder_mode=bmode,
        max_pola_repairs=int(getattr(args, "pola_repairs", 0)),
        candidates_per_step=int(getattr(args, "candidates", 1)),
        measure_direct_llm=not bool(args.skip_direct),
        direct_probes=int(args.direct_probes),
        compile_dir=compile_dir,
    )
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if args.json:
        _emit_json(report)
    else:
        agg = report["aggregate"]
        wo = agg["without_loopback_hl"]
        wi = agg["with_loopback_hl"]
        print(
            f"LLM Head-to-Head [{report['model']}] tasks={agg['tasks_evaluated']} "
            f"steps={report['steps_per_task']}"
        )
        print(
            f"  WITHOUT loopback-hl (Naive Overwrite): clean={wo['mean_clean_score']:.4f} "
            f"robustness={wo['mean_robustness_score']:.4f} "
            f"worst={wo['mean_worst_class_score']:.4f} gap={wo['mean_brittleness_gap']:+.4f}"
        )
        print(
            f"  WITH loopback-hl    (CAIS + POLA):     clean={wi['mean_clean_score']:.4f} "
            f"robustness={wi['mean_robustness_score']:.4f} "
            f"worst={wi['mean_worst_class_score']:.4f} gap={wi['mean_brittleness_gap']:+.4f} "
            f"latency={wi['mean_compiled_latency_us']:.2f}us tokens=0"
        )
        if args.out_json:
            print(f"Wrote comparison JSON: {args.out_json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the root ``loopback-hl`` CLI parser and all subcommands."""
    parser = argparse.ArgumentParser(
        prog="loopback-hl",
        description=(
            "loopback-hl: Loopback residual decay, Heuristic Learning, and CAIS "
            "role-separated harnesses for verified zero-token policies."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"loopback-hl {__version__}",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_lt = sub.add_parser("list-tasks", help="List built-in deterministic benchmark tasks.")
    p_lt.add_argument("--json", action="store_true", help="Output RFC 8259 JSON.")
    p_lt.set_defaults(handler=_cmd_list_tasks)

    p_run = sub.add_parser("run", help="Run the 3-role CAIS synthesis loop on a task.")
    p_run.add_argument("--task", required=True, help="Task name (see list-tasks).")
    p_run.add_argument("--steps", type=int, default=4, help="Number of synthesis steps.")
    p_run.add_argument("--seed", type=int, default=0, help="Deterministic public seed.")
    p_run.add_argument(
        "--decay-lambda",
        type=float,
        default=0.75,
        help="Loopback geometric decay factor lambda in (0.0, 1.0].",
    )
    p_run.add_argument("--ledger-out", type=str, default=None, help="Path to write ledger JSON.")
    p_run.add_argument(
        "--compile-out",
        type=str,
        default=None,
        help="Path to write standalone compiled policy (.py, .h, or .mjs).",
    )
    p_run.add_argument(
        "--target",
        choices=("python", "py", "c99", "c", "js", "mjs"),
        default="python",
        help="Compilation target language for --compile-out (default: python).",
    )
    p_run.add_argument(
        "--dynamic-routing",
        action="store_true",
        help="Embed live state-conditioned ContentPriorReader routing in compiled output.",
    )
    p_run.add_argument(
        "--llm-url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible / Ollama / llama-server URL to drive the Builder role.",
    )
    p_run.add_argument(
        "--llm-model",
        type=str,
        default="qwen3.5-9b",
        help="Model identifier for --llm-url (default: qwen3.5-9b).",
    )
    p_run.add_argument(
        "--llm-api-key-env",
        type=str,
        default=None,
        help="Optional environment variable name holding a Bearer API key.",
    )
    p_run.add_argument(
        "--llm-timeout",
        type=float,
        default=180.0,
        help="HTTP timeout in seconds per LLM completion call.",
    )
    p_run.add_argument(
        "--builder-mode",
        choices=("auto_delta", "raw_delta"),
        default="auto_delta",
        help="LLM synthesis mode: auto_delta (exact convex EMA wrapper) or raw_delta.",
    )
    p_run.add_argument(
        "--pola-repairs",
        type=int,
        default=0,
        help="Max benign static-lint self-repair retries per LLM candidate (default: 0).",
    )
    p_run.add_argument(
        "--candidates",
        type=int,
        default=1,
        help="Best-of-N public-probe tournament candidates per LLM step (default: 1).",
    )
    p_run.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable reasoning <think> blocks on thinking-capable LLMs (disabled by default).",
    )
    p_run.add_argument("--json", action="store_true", help="Output RFC 8259 JSON.")
    p_run.set_defaults(handler=_cmd_run)

    p_aud = sub.add_parser("audit", help="Run 5-class perturbation audit on a saved ledger.")
    p_aud.add_argument("--ledger", required=True, help="Path to saved DeltaLedger JSON.")
    p_aud.add_argument("--task", default=None, help="Optional task name override.")
    p_aud.add_argument("--seed", type=int, default=0, help="Audit seed offset (default 0).")
    p_aud.add_argument("--json", action="store_true", help="Output RFC 8259 JSON.")
    p_aud.set_defaults(handler=_cmd_audit)

    p_comp = sub.add_parser(
        "compile",
        help="Compile a verified DeltaLedger into a zero-token .py, .h (C99), or .mjs artifact.",
    )
    p_comp.add_argument("--ledger", required=True, help="Path to saved DeltaLedger JSON.")
    p_comp.add_argument("--out", required=True, help="Output path (.py, .h, or .mjs).")
    p_comp.add_argument(
        "--target",
        choices=("python", "py", "c99", "c", "js", "mjs"),
        default="python",
        help="Target language: python (default), c99, or js.",
    )
    p_comp.add_argument(
        "--dynamic-routing",
        action="store_true",
        help="Embed live state-conditioned ContentPriorReader routing in compiled output.",
    )
    p_comp.add_argument(
        "--decay-lambda",
        type=float,
        default=None,
        help="Optional Loopback decay_lambda override in (0.0, 1.0].",
    )
    p_comp.add_argument("--json", action="store_true", help="Output RFC 8259 JSON.")
    p_comp.set_defaults(handler=_cmd_compile)

    p_insp = sub.add_parser("inspect", help="Verify hash chain and inspect a saved DeltaLedger.")
    p_insp.add_argument("--ledger", required=True, help="Path to saved DeltaLedger JSON.")
    p_insp.add_argument("--json", action="store_true", help="Output RFC 8259 JSON.")
    p_insp.set_defaults(handler=_cmd_inspect)

    p_sec = sub.add_parser(
        "verify-security",
        help="Actively verify all 6 POLA defense layers on the current host.",
    )
    p_sec.add_argument("--json", action="store_true", help="Output RFC 8259 JSON.")
    p_sec.set_defaults(handler=_cmd_verify_security)

    p_bench = sub.add_parser(
        "benchmark",
        help="Run multi-seed benchmark suite across tasks/methods and emit SVG/PNG plots.",
    )
    p_bench.add_argument("--seeds", type=int, default=5, help="Number of seeds (>= 1).")
    p_bench.add_argument("--steps", type=int, default=5, help="Number of steps per run (>= 1).")
    p_bench.add_argument(
        "--out-json",
        type=str,
        default="benchmarks/results/latest_benchmark.json",
        help="Output benchmark JSON path.",
    )
    p_bench.add_argument(
        "--plots-dir",
        type=str,
        default="assets",
        help="Directory for generated SVG and PNG charts.",
    )
    p_bench.add_argument("--json", action="store_true", help="Output RFC 8259 JSON.")
    p_bench.set_defaults(handler=_cmd_benchmark)

    p_lcmp = sub.add_parser(
        "llm-compare",
        help="Run a live head-to-head WITHOUT vs. WITH loopback-hl comparison using a real LLM.",
    )
    p_lcmp.add_argument(
        "--llm-url",
        required=True,
        help="OpenAI-compatible / Ollama / llama-server URL (e.g. http://127.0.0.1:18080/v1/chat/completions).",
    )
    p_lcmp.add_argument("--llm-model", type=str, default="qwen3.5-9b", help="Model name.")
    p_lcmp.add_argument(
        "--llm-api-key-env",
        type=str,
        default=None,
        help="Optional env var name holding an API key.",
    )
    p_lcmp.add_argument(
        "--llm-timeout",
        type=float,
        default=180.0,
        help="HTTP timeout in seconds per completion call.",
    )
    p_lcmp.add_argument(
        "--builder-mode",
        choices=("auto_delta", "raw_delta"),
        default="auto_delta",
        help="LLM synthesis mode: auto_delta (default) or raw_delta.",
    )
    p_lcmp.add_argument(
        "--pola-repairs",
        type=int,
        default=0,
        help="Max benign static-lint self-repair retries per LLM candidate (default: 0).",
    )
    p_lcmp.add_argument(
        "--candidates",
        type=int,
        default=1,
        help="Best-of-N public-probe tournament candidates per LLM step (default: 1).",
    )
    p_lcmp.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable reasoning <think> blocks on thinking-capable LLMs.",
    )
    p_lcmp.add_argument(
        "--tasks",
        type=str,
        default="quantized_corridor,sticky_navigation,regime_stabilizer",
        help="Comma-separated list of tasks to compare.",
    )
    p_lcmp.add_argument("--steps", type=int, default=3, help="Synthesis steps per task (>= 1).")
    p_lcmp.add_argument("--seed", type=int, default=0, help="Deterministic public seed.")
    p_lcmp.add_argument(
        "--decay-lambda",
        type=float,
        default=0.75,
        help="Loopback geometric decay factor lambda in (0.0, 1.0].",
    )
    p_lcmp.add_argument(
        "--skip-direct",
        action="store_true",
        help="Skip direct LLM-in-the-loop per-step latency benchmark.",
    )
    p_lcmp.add_argument(
        "--direct-probes",
        type=int,
        default=2,
        help="Number of live probes for direct LLM-in-the-loop latency measurement (default: 2).",
    )
    p_lcmp.add_argument(
        "--compile-dir",
        type=str,
        default=None,
        help="Optional directory to keep compiled zero-token policies.",
    )
    p_lcmp.add_argument("--out-json", type=str, default=None, help="Output comparison JSON path.")
    p_lcmp.add_argument("--json", action="store_true", help="Output RFC 8259 JSON.")
    p_lcmp.set_defaults(handler=_cmd_llm_compare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for ``loopback-hl`` console script and ``python3 -m loopback_hl``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    try:
        return int(handler(args))
    except Exception as exc:
        print(f"loopback-hl error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
