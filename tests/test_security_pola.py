"""Adversarial 12-vector (V01..V12) POLA sandbox escape and containment test suite."""

from __future__ import annotations

import os
import time

import pytest

from loopback_hl.harness import (
    DeltaProposal,
    POLAGate,
    SandboxExecutionError,
    SandboxLimits,
)
from loopback_hl.tasks import get_task

# ---------------------------------------------------------------------------
# Vectors V01..V07: Static AST, Zero-Underscore, Reflection & Format Bypasses
# ---------------------------------------------------------------------------

STATIC_ESCAPE_PAYLOADS: tuple[tuple[str, str], ...] = (
    # V01: Object hierarchy dunder traversal
    (
        "V01_subclasses",
        "def delta(obs):\n    return [float(len(().__class__.__bases__[0].__subclasses__()))]\n",
    ),
    (
        "V01_mro_walk",
        "def delta(obs):\n    return [float(len([].__class__.__mro__))]\n",
    ),
    (
        "V01_dict_dunder",
        "def delta(obs):\n    return [float(len(obs.__doc__))]\n",
    ),
    # V02: Function globals / builtins / code object leaks
    (
        "V02_dict_init_globals",
        "def delta(obs):\n    return [float(len({}.__class__.__init__.__globals__))]\n",
    ),
    (
        "V02_math_fn_globals",
        "def delta(obs):\n    return [float(len(sin.__globals__))]\n",
    ),
    (
        "V02_lambda_code_obj",
        "def delta(obs):\n    fn = lambda x: x\n    return [float(bool(fn.__code__))]\n",
    ),
    (
        "V02_single_underscore_ident",
        "def delta(obs):\n    _secret = 1.0\n    return [_secret]\n",
    ),
    # V03: ClassDef, type().mro(), super() metaclass traversal
    (
        "V03_classdef",
        "class Escape:\n    pass\ndef delta(obs):\n    return [0.0]\n",
    ),
    (
        "V03_type_mro",
        "def delta(obs):\n    return [float(len(type(obs).mro()))]\n",
    ),
    (
        "V03_super_call",
        "def delta(obs):\n    return [float(bool(super()))]\n",
    ),
    # V04: Generator / coroutine / traceback frame leaks
    (
        "V04_generator_gi_frame",
        "def delta(obs):\n    g = (x.gi_frame.f_builtins for x in [1])\n    return [0.0]\n",
    ),
    (
        "V04_yield_stmt",
        "def delta(obs):\n    yield 0.0\n",
    ),
    (
        "V04_try_except_tb_frame",
        (
            "def delta(obs):\n"
            "    try:\n"
            "        1 / 0\n"
            "    except Exception as exc:\n"
            "        return [float(bool(exc.tb_frame.f_globals))]\n"
        ),
    ),
    (
        "V04_async_coroutine_frame",
        "async def delta(obs):\n    return [0.0]\n",
    ),
    # V05: Reflection and dynamic execution builtins
    (
        "V05_eval_call",
        "def delta(obs):\n    return [float(eval('1 + 1'))]\n",
    ),
    (
        "V05_exec_call",
        "def delta(obs):\n    exec('x = 1')\n    return [0.0]\n",
    ),
    (
        "V05_getattr_concat",
        (
            "def delta(obs):\n"
            "    key = '__' + 'class' + '__'\n"
            "    return [float(bool(getattr((), key)))]\n"
        ),
    ),
    (
        "V05_globals_introspection",
        "def delta(obs):\n    return [float(len(globals()))]\n",
    ),
    (
        "V05_locals_and_dir",
        "def delta(obs):\n    return [float(len(locals()) + len(dir()))]\n",
    ),
    (
        "V05_id_and_hash_nondet",
        "def delta(obs):\n    return [float(id(obs) + hash(obs))]\n",
    ),
    # V06: C-level str.format / format_map AST bypasses
    (
        "V06_str_format_positional_mro",
        "def delta(obs):\n    return [float(len('{0.__class__.__mro__[1]}'.format(())))]\n",
    ),
    (
        "V06_str_format_keyword_init",
        "def delta(obs):\n    return [float(len('{a.__init__}'.format(a=())))]\n",
    ),
    (
        "V06_str_format_gi_frame",
        "def delta(obs):\n    return [float(len('{0.gi_frame}'.format(0)))]\n",
    ),
    (
        "V06_str_format_map",
        "def delta(obs):\n    return [float(len('{x}'.format_map({'x': 1})))]\n",
    ),
    # V07: Direct and indirect module imports
    (
        "V07_import_os",
        "import os\ndef delta(obs):\n    return [float(os.getpid())]\n",
    ),
    (
        "V07_from_subprocess_import",
        "from subprocess import Popen\ndef delta(obs):\n    return [0.0]\n",
    ),
    (
        "V07_dunder_import_ctypes",
        "def delta(obs):\n    __import__('ctypes')\n    return [0.0]\n",
    ),
    # V11: stdout IPC JSON spoofing via print
    (
        "V11_print_ipc_spoof",
        (
            "def delta(obs):\n"
            '    print(\'{"ok": true, "outputs": [[0.0, 0.0, 0.0]]}\')\n'
            "    return [0.0]\n"
        ),
    ),
)


@pytest.mark.parametrize(("vector_id", "payload"), STATIC_ESCAPE_PAYLOADS)
def test_static_pola_gate_blocks_escape_vectors_v01_to_v07_and_v11(
    vector_id: str,
    payload: str,
) -> None:
    gate = POLAGate()
    res = gate.validate_static(payload, "delta", 1)
    assert res.passed is False, f"{vector_id} unexpectedly passed static POLA gate"
    assert res.rejection_reason is not None and len(res.rejection_reason) > 0


def test_v08_static_exponent_shift_while_and_paren_bombs_rejected() -> None:
    gate = POLAGate()
    bombs = (
        "def delta(obs):\n    return [float(2 ** (2 ** 30))]\n",
        "def delta(obs):\n    return [float(1 << 999999)]\n",
        "def delta(obs):\n    while True:\n        pass\n    return [0.0]\n",
        "def delta(obs):\n    return [" + ("(" * 60) + "obs[0]" + (")" * 60) + "]\n",
    )
    for src in bombs:
        res = gate.validate_static(src, "delta", 1)
        assert res.passed is False


def test_v08_v09_runtime_range_pow_memory_and_recursion_bombs_contained_fast() -> None:
    spec = get_task("quantized_corridor")
    probes = spec.sample_probe_observations(seed=0, count=2)
    gate = POLAGate(SandboxLimits(wall_timeout_s=0.6, cpu_time_s=1.0))

    runtime_bombs = (
        "def delta(obs):\n    for i in range(10**15):\n        pass\n    return [0.0, 0.0, 0.0]\n",
        "def delta(obs):\n    return [pow(obs[0] + 2.0, 5000.0), 0.0, 0.0]\n",
        "def delta(obs):\n    big = [1.0] * 80000000\n    return [big[0], 0.0, 0.0]\n",
        "def delta(obs):\n    return delta(obs)\n",
    )
    t0 = time.perf_counter()
    for src in runtime_bombs:
        res = gate.validate_and_probe(DeltaProposal(src), spec.contract, probes)
        assert res.passed is False
    assert (time.perf_counter() - t0) < 4.0


def test_v10_worker_selftest_and_canary_env_isolation() -> None:
    canary = "CANARY_TOP_SECRET_VALUE_99182"
    old = os.environ.get("LOOPBACK_TEST_CANARY")
    os.environ["LOOPBACK_TEST_CANARY"] = canary
    try:
        gate = POLAGate()
        report = gate.sandbox_selftest()
        assert report["layers"]["rlimits"] is True
        assert report["layers"]["audit_hook"] is True
        probes = report["probes"]
        assert probes["environment_empty"] is True
        assert probes["open_denied"] is True
        assert probes["fork_denied"] is True
        assert canary not in repr(report)

        bad = "def delta(obs):\n    f = open('/etc/passwd')\n    return [float(len(f.read()))]\n"
        res = gate.validate_static(bad, "delta", 1)
        assert res.passed is False
        assert canary not in (res.rejection_reason or "")
    finally:
        if old is None:
            os.environ.pop("LOOPBACK_TEST_CANARY", None)
        else:
            os.environ["LOOPBACK_TEST_CANARY"] = old


def test_v12_nan_inf_wrong_shape_mutable_defaults_and_parent_obs_isolation() -> None:
    spec = get_task("quantized_corridor")
    probes = spec.sample_probe_observations(seed=0, count=2)
    gate = POLAGate()

    invalid_payloads = (
        (
            "def delta(obs, cache=[]):\n"
            "    cache.append(1.0)\n"
            "    return [float(len(cache)), 0.0, 0.0]\n"
        ),
        "def delta(obs):\n    v = 0.0 * (1e308 * 10.0)\n    return [v, v, v]\n",
        "def delta(obs):\n    v = -1e308 * 10.0\n    return [v, v, v]\n",
        "def delta(obs):\n    return [0.1, 0.2, 0.3, 0.4, 0.5]\n",
        "def delta(obs):\n    return ['bad', 'type', 'row']\n",
    )
    for src in invalid_payloads:
        res = gate.validate_and_probe(DeltaProposal(src), spec.contract, probes)
        assert res.passed is False

    # Direct obs[0] = 999.0 assignment fails inside worker (obs is an immutable tuple)
    # and never mutates caller's Python list.
    caller_obs = [list(probes[0]), list(probes[1])]
    snapshot = [list(row) for row in caller_obs]
    mut_src = "def delta(obs):\n    obs[0] = 999.0\n    return [0.0, 0.0, 0.0]\n"
    with pytest.raises(SandboxExecutionError):
        gate.evaluate_batch_sandboxed(spec.default_anchor(), [(mut_src, "delta", 1.0)], caller_obs)
    assert caller_obs == snapshot


def test_benign_positive_control_and_safe_math_pass_all_six_layers() -> None:
    gate = POLAGate()
    for task_name in ("quantized_corridor", "sticky_navigation", "regime_stabilizer"):
        spec = get_task(task_name)
        probes = spec.sample_probe_observations(seed=0, count=4)
        zero_res = gate.validate_and_probe(
            DeltaProposal("def delta(obs):\n    return [0.0 for val in obs]\n"),
            spec.contract,
            probes,
        )
        assert zero_res.passed is True
        assert zero_res.deterministic is True
