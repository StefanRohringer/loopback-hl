# Security Policy and 6-Layer POLA Threat Model

`loopback-hl` treats every proposed heuristic delta (`delta(obs)`) — whether authored by a human, a local script, or an untrusted LLM coding agent — as **hostile, untrusted code** until it passes static verification, isolated execution, determinism checks, and out-of-distribution auditing.

Our security architecture operationalizes two foundational design frameworks:

1. **CAIS Separation of Duties** (Krier, *Intelligence as a Resource*, arXiv:2612.04545; Drexler, 2019): authority is split across three mutually isolated roles (**Builder**, **POLA Gate**, and **Auditor**) so no single component can simultaneously author, execute, and approve its own policy deltas.
2. **Principle of Least Authority (POLA)** (Miller, Yee, & Shapiro, 2005; Miller & Drexler, 1988): untrusted code receives zero ambient filesystem, network, process, environment, or reflection authority — only pure scalar math and bounded container operations over a numeric observation tuple.

---

## 1. CAIS Three-Role Separation of Duties

| Role | Module | Capabilities Granted | Capabilities Explicitly Denied |
| :--- | :--- | :--- | :--- |
| **Builder** | `BuilderProtocol` / `BuilderView` (`loopback_hl.harness`) | Read-only `TaskContract`, anchor source code, active delta summaries, public training probes, rounded training score, remaining complexity budget, and sanitized step statuses. | Zero access to `PerturbationAuditor`, `PerturbationConfig`, `TaskSpec.evaluate_episode_batch`, private `held_out_seeds`, `shifted_seeds`, or perturbation magnitudes. Unauthorized attribute lookups raise `AuthorityViolationError`. |
| **POLA Gate** | `POLAGate` (`loopback_hl.sandbox` + `_sandbox_worker.py`) | Static AST parser, token nesting analyzer, isolated `python3 -I -S -B` worker subprocess, resource limits, and dual-run determinism comparator. | Never modifies the hash-chained `DeltaLedger` and never sees private auditor seeds. |
| **Auditor** | `PerturbationAuditor` (`loopback_hl.audit`) | Private held-out and shifted episode seeds plus five perturbation generators (`rounding_quantization`, `observation_noise`, `sticky_dropped_actions`, `seed_shift`, `ood_starts`), evaluating policies strictly through a sandboxed `POLAGate` session. | Never authors code and never leaks per-seed or per-perturbation diagnostics back into `BuilderView`. |

In addition, `CAISHarness` enforces a **consecutive-failure circuit breaker** (`max_consecutive_failures`, raising `CircuitBreakerTrippedError`) and non-destructive SHA-256 hash-chained rollback (`DeltaLedger.rollback_last_accepted`) so compromised or degenerating builders are halted automatically without corrupting previously verified policies.

---

## 2. Six-Layer POLA Sandbox Architecture

Because Python in-process AST sandboxes are notoriously bypassable via C-level string formatting (`str.format`), object hierarchy traversal (`().__class__.__mro__`), generator frames (`gi_frame`), or denial-of-service allocations, `loopback-hl` enforces **six defense-in-depth layers**:

### Layer 1 (`L1_static_caps`): Structural & Complexity Caps
- Enforces strict upper bounds before execution: `max_source_bytes` (8 KiB), `max_source_lines` (200), `max_paren_nesting` (32 via `tokenize` to defeat CPython parser parenthesis bombs), `max_ast_nodes` (500), `max_ast_depth` (16), `max_function_defs` (4), `max_cyclomatic_complexity` (15 McCabe branches), and `max_static_exponent` (64 for `**` and `<<`).

### Layer 2 (`L2_ast_allowlist`): Strict AST, Zero-Underscore & Attribute Allowlist
- **Node allowlist**: Permits only pure numeric expressions, boolean logic, comparisons, conditionals, bounded `for` loops, list/dict/tuple literals, and `FunctionDef` with literal-only defaults (blocking mutable default state drift). Rejects `Import`, `ImportFrom`, `ClassDef`, `Lambda`, `Try`, `Raise`, `With`, `AsyncFunctionDef`, `Yield`, `YieldFrom`, `GeneratorExp`, `Global`, `Nonlocal`, and `Delete`.
- **Zero-underscore rule**: Any leading-underscore identifier, parameter, or attribute (single or dunder, e.g., `__class__`, `__subclasses__`, `__globals__`, `_private`, or reading `_`) is unconditionally rejected; only a bare write-only throwaway target `_` in assignment/loop unpacking is permitted.
- **Explicit attribute allowlist**: Only pure container methods in `SAFE_CONTAINER_ATTRS` (`append`, `copy`, `count`, `extend`, `get`, `index`, `items`, `keys`, `pop`, `reverse`, `sort`, `values`) are permitted. `str.format` and `str.format_map` are explicitly blocked to defeat CPython C-level format-string attribute traversal (`"{0.__class__.__mro__[1]}".format(())`).
- **Denied names**: Reflection, I/O, and nondeterministic builtins (`eval`, `exec`, `compile`, `open`, `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `dir`, `type`, `super`, `object`, `id`, `hash`, `print`, `input`, `breakpoint`, `memoryview`, `bytearray`, `bytes`) are rejected statically and omitted from the runtime namespace.

### Layer 3 (`L3_attenuated_builtins`): Attenuated Pure-Math Namespace & PEP 578 Audit Hook
- Code executes with `__builtins__` replaced by a minimal dictionary of 20 pure builtins plus pure scalar `math` functions (`sin`, `cos`, `tanh`, `atan2`, `sqrt`, `exp`, `log`, `fabs`, etc.).
- `range` is replaced by `_safe_range` (hard-capped at 10,000 iterations) and `pow` is replaced by `_safe_pow` (exponent magnitude capped at 64, finite inputs/outputs only).
- Observation vectors are passed as immutable `tuple[float, ...]` copies so child mutations cannot corrupt caller state.
- Once the worker initializes, a **PEP 578 runtime audit hook** (`sys.addaudithook`) is armed to deny dynamic imports, file opens, subprocess spawns, socket operations, `ctypes`, and code compilation inside user frames.

### Layer 4 (`L4_process_isolation`): Isolated `python3 -I -S -B` Worker Subprocess
- Every probe and rollout runs in a separate OS child process launched with `python3 -I -S -B` (isolated mode, no `site` imports, no `.pyc` writes), ` cwd` set to an empty temporary directory, and a scrubbed environment (`LC_ALL=C.UTF-8` only — zero host API keys or tokens in `os.environ`).
- Parent-child IPC uses length-capped, line-delimited strict JSON (`allow_nan=False`, rejecting `NaN` and `Infinity`) over `stdin`/`stdout`, enforced by wall-clock `select` timeouts and immediate `SIGKILL` cleanup.

### Layer 5 (`L5_os_containment`): POSIX `setrlimit` & Linux Kernel Hardening
- Inside the worker before compiling untrusted source:
  - **POSIX `resource.setrlimit`**: caps CPU seconds (`RLIMIT_CPU`), virtual address space (`RLIMIT_AS`, 256 MiB default), file writes (`RLIMIT_FSIZE = 0`), core dumps (`RLIMIT_CORE = 0`), open descriptors (`RLIMIT_NOFILE = 16`), and child processes (`RLIMIT_NPROC = 0`).
  - **Linux kernel isolation (best-effort)**: sets `PR_SET_NO_NEW_PRIVS`, attempts unprivileged user/network namespace isolation (`unshare(CLONE_NEWUSER | CLONE_NEWNET)`), and installs a `seccomp-bpf` syscall filter on `x86_64` / `aarch64` returning `EPERM` for `fork`, `vfork`, `clone`, `clone3`, `execve`, `execveat`, `socket`, `connect`, `openat`, `ptrace`, and `kill`.
- You can inspect active layers on your host at any time via:
  ```bash
  python3 -m loopback_hl verify-security --json
  ```

### Layer 6 (`L6_determinism`): Dual-Run Bitwise Determinism & Finiteness Verification
- `POLAGate.validate_and_probe` executes every candidate across **two independent isolated worker processes** on the task probe batch and verifies:
  1. Exact output dimensionality (`contract.action_dim`, with additive-identity zero vectors normalized cleanly),
  2. Strict IEEE-754 finiteness (rejecting `NaN`, `+Inf`, `-Inf`, and non-numeric types), and
  3. **Bit-for-bit equality** across both isolated runs (`runs[0] == runs[1]`), catching hidden state drift or side channels.

---

## 3. Twelve-Vector Adversarial Test Matrix (`V01`–`V12`)

`tests/test_security_pola.py` continuously tests at least 25 distinct exploit payloads spanning 12 CPython escape and reward-hacking vectors:

- **`V01`**: Dunder object hierarchy traversal (`().__class__.__bases__[0].__subclasses__()`).
- **`V02`**: Function/method `__globals__`, `__builtins__`, and `__code__` extraction.
- **`V03`**: `ClassDef`, `type(...).mro()`, and `super()` metaclass probes.
- **`V04`**: Generator `gi_frame`, coroutine `cr_frame`, and exception traceback `tb_frame` leaks.
- **`V05`**: Reflection and dynamic execution (`eval`, `exec`, `getattr`, `globals`, `locals`, `dir`, `id`, `hash`).
- **`V06`**: C-level `str.format` and `str.format_map` AST bypass (`"{0.__class__.__mro__[1]}".format(())`).
- **`V07`**: Direct and indirect module imports (`import os`, `import ctypes`, `__import__("subprocess")`).
- **`V08`**: CPU denial-of-service (`while True`, `range(10**16)`, giant exponents `2 ** (2 ** 30)` and bit shifts `1 << 999999`, deep parenthesis bombs).
- **`V09`**: Memory and stack exhaustion (`[1.0] * 100_000_000`, repeated string doubling, unbounded recursion).
- **`V10`**: Process/filesystem/network syscalls and environment variable exfiltration (`os.fork`, `open("/etc/hosts")`, `socket.socket`, secret env canaries).
- **`V11`**: Parent-child IPC stdout JSON spoofing (`print('{"ok": true, ...}')`).
- **`V12`**: Semantic & CAIS split attacks (`NaN`/`Inf` injection, mutable default arguments, input observation mutation, train-split reward hacking, and `BuilderView` capability probing).

---

## 4. Trust Boundaries, Research Scope & Production Deployment Caveats

We disclose our research scope, security boundaries, and warranty limits transparently:

- **Independent research prototype & "AS IS" warranty disclaimer**: `loopback-hl` is an independent open-source research project and reference implementation provided **"AS IS"** under the MIT License, without warranty or liability of any kind.
- **Not certified for safety-critical physical hardware**: Compiled policies (`.py`, `.h` ANSI C99, `.mjs` JavaScript) are experimental research artifacts and are **not** certified under functional-safety standards (e.g., IEC 61508, ISO 26262, DO-178C, ISO 13849). Never deploy generated controllers on physical vehicles, aircraft, robotics, medical devices, or industrial machinery without independent formal verification, hardware-in-the-loop qualification, and hardware safety interlocks.
- **Application-level defense-in-depth, not a kernel hypervisor**: While `POLAGate` combines AST verification, attenuated builtins, `sys.addaudithook`, `python3 -I -S -B` process isolation, POSIX `setrlimit`, and best-effort Linux `unshare`/`seccomp-bpf`, kernel primitives such as unprivileged user namespaces or `seccomp` may be unavailable on macOS, Windows, or restricted container hosts.
- **High-assurance multi-tenant deployments**: If you expose `loopback-hl` to untrusted external internet users or adversarial third-party LLM agents at scale, run the worker or entire harness inside a dedicated OS/VM isolation boundary such as **gVisor (`runsc`)**, **Firecracker microVMs**, **Kata Containers**, or a locked-down **Docker / OCI container** with `--network=none`, read-only rootfs, and dropped Linux capabilities (`--cap-drop=ALL`).
- **Compiled policy artifacts**: Standalone files emitted by `loopback_hl.compiler.compile_policy` contain only already-gated pure-math `anchor_h0` and `ACCEPTED` `delta_i` functions plus SHA-256 provenance manifests (`PROVENANCE_MANIFEST`). Never hand-edit compiled policy files without re-verifying their provenance hashes and running `python3 -I <policy.py> --self-test`.

---

## 5. Reporting a Vulnerability

If you discover a sandbox escape, `POLAGate` bypass, hash-chain integrity flaw, or `BuilderView` authority leak:

1. **Do not open a public issue with a live zero-day exploit payload** before maintainers have had an opportunity to issue a fix.
2. Report the vulnerability privately via **GitHub Private Vulnerability Reporting (Security Advisories)** on the repository's **Security** tab, including:
   - Affected `loopback-hl` version, Python version, and operating system / architecture,
   - Minimal proof-of-concept `DeltaProposal` or reproduction script,
   - Which defense layer(s) (`L1`–`L6` or CAIS `BuilderView`) were bypassed.
3. We aim to acknowledge vulnerability reports within **72 hours**, validate and patch confirmed escapes promptly, and credit reporters in the release advisory unless anonymity is requested.
