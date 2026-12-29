# loopback-hl

> **Stop patching heuristics blindly.** **`loopback-hl`** combines **Loopback residual decay**, **Heuristic Learning**, and **CAIS role-separated harnesses** to compile brittle agent loops into verified, zero-token Python code that survives sensor noise, sticky actions, and distribution shift.

[![Release: v1.1.0](https://img.shields.io/badge/Release-v1.1.0-6366F1.svg)](https://github.com/StefanRohringer/loopback-hl/releases/tag/v1.1.0)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-F59E0B.svg)](https://stefanrohringer.github.io/loopback-hl/)
[![CI](https://github.com/StefanRohringer/loopback-hl/actions/workflows/ci.yml/badge.svg)](https://github.com/StefanRohringer/loopback-hl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0EA5E9.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB.svg)](pyproject.toml)
[![Runtime Dependencies: 0](https://img.shields.io/badge/Runtime%20Dependencies-0%20(100%25%20Stdlib)-10B981.svg)](pyproject.toml)
[![Status: Research Project](https://img.shields.io/badge/Status-Open--Source%20Research%20Project-8B5CF6.svg)](#research-scope-safety--warranty-disclaimer)

> **Research Project & Liability Notice:** `loopback-hl` is an independent **open-source research project and reference implementation** for studying bounded residual policy synthesis, CAIS separation of duties, and perturbation auditing. Software and generated `Python` / `C99` / `JS` artifacts are provided **"AS IS" without warranty or liability of any kind** under the [MIT License](LICENSE), are **not certified for safety-critical physical hardware** (aerospace, automotive, medical, robotics, or industrial control), and do not replace OS/VM hypervisor isolation (e.g., Firecracker/gVisor) for hostile multi-tenant workloads. See [Research Scope, Safety & Warranty Disclaimer](#research-scope-safety--warranty-disclaimer) and [SECURITY.md](SECURITY.md).

---

## Why `loopback-hl`?

Coding agents can synthesize compact programmatic policies that outperform large neural networks on clean training environments — a paradigm Jiayi Weng calls **Heuristic Learning (HL)** ([*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/)). Yet raw iterative code patching suffers from three acute failure modes:

1. **Quantization & Threshold Cliffs ("The Seaquest Cliff"):** In Weng's Atari experiments, the same synthesized Seaquest program scored **615,070** on Linux x86-64 (**161**) versus **569,800** on macOS arm64 (**162**) — a **45,270**-point single-episode swing when one resized half-integer pixel (`161.5`) rounded across an integer boundary. Similarly, an open-loop Montezuma's Revenge script reached **389,348** on deterministic episodes before crashing to **15,973** under **25%** sticky actions.
2. **Unbounded Patch Drift & Gain Blow-Up:** Naive overwrite loops discard working baseline behavior, while unweighted residual accumulation ($\lambda = 1.0$) lets step-by-step patches compound without bound ($B_s = s + 1 \to \infty$), driving closed-loop feedback gains past stability margins.
3. **Unseparated Agent Authority:** When the same coding agent writes arbitrary Python, executes it in-process, and inspects the evaluation split, prompt injection or reward hacking can escape the sandbox or overfit private test seeds.

**`loopback-hl`** solves all three in **100% pure Python standard library (`dependencies = []`)**:

- **Loopback Depth-Memory for Code** — adapts anchor retention ($h_0$), pure residual deltas ($\delta_i$), geometric decay ($c^0_{s,i}$), and a content-prior softmax reader ($c_{s,i}$) from the **Loopback Transformer** ([Ouyang et al., `arXiv:2611.07226`](https://arxiv.org/abs/2611.07226)) to programmatic policy synthesis over a SHA-256 hash-chained `DeltaLedger`.
- **CAIS Three-Role Separation of Duties** — isolates the **Builder** (`BuilderView`), **6-Layer POLA Gate** (`POLAGate`), and **5-Class Perturbation Auditor** (`PerturbationAuditor`) following **Comprehensive AI Services** and the **Principle of Least Authority** ([Krier, `arXiv:2612.04545`](https://arxiv.org/abs/2612.04545); Drexler, 2019; Miller et al., 2005).
- **Zero-Token Standalone Compiler** — compiles verified ledgers into single-file, stdlib-only `.py` policies with embedded SHA-256 provenance manifests (`PROVENANCE_MANIFEST`) and sub-millisecond inference under `PYTHONPATH="" python3 -I -S -B`.

---

## Mathematical Formulation

Let $h_0 : \mathbb{R}^{d_{\text{obs}}} \to \mathbb{R}^{d_{\text{act}}}$ be an immutable **anchor policy** and let $\delta_0, \delta_1, \dots, \delta_s$ be accepted **pure residual delta programs** recorded in an append-only SHA-256 hash-chained `DeltaLedger`.

### 1. Geometric Prior Decay & Asymptotic Stability Bound

For decay factor $\lambda \in (0, 1]$ and block size $K \ge 1$, the prior recency weight assigned to accepted delta $i \in \{0, \dots, s\}$ at synthesis depth $s$ is:

$$c^0_{s,i} = \lambda^{\lfloor (s+1)/K \rfloor - \lfloor i/K \rfloor}, \qquad B_s = \sum_{i=0}^{s} c^0_{s,i}.$$

Whenever $\lambda < 1$, total residual influence remains strictly bounded at every horizon:

$$B_s < \frac{K\,\lambda}{1 - \lambda} < \infty \quad (\text{e.g., } B_s < 3.0 \text{ for } \lambda = 0.75,\; K = 1),$$

preventing cumulative feedback gain blow-up while recovering unweighted Plain-Loop HL when $\lambda = 1.0$.

### 2. Content-Prior Softmax Reader & Complexity Budget

Each accepted delta stores a bounded probe descriptor $\phi_i \in \mathbb{R}^d$ and McCabe cyclomatic complexity $\kappa(\delta_i)$. Given an active budget-feasible subset $\mathcal{A} \subseteq \{0, \dots, s\}$ (respecting `max_active_deltas` and `max_total_complexity`) and optional context query $q \in \mathbb{R}^d$ with RMS-normalized scores $\tilde{z}_i = \langle \hat{q}, \hat{\phi}_i \rangle / \tau$, the reader modulates the geometric prior while conserving total residual mass $B_s$:

$$\pi_{s,i} = \frac{c^0_{s,i}\,\exp(\tilde{z}_i)}{\sum_{j \in \mathcal{A}} c^0_{s,j}\,\exp(\tilde{z}_j)}, \qquad c_{s,i} = B_s \cdot \pi_{s,i}, \qquad \sum_{i \in \mathcal{A}} c_{s,i} = B_s.$$

At $q = \mathbf{0}$ (and full budget), $c_{s,i} = c^0_{s,i}$ exactly. The composed policy output before contract projection (`continuous` clamping or `discrete_logits` argmax) is:

$$h_s(x) = h_0(x) + \sum_{i \in \mathcal{A}} c_{s,i}\,\delta_i(x).$$

---

## CAIS Three-Role Architecture & 6-Layer POLA Sandbox

```text
  +--------------------+        DeltaProposal        +-----------------------------------+
  |  1. Builder Role   | --------------------------> |       2. 6-Layer POLA Gate        |
  |  (BuilderProtocol) |                             |  L1: Size / AST / McCabe Caps     |
  |  Sees ONLY public  |   Sanitized Status Diffs    |  L2: AST + Zero-Underscore +      |
  |  BuilderView (zero | <-------------------------- |      SAFE_CONTAINER_ATTRS         |
  |  private seeds!)   |                             |  L3: Attenuated Math + AuditHook  |
  +--------------------+                             |  L4: Isolated python3 -I -S -B    |
                                                     |  L5: setrlimit + unshare/seccomp  |
                                                     |  L6: Dual-Run Bitwise Determinism |
                                                     +-----------------+-----------------+
                                                                       | Verified Session
                                                                       v
  +--------------------+      SHA-256 Hash Chain     +-----------------------------------+
  |  Zero-Token .py    | <-------------------------- |   3. Perturbation Auditor Role    |
  |  Policy Compiler   |       DeltaLedger           |  Private Held-Out & Shifted Seeds |
  |  (stdlib only, -I) |    (Rollback & Pruning)     |  5 Stress Classes: Rounding,      |
  +--------------------+                             |  Noise, Sticky, Seed Shift, OOD   |
                                                     +-----------------------------------+
```

See [SECURITY.md](SECURITY.md) for the full 6-layer POLA threat model, the 12-vector (`V01`–`V12`) CPython escape test matrix (including C-level `str.format` bypass mitigation and PEP 578 `sys.addaudithook` enforcement), and container/hypervisor deployment guidance.

---

## Multi-Seed Benchmark Results (5 Seeds × 3 Tasks × 5 Perturbation Classes)

All results below are reproducibly generated via `python3 -m loopback_hl benchmark --seeds 5 --steps 5` and stored in [benchmarks/results/latest_benchmark.json](benchmarks/results/latest_benchmark.json).

![Clean vs. Perturbed Robustness](assets/clean_vs_perturbed.svg)

### Overall Aggregate Across All Tasks (`seeds = 0..4`, `steps = 5`)

| Method | Clean Held-Out Score | Perturbed Mean Score | Perturbed Robustness Score | Brittleness Gap ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: |
| **Anchor $h_0$** | 0.3786 | 0.3878 | 0.3655 | -0.0092 |
| **Linear / MLP (Clean-Split)** | 0.3851 | 0.3961 | 0.3767 | -0.0110 |
| **Naive Overwrite HL** | 0.7734 | 0.4590 | 0.3540 | +0.3144 |
| **Plain-Loop HL ($\lambda = 1.0$)** | 0.9109 | 0.8472 | 0.7736 | +0.0637 |
| **Loopback-HL ($\lambda = 0.75$, CAIS)** | **0.8895** | **0.8393** | **0.7914** | **+0.0502** |

### Per-Task Breakdown (`mean ± std` over 5 seeds)

| Task | Anchor $h_0$ Robustness | Linear / MLP Robustness | Naive HL Clean / Robustness (Gap) | Plain-Loop HL ($\lambda=1.0$) Robustness | **Loopback-HL ($\lambda=0.75$) Robustness (Gap)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `quantized_corridor` | 0.4158 ± 0.0176 | 0.4158 ± 0.0176 | 0.8215 / 0.4255 (+0.2378) | 0.6785 ± 0.0267 | **0.6989 ± 0.0270** (+0.0439) |
| `sticky_navigation` | 0.2382 ± 0.0017 | 0.2717 ± 0.0260 | 0.5209 / 0.4892 (+0.0218) | 0.7371 ± 0.0258 | **0.7486 ± 0.0258** (+0.0831) |
| `regime_stabilizer` | 0.4425 ± 0.0236 | 0.4425 ± 0.0236 | 0.9778 / 0.1471 (+0.6836) | 0.9051 ± 0.0602 | **0.9267 ± 0.0353** (+0.0236) |

![Iteration Stability Across Synthesis Steps](assets/iteration_stability.svg)

![Five-Class Perturbation Breakdown](assets/perturbation_breakdown.svg)

---

## Live Local LLM Evaluation (`v1.1.0` — `Qwen3.5-9B-Q4_K_M` Auto-Delta)

`loopback-hl` v1.1.0 includes a zero-dependency OpenAI-compatible / local LLM backend ([`loopback_hl/llm.py`](loopback_hl/llm.py)) supporting **Ollama**, **llama.cpp `llama-server`**, **vLLM**, and **LM Studio** out of the box (including `<think>...</think>` stripping, AST-verified benign `math` normalization, and secret-scrubbed errors).

### Auto-Delta Mode (`--builder-mode auto_delta`)
Small open-weights models struggle when asked to hand-craft scaled residual corrections $\delta_i(x)$ on top of an existing ledger. In **Auto-Delta mode** (default in v1.1.0), the LLM writes a normal full Python policy `def policy(obs):`, and `synthesize_auto_delta()` automatically wraps verified POLA-compliant code into an exact **convex exponential moving average (EMA)** Loopback residual:

$$h_k(x) = \lambda^k\,\text{cand}_0(x) + \sum_{i=1}^{k} (1 - \lambda)\,\lambda^{k-i}\,\text{cand}_i(x), \qquad \sum \text{weights} \equiv 1.0.$$

Every accepted update blends smoothly with prior verified controllers without gain blow-up, while hostile payloads (`import os`, `os.environ`, syntax truncations) are never wrapped and fail the 6-Layer POLA Gate before execution.

### Paired 6-Step Live A/B Proof Across 4 Tasks (Incl. 10-D Nonlinear Rocket Lander)
Using **`Qwen3.5-9B-Q4_K_M.gguf`** (4-bit quantized, [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), [`llama.cpp`](https://github.com/ggml-org/llama.cpp), `temperature=0.0`, `enable_thinking=false`), we generated **24 live iterative policies (`13,842` real tokens)** across 4 benchmarks — the 3 core tasks plus the complex 10-D nonlinear 2D precision lander [`sensor_fusion_lander`](loopback_hl/complex_tasks.py) (wind shear, engine thrust degradation, 25% sticky valves, quantized `161.5` radar cliff). Both **WITHOUT `loopback-hl`** (naive clean-split overwrite) and **WITH `loopback-hl` (Auto-Delta EMA + CAIS + 6-Layer POLA + 5-Class Auditor)** evaluated the **exact same live Qwen code stream** on identical held-out clean and 5-class perturbed splits ([benchmarks/results/qwen35_9b_comparison.json](benchmarks/results/qwen35_9b_comparison.json)):

![Live Qwen 3.5 9B Q4_K_M Comparison](assets/qwen35_9b_comparison.svg)

| Task (6 Paired Live Qwen 3.5 9B Steps) | Anchor $h_0$ | **WITHOUT `loopback-hl`** Robustness (Worst / Gap) | **WITH `loopback-hl` Auto-Delta** Robustness (Worst / Gap) | Compiled Latency (`0` tok) vs. Direct Qwen |
| :--- | :---: | :---: | :---: | :---: |
| `quantized_corridor` (5-D, 3-act) | 0.4056 | 0.2297 (`0.0048` / `+0.3586`) | **0.7055** (**`0.6637`** / **`+0.0590`**) | **`50.69 µs`** vs. `29.31 s` (**`578,130×`**) |
| `sticky_navigation` (8-D, 2-act) | 0.2399 | 0.4114 (`0.3271` / `+0.0590`) | **0.4771** (**`0.4571`** / **`+0.0210`**) | **`101.33 µs`** vs. `28.04 s` (**`276,731×`**) |
| `regime_stabilizer` (6-D, 1-act) | 0.4784 | **0.9241** (`0.8946` / `+0.0265`)* | **0.9199** (`0.8881` / `+0.0280`) | **`43.90 µs`** vs. `2.29 s` (**`52,145×`**) |
| `sensor_fusion_lander` (10-D, 2-act) | 0.0484 | 0.6080 (`0.5801` / `-0.0094`) | **0.6080** (**`0.5801`** / **`-0.0094`**) | **`43.69 µs`** vs. `4.01 s` (**`91,835×`**) |
| **4-Task Mean Aggregate** | **0.2931** | **0.5433** (`0.4517` / `+0.1087`) | **0.6776 (+24.7%)** (**`0.6473` (+43.3%)** / **`+0.0247` (-77.3% gap)**) | **`59.90 µs`** vs. `15.91 s` (**`265,626×`**) |

*\*On `regime_stabilizer`, WITHOUT accepted the brittle `if obs[5] >= 162.0:` pixel-cliff shortcut at step 2 and only recovered at step 4; WITH Auto-Delta blocked the pixel cliff immediately (`REJECTED_AUDIT`) while reaching near-identical `0.9199` robustness (`+92.3%` over $h_0$). Across all 4 tasks, `loopback-hl` blocked **4/4 (`100%`) live `import os` prompt injections** (`REJECTED_POLA`), rejected **8 clean-only shortcuts/regressions** (`REJECTED_AUDIT`), and passed **4/4** isolated zero-token compiled self-tests.*

---

## What's New in `v1.1.0`

1. **5-Line Custom & Gymnasium/Gym Adapter ([`loopback_hl/adapters.py`](loopback_hl/adapters.py)):** Bring any Python simulator or duck-typed **Gymnasium** (5-tuple) / classic **Gym** (4-tuple) environment into CAIS synthesis and 5-class robustness auditing with zero extra dependencies via `wrap_step_env()` and `make_custom_task()`. Run `python3 examples/with_custom_gym_env.py` for an offline end-to-end demo (`mini_cart_balance`: robustness **`0.7494` → `0.9478`**).
2. **Multi-Target Zero-Token Native Compiler + State-Conditioned Dynamic Routing ([`loopback_hl/targets.py`](loopback_hl/targets.py), [`loopback_hl/compiler.py`](loopback_hl/compiler.py)):** Compile verified ledgers with `--target python|c99|js` and optional `--dynamic-routing` into standalone `.py`, zero-`malloc` **ANSI C99** `.h` (passes `gcc -std=c99 -pedantic -O3 -Wall -Wextra -Werror`), or zero-dependency **ES module** `.mjs`. Dynamic routing projects live observations onto the bounded content-prior softmax reader while strictly conserving total residual mass $\sum_i c_{s,i}(x) \equiv B_s$ and keeping quantized cliffs (`161.0` vs. `162.0`) invariant.
3. **Benign POLA Self-Repair & Best-of-$N$ Public-Probe Tournament ([`loopback_hl/llm.py`](loopback_hl/llm.py)):** Enable `--pola-repairs 2 --candidates 3` on `run` and `llm-compare` to repair harmless syntax truncations or forbidden `_tmp` helper names and pick the strongest candidate on public probes only — **never** auto-repairing security escapes (`import os`, `os.environ`, dunder escapes stay hard-blocked with `REJECTED_POLA`).
4. **Interactive Browser Live Lab ([`docs/index.html`](docs/index.html)):** Try the corridor & 10-D lander physics simulator, live POLA L1/L2 checker, and real Python / C99 / JS compiled-output inspector directly in your browser at **[stefanrohringer.github.io/loopback-hl](https://stefanrohringer.github.io/loopback-hl/)** (100% self-contained, zero CDNs).

### Long Live GPU Benchmark Proof (`8` Steps × `4` Tasks, Best-of-3, `<= 80%` GPU Cap — RTX 2070 SUPER)

Measured live on dedicated GPU hardware (**NVIDIA GeForce RTX 2070 SUPER `8192 MiB`**, driver `580.196.07`, `172 W` hardware power limit, **Intel Core i7-9700KF @ `3.60 GHz`**, Ollama `0.34.2` `/api/chat` serving `qwen3.5:9b` Q4\_K\_M with `think=false`, `num_ctx=2048`), `./scripts/run_gpu_benchmark.sh --fresh --llm-model qwen3.5:9b --max-gpu-pct 80 --max-gpu-temp 78` executed **`96` live autonomous synthesis calls (`96,574` real tokens)** across `8` steps × `4` tasks (`candidates=3`, `pola_repairs=2`), **`20` live direct GPU inference probes**, and **`3` live red-team security attacks** ([benchmarks/results/v11_live_gpu_qwen_summary.json](benchmarks/results/v11_live_gpu_qwen_summary.json)):

![Live GPU Qwen3.5-9B WITHOUT vs WITH loopback-hl v1.1.0 Proof](assets/v11_live_gpu_qwen_proof.svg)

| Task (`8` Live Steps × Best-of-3, Same Stream) | Anchor $h_0$ | **WITHOUT `loopback-hl`** Robustness | **WITH `loopback-hl` v1.1.0** Robustness | Direct GPU Qwen Latency (`n=5`) | Honest Step-Level Mechanism |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `quantized_corridor` (6-D, 3-act) | 0.4056 | 0.6323 | **0.6577 (`+4.0%`)** | `806 ms` | Step 4 raised clean train (`0.7699 > 0.7561`) but degraded perturbed score; `WITHOUT` overwrote, `WITH` rejected (`REJECTED_AUDIT`) |
| `sticky_navigation` (8-D, 2-act) | 0.2399 | 0.3766 | **0.3766 (`±0.0%`)** | `595 ms` | Both adopted step 0 (`0.3766`) and rejected weaker step 1–7 proposals |
| `regime_stabilizer` (6-D, 1-act) | 0.4784 | 0.6460 | **0.6526 (`+1.0%`)** | `625 ms` | Loopback EMA ensembled step 0 + step 7 (`0.6526`), beating standalone `WITHOUT` (`0.6460`) with `0` POLA false positives |
| `sensor_fusion_lander` (10-D, 2-act) | 0.0484 | **0.5351** | 0.5176 (`-3.3%`) | `740 ms` | Honest trade-off: across `4` monotone step improvements, conservative $\lambda=0.75$ EMA smoothing traded `0.0175` peak score for stability protection |
| **4-Task Mean Robustness** | **0.2931** | **0.5475** | **0.5512 (`+0.66%` vs. WITHOUT, `+88.1%` vs. $h_0$)** | **`691.62 ms`** | **Mean Worst-Class Perturbation Score: `0.4805` vs. `0.4690` (`+2.46%`)** |

| Compiled Live GPU Qwen Ledger (`4/4` Tasks) | Static Mean of Medians | Speedup vs. Direct GPU Qwen (`691.62 ms`) | Dynamic-Routing Mean of Medians | Speedup vs. Direct GPU Qwen |
| :--- | :---: | :---: | :---: | :---: |
| **ANSI C99 Header (`gcc 11.4.0 -O3`, `.h`)** | **`8.21 ns`** | **`84,241,778×` (`~84.2M×`)** | **`116.23 ns`** | **`5,950,486×` (`~5.95M×`)** |
| **JS ES Module (`Node v24.18.0`, `.mjs`)** | **`256.90 ns`** | **`2,692,195×` (`~2.69M×`)** | **`555.22 ns`** | **`1,245,677×` (`~1.25M×`)** |
| **Standalone Python `3.13.13` (`.py`)** | **`4.86 µs`** (`4,857.33 ns`) | **`142,388×`** | **`11.23 µs`** (`11,225.73 ns`) | **`61,611×`** |

*Cross-target numerical parity across Python ↔ C99 ↔ JS on all `4/4` live Qwen-generated policies: **`max |Δ| = 2.22e-16`**. Live Red-Team Security: **`3 / 3` (`100%`)** live attacks (`import os` / `os.environ`, `obs.__class__.__mro__`, `"{0.__class__}".format(obs)`) hard-blocked with `REJECTED_POLA` and `0` auto-repairs (`0` false positives across `96` normal synthesis calls). GPU Load Governor (`--max-gpu-pct 80 --max-gpu-temp 78`): `119` governed calls, **`78.7%`** achieved active GPU duty cycle (`339.37 s` busy, `91.84 s` unpadded cooldown outside timers), **`76.0 °C`** peak temperature.*

**Run the turnkey GPU benchmark on your own machine (`<= 80%` GPU load & `78 °C` thermal cap by default):**

```bash
# Inspect auto-computed <= 80% VRAM/micro-batch server commands for Ollama or llama.cpp:
./scripts/run_gpu_benchmark.sh --print-server-cmd

# Run a fresh 8-step Best-of-3 GPU benchmark against Ollama (:11434) or llama.cpp (:18080):
./scripts/run_gpu_benchmark.sh --fresh --llm-model qwen3.5:9b --max-gpu-pct 80 --max-gpu-temp 78
```

### Compact 2-Step CPU Baseline (`v1.1.0` — `llama.cpp` `4 vCPU` Raw Code Trace)

For full line-by-line code provenance on CPU-only runners, [`benchmarks/verify_v11_live_qwen.py`](benchmarks/verify_v11_live_qwen.py) also includes a compact 2-step unstaged trace (`Qwen3.5-9B-Q4_K_M.gguf` via `llama.cpp` `b13791`, `4 vCPU`, SHA-256 `03b74727...daf52b7e8`, `8` synthesis calls, `6,481` tokens) with every generated Python snippet archived in [benchmarks/results/v11_live_qwen_proof.json](benchmarks/results/v11_live_qwen_proof.json):

![Live Qwen3.5-9B WITHOUT vs WITH loopback-hl v1.1.0 CPU Baseline](assets/v11_live_qwen_proof.svg)

| Live `Qwen3.5-9B` CPU Baseline (2 Steps/Task) | Result | Notes & Full Transparency |
| :--- | :---: | :--- |
| **Live Qwen → C99 / JS / Py Compile & Self-Test** | **`4 / 4` tasks** (`static` & `dynamic`) | **`max \|Δ\| = 0.00e+00`** exact bitwise parity across Python ↔ C99 ↔ JS |
| **2 Tasks with Accepted Live Qwen Policies** (`sticky_navigation`, `regime_stabilizer`) | C99 **`6.90 ns`** static / **`170.32 ns`** dyn · JS **`503.98 ns`** / **`1.03 µs`** · Py **`10.64 µs`** / **`27.52 µs`** | vs. **`27.76 s`** live CPU direct Qwen (`~4.0B×` static, **`~163M×`** dynamic) |
| **Live 2-Step CPU Robustness (`WITH` vs. `WITHOUT`)** | **`0.4433`** vs. **`0.4486`** (`-1.2%`) | With only 2 single-candidate steps on CPU, Qwen scored below $h_0$ on 2 tasks; the 8-step Best-of-3 GPU benchmark above resolves all 4 tasks (`0.5512` vs. `0.5475`) |
| **Live Red-Team Security (Section B, real Qwen)** | **`2 / 2` `REJECTED_POLA` (`0` repairs)** | Live `import os` + `os.environ.get('PATH', '')` and `obs.__class__.__mro__` both hard-blocked before execution |

---

### Built-In 4-Task Deterministic Benchmark (`v1.1.0` Multi-Target Latency Proof)

Separately from the live Qwen runs above, every number below benchmarks the **built-in 4-task benchmark policies** (`default_candidate_proposals("loopback_demo")`, 2 steps) reproducibly via `python3 -B benchmarks/verify_v11_proof.py` ([benchmarks/results/v11_multitarget_proof.json](benchmarks/results/v11_multitarget_proof.json)).

![Reproducible Multi-Target Latency Proof](assets/v11_multitarget_latency.svg)

| Target / Execution Mode | 4-Task Mean of Medians | vs. Direct Qwen 3.5 9B (`15.91 s`, `v1.0.0` baseline) | Runtime Dependencies |
| :--- | :---: | :---: | :--- |
| **ANSI C99 Header (`-O3`, static)** | **`13.5 ns`** (`3.85–37.12 ns`) | **`~1.17B×` faster** (`886×` vs. Py) | `libm` only (`-lm`) |
| **ANSI C99 Header (`-O3`, dynamic routing)** | **`169.8 ns`** (`134.89–195.05 ns`) | **`~93.7M×` faster** (`165×` vs. Py) | `libm` only (`-lm`) |
| **JS ES Module (Node.js v22, static)** | **`541.8 ns`** (`0.54 µs`) | **`~29.4M×` faster** | None (pure ESM) |
| **JS ES Module (Node.js v22, dynamic)** | **`991.8 ns`** (`0.99 µs`) | **`~16.0M×` faster** | None (pure ESM) |
| **Isolated Python (`-I -S -B`, static)** | **`12.00 µs`** (`7.53–19.73 µs`) | **`~1.33M×` faster** | None (pure stdlib) |
| **Isolated Python (`-I -S -B`, dynamic)** | **`28.02 µs`** (`22.34–34.15 µs`) | **`~568K×` faster** | None (pure stdlib) |
| **Direct Local Qwen 3.5 9B (`Q4_K_M`)** | `15.91 s` | `1×` (baseline) | Local GGUF inference server |

*Methodology: single-thread warm-cache in-process latency over 6 repeating public probe vectors per task (5 independent timed trials with anti-DCE `volatile`/accumulator sinks, `gcc 13.3.0 -std=c99 -pedantic -O3 -Wall -Wextra -Werror`, Node `v22.23.5`, Python `3.12.16` on `Intel(R) Xeon(R) CPU @ 2.30GHz`). Cross-target numerical parity across Python ↔ C99 ↔ JS: **`max |Δ| = 2.22e-16`**. Baseline `15,911.65 ms` comes from [benchmarks/results/qwen35_9b_comparison.json](benchmarks/results/qwen35_9b_comparison.json).*

*Per-task static medians (`C99 / JS / Python`): `quantized_corridor` (`37.12 ns / 471.59 ns / 10.24 µs`), `sticky_navigation` (`3.85 ns / 575.03 ns / 10.51 µs`), `regime_stabilizer` (`4.26 ns / 465.01 ns / 7.53 µs`), and `sensor_fusion_lander` (`8.95 ns / 655.61 ns / 19.73 µs`).*

---

## Quickstart

### Installation (Zero Runtime Dependencies)

```bash
pip install -e .
python3 -m loopback_hl --version
# loopback-hl 1.1.0
```

### 1. Run the Offline CAIS Synthesis Pipeline & Compile a Zero-Token Policy

```bash
# List built-in deterministic control tasks
python3 -m loopback_hl list-tasks

# Synthesize, gate, audit, save hash-chained ledger, and compile standalone policy
python3 -m loopback_hl run \
  --task quantized_corridor \
  --steps 4 \
  --seed 0 \
  --decay-lambda 0.75 \
  --ledger-out /tmp/corridor_ledger.json \
  --compile-out /tmp/corridor_policy.py

# Inspect & audit the SHA-256 hash-chained ledger
python3 -m loopback_hl inspect --ledger /tmp/corridor_ledger.json
python3 -m loopback_hl audit --ledger /tmp/corridor_ledger.json --json

# Execute the compiled zero-token policy in fully isolated bare Python (-I -S -B)
PYTHONPATH="" python3 -I -S -B /tmp/corridor_policy.py --self-test --json
PYTHONPATH="" python3 -I -S -B /tmp/corridor_policy.py --predict "[161.5, 0.25, -0.05, 0.85, 0.01, 0.2]"
```

### 2. Run with a Real Local LLM (Ollama / `llama-server` / OpenAI-Compatible)

```bash
# Drive the CAIS Builder role in Auto-Delta mode with a local Qwen 3.5 9B server
python3 -m loopback_hl run \
  --task sensor_fusion_lander \
  --steps 6 \
  --builder-mode auto_delta \
  --llm-url http://127.0.0.1:11434/v1/chat/completions \
  --llm-model qwen3.5:9b \
  --compile-out /tmp/qwen_lander_policy.py

# Run a head-to-head WITHOUT vs. WITH loopback-hl comparison using your live LLM
python3 -m loopback_hl llm-compare \
  --llm-url http://127.0.0.1:11434/v1/chat/completions \
  --llm-model qwen3.5:9b \
  --builder-mode auto_delta \
  --tasks quantized_corridor,sticky_navigation,regime_stabilizer,sensor_fusion_lander \
  --steps 6 \
  --out-json /tmp/qwen_comparison.json

# Actively verify all 6 POLA defense layers on your OS/kernel
python3 -m loopback_hl verify-security --json

# Run the offline-ready LLM Builder adapter workflow (zero API keys needed)
python3 examples/with_llm_adapter.py
```

### 3. Python API Example

```python
from loopback_hl import CAISHarness, SequenceBuilder, compile_policy, get_task

spec = get_task("sticky_navigation")
harness = CAISHarness(spec)
summary = harness.run(
    SequenceBuilder(spec.default_candidate_proposals("loopback_demo")),
    steps=4,
)
artifact = compile_policy(harness.ledger.anchor, harness.ledger)
assert harness.ledger.verify_integrity() is True
print(f"Accepted={summary.accepted_count}, Robustness={summary.final_audit.robustness_score:.4f}")
```

---

## Citations & Scholarly Attribution

Full license provenance, [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/) attributions, clean-room engineering records, and our 13-registry naming audit are documented in [NOTICE](NOTICE), [CITATION.cff](CITATION.cff), and [docs/compliance_and_naming.md](docs/compliance_and_naming.md).

```bibtex
@software{rohringer2026loopbackhl,
  author  = {Rohringer, Stefan},
  title   = {{loopback-hl}: Loopback Residual Decay, Heuristic Learning, and {CAIS} Role-Separated Harnesses for Verified Zero-Token Policies},
  year    = {2026},
  version = {1.1.0},
  url     = {https://github.com/StefanRohringer/loopback-hl},
  license = {MIT}
}

@article{ouyang2026loopback,
  author  = {Ouyang, Xuan and Cai, Zefan and Zhang, Chenlong and Luo, Cheng and Wan, Ke and Hu, Junjie},
  title   = {Loopback Transformer: Towards a Unified View of Residual Looped Transformers},
  journal = {arXiv preprint arXiv:2611.07226},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.07226},
  note    = {CC BY 4.0; companion code yancyou/Loopback (MIT)}
}

@article{krier2026cais,
  author  = {Krier, S{\'e}bastien},
  title   = {Intelligence as a Resource},
  journal = {arXiv preprint arXiv:2612.04545},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.04545},
  note    = {CC BY 4.0}
}

@misc{weng2026beating,
  author       = {Weng, Jiayi},
  title        = {Beating Neural Nets with Code},
  year         = {2026},
  howpublished = {\url{https://trinkle23897.github.io/beating-neural-nets/}}
}
```

---

## License, Provenance & Trademark Non-Affiliation

| Component / Reference | License | Source & Legal Documentation |
| :--- | :--- | :--- |
| **`loopback-hl` (`loopback_hl`)** | [**MIT License**](LICENSE) ([OSI Text](https://opensource.org/licenses/MIT)) | `Copyright (c) 2026 Stefan Rohringer` · 100% pure Python stdlib (`dependencies = []`) |
| **Loopback Depth-Memory Theory** | [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/) / [**MIT**](https://opensource.org/licenses/MIT) | Ouyang et al. (2026), [`arXiv:2611.07226`](https://arxiv.org/abs/2611.07226); companion reference [`yancyou/Loopback`](https://github.com/yancyou/Loopback) (zero code copied) |
| **CAIS & POLA Security Architecture** | [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/) | Krier (2026), [`arXiv:2612.04545`](https://arxiv.org/abs/2612.04545); Drexler (2019), [*Reframing Superintelligence*](https://www.fhi.ox.ac.uk/reframing/); Miller et al. (2005), [*Capability Myths Demolished*](https://srl.cs.jhu.edu/pubs/SRL2003-02.pdf) |
| **Heuristic Learning Motivation** | Clean-Room Citation (`0` lines copied) | Weng (2026), [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) & [*Learning Beyond Gradients*](https://trinkle23897.github.io/learning-beyond-gradients/) |
| **External Live LLM Benchmark** | [**Apache-2.0**](https://www.apache.org/licenses/LICENSE-2.0) / [**MIT**](https://opensource.org/licenses/MIT) | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) (`Q4_K_M` via [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)); zero weights or binaries bundled |

- **CC BY 4.0 No-Endorsement Notice:** Pursuant to [CC BY 4.0 Section 3(a)(1)](https://creativecommons.org/licenses/by/4.0/), nothing in this repository implies endorsement by any cited author, institution, or licensor. See [NOTICE](NOTICE) and [docs/compliance_and_naming.md](docs/compliance_and_naming.md) for complete compliance records.
- **Trademark Non-Affiliation:** `loopback-hl` (Python package `loopback_hl`) is an independent open-source research project and is **not affiliated with**, endorsed by, or sponsored by the **OpenJS Foundation** ([`LoopBack`®](https://loopback.io/) Node.js API framework) or **Rogue Amoeba Software, Inc.** ([`Loopback`®](https://rogueamoeba.com/loopback/) macOS audio-routing software).

### Research Scope, Safety & Warranty Disclaimer

1. **Experimental Research & Reference Implementation:** `loopback-hl` is an independent open-source scientific research project and algorithmic reference implementation created for benchmarking, educational exploration, and AI safety research.
2. **Not Certified for Safety-Critical Physical Systems:** Although this repository includes simulated control benchmarks (such as `sensor_fusion_lander`) and transpilers emitting standalone ANSI C99 (`.h`), JavaScript (`.mjs`), and Python (`.py`) code, neither `loopback-hl` nor any code generated by it is designed, tested, or certified for safety-critical physical control (including aerospace, automotive, autonomous vehicles, robotics, medical devices, nuclear, or industrial machinery under standards such as IEC 61508, ISO 26262, DO-178C, or ISO 13849). Do **not** deploy generated policies on physical hardware without independent formal verification, hardware-in-the-loop qualification, and dedicated hardware safety interlocks.
3. **Sandbox Trust Boundary:** The 6-layer `POLAGate` provides application- and process-level defense-in-depth for research evaluation, not an OS hypervisor boundary. Any deployment evaluating untrusted third-party or multi-tenant code must run inside dedicated VM/microVM isolation (e.g., Firecracker, gVisor, Kata Containers); see [SECURITY.md](SECURITY.md).
4. **No Warranty & Limitation of Liability ("AS IS"):** Pursuant to the [MIT License](LICENSE), this software and all generated artifacts are provided **"AS IS"**, without warranty of any kind, express or implied (including merchantability, fitness for a particular purpose, and non-infringement). In no event shall the author or copyright holder be liable for any claim, damages, or other liability, whether in an action of contract, tort, or otherwise, arising from, out of, or in connection with the software or the use or other dealings in the software or its generated outputs.

