# Naming Availability, License Provenance, and Compliance Audit

This document records the pre-release naming, trademark, license, clean-room,
and zero-dependency compliance verification performed for **`loopback-hl`**
([`StefanRohringer/loopback-hl`](https://github.com/StefanRohringer/loopback-hl);
distribution and CLI name `loopback-hl`; Python import package `loopback_hl`;
PEP 503 normalized distribution identifier `loopback-hl`).

---

## 1. Multi-Registry Name Availability Audit (13 Platforms)

Prior to initializing and publishing the repository, the exact distribution name
`loopback-hl`, the Python module identifier `loopback_hl`, and the collapsed
PEP 503 / package slug `loopbackhl` were verified across **13 major software,
package, container, and research registries**:

| # | Registry / Platform | Queried Identifiers | Status | Notes |
| :- | :--- | :--- | :--- | :--- |
| 1 | **GitHub** (`github.com`) | `loopback-hl`, `loopback_hl`, `loopbackhl` | **Available (0 prior collisions)** | Published solely at [`StefanRohringer/loopback-hl`](https://github.com/StefanRohringer/loopback-hl). |
| 2 | **PyPI** (`pypi.org`) | `loopback-hl`, `loopbackhl` (PEP 503 normalized) | **Available (HTTP 404)** | Unclaimed on `pypi.org/pypi/loopback-hl/json`. Bare `loopback` is intentionally avoided. |
| 3 | **TestPyPI** (`test.pypi.org`) | `loopback-hl`, `loopbackhl` | **Available (HTTP 404)** | Unclaimed on `test.pypi.org`. |
| 4 | **npm** (`npmjs.com`) | `loopback-hl`, `loopbackhl` | **Available (HTTP 404)** | Unclaimed on `registry.npmjs.org` (distinct from OpenJS `loopback`). |
| 5 | **crates.io** | `loopback-hl`, `loopback_hl` | **Available (0 crates)** | Zero matching Rust crates on `crates.io`. |
| 6 | **arXiv** (`arxiv.org`) | `"loopback-hl"`, `"loopback_hl"` | **Available (0 papers)** | Zero preprints using the identifier `loopback-hl` on `arxiv.org`. |
| 7 | **Hugging Face** (`huggingface.co`) | `loopback-hl`, `loopback_hl` | **Available (0 models/spaces/datasets)** | Zero collisions across Hugging Face Hub models, datasets, and Spaces. |
| 8 | **Docker Hub** (`hub.docker.com`) | `loopback-hl`, `loopbackhl` | **Available (0 repositories)** | Zero container images on `hub.docker.com`. |
| 9 | **ReadTheDocs** (`readthedocs.org`) | `loopback-hl`, `loopbackhl` | **Available (HTTP 404)** | Subdomain and project slug unclaimed on ReadTheDocs. |
| 10 | **Homebrew** (`brew.sh`) | `loopback-hl` | **Available (0 formulae/casks)** | Distinct from the macOS audio routing cask `loopback`; `loopback-hl` is unused. |
| 11 | **Conda-Forge / Anaconda** (`anaconda.org`) | `loopback-hl`, `loopback_hl` | **Available (0 packages)** | Zero packages across `conda-forge` and `anaconda.org`. |
| 12 | **GitLab** (`gitlab.com`) | `loopback-hl`, `loopback_hl` | **Available (0 public projects)** | Zero public repositories matching `loopback-hl` on `gitlab.com`. |
| 13 | **General Web Search** (`google.com`) | `"loopback-hl"`, `"loopback_hl"` | **Available (0 prior projects)** | Verified via Google / general web search with zero prior software or academic usage. |

### PEP 503 Normalization & Collision Avoidance
Under [**PEP 503**](https://peps.python.org/pep-0503/), runs of `-`, `_`, and `.` normalize to a single hyphen (`loopback-hl`). Throughout all documentation, packaging metadata, and CLI entrypoints:
- Distribution & CLI name is always **`loopback-hl`** (never bare `loopback`).
- Python import root is always **`loopback_hl`** (never bare `import loopback`).

---

## 2. Trademark & Non-Affiliation Notice

`loopback-hl` is an independent open-source machine-learning and program-synthesis library. It has **no affiliation** with, and is **not affiliated with, endorsed by, or sponsored by**:
- **OpenJS Foundation** or the [**LoopBack**®](https://loopback.io/) Node.js / TypeScript API framework, or
- **Rogue Amoeba Software, Inc.** or the [**Loopback**®](https://rogueamoeba.com/loopback/) macOS audio-routing application.

---

## 3. License Provenance & Clean-Room Engineering Audit

`loopback-hl` is distributed under the [**MIT License**](../LICENSE) ([OSI MIT Text](https://opensource.org/licenses/MIT)) with zero third-party runtime dependencies (`dependencies = []` in [pyproject.toml](../pyproject.toml)).

### Source-by-Source License Audit

1. **Xuan Ouyang, Zefan Cai, Chenlong Zhang, Cheng Luo, Ke Wan, & Junjie Hu (2026), [*Loopback Transformer: Towards a Unified View of Residual Looped Transformers*](https://arxiv.org/abs/2611.07226) (`arXiv:2611.07226v1`)**
   - Preprint URL: https://arxiv.org/abs/2611.07226 — licensed under [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/).
   - Companion GitHub repository: [`yancyou/Loopback`](https://github.com/yancyou/Loopback) — licensed under the [**MIT License**](https://opensource.org/licenses/MIT).
   - Compliance: Full attribution, URI, CC BY 4.0 license link, adaptation description, and explicit no-endorsement statement are provided in [NOTICE](../NOTICE) and [CITATION.cff](../CITATION.cff). Zero lines of PyTorch/Triton code were copied.

2. **Sébastien Krier (2026), [*Intelligence as a Resource*](https://arxiv.org/abs/2612.04545) (`arXiv:2612.04545v2`)**
   - Preprint URL: https://arxiv.org/abs/2612.04545 — licensed under [**CC BY 4.0**](https://creativecommons.org/licenses/by/4.0/).
   - Foundational capability-security and CAIS lineage also cited with links:
     - **K. Eric Drexler (2019)**, [*Reframing Superintelligence: Comprehensive AI Services as General Intelligence*](https://www.fhi.ox.ac.uk/reframing/), FHI Technical Report `#2019-1`.
     - **Mark S. Miller & K. Eric Drexler (1988)**, [*Markets and Computation: Agoric Open Systems*](https://papers.agoric.com/papers/agoricpapers/aos/).
     - **Mark S. Miller, Ka-Ping Yee, & Jonathan Shapiro (2005)**, [*Capability Myths Demolished*](https://srl.cs.jhu.edu/pubs/SRL2003-02.pdf), JHU Technical Report `SRL2003-02`.
   - Compliance: Full attribution, URI, CC BY 4.0 link, adaptation summary, and explicit no-endorsement notice are included in [NOTICE](../NOTICE) and [CITATION.cff](../CITATION.cff).

3. **Jiayi Weng (2026), [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) & [*Learning Beyond Gradients*](https://trinkle23897.github.io/learning-beyond-gradients/)**
   - URLs: https://trinkle23897.github.io/beating-neural-nets/ and https://trinkle23897.github.io/learning-beyond-gradients/.
   - Compliance: Because Weng's blog repositories do not publish an explicit SPDX open-source license, `loopback-hl` was engineered under a **strict zero-copy clean-room protocol**. Zero code, prompts, or Atari/EnvPool wrappers were copied. Only public scientific ideas and cited empirical motivations (cited with full scholarly credit) are referenced.

4. **arXiv Terms of Use & Zero Bundled Manuscripts**
   - In compliance with the [arXiv Terms of Use](https://info.arxiv.org/help/api/tou.html), no arXiv PDF files, HTML downloads, or LaTeX source archives are committed or redistributed in this repository.

5. **Zero Third-Party Runtime Dependencies**
   - Every runtime module under `loopback_hl/`, every benchmark/chart generator under `benchmarks/`, every example under `examples/`, and every compiled policy artifact imports **exclusively** the Python 3.10+ standard library.

6. **Optional External Local LLM Evaluation Provenance (`Apache-2.0` & `MIT`)**
   - Live benchmark measurements stored in [benchmarks/results/qwen35_9b_comparison.json](../benchmarks/results/qwen35_9b_comparison.json) were produced externally over localhost HTTP using [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) / [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) ([**Apache License 2.0**](https://www.apache.org/licenses/LICENSE-2.0)) served via [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) ([**MIT License**](https://opensource.org/licenses/MIT)).
   - Zero model weights, GGUF binaries, or C++ runtime files are bundled or distributed in `loopback-hl`.
