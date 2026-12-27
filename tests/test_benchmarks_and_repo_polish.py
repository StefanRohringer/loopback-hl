"""Tests for multi-seed benchmarks, SVG/PNG chart generation, and repository compliance polish."""

from __future__ import annotations

import json
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

from loopback_hl.benchmarking import execute_benchmark_suite

REPO_ROOT = Path(__file__).resolve().parents[1]
CHART_STEMS = ("clean_vs_perturbed", "iteration_stability", "perturbation_breakdown")


def test_committed_benchmark_json_and_six_chart_assets_exist_and_validate() -> None:
    bench_json = REPO_ROOT / "benchmarks" / "results" / "latest_benchmark.json"
    assert bench_json.is_file()
    data = json.loads(bench_json.read_text(encoding="utf-8"))
    assert data["num_seeds"] >= 5
    overall = data["overall_methods"]
    assert overall["loopback_hl"]["robustness_mean"] > overall["anchor"]["robustness_mean"]
    assert overall["loopback_hl"]["robustness_mean"] > overall["naive_hl"]["robustness_mean"]
    assert overall["loopback_hl"]["robustness_mean"] > overall["plain_loop_hl"]["robustness_mean"]
    assert (
        overall["loopback_hl"]["brittleness_gap_mean"]
        < overall["naive_hl"]["brittleness_gap_mean"]
    )

    for stem in CHART_STEMS:
        svg_path = REPO_ROOT / "assets" / f"{stem}.svg"
        png_path = REPO_ROOT / "assets" / f"{stem}.png"
        assert svg_path.is_file() and svg_path.stat().st_size >= 1024
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))  # noqa: S314
        assert root.tag.endswith("svg")

        raw_png = png_path.read_bytes()
        assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
        clen, ctype = struct.unpack(">I4s", raw_png[8:16])
        assert ctype == b"IHDR" and clen == 13
        ihdr = raw_png[16:29]
        (crc_expected,) = struct.unpack(">I", raw_png[29:33])
        assert (zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF) == crc_expected


def test_execute_benchmark_suite_is_deterministic_in_tempdir(tmp_path: Path) -> None:
    j1 = tmp_path / "b1.json"
    p1 = tmp_path / "p1"
    r1 = execute_benchmark_suite(num_seeds=2, steps=2, out_json=j1, plots_dir=p1)
    r2 = execute_benchmark_suite(num_seeds=2, steps=2)
    assert r1["overall_methods"] == r2["overall_methods"]
    for stem in CHART_STEMS:
        assert (p1 / f"{stem}.svg").is_file()
        assert (p1 / f"{stem}.png").is_file()


def test_release_documentation_and_compliance_files_present() -> None:
    for rel in (
        "README.md",
        "SECURITY.md",
        "LICENSE",
        "NOTICE",
        "CITATION.cff",
        "docs/compliance_and_naming.md",
        ".github/workflows/ci.yml",
    ):
        p = REPO_ROOT / rel
        assert p.is_file() and p.stat().st_size > 100
