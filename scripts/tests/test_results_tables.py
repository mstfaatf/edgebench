"""Tests for the generated parts of docs/results.md (scripts/build_results_tables.py)
and the findings summary script (scripts/summarize_results.py).

Marker handling and the prose number rule are tested on small strings; the
committed docs are checked to be current, and a changed site-data value must
make --check fail.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("pandas")

import build_results_tables as brt  # noqa: E402
import summarize_results as sr  # noqa: E402

ROOT = brt.REPO_ROOT


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(brt, "TABLES", {"t": lambda d: "| a |\n|---|\n| 1 |"})
    monkeypatch.setattr(brt, "VALUES", {"v": lambda d: "42.5"})


# ---------------------------------------------------------------- markers


def test_markers_are_filled_and_kept(registry):
    text = "x <!-- value:v -->old<!-- /value --> y\n<!-- table:t -->\nold\n<!-- /table -->\n"
    out = brt.render(text, brt.Data(), "doc")
    assert out == ("x <!-- value:v -->42.5<!-- /value --> y\n"
                   "<!-- table:t -->\n| a |\n|---|\n| 1 |\n<!-- /table -->\n")
    assert brt.render(out, brt.Data(), "doc") == out


def test_unknown_names_are_errors(registry):
    with pytest.raises(brt.RenderError, match="unknown value 'nope'"):
        brt.render("<!-- value:nope -->1<!-- /value -->", brt.Data(), "doc")
    with pytest.raises(brt.RenderError, match="unknown table 'nope'"):
        brt.render("<!-- table:nope -->\n<!-- /table -->", brt.Data(), "doc")


def test_unclosed_marker_is_an_error(registry):
    with pytest.raises(brt.RenderError, match="without its closing"):
        brt.render("<!-- value:v -->1", brt.Data(), "doc")


# ---------------------------------------------------------------- prose numbers


@pytest.mark.parametrize("text, found", [
    ("three repetitions at batch 8, 2% and 10 calls", []),
    ("p50 of 12 ms", ["12"]),
    ("about 0.5 ms", ["0.5"]),
    ("version 2.8.0", ["2.8.0"]),
    ("1,000 images", ["1,000"]),
    ("<!-- value:v -->12.5<!-- /value --> ms", []),
    ("<!-- table:t -->\n| 99 |\n<!-- /table -->", []),
    ("`--iterations 100` and [link](docs/a-200.md)", []),
    ("```\nedgebench run --iterations 500\n```", []),
    ("ResNet-18, INT8, p99, b8, x64, v73, 2x2", []),
    ("<!-- a comment with 300 in it -->", []),
])
def test_prose_number_rule(text, found):
    assert [n for _, n in brt.prose_numbers(text)] == found


def test_prose_number_line_numbers():
    assert brt.prose_numbers("a\n<!-- table:t -->\n| 9 |\n<!-- /table -->\nb 77\n") == [(5, "77")]


# ---------------------------------------------------------------- formatting


@pytest.mark.parametrize("value, text", [
    (12.5663, "12.57"), (0.0501, "0.0501"), (1826.9, "1827"), (0.228, "0.228"),
    (3.0, "3"), (0.0, "0")])
def test_significant_digits(value, text):
    assert brt.sig(value) == text


def test_span_separators():
    assert brt.span([14.2, 40.06], lambda v: f"{v:.1f}") == "14.2–40.1"
    assert brt.span([-0.12, -0.08], brt.pct) == "-12.0% to -8.0%"
    assert brt.span([1.0, 1.0], str) == "1.0"


# ---------------------------------------------------------------- real data


def test_committed_docs_are_current():
    assert brt.process(ROOT, brt.Data(), check=True) == []


def test_a_changed_site_value_makes_the_check_fail(tmp_path):
    site = tmp_path / "data"
    shutil.copytree(brt.SITE_DATA_DIR, site)
    headline = json.loads((site / "headline.json").read_text(encoding="utf-8"))
    headline["rows"][0]["p50_ms"]["median"] += 1.0
    (site / "headline.json").write_text(json.dumps(headline), encoding="utf-8")
    root = tmp_path / "repo"
    for rel in brt.TARGETS:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    problems = brt.process(root, brt.Data(site), check=True)
    assert any("out of date" in p and brt.RESULTS_DOC in p for p in problems)


def test_breakeven_follows_the_published_numbers():
    d = brt.Data()
    assert brt.breakeven(d, "conv1d_autoencoder", "cpu_fp32", "cold_ms") is None
    n = brt.breakeven(d, "resnet18", "cpu_fp32", "cold_ms")
    npu, cpu = d.head("resnet18", "npu_int8"), d.head("resnet18", "cpu_fp32")
    npu_init = brt.init_row(d, "resnet18", "npu_int8")["cold_ms"]["median"]
    cpu_init = brt.init_row(d, "resnet18", "cpu_fp32")["cold_ms"]["median"]
    total = lambda init, call, calls: init + call * calls  # noqa: E731
    assert total(npu_init, npu["p50_ms"]["median"], n + 1) < \
        total(cpu_init, cpu["p50_ms"]["median"], n + 1)
    assert total(npu_init, npu["p50_ms"]["median"], n - 1) > \
        total(cpu_init, cpu["p50_ms"]["median"], n - 1)


def test_finalization_findings_name_the_current_external_files():
    manifest = json.loads((ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))
    shas = {Path(f["file"]).name: f["sha256"] for f in manifest["files"]}
    d = brt.Data()
    for model in brt.IMAGE_MODELS:
        default, mode1 = brt.external_finalization(d, model)
        for run in (default, mode1):
            assert shas[run["model_file"]] == run["model_sha256"]
            assert run["batch"] == 8 and run["compute_precision"] == "int8"


# ---------------------------------------------------------------- summarize_results


def test_summary_of_a_published_result(tmp_path):
    provenance = json.loads((brt.bsd.LATENCY_DIR / "provenance.json").read_text(encoding="utf-8"))
    conf = next(c for c in provenance["configurations"]
                if c["configuration"]["provider"] == "npu" and c["set"] == "latency")
    attempt = conf["attempts"][0]
    path = brt.bsd.LATENCY_DIR / attempt["result"]
    out = tmp_path / "summary.json"
    assert sr.main([str(path), "--description", "test", "--output", str(out)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    (entry,) = doc["results"]
    result = json.loads(path.read_text(encoding="utf-8"))
    assert entry["sha256"] == attempt["sha256"]
    assert entry["p50_ms"] == result["timing"]["aggregate"]["stats"]["p50_ms"]
    assert entry["accelerator_ms"] == \
        result["timing"]["profiled_pass"]["accelerator_ms"]["median_ms"]
    assert "backend_path" not in entry["ep_options"]
    assert entry["source"].startswith("benchmarks/results/published/latency/")
    again = tmp_path / "again.json"
    sr.main([str(path), "--description", "test", "--output", str(again)])
    assert again.read_bytes() == out.read_bytes()


def test_summary_refuses_a_failed_result(tmp_path):
    failed = ROOT / "docs" / "examples" / "v1.1.0" / "example-failed-ort-load.json"
    assert sr.main([str(failed), "--description", "x",
                    "--output", str(tmp_path / "o.json")]) == 1
