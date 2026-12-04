"""Tests for scripts/compare_with_published.py on the committed published dataset."""

import json
import shutil

import compare_with_published as cwp

PROVENANCE = json.loads((cwp.PUBLISHED / "provenance.json").read_text(encoding="utf-8"))


def configuration(name):
    return next(c for c in PROVENANCE["configurations"] if c["name"] == name)


def make_suite(tmp_path, name, scale=None):
    """A suite directory holding the published repetition-0 result of a configuration."""
    attempt = next(a for a in configuration(name)["attempts"] if a["repetition"] == 0)
    source = cwp.PUBLISHED / attempt["result"]
    run_dir = tmp_path / "runs" / attempt["run_id"][:12]
    run_dir.mkdir(parents=True)
    target = run_dir / source.name
    shutil.copyfile(source, target)
    if scale is not None:
        result = json.loads(target.read_text(encoding="utf-8"))
        result["timing"]["aggregate"]["stats"]["p50_ms"] *= scale
        target.write_text(json.dumps(result), encoding="utf-8")
    return tmp_path


def rows_by_metric(rows):
    return {r.metric: r for r in rows}


def test_a_published_result_matches_itself(tmp_path):
    rows, unmatched = cwp.compare(make_suite(tmp_path, "resnet18_b1_npu_int8_folded"))
    assert not unmatched
    by_metric = rows_by_metric(rows)
    assert {"p50", "accel", "cached_init"} <= set(by_metric)
    assert all(r.passed for r in rows if r.judged)
    assert by_metric["cached_init"].verdict == "info"
    assert cwp.main([str(tmp_path)]) == 0


def test_tolerance_depends_on_the_provider(tmp_path):
    # 4% slower than published: inside the CPU tolerance, outside the NPU one.
    cpu = rows_by_metric(cwp.compare(make_suite(tmp_path / "cpu", "resnet18_b1_cpu_fp32_folded", 1.04))[0])
    npu = rows_by_metric(cwp.compare(make_suite(tmp_path / "npu", "resnet18_b1_npu_int8_folded", 1.04))[0])
    assert cpu["p50"].tolerance == 0.05 and cpu["p50"].passed
    assert npu["p50"].tolerance == 0.03 and not npu["p50"].passed
    assert cwp.main([str(tmp_path / "npu")]) == 1


def test_inside_the_published_range_passes_beyond_the_tolerance():
    row = cwp.Row("x", "p50", 1.10, 1.0, 0.9, 1.2, 0.03, [])
    assert row.passed and row.verdict == "PASS"
    assert not cwp.Row("x", "p50", 1.25, 1.0, 0.9, 1.2, 0.03, []).passed


def test_unknown_run_ids_are_reported(tmp_path):
    suite = make_suite(tmp_path, "conv1d_autoencoder_b1_cpu_fp32")
    path = next(suite.glob("runs/*/*.json"))
    result = json.loads(path.read_text(encoding="utf-8"))
    result["suite"]["run_id"] = "0" * 64
    path.write_text(json.dumps(result), encoding="utf-8")
    rows, unmatched = cwp.compare(suite)
    assert rows == [] and unmatched == [str(path)]
    assert cwp.main([str(suite)]) == 1


def test_a_directory_without_runs_is_a_usage_error(tmp_path):
    assert cwp.main([str(tmp_path)]) == 2
