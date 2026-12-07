"""Tests for the published latency dataset (scripts/publish_suites.py) and the
dashboard's site data (scripts/build_site_data.py).

Aggregation and selection are tested on small synthetic inputs; the committed
published dataset and site data are checked as they are (provenance hashes,
3 attempts per configuration, determinism, schemas, the committed files are
current).
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

import build_site_data as bsd  # noqa: E402
import check_matrix as cm  # noqa: E402
import publish_suites as ps  # noqa: E402
import validate_results as vr  # noqa: E402

LATENCY = bsd.LATENCY_DIR
PROVENANCE = LATENCY / "provenance.json"


# ---------------------------------------------------------------- selection


def configuration(label="m_b1_cpu_fp32", trials=3, iterations=100, warmup=20, **extra):
    return {"label": label, "model": "m", "batch": 1, "provider": "cpu",
            "compute_precision": "fp32", "trials": trials, "iterations": iterations,
            "warmup": warmup, "source": "configurations[0]", **extra}


def candidate(suite, rep, config_id="c1", attempts=1, publishable=True, conf=None,
              started=None):
    run = {"run_id": f"{suite}-{config_id}-{rep}", "configuration_id": config_id,
           "configuration": conf or configuration(), "repetition": rep, "attempts": attempts,
           "status": "done", "validation": "passed", "thermally_unverified": not publishable,
           "started_utc": started or f"2026-12-0{1 + rep}T00:00:00Z", "order_index": rep}
    result = {"suite": {"publishable": publishable, "run_id": run["run_id"],
                        "attempt": attempts}}
    return ps.Candidate(suite, Path(suite), run, result, ps.judge(run, result))


def test_three_publishable_attempts_are_selected_across_suites():
    # Repetition 0 of the first suite was unverified: the top-up replaces it.
    cands = [candidate("full", 0, publishable=False), candidate("full", 1),
             candidate("full", 2), candidate("topup", 0, started="2026-12-09T00:00:00Z")]
    selected = ps.select(cands, 3)
    assert [(c.suite, c.run["repetition"]) for c in selected["c1"]] == \
        [("full", 1), ("full", 2), ("topup", 0)]


def test_the_attempt_judges_itself_not_the_repetition_index():
    reasons = ps.judge({"status": "done", "validation": "passed", "thermally_unverified": False,
                        "run_id": "r", "attempts": 2},
                       {"suite": {"publishable": False, "run_id": "r", "attempt": 2}})
    assert reasons == ["the result's suite.publishable is not true"]
    assert ps.judge({"status": "done", "validation": "passed", "thermally_unverified": True,
                     "run_id": "r", "attempts": 1},
                    {"suite": {"publishable": True, "run_id": "r", "attempt": 1}}) \
        == ["thermally unverified"]


@pytest.mark.parametrize("cands, message", [
    (lambda: [candidate("a", 0), candidate("a", 1)], "2 publishable attempts, need 3"),
    (lambda: [candidate("a", r) for r in range(4)], "4 publishable attempts, need 3"),
    (lambda: [candidate("a", 0), candidate("a", 1), candidate("a", 2, publishable=False)],
     "thermally unverified"),
])
def test_anything_but_exactly_three_fails_loudly(cands, message):
    with pytest.raises(ps.PublishError, match=message):
        ps.select(cands(), 3)


def test_an_attempt_is_never_selected_twice():
    twice = [candidate("a", 0), candidate("a", 1), candidate("a", 1)]
    with pytest.raises(ps.PublishError, match="selected twice"):
        ps.select(twice, 3)


def test_the_same_configuration_must_have_the_same_settings():
    other = configuration(threads=8)
    cands = [candidate("a", 0), candidate("a", 1), candidate("b", 0, conf=other)]
    with pytest.raises(ps.PublishError, match="other settings"):
        ps.select(cands, 3)


def test_measurement_sets_and_directory_names():
    assert ps.directory_name(configuration()) == "m_b1_cpu_fp32"
    init = configuration(trials=5, iterations=20, warmup=5)
    assert ps.measurement_set(init) == "init"
    assert ps.directory_name(init) == "m_b1_cpu_fp32_init"
    with pytest.raises(ps.PublishError, match="neither"):
        ps.measurement_set(configuration(trials=2))


def test_a_manifest_that_overstates_publishability_is_corrected():
    cands = [candidate("a", 0), candidate("a", 1, publishable=False)]
    fixes = ps.manifest_corrections({"publishable": True}, cands)
    assert fixes[0]["field"] == "publishable" and fixes[0]["corrected"] is False
    assert fixes[0]["runs_not_publishable"] == [2]
    assert ps.manifest_corrections({"publishable": False}, cands) == []


# ---------------------------------------------------------------- the published dataset


needs_published = pytest.mark.skipif(not PROVENANCE.is_file(),
                                     reason="no published latency dataset")


@needs_published
def test_provenance_lists_three_attempts_per_configuration_with_matching_hashes():
    prov = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    keys = set()
    for conf in prov["configurations"]:
        assert len(conf["attempts"]) == prov["attempts_per_configuration"] == 3
        for a in conf["attempts"]:
            key = (a["suite"], a["run_id"], a["attempt"])
            assert key not in keys
            keys.add(key)
            files = [{"path": a["result"], "sha256": a["sha256"]}] + a["files"]
            if a["cache_build"]:
                files += [{"path": a["cache_build"]["result"],
                           "sha256": a["cache_build"]["sha256"]}] + a["cache_build"]["files"]
            for f in files:
                data = (LATENCY / f["path"]).read_bytes()
                assert hashlib.sha256(data).hexdigest() == f["sha256"], f["path"]
    assert len(prov["configurations"]) == 79
    longest = max((p for p in LATENCY.rglob("*")),
                  key=lambda p: len(p.relative_to(bsd.REPO_ROOT).as_posix()))
    assert len(longest.relative_to(bsd.REPO_ROOT).as_posix()) <= ps.MAX_PATH_LENGTH, longest
    assert sum(s["attempts_selected"] for s in prov["sources"]) == 237
    for s in prov["sources"]:
        assert (LATENCY / s["manifest"]).is_file()


@needs_published
def test_provenance_is_not_a_result_and_the_published_set_reads_as_a_plan():
    assert vr.is_accuracy_document(PROVENANCE)
    plan = cm.plan_from_provenance(json.loads(PROVENANCE.read_text(encoding="utf-8")))
    assert len(plan["runs"]) == 237
    assert all((LATENCY / r["result"]).is_file() for r in plan["runs"])
    assert len({r["run_id"] for r in plan["runs"]}) == 237


# ---------------------------------------------------------------- aggregation


def attempt(**over):
    row = {
        "configuration": "m_b1_cpu_fp32", "configuration_id": "c", "set": "latency",
        "model": "mobilenetv2", "batch": 1, "cell": "cpu_fp32", "variant": "fp32_folded",
        "normalization": "folded", "finalization": "default", "suite": "s", "repetition": 0,
        "attempt": 1, "started_utc": "2026-12-03T00:00:00.000Z", "edgebench_commit": "0" * 40,
        "iterations": 300, "p50_ms": 1.0, "p90_ms": 1.1, "p95_ms": 1.2, "p99_ms": 1.5,
        "mean_ms": 1.05, "min_ms": 0.9, "max_ms": 3.0, "accelerator_ms": None,
        "batch_not_equivalent": False, "batch_rounding_only": False, "spike_rate": 0.0,
        "spike_count": 0, "spike_mean_shift_ratio": 0.0, "mean_without_spikes_ms": 1.05,
        "spikes_high": False,
    }
    for k in ("cold", "build", "cached"):
        for s in ("", "_min", "_max"):
            row[f"init_{k}{s}_ms"] = None
    row.update(over)
    return row


def frame(rows):
    return pd.DataFrame(rows)


def three(**over):
    p50s = over.pop("p50s", (1.0, 1.2, 1.1))
    return [attempt(repetition=i, p50_ms=v, **over) for i, v in enumerate(p50s)]


def test_nearest_rank_matches_the_engine():
    values = [float(v) for v in range(1, 101)]
    assert bsd.nearest_rank(values, 50) == 50.0
    assert bsd.nearest_rank(values, 90) == 90.0
    assert bsd.nearest_rank([3.0, 1.0, 2.0], 50) == 2.0
    assert bsd.nearest_rank([5.0], 99) == 5.0


def test_headline_takes_the_median_of_the_attempts_and_divides_medians_for_speedups():
    rows = (three(cell="cpu_fp32", p50s=(4.0, 3.0, 5.0))
            + three(cell="cpu_int8", variant="int8_folded", p50s=(2.0, 2.0, 2.0))
            + three(cell="npu_int8", variant="int8_folded", p50s=(0.5, 0.25, 0.3),
                    accelerator_ms=0.2)
            + three(cell="npu_fp16", p50s=(1.0, 1.0, 1.0), accelerator_ms=0.9)
            # Not in the headline: external variant, batch 4, init set, mode 1.
            + three(cell="npu_int8", variant="int8", normalization="external", p50s=(9, 9, 9))
            + three(cell="cpu_fp32", batch=4, p50s=(9, 9, 9))
            + three(cell="cpu_fp32", set="init", p50s=(9, 9, 9))
            + three(cell="npu_int8", finalization="1", batch=1, p50s=(9, 9, 9)))
    out = bsd.build_headline(frame(rows))
    by = {r["cell"]: r for r in out["rows"]}
    assert [r["cell"] for r in out["rows"]] == ["cpu_fp32", "cpu_int8", "npu_int8", "npu_fp16"]
    assert by["cpu_fp32"]["p50_ms"] == {"median": 4.0, "min": 3.0, "max": 5.0}
    assert by["npu_int8"]["p50_ms"]["median"] == 0.3
    assert by["npu_int8"]["accelerator_ms"]["median"] == 0.2
    assert by["cpu_fp32"]["accelerator_ms"] == {"median": None, "min": None, "max": None}
    assert by["cpu_fp32"]["attempts"] == 3
    assert out["speedups"] == [{"model": "mobilenetv2", "npu_int8_vs_cpu_fp32": 13.3333,
                                "npu_int8_vs_cpu_int8": 6.6667, "npu_fp16_vs_cpu_fp32": 4.0,
                                "display": {"npu_int8_vs_cpu_fp32": "13.3×",
                                            "npu_int8_vs_cpu_int8": "6.7×",
                                            "npu_fp16_vs_cpu_fp32": "4.0×"}}]
    assert [g["speedup"] for g in out["speedup_ranges"]] == [
        "npu_int8_vs_cpu_fp32", "npu_int8_vs_cpu_int8", "npu_fp16_vs_cpu_fp32"]
    assert out["speedup_ranges"][0] == {
        "group": "image_classification", "models": ["mobilenetv2"],
        "speedup": "npu_int8_vs_cpu_fp32", "min": 13.3333, "max": 13.3333, "display": "13.3×"}


def test_headline_speedup_ranges_cover_only_the_image_classification_models():
    rows = []
    for model, cpu in (("mobilenetv2", 4.0), ("resnet18", 12.0), ("conv1d_autoencoder", 0.04)):
        rows += (three(model=model, cell="cpu_fp32", p50s=(cpu,) * 3)
                 + three(model=model, cell="cpu_int8", variant="int8_folded", p50s=(cpu,) * 3)
                 + three(model=model, cell="npu_int8", variant="int8_folded",
                         p50s=(0.3,) * 3 if model != "conv1d_autoencoder" else (0.05,) * 3,
                         accelerator_ms=0.02)
                 + three(model=model, cell="npu_fp16", p50s=(1.0,) * 3, accelerator_ms=0.9))
    out = bsd.build_headline(frame(rows))
    first = out["speedup_ranges"][0]
    assert first["models"] == ["mobilenetv2", "resnet18"]
    assert (first["min"], first["max"], first["display"]) == (13.3333, 40.0, "13.3–40.0×")
    ae = next(e for e in out["speedups"] if e["model"] == "conv1d_autoencoder")
    assert ae["display"]["npu_int8_vs_cpu_fp32"] == "0.80×"


def test_speedups_are_formatted_with_one_decimal_from_1x_and_two_below():
    assert bsd.times(14.1991) == "14.2×"
    assert bsd.times(0.7465) == "0.75×"
    assert bsd.times_span([14.1991, 40.0583, 19.9281]) == "14.2–40.1×"
    assert bsd.times_span([5.0, 5.04]) == "5.0×"


def test_every_dataset_version_has_a_schema_file():
    assert sorted(bsd.DATASET_VERSIONS) == sorted(bsd.DATASETS)
    for name, version in bsd.DATASET_VERSIONS.items():
        assert (bsd.SCHEMA_DIR / f"{name}.v{version}.schema.json").is_file(), name


def test_batch_reports_per_sample_latency_and_marks_non_equivalent_batches():
    rows = (three(batch=1, p50s=(1.0, 1.0, 1.0))
            + three(batch=8, cell="npu_int8", p50s=(2.0, 2.0, 2.0), batch_not_equivalent=True))
    out = bsd.build_batch(frame(rows))["rows"]
    b8 = [r for r in out if r["batch"] == 8][0]
    assert b8["per_sample_ms"] == 0.25 and b8["throughput_samples_per_s"] == 4000.0
    assert b8["batch_not_equivalent"] is True
    assert [r for r in out if r["batch"] == 1][0]["batch_not_equivalent"] is False
    mixed = three(batch=8)
    mixed[0]["batch_not_equivalent"] = True
    with pytest.raises(ValueError, match="disagree"):
        bsd.build_batch(frame(mixed))


def test_finalization_cost_is_mode_1_over_default():
    rows = (three(batch=8, cell="npu_int8", p50s=(2.0, 2.0, 2.0), accelerator_ms=1.6)
            + three(batch=8, cell="npu_int8", finalization="1", p50s=(2.5, 2.5, 2.5),
                    accelerator_ms=2.0))
    row = bsd.build_finalization(frame(rows))["rows"][0]
    assert row["cost_ratio"] == 0.25 and row["accelerator_cost_ratio"] == 0.25


def test_init_aggregates_per_attempt_medians_and_keeps_the_trial_range():
    rows = [attempt(set="init", cell="npu_int8", repetition=i, init_cold_ms=c,
                    init_cold_min_ms=c - 100, init_cold_max_ms=c + 100, init_build_ms=c,
                    init_build_min_ms=c, init_build_max_ms=c, init_cached_ms=200.0,
                    init_cached_min_ms=190.0, init_cached_max_ms=210.0)
            for i, c in enumerate((1800.0, 2000.0, 1900.0))]
    row = bsd.build_init(frame(rows))["rows"][0]
    assert row["cold_ms"] == {"median": 1900.0, "min": 1800.0, "max": 2000.0,
                              "trial_min": 1700.0, "trial_max": 2100.0}
    assert row["cached_ms"]["median"] == 200.0
    cpu = [attempt(set="init", repetition=i, init_cold_ms=20.0, init_cold_min_ms=18.0,
                   init_cold_max_ms=25.0) for i in range(3)]
    assert bsd.build_init(frame(cpu))["rows"][0]["context_build_ms"] is None


def test_finalization_cost_is_displayed_as_a_signed_percentage():
    rows = (three(batch=8, cell="npu_int8", p50s=(2.0, 2.0, 2.0), accelerator_ms=None)
            + three(batch=8, cell="npu_int8", finalization="1", p50s=(2.49, 2.49, 2.49)))
    row = bsd.build_finalization(frame(rows))["rows"][0]
    assert row["display"] == {"cost_ratio": "+24.5%", "accelerator_cost_ratio": None}
    assert (bsd.percent(-0.0525), bsd.percent(0.0), bsd.percent(0.02, signed=False)) == (
        "−5.2%", "0.0%", "2.0%")


def init_rows(model, cell, cold, cached=None):
    return [attempt(model=model, set="init", cell=cell, repetition=i, init_cold_ms=cold,
                    init_cold_min_ms=cold, init_cold_max_ms=cold,
                    init_build_ms=cold if cached else None,
                    init_build_min_ms=cold if cached else None,
                    init_build_max_ms=cold if cached else None, init_cached_ms=cached,
                    init_cached_min_ms=cached, init_cached_max_ms=cached) for i in range(3)]


def test_break_even_counts_calls_until_the_npu_session_has_taken_less_time():
    rows = []
    for model, cpu32, cpu8, npu in (("resnet18", 12.0, 3.0, 0.3), ("conv1d_autoencoder",
                                                                   0.04, 0.05, 0.05)):
        rows += (three(model=model, cell="cpu_fp32", p50s=(cpu32,) * 3)
                 + three(model=model, cell="cpu_int8", variant="int8_folded", p50s=(cpu8,) * 3)
                 + three(model=model, cell="npu_int8", variant="int8_folded", p50s=(npu,) * 3)
                 + init_rows(model, "cpu_fp32", 25.0) + init_rows(model, "cpu_int8", 30.0)
                 + init_rows(model, "npu_int8", 1900.0, 210.0))
    out = bsd.build_init(frame(rows))["break_even"]
    by = {(e["model"], e["npu_start"], e["cpu_cell"]): e for e in out}
    assert len(out) == 8
    # (1900 - 25) / (12 - 0.3) = 160.26 -> 161 calls
    assert by[("resnet18", "cold", "cpu_fp32")]["calls"] == 161
    assert by[("resnet18", "cached", "cpu_int8")] == {
        "model": "resnet18", "npu_cell": "npu_int8", "npu_start": "cached",
        "cpu_cell": "cpu_int8", "calls": 67, "display": "67"}  # (210 - 30) / 2.7 = 66.7
    never = [e for e in out if e["model"] == "conv1d_autoencoder"]
    assert {(e["calls"], e["display"]) for e in never} == {(None, "never")}
    total = lambda init, call, n: init + call * n  # noqa: E731
    n = by[("resnet18", "cold", "cpu_fp32")]["calls"]
    assert total(1900.0, 0.3, n) < total(25.0, 12.0, n)
    assert total(1900.0, 0.3, n - 1) > total(25.0, 12.0, n - 1)
    assert bsd.count(1634) == "1,634"


def test_published_break_even_matches_the_published_medians():
    data = {n: json.loads((bsd.DEFAULT_OUTPUT / f"{n}.json").read_text(encoding="utf-8"))
            for n in ("headline", "init")}
    head = {(r["model"], r["cell"]): r["p50_ms"]["median"] for r in data["headline"]["rows"]}
    init = {(r["model"], r["cell"]): r for r in data["init"]["rows"]
            if r["normalization"] in ("folded", "single")}
    assert len(data["init"]["break_even"]) == 16
    for e in data["init"]["break_even"]:
        m = e["model"]
        npu_init = init[(m, "npu_int8")][f"{e['npu_start']}_ms"]["median"]
        cpu_init = init[(m, e["cpu_cell"])]["cold_ms"]["median"]
        npu_call, cpu_call = head[(m, "npu_int8")], head[(m, e["cpu_cell"])]
        if e["calls"] is None:
            assert npu_call >= cpu_call and e["display"] == "never"
            continue
        n = e["calls"]
        assert npu_init + npu_call * n < cpu_init + cpu_call * n
        assert npu_init + npu_call * (n - 1) >= cpu_init + cpu_call * (n - 1)


def test_meta_describes_each_model_task_and_tensors():
    meta = json.loads((bsd.DEFAULT_OUTPUT / "meta.json").read_text(encoding="utf-8"))
    by = {m["model"]: m for m in meta["models"]}
    assert by["resnet18"]["task"] == "image_classification"
    assert by["resnet18"]["inputs"] == [{"dtype": "float32", "name": "input",
                                         "shape": [1, 3, 224, 224]}]
    assert by["conv1d_autoencoder"]["task"] == "anomaly_detection"
    assert by["conv1d_autoencoder"]["outputs"][0]["shape"] == [1, 128, 1]


def test_spikes_compare_flagged_and_unflagged_attempts():
    rows = three(p50s=(1.0, 1.0, 1.02))
    rows[2].update(spikes_high=True, spike_rate=0.05, spike_mean_shift_ratio=0.2)
    row = bsd.build_spikes(frame(rows))["rows"][0]
    assert row["attempts_flagged"] == 1
    assert row["p50_flagged_vs_unflagged_ratio"] == 1.02
    assert row["spike_rate"]["max"] == 0.05
    assert row["display"] == {"spike_rate": "0.0%", "mean_shift_ratio": "0.0%",
                              "spike_rate_range": "0.0%–5.0%", "mean_shift_ratio_range": "0.0% to +20.0%"}


def test_rounding_and_json_values():
    assert bsd.r(1.234567) == 1.2346
    assert bsd.r(-0.00001) == 0.0
    assert bsd.r(float("nan")) is None
    assert bsd.r(True) is True
    assert bsd.ratio(1.0, 0) is None


# ---------------------------------------------------------------- the committed site data


@needs_published
def test_building_twice_gives_identical_files_that_follow_the_schemas():
    first = {n: bsd.serialize(d) for n, d in bsd.build_all().items()}
    second = {n: bsd.serialize(d) for n, d in bsd.build_all().items()}
    assert first == second
    assert sorted(first) == sorted(bsd.DATASETS)
    for name, text in first.items():
        assert bsd.schema_problems(name, json.loads(text)) == []


@needs_published
def test_the_committed_site_data_is_current():
    assert bsd.main(["--check"]) == 0


@needs_published
def test_schemas_reject_a_broken_dataset():
    doc = copy.deepcopy(bsd.build_all()["headline"])
    doc["rows"][0]["cell"] = "gpu_fp32"
    del doc["rows"][1]["p50_ms"]
    problems = bsd.schema_problems("headline", doc)
    assert any("gpu_fp32" in p for p in problems)
    assert any("p50_ms" in p for p in problems)


@needs_published
def test_headline_cells_are_the_published_model_files():
    rows = bsd.build_all()["headline"]["rows"]
    assert len(rows) == 16
    for r in rows:
        if r["model"] == "conv1d_autoencoder":
            assert not r["variant"].endswith("_folded")
        else:
            assert r["variant"].endswith("_folded")
        assert r["attempts"] == 3
        assert (r["accelerator_ms"]["median"] is not None) == r["cell"].startswith("npu")


def test_throughput_is_displayed_whole_with_separators_and_one_decimal_below_100():
    assert bsd.throughput(103225.8065) == "103,226"
    assert bsd.throughput(4000.0) == "4,000"
    assert bsd.throughput(100.4) == "100"
    assert bsd.throughput(79.5779) == "79.6"
    rows = three(batch=8, cell="npu_int8", p50s=(2.0, 2.0, 2.0))
    row = bsd.build_batch(frame(rows))["rows"][0]
    assert row["throughput_samples_per_s"] == 4000.0
    assert row["display"] == {"throughput_samples_per_s": "4,000"}


def test_batch_gain_is_the_largest_batch_throughput_over_batch_1():
    rows = []
    for model, b1, b8 in (("mobilenetv2", 0.25, 1.6), ("resnet18", 0.3, 1.8),
                          ("conv1d_autoencoder", 0.05, 0.08)):
        rows += (three(model=model, cell="npu_int8", variant="int8_folded", p50s=(b1,) * 3)
                 + three(model=model, cell="npu_int8", variant="int8_folded", batch=8,
                         p50s=(b8,) * 3, batch_not_equivalent=model != "conv1d_autoencoder"))
    out = bsd.build_batch(frame(rows))
    by = {g["model"]: g for g in out["gains"]}
    # 8 / 1.6 = 5000 samples/s against 1 / 0.25 = 4000 -> 1.25x
    assert by["mobilenetv2"] == {"model": "mobilenetv2", "cell": "npu_int8", "from_batch": 1,
                                 "to_batch": 8, "throughput_ratio": 1.25,
                                 "to_batch_not_equivalent": True,
                                 "display": {"throughput_ratio": "1.2×"}}
    assert by["conv1d_autoencoder"]["display"]["throughput_ratio"] == "5.0×"
    (gain_range,) = out["gain_ranges"]
    assert gain_range["models"] == ["mobilenetv2", "resnet18"]  # image models only
    assert (gain_range["min"], gain_range["max"]) == (1.25, 1.3333)
    assert gain_range["display"] == {"throughput_ratio": "1.2–1.3×"}


def test_init_ranges_cover_the_image_models_and_skip_pairs_that_never_break_even():
    rows = []
    for model, cpu32, npu, cold in (("mobilenetv2", 4.0, 0.25, 1800.0),
                                    ("resnet18", 12.0, 0.3, 2030.0),
                                    ("conv1d_autoencoder", 0.04, 0.05, 1600.0)):
        rows += (three(model=model, cell="cpu_fp32", p50s=(cpu32,) * 3)
                 + three(model=model, cell="npu_int8", variant="int8_folded", p50s=(npu,) * 3)
                 + init_rows(model, "cpu_fp32", 6.0 if model == "conv1d_autoencoder" else 24.5)
                 + init_rows(model, "npu_int8", cold, 214.0))
    out = bsd.build_init(frame(rows))
    ranges = {(x["cell"], x["start"]): x for x in out["ranges"]}
    assert ranges[("npu_int8", "cold")]["display"] == "1,800–2,030 ms"
    assert ranges[("npu_int8", "cold")]["models"] == ["mobilenetv2", "resnet18"]
    assert ranges[("npu_int8", "cached")]["display"] == "214 ms"
    assert ranges[("cpu_fp32", "cold")]["display"] == "24.5 ms"
    pairs = {(x["npu_start"], x["cpu_cell"]): x for x in out["break_even_ranges"]}
    # (214 - 24.5) / (4 - 0.25) = 50.5 -> 51; (214 - 24.5) / (12 - 0.3) = 16.2 -> 17
    assert pairs[("cached", "cpu_fp32")]["display"] == "17–51"
    ae = [r for r in out["rows"] if r["model"] == "conv1d_autoencoder" and r["cell"] == "npu_int8"]
    assert ae[0]["display"] == {"cold_ms": "1,600 ms", "context_build_ms": "1,600 ms",
                                "cached_ms": "214 ms"}
    assert (bsd.millis(1826.9), bsd.millis(99.96), bsd.millis(5.99)) == ("1,827", "100.0", "6.0")
    assert bsd.count_span([1634, 524]) == "524–1,634"


def test_sustained_summaries_give_the_drift_range_per_provider():
    assert bsd.leg_provider("resnet18_b1_cpu_fp32") == "cpu"
    assert bsd.leg_provider("resnet18_b1_npu_int8") == "npu"
    with pytest.raises(ValueError, match="no single provider"):
        bsd.leg_provider("resnet18_b1_fp32")
    data = json.loads((bsd.DEFAULT_OUTPUT / "sustained.json").read_text(encoding="utf-8"))
    for summary in data["summaries"]:
        legs = [r for r in data["rows"] if r["provider"] == summary["provider"]]
        assert summary["legs"] == len(legs)
        assert summary["min"] == min(r["drift_ratio"] for r in legs)
        assert summary["display"]["drift_ratio"] == bsd.span(
            [r["drift_ratio"] for r in legs], bsd.percent)
    assert {s["provider"] for s in data["summaries"]} == {"cpu", "npu"}


def test_spikes_mark_the_main_configurations():
    rows = (three(configuration="m_b1_cpu_fp32_folded")
            + three(configuration="m_b8_npu_int8_folded", batch=8, cell="npu_int8")
            + three(configuration="m_b1_cpu_fp32_folded_init", set="init")
            + three(configuration="m_b1_cpu_int8", cell="cpu_int8", variant="int8",
                    normalization="external")
            + three(configuration="m_b8_npu_int8_folded_finalization1", batch=8,
                    cell="npu_int8", finalization="1"))
    main = {r["configuration"]: r["main"] for r in bsd.build_spikes(frame(rows))["rows"]}
    assert main == {"m_b1_cpu_fp32_folded": True, "m_b8_npu_int8_folded": True,
                    "m_b1_cpu_fp32_folded_init": False, "m_b1_cpu_int8": False,
                    "m_b8_npu_int8_folded_finalization1": False}


def test_accuracy_formatting():
    assert bsd.accuracy_percent(0.5956) == "59.56%"
    assert bsd.interval_percent(0.5859, 0.6052) == "58.59–60.52%"
    assert bsd.points(-0.0037) == "−0.37 points"
    assert bsd.points(0.0) == "+0.00 points"
    assert bsd.points_span([0.0013, 0.0015, 0.0014]) == "+0.13 to +0.15 points"
    assert (bsd.pvalue(0.05452), bsd.pvalue(1.0), bsd.pvalue(2e-117)) == ("0.055", "1.000", "<0.001")
    assert bsd.verdict(0.0421) == "significant (McNemar p = 0.042)"
    assert bsd.verdict(0.367) == "not significant (McNemar p = 0.367)"
    assert bsd.verdict(1e-9) == "significant (McNemar p < 0.001)"


def published_accuracy():
    return bsd.build_accuracy(bsd.accuracy_rows(bsd.ACCURACY_DIR), bsd.ACCURACY_DIR)


def test_accuracy_deltas_are_against_the_models_cpu_fp32_row():
    acc = published_accuracy()
    rows = [r for r in acc["rows"] if r["task"] == "classification"]
    base = {r["model"]: r for r in rows if r["cell"] == "cpu_fp32"}
    for r in rows:
        if r["cell"] == "cpu_fp32":
            assert r["top1_delta_vs_cpu_fp32"] is None
            assert r["display"]["top1_delta_vs_cpu_fp32"] is None
        else:
            assert r["top1_delta_vs_cpu_fp32"] == bsd.r(r["top1"] - base[r["model"]]["top1"])
    mnv2_int8 = next(r for r in rows if r["model"] == "mobilenetv2" and r["cell"] == "cpu_int8"
                     and r["normalization"] == "folded")
    assert mnv2_int8["display"] == {"top1": "59.19%", "top1_ci95": "58.22–60.15%",
                                    "top5": "81.83%", "top5_ci95": "81.06–82.57%",
                                    "top1_delta_vs_cpu_fp32": "−0.37 points"}
    ae = [r for r in acc["rows"] if r["task"] == "anomaly_detection"]
    assert {r["display"]["events"] for r in ae} == {"2 of 4", "4 of 4"}
    assert all(r["top1_delta_vs_cpu_fp32"] is None for r in ae)
    assert [e["display"] for e in acc["evaluation"]] == ["10,000 images", "11,230 windows"]


def test_accuracy_comparisons_and_summaries_follow_the_published_comparisons():
    acc = published_accuracy()
    recorded = {c["name"]: c for c in bsd.read_json(bsd.ACCURACY_DIR / "comparisons.json")
                ["comparisons"]}
    assert len(acc["comparisons"]) == 3 * len(bsd.ACCURACY_COMPARISONS)
    for c in acc["comparisons"]:
        src = recorded[c["name"]]
        assert c["p_value"] == bsd.r(src["p_value"])
        assert c["significant"] == (src["p_value"] < acc["significance_level"])
        assert c["images"] == 10000
    by = {(c["model"], c["comparison"], c["normalization"]): c for c in acc["comparisons"]}
    # The one significant difference: MobileNetV2, INT8 against FP32, external files.
    assert [k for k, c in by.items() if c["significant"]] == [
        ("mobilenetv2", "cpu_int8_vs_cpu_fp32", "external")]
    assert by[("mobilenetv2", "cpu_int8_vs_cpu_fp32", "folded")]["display"]["p_value"] == "0.055"
    summary = {(s["comparison"], s["normalization"]): s for s in acc["summaries"]}
    npu = summary[("npu_int8_vs_cpu_int8", "folded")]
    assert npu["significant_count"] == 0
    assert npu["display"] == {"top1_delta": "+0.13 to +0.15 points", "p_value": "0.225–0.367"}
    assert ("npu_int8_vs_cpu_int8", "external") not in summary


def test_accuracy_vs_speed_points_carry_the_accuracy_display_strings():
    data = json.loads((bsd.DEFAULT_OUTPUT / "accuracy_vs_speed.json").read_text(encoding="utf-8"))
    acc = json.loads((bsd.DEFAULT_OUTPUT / "accuracy.json").read_text(encoding="utf-8"))
    by = {(r["model"], r["cell"]): r for r in acc["rows"] if r["normalization"] != "external"}
    assert len(data["rows"]) == 16
    for p in data["rows"]:
        a = by[(p["model"], p["cell"])]
        if p["metric"] == "top1":
            assert p["display"] == {"value": a["display"]["top1"],
                                    "value_ci95": a["display"]["top1_ci95"]}
            assert p["value_ci95"] == a["top1_ci95"]
        else:
            assert p["display"] == {"value": a["display"]["roc_auc"], "value_ci95": None}


def external_run(model, mode1, p50, accelerator):
    return {"model_file": f"{model}_int8_b8.onnx", "model_sha256": "a" * 64,
            "ep_options": ({"htp_performance_mode": "burst",
                            "htp_graph_finalization_optimization_mode": "1"} if mode1
                           else {"htp_performance_mode": "burst"}),
            "p50_ms": p50, "accelerator_ms": accelerator, "trials": 3, "measured_iterations": 100,
            "timestamp_utc": "2026-11-27T00:00:00.000Z", "sha256": "b" * 64}


def test_external_finalization_gives_the_folded_against_external_2x2(tmp_path):
    rows = (three(model="resnet18", batch=8, cell="npu_int8", variant="int8_folded",
                  p50s=(1.8, 1.8, 1.8), accelerator_ms=1.6)
            + three(model="resnet18", batch=8, cell="npu_int8", variant="int8_folded",
                    finalization="1", p50s=(2.7, 2.7, 2.7), accelerator_ms=2.5))
    findings = tmp_path / "findings.json"
    findings.write_text(json.dumps({"description": "earlier runs", "results": [
        external_run("resnet18", False, 2.0, 2.0), external_run("resnet18", True, 2.5, 2.5)]}),
        encoding="utf-8")
    data = bsd.with_external_finalization(bsd.build_finalization(frame(rows)), findings)
    assert data["cost_range"]["display"] == "+50.0%"
    ext = data["external"]
    assert ext["published"] is False and ext["source_sha256"] == bsd.sha256_file(findings)
    assert ext["rows"][0]["display"] == {"cost_ratio": "+25.0%",
                                         "accelerator_cost_ratio": "+25.0%"}
    effect = ext["fold_effect"][0]
    # Folding speeds up the default graph (-20% accelerator), not the mode-1 graph (0%).
    assert effect["display"] == {"default_p50": "−10.0%", "default_accelerator": "−20.0%",
                                 "mode_1_p50": "+8.0%", "mode_1_accelerator": "0.0%"}
    assert ext["fold_effect_ranges"]["display"]["default_accelerator"] == "−20.0%"
    findings.write_text(json.dumps({"description": "", "results": [
        external_run("resnet18", False, 2.0, 2.0)]}), encoding="utf-8")
    with pytest.raises(ValueError, match="one default and one mode-1"):
        bsd.with_external_finalization(bsd.build_finalization(frame(rows)), findings)


def test_published_fold_effect_matches_the_results_write_up():
    data = json.loads((bsd.DEFAULT_OUTPUT / "finalization.json").read_text(encoding="utf-8"))
    ranges = data["external"]["fold_effect_ranges"]["display"]
    assert ranges["default_accelerator"] == "−12.6% to −8.5%"
    assert ranges["mode_1_accelerator"] == "−2.6% to +7.0%"
    assert [r["model"] for r in data["external"]["rows"]] == list(bsd.IMAGE_CLASSIFICATION_MODELS)


def test_variants_display_the_folded_against_external_change():
    rows = []
    for cell, ext, fold in (("cpu_int8", 1.0, 1.02), ("npu_int8", 0.30, 0.26)):
        for norm, variant, p50 in (("external", "int8", ext), ("folded", "int8_folded", fold)):
            rows += three(cell=cell, normalization=norm, variant=variant, p50s=(p50,) * 3,
                          accelerator_ms=None if cell == "cpu_int8" else p50 - 0.03)
    data = bsd.build_variants(frame(rows), [], bsd.ACCURACY_DIR)
    by = {r["cell"]: r for r in data["rows"]}
    assert by["cpu_int8"]["display"]["p50_change"] == "+2.0%"
    assert by["cpu_int8"]["display"]["accelerator_change"] is None
    assert by["npu_int8"]["display"]["p50_change"] == "−13.3%"
    summary = {s["cell"]: s for s in data["summaries"]}
    assert summary["npu_int8"]["display"] == {"p50_change": "−13.3%", "p50_reduction": "13.3%"}
    assert summary["cpu_int8"]["display"]["p50_reduction"] is None


def test_variant_accuracy_shows_fp32_files_agree_on_every_image():
    data = json.loads((bsd.DEFAULT_OUTPUT / "variants.json").read_text(encoding="utf-8"))
    summary = {s["cell"]: s for s in data["accuracy_summaries"]}
    assert summary["cpu_fp32"]["identical_top1"] is True
    assert summary["cpu_fp32"]["display"]["top1_agreement"] == "100.00%"
    assert summary["cpu_int8"]["significant_count"] == 0
    assert len(data["accuracy"]) == 3 * len(bsd.VARIANT_COMPARISONS)


def test_device_display_names_the_processor_and_the_laptop():
    device = {"manufacturer": "Microsoft Corporation",
              "model": "Microsoft Surface Laptop, 7th Edition"}
    out = bsd.device_display(device, "Snapdragon(R) X 10-core X1P64100 @ 3.40 GHz")
    assert out == {"processor": "Snapdragon X Plus (X1P64100)",
                   "device": "Microsoft Surface Laptop, 7th Edition",
                   "summary": "Microsoft Surface Laptop, 7th Edition with a "
                              "Snapdragon X Plus (X1P64100)"}
    assert bsd.device_display(device, "Snapdragon(R) X Elite - X1E78100 - Qualcomm(R) Oryon(TM) "
                              "CPU")["processor"] == "Snapdragon X Elite (X1E78100)"


def test_device_display_falls_back_to_the_cleaned_cpu_string(capsys):
    device = {"manufacturer": "Contoso", "model": "Laptop"}
    out = bsd.device_display(device, "Snapdragon(R) X  8-core X1X26100 @ 2.97 GHz")
    assert out["processor"] == "Snapdragon X 8-core X1X26100 @ 2.97 GHz"
    assert out["summary"] == "Laptop with a Snapdragon X 8-core X1X26100 @ 2.97 GHz"
    assert "warning: no product name" in capsys.readouterr().err
    out = bsd.device_display(device, "Intel(R) Core(TM) i7-1185G7")
    assert out["processor"] == "Intel Core i7-1185G7"
    assert out["summary"] == "Laptop with an Intel Core i7-1185G7"
    bsd.device_display(device, "Snapdragon(R) X 10-core X1P64100 @ 3.40 GHz")
    assert "X1P64100" not in capsys.readouterr().err.split("i7-1185G7")[-1]


def test_sustained_windows_and_thermal_probes_are_formatted():
    assert bsd.leg_identity("resnet18_b1_npu_int8") == {"model": "resnet18", "cell": "npu_int8"}
    with pytest.raises(ValueError, match="no known model"):
        bsd.leg_identity("other_b1_cpu_fp32")
    windows = bsd.leg_windows([13.2839, 0.3529], 30.0)
    assert [w["display"] for w in windows] == [{"time": "0–30 s", "p50_ms": "13.28 ms"},
                                               {"time": "30–60 s", "p50_ms": "0.3529 ms"}]
    assert (bsd.minutes(180.0), bsd.minutes(60.0)) == ("3 minutes", "1 minute")

    def manifest(drift):
        return {"suite": {"name": "s"}, "thermal_baseline": {"p50_ms": 10.0},
                "preflight": [{"checks": [{"name": "thermal_recovery",
                                           "details": {"tolerance_ratio": 0.03}}]}],
                "thermal_probes": [{"trigger": "final", "p50_ms": 10.0 * (1 + drift),
                                    "drift_ratio": drift}]}

    out = bsd.thermal_summary({"a": manifest(-0.059), "b": manifest(-0.052)})
    assert out["display"] == {"tolerance_ratio": "3%", "final_drift_ratio": "−5.9% to −5.2%",
                              "final_faster": "5.2%–5.9%"}
    assert bsd.thermal_summary({"a": manifest(0.01)})["display"]["final_faster"] is None


def test_batch_8_accuracy_is_compared_with_batch_4_on_the_published_files():
    data = json.loads((bsd.DEFAULT_OUTPUT / "batch.json").read_text(encoding="utf-8"))
    recorded = {c["name"]: c for c in bsd.read_json(bsd.ACCURACY_DIR / "comparisons.json")
                ["comparisons"]}
    assert [r["model"] for r in data["accuracy"]] == list(bsd.IMAGE_CLASSIFICATION_MODELS)
    for row in data["accuracy"]:
        assert "folded" in row["name"]
        assert row["p_value"] == bsd.r(recorded[row["name"]]["p_value"])
    summary = data["accuracy_summary"]
    assert summary["significant_count"] == 0
    assert summary["display"]["top1_delta"] == "−0.05 to +0.00 points"
