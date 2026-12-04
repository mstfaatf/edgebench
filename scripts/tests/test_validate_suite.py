"""Suite configuration and manifest schemas, and scripts/validate_suite.py.

The configuration fixtures in fixtures/suite/ are shared with the engine's tests
(engine/tests/suite_test.cpp): valid/ holds configurations both accept; each
invalid/ fixture says whether the schema alone can reject it ("expect.schema")
and which error kind the engine reports ("expect.engine_kind").
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import validate_results as vr
import validate_suite as vs

REPO = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "suite"
VALID = sorted((FIXTURES / "valid").glob("*.json"))
INVALID = sorted((FIXTURES / "invalid").glob("*.json"))
EXAMPLE_MANIFEST = REPO / "docs" / "examples" / "suite" / "example-suite-manifest.json"
CONFIGS = sorted((REPO / "benchmarks" / "configs").glob("*.json"))

# The canonical hash of valid/explicit_cpu.json; the engine's test pins the same value.
EXPLICIT_CPU_HASH = "ec3a3527ee0872df1e2872db3b511d64a8fe3ef221395162dff32ff4ddf2a5bb"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", VALID + CONFIGS, ids=lambda p: p.name)
def test_valid_configurations_pass_the_schema(path):
    assert vs.validate_file(path) == []


@pytest.mark.parametrize("path", INVALID, ids=lambda p: p.stem)
def test_invalid_fixture_schema_verdict(path):
    fixture = load(path)
    issues = vs.schema_issues(fixture["config"], "suite-config", "1.0.0")
    if fixture["expect"]["schema"] == "invalid":
        assert issues, f"{path.name}: the schema should reject it ({fixture['description']})"
    else:
        assert issues == [], f"{path.name}: only the engine can reject it, the schema says {issues}"


def test_every_invalid_fixture_names_an_engine_kind():
    kinds = {load(p)["expect"]["engine_kind"] for p in INVALID}
    assert {"invalid_combination", "unknown_model", "model_file_mismatch", "unmatched_exclude",
            "duplicate_configuration", "no_model_file"} <= kinds
    assert len(INVALID) >= 15


def test_config_hash_is_canonical_and_pinned():
    doc = load(FIXTURES / "valid" / "explicit_cpu.json")
    assert vs.config_hash(doc) == EXPLICIT_CPU_HASH
    reordered = json.loads(json.dumps(doc, sort_keys=True, indent=7))
    assert vs.config_hash(reordered) == EXPLICIT_CPU_HASH
    doc["repetitions"] = 3
    assert vs.config_hash(doc) != EXPLICIT_CPU_HASH


def manifest():
    return load(EXAMPLE_MANIFEST)


def manifest_issues(doc):
    issues = vs.schema_issues(doc, "suite-manifest", "1.0.0")
    return issues or vs.manifest_issues(doc, None)


def test_example_manifest_passes():
    assert manifest_issues(manifest()) == []


def tampered(change):
    doc = copy.deepcopy(manifest())
    change(doc)
    return manifest_issues(doc)


def test_counts_must_match_the_runs():
    def change(m):
        m["counts"]["done"] += 1
    assert any("/counts/done" in i for i in tampered(change))


def test_order_index_must_follow_the_list():
    def change(m):
        m["runs"][0]["order_index"], m["runs"][1]["order_index"] = 1, 0
    assert any("order_index" in i for i in tampered(change))


def test_config_hash_must_match_the_config():
    def change(m):
        m["suite"]["config"]["repetitions"] = 99
    assert any("config_sha256" in i for i in tampered(change))


def two_rounds(m):
    """The example (one repetition) as a valid rotated suite of two repetitions."""
    m["repetitions"] = m["suite"]["config"]["repetitions"] = 2
    m["suite"]["config_sha256"] = vs.config_hash(m["suite"]["config"])
    second = copy.deepcopy(m["runs"])
    for r in second:
        r["repetition"] = 1
        r["run_id"] = r["run_id"][::-1]
        r["short_id"] = r["run_id"][:12]
    m["runs"] += second
    for i, r in enumerate(m["runs"]):
        r["order_index"] = i
    m["counts"]["done"] = len(m["runs"])


def test_rotated_rounds_run_every_configuration_once():
    assert tampered(two_rounds) == []

    def change(m):
        two_rounds(m)
        m["runs"][0], m["runs"][-1] = m["runs"][-1], m["runs"][0]
        for i, r in enumerate(m["runs"]):
            r["order_index"] = i
    assert any("round" in i for i in tampered(change))


def test_skipped_preflight_is_never_publishable():
    def change(m):
        m["invocations"][0]["skip_preflight"] = True
        m["preflight_ever_skipped"] = True
        m["publishable"] = True
        m["not_publishable_reasons"] = []
    assert any("/publishable" in i for i in tampered(change))


def test_a_done_run_needs_a_validated_result():
    def change(m):
        m["runs"][0]["validation"] = None
    assert tampered(change)


def test_repetitions_must_be_complete():
    def change(m):
        two_rounds(m)
        m["runs"] = m["runs"][:-1]
        m["counts"]["done"] -= 1
    assert any("repetitions" in i for i in tampered(change))


def test_results_validator_skips_suite_documents():
    assert vr.is_accuracy_document(EXAMPLE_MANIFEST)
    assert vr.is_accuracy_document(FIXTURES / "valid" / "explicit_cpu.json")


def test_result_files_are_checked_when_present(tmp_path):
    doc = manifest()
    issues = vs.manifest_issues(doc, tmp_path)  # no result files next to the copy
    assert any("does not exist" in i for i in issues)


def test_gate_passed_follows_the_latest_preflight():
    def change(m):
        m["gate_passed"] = not m["gate_passed"]
    assert any("/gate_passed" in i for i in tampered(change))


def test_a_lost_gate_is_not_publishable():
    def change(m):
        for c in m["preflight"][-1]["checks"]:
            c["status"] = "pass"
        names = {c["name"] for c in m["preflight"][-1]["checks"]}
        for name in vs.GATE_CHECKS:
            if name not in names:
                m["preflight"][-1]["checks"].append(
                    {"name": name, "status": "pass", "summary": "", "details": {}})
        m["gate_passed"] = True
        m["gate_lost"] = "not on AC power"
        m["publishable"] = True
        m["not_publishable_reasons"] = []
    assert any("/publishable" in i for i in tampered(change))


def passing_gate(m):
    """Make the example's suite-wide conditions publishable."""
    for c in m["preflight"][-1]["checks"]:
        c["status"] = "pass"
    names = {c["name"] for c in m["preflight"][-1]["checks"]}
    for name in vs.GATE_CHECKS:
        if name not in names:
            m["preflight"][-1]["checks"].append(
                {"name": name, "status": "pass", "summary": "", "details": {}})
    m["gate_passed"] = True
    m["tool"]["git_dirty"] = False
    m["publishable"] = True
    m["not_publishable_reasons"] = []


def test_a_publishable_suite_passes_with_a_passing_gate():
    assert tampered(passing_gate) == []


def test_a_thermally_unverified_run_makes_the_suite_not_publishable():
    def change(m):
        passing_gate(m)
        m["runs"][2]["thermally_unverified"] = True
    issues = tampered(change)
    assert any("/publishable" in i and "1 are thermally unverified" in i for i in issues), issues


def test_a_runs_publishable_flag_follows_its_status_and_thermal_state():
    def unverified_but_publishable(m):
        passing_gate(m)
        m["publishable"] = False
        m["not_publishable_reasons"] = ["1 of 4 runs thermally unverified: run 1"]
        m["runs"][0]["thermally_unverified"] = True
        m["runs"][0]["publishable"] = True
    assert any("/runs/0/publishable" in i for i in tampered(unverified_but_publishable))

    def consistent(m):
        passing_gate(m)
        m["publishable"] = False
        m["not_publishable_reasons"] = ["1 of 4 runs thermally unverified: run 1"]
        m["runs"][0]["thermally_unverified"] = True
        m["runs"][0]["publishable"] = False
        m["runs"][1]["publishable"] = True
    assert tampered(consistent) == []

    def gate_not_passed(m):  # a gate check warned: no run is publishable
        m["preflight"][-1]["checks"][0]["status"] = "warn"
        m["gate_passed"] = False
        m["publishable"] = False
        m["not_publishable_reasons"] = ["the gate did not pass"]
        m["runs"][1]["publishable"] = True
    assert any("/runs/1/publishable" in i for i in tampered(gate_not_passed))


def test_retry_skipped_only_on_a_retry_worthy_run():
    def on_a_clean_run(m):
        m["runs"][0]["retry_skipped"] = "the machine did not recover"
    assert any("/runs/0/retry_skipped" in i for i in tampered(on_a_clean_run))

    def on_an_unverified_run(m):
        m["runs"][0]["thermally_unverified"] = True
        m["runs"][0]["retry_skipped"] = "the machine did not recover"
    assert not any("retry_skipped" in i for i in tampered(on_an_unverified_run))


def test_a_retry_probe_is_a_valid_trigger():
    def change(m):
        m["thermal_probes"].append({
            "at_utc": "2026-11-28T02:05:00.000Z", "trigger": "retry", "before_run_order_index": 0,
            "attempt": 1, "p50_ms": 1.0, "drift_ratio": 0.0, "within_tolerance": True,
            "failure": None, "log_file": "preflight/thermal-monitor/retry-1-1.log",
            "result_file": None})
    assert tampered(change) == []


def test_retries_need_a_history():
    def change(m):
        m["runs"][0]["retries"] = 1
    assert any("/retries" in i for i in tampered(change))


@pytest.mark.parametrize("bad", [
    {"preflight": {"checks": ["thermals"]}},
    {"preflight": {"idle": {"max_cpu_ratio": 2}}},
    {"preflight": {"sustained_load": {"legs": [{"provider": "cpu", "precision": "fp32", "duration_s": 60}]}}},
    {"in_flight": {"on_gate_loss": "ignore"}},
    {"retry_flagged": 9},
])
def test_gate_settings_outside_the_schema_are_rejected(bad):
    doc = load(FIXTURES / "valid" / "explicit_cpu.json")
    doc.update(bad)
    assert vs.schema_issues(doc, "suite-config", "1.0.0")


def test_the_default_gate_is_the_engines():
    schema = json.loads((REPO / "schemas" / "suite-config.v1.0.0.schema.json").read_text(encoding="utf-8"))
    checks = schema["properties"]["preflight"]["properties"]["checks"]
    all_checks = tuple(checks["items"]["enum"])
    assert tuple(checks["default"]) == all_checks  # every check runs by default
    # every check gates publishability except sustained_load (characterization only)
    assert vs.GATE_CHECKS == tuple(c for c in all_checks if c != "sustained_load")
