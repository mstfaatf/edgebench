"""Tests for scripts/verify_provenance.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import verify_provenance as vp


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_set(root: Path) -> Path:
    """A small published directory: one configuration, one attempt with an NPU context build."""
    files = {
        "results/aaa/run.json": b'{"result": 1}',
        "results/aaa/run/latencies.csv": b"trial,iteration,ms\r\n0,0,1.0\r\n",
        "results/aaa/cache_build/build.json": b'{"build": 1}',
        "results/aaa/cache_build/build/summary.csv": b"row\r\n",
        "suites/s1/suite-manifest.json": b'{"manifest": 1}',
        "suites/s1/suite-config.json": b'{"config": 1}',
    }
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    provenance = {
        "provenance_version": "1.0.0",
        "sources": [{"manifest": "suites/s1/suite-manifest.json", "manifest_sha256": sha(files["suites/s1/suite-manifest.json"])}],
        "configurations": [
            {
                "attempts": [
                    {
                        "result": "results/aaa/run.json",
                        "sha256": sha(files["results/aaa/run.json"]),
                        "files": [{"path": "results/aaa/run/latencies.csv", "sha256": sha(files["results/aaa/run/latencies.csv"])}],
                        "cache_build": {
                            "result": "results/aaa/cache_build/build.json",
                            "sha256": sha(files["results/aaa/cache_build/build.json"]),
                            "files": [{"path": "results/aaa/cache_build/build/summary.csv", "sha256": sha(files["results/aaa/cache_build/build/summary.csv"])}],
                        },
                    }
                ]
            }
        ],
    }
    (root / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    return root


def test_a_matching_set_passes(tmp_path, capsys):
    root = make_set(tmp_path)
    assert vp.verify(root) == (5, [])
    assert vp.main([str(root)]) == 0
    assert capsys.readouterr().out.startswith("PASS: all 5 files")


def test_a_changed_file_fails(tmp_path, capsys):
    root = make_set(tmp_path)
    (root / "results/aaa/run/latencies.csv").write_bytes(b"tampered")
    assert vp.verify(root)[1] == ["changed    results/aaa/run/latencies.csv"]
    assert vp.main([str(root)]) == 1
    assert "FAIL: 1 problem(s)" in capsys.readouterr().out


def test_a_missing_file_fails(tmp_path):
    root = make_set(tmp_path)
    (root / "results/aaa/cache_build/build.json").unlink()
    assert vp.verify(root)[1] == ["missing    results/aaa/cache_build/build.json"]


def test_a_file_that_is_not_listed_fails(tmp_path):
    root = make_set(tmp_path)
    (root / "results/aaa/extra.json").write_text("{}")
    assert vp.verify(root)[1] == ["not listed results/aaa/extra.json"]


def test_the_suite_config_is_allowed_without_a_hash(tmp_path):
    root = make_set(tmp_path)
    assert not (root / "suites/s1/suite-config.json").samefile(root / "provenance.json")
    assert vp.verify(root)[1] == []


def test_an_unreadable_provenance_file_exits_2(tmp_path, capsys):
    assert vp.main([str(tmp_path)]) == 2
    (tmp_path / "provenance.json").write_text("not json")
    assert vp.main([str(tmp_path)]) == 2
    assert "cannot read the provenance file" in capsys.readouterr().err


def test_the_same_path_with_two_hashes_is_refused(tmp_path):
    root = make_set(tmp_path)
    prov = json.loads((root / "provenance.json").read_text())
    prov["configurations"][0]["attempts"][0]["files"].append({"path": "results/aaa/run.json", "sha256": "0" * 64})
    (root / "provenance.json").write_text(json.dumps(prov))
    assert vp.main([str(root)]) == 2


@pytest.mark.skipif(not (vp.DEFAULT_DIR / "provenance.json").is_file(), reason="published latency results not present")
def test_the_published_results_match_their_provenance():
    checked, problems = vp.verify(vp.DEFAULT_DIR)
    assert problems == []
    assert checked > 0
