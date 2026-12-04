"""Merge finished `edgebench suite` runs into the published latency dataset.

Reads one or more suite directories (docs/suite.md) and, for every
configuration (``configuration_id``), selects the attempts whose own result is
publishable: the run is done, its result validated, it is not thermally
unverified, and the result's ``suite.publishable`` is true. Only the attempt a
suite kept for a run is a candidate (an attempt the suite replaced by a retry
lives in ``discarded/`` and is never selected). The selection is made per
attempt, not per repetition index: a configuration whose repetition 0 failed
the thermal check in one suite takes its attempts from the others.

The script fails (exit 1, nothing written) unless every configuration ends up
with exactly ``--attempts`` publishable attempts (default 3), the same
configuration means the same settings in every suite, and no attempt
(suite, run ID, attempt) is selected twice.

Output (``--output``, default benchmarks/results/published/latency/; replaced
as a whole):

- ``results/<configuration>/``: the selected result files, byte for byte, with
  the directory of latency CSVs (and QNN profiles) each one links to, and for
  NPU runs that load an EP context the result of the cache build run that made
  it (``cache_build/``). ``<configuration>`` is the first 12 hex digits of the
  configuration ID (the result file names start with the run label), which
  keeps every path short enough for a Windows checkout (MAX_PATH_LENGTH below).
  provenance.json names each configuration: the run label, with ``_init``
  appended for the configurations of the initialization set (5 trials of 20
  iterations, cold sessions).
- ``suites/<suite directory>/``: each suite's manifest and configuration file,
  unchanged (pre-flight gate, thermal probes, sustained-load series).
- ``provenance.json``: every published file with its source suite, run ID,
  repetition, attempt, original path and SHA256, and corrections to what a
  suite manifest says (for example a ``publishable`` flag written by an older
  engine that did not yet judge runs one by one).

Every selected result (and cache build result) is validated in strict mode
(scripts/validate_results.py) after copying.

Standard library and jsonschema only; reads files, runs no model.

Usage:
    python scripts/publish_suites.py SUITE_DIR [SUITE_DIR ...] [--output DIR] [--attempts N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import validate_results as vr  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "results" / "published" / "latency"
PROVENANCE_VERSION = "1.0.0"
MANIFEST_NAME = "suite-manifest.json"
CONFIG_NAME = "suite-config.json"
# The initialization set: short cold-session runs that measure session creation.
INIT_SET_SHAPE = {"trials": 5, "iterations": 20, "warmup": 5}
LATENCY_SET_SHAPE = {"trials": 3, "iterations": 100, "warmup": 20}
# Longest path, relative to the repository root, the published dataset may have:
# a checkout up to 260 - 180 = 80 characters deep stays below Windows' MAX_PATH.
MAX_PATH_LENGTH = 180
# Configuration keys that name where a setting came from, not what it is.
NOT_SETTINGS = ("source", "model_file_path")


class PublishError(Exception):
    """The suites cannot be merged as asked; the message says why."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def measurement_set(configuration: dict[str, Any]) -> str:
    """'latency' or 'init', from the trial shape of a configuration."""
    shape = {k: configuration[k] for k in INIT_SET_SHAPE}
    if shape == INIT_SET_SHAPE:
        return "init"
    if shape == LATENCY_SET_SHAPE:
        return "latency"
    raise PublishError(f"configuration {configuration.get('label')}: trials/iterations/warmup "
                       f"{shape} are neither the latency set {LATENCY_SET_SHAPE} nor the "
                       f"initialization set {INIT_SET_SHAPE}")


def directory_name(configuration: dict[str, Any]) -> str:
    label = configuration["label"]
    return f"{label}_init" if measurement_set(configuration) == "init" else label


def settings(configuration: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in configuration.items() if k not in NOT_SETTINGS}


@dataclass
class Candidate:
    """The attempt a suite kept for one of its runs."""
    suite: str                # suite directory name
    suite_dir: Path
    run: dict[str, Any]       # the manifest's run entry
    result: dict[str, Any] | None
    reasons: list[str] = field(default_factory=list)  # why it is not publishable

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.suite, self.run["run_id"], self.run["attempts"])

    @property
    def publishable(self) -> bool:
        return not self.reasons


def judge(run: dict[str, Any], result: dict[str, Any] | None) -> list[str]:
    """Why a kept attempt is not publishable (empty: it is)."""
    reasons = []
    if run["status"] != "done":
        reasons.append(f"status {run['status']}")
    if run.get("validation") != "passed":
        reasons.append(f"validation {run.get('validation')}")
    if run.get("thermally_unverified"):
        reasons.append("thermally unverified")
    if result is None:
        reasons.append("no result file")
    else:
        suite = result.get("suite") or {}
        if suite.get("publishable") is not True:
            reasons.append("the result's suite.publishable is not true")
        if suite.get("run_id") != run["run_id"] or suite.get("attempt") != run["attempts"]:
            reasons.append("the result's suite block names another run or attempt")
    if run.get("publishable") is False and not reasons:
        reasons.append("the manifest marks the run not publishable")
    return reasons


def load_candidates(suite_dir: Path) -> tuple[dict[str, Any], list[Candidate]]:
    manifest = read_json(suite_dir / MANIFEST_NAME)
    out = []
    for run in manifest["runs"]:
        result = None
        if run.get("result_file"):
            path = suite_dir / run["result_file"]
            if path.is_file():
                if run.get("result_sha256") and sha256_file(path) != run["result_sha256"]:
                    raise PublishError(f"{path}: SHA256 differs from the manifest's result_sha256")
                result = read_json(path)
        out.append(Candidate(suite_dir.name, suite_dir, run, result, judge(run, result)))
    return manifest, out


def select(candidates: list[Candidate], attempts: int) -> dict[str, list[Candidate]]:
    """configuration_id -> the selected publishable attempts; raises PublishError."""
    by_config: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        by_config[c.run["configuration_id"]].append(c)
    problems = []
    selected: dict[str, list[Candidate]] = {}
    seen: set[tuple[str, str, int]] = set()
    for config_id, group in by_config.items():
        first = settings(group[0].run["configuration"])
        for c in group[1:]:
            if settings(c.run["configuration"]) != first:
                problems.append(f"configuration {config_id[:12]}: {c.suite} records other "
                                f"settings than {group[0].suite}")
        good = [c for c in group if c.publishable]
        for c in good:
            if c.key in seen:
                problems.append(f"attempt {c.key} selected twice")
            seen.add(c.key)
        if len(good) != attempts:
            label = group[0].run["configuration"].get("label", config_id[:12])
            rejected = "; ".join(f"{c.suite} rep {c.run['repetition']} attempt "
                                 f"{c.run['attempts']}: {', '.join(c.reasons)}"
                                 for c in group if not c.publishable)
            problems.append(f"{label} ({config_id[:12]}): {len(good)} publishable attempts, "
                            f"need {attempts}" + (f" (not publishable: {rejected})" if rejected
                                                  else ""))
        selected[config_id] = sorted(good, key=lambda c: (c.run["started_utc"], c.suite))
    names = defaultdict(list)
    for config_id, group in by_config.items():
        names[directory_name(group[0].run["configuration"])].append(config_id)
    problems += [f"directory name {n} is shared by configurations {ids}"
                 for n, ids in names.items() if len(ids) > 1]
    if problems:
        raise PublishError("cannot publish:\n  " + "\n  ".join(problems))
    return selected


def companion_dir(result_path: Path) -> Path:
    """The directory of CSVs (and profiles) a result file links to."""
    return result_path.with_suffix("")


def copy_result(src: Path, dest_dir: Path) -> list[Path]:
    """Copy a result file and its companion directory; returns the copied files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if dest.exists():
        raise PublishError(f"two selected results share the file name {dest}")
    shutil.copy2(src, dest)
    copied = [dest]
    side = companion_dir(src)
    if side.is_dir():
        shutil.copytree(side, dest_dir / side.name)
        copied += sorted(p for p in (dest_dir / side.name).rglob("*") if p.is_file())
    return copied


def rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def original_path(path: Path) -> str:
    try:
        return rel(path.resolve(), REPO_ROOT)
    except ValueError:
        return str(path)


def manifest_corrections(manifest: dict[str, Any], candidates: list[Candidate]) -> list[dict]:
    """Where a suite manifest's own summary disagrees with its runs."""
    bad = [c for c in candidates if not c.publishable]
    out = []
    if manifest.get("publishable") is True and bad:
        out.append({
            "field": "publishable",
            "recorded": True,
            "corrected": False,
            "reason": (f"{len(bad)} of {len(candidates)} runs are not publishable "
                       f"({sorted({r for c in bad for r in c.reasons})}); the manifest was "
                       "written by an engine build that judged publishability for the suite as "
                       "a whole only. The per-run judgement here is what selects results; the "
                       "manifest itself is published unchanged."),
            "runs_not_publishable": sorted(c.run["order_index"] + 1 for c in bad),
        })
    return out


def publish(suite_dirs: list[Path], output: Path, attempts: int) -> dict[str, Any]:
    manifests, candidates = {}, []
    for d in suite_dirs:
        if not (d / MANIFEST_NAME).is_file():
            raise PublishError(f"{d}: no {MANIFEST_NAME}")
        manifests[d.name], found = load_candidates(d)
        candidates += found
    if len(manifests) != len(suite_dirs):
        raise PublishError("two suite directories have the same name")
    selected = select(candidates, attempts)

    staging = output.with_name(output.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        sources = []
        for d in suite_dirs:
            dest = staging / "suites" / d.name
            dest.mkdir(parents=True)
            for name in (MANIFEST_NAME, CONFIG_NAME):
                if (d / name).is_file():
                    shutil.copy2(d / name, dest / name)
            m = manifests[d.name]
            mine = [c for c in candidates if c.suite == d.name]
            sources.append({
                "suite": d.name,
                "suite_name": m["suite"]["name"],
                "config_sha256": m["suite"]["config_sha256"],
                "manifest": rel(dest / MANIFEST_NAME, staging),
                "manifest_sha256": sha256_file(d / MANIFEST_NAME),
                "original_manifest": original_path(d / MANIFEST_NAME),
                "edgebench_commit": m["tool"]["git_commit"],
                "git_dirty": m["tool"]["git_dirty"],
                "created_utc": m["created_utc"],
                "updated_utc": m["updated_utc"],
                "runs": len(mine),
                "runs_publishable": sum(c.publishable for c in mine),
                "attempts_selected": sum(c.suite == d.name for g in selected.values() for c in g),
                "corrections": manifest_corrections(m, mine),
            })

        configurations = []
        to_validate: list[Path] = []
        for config_id, group in sorted(selected.items(),
                                       key=lambda kv: directory_name(kv[1][0].run["configuration"])):
            configuration = group[0].run["configuration"]
            name = directory_name(configuration)
            dest_dir = staging / "results" / config_id[:12]
            entries = []
            for c in group:
                src = c.suite_dir / c.run["result_file"]
                files = copy_result(src, dest_dir)
                to_validate.append(files[0])
                entry = {
                    "suite": c.suite,
                    "run_id": c.run["run_id"],
                    "repetition": c.run["repetition"],
                    "attempt": c.run["attempts"],
                    "started_utc": c.run["started_utc"],
                    "result": rel(files[0], staging),
                    "original_path": original_path(src),
                    "sha256": sha256_file(files[0]),
                    "files": [{"path": rel(p, staging), "sha256": sha256_file(p)}
                              for p in files[1:]],
                    "cache_build": None,
                }
                build = (c.run.get("cache_build") or {}).get("result_file")
                if build:
                    build_src = c.suite_dir / build
                    build_files = copy_result(build_src, dest_dir / "cache_build")
                    to_validate.append(build_files[0])
                    entry["cache_build"] = {
                        "result": rel(build_files[0], staging),
                        "original_path": original_path(build_src),
                        "sha256": sha256_file(build_files[0]),
                        "files": [{"path": rel(p, staging), "sha256": sha256_file(p)}
                                  for p in build_files[1:]],
                    }
                entries.append(entry)
            configurations.append({
                "configuration_id": config_id,
                "name": name,
                "directory": rel(dest_dir, staging),
                "label": configuration["label"],
                "set": measurement_set(configuration),
                "configuration": settings(configuration),
                "attempts": entries,
            })

        too_long = [p for p in staging.rglob("*")
                    if len(original_path(output / rel(p, staging))) > MAX_PATH_LENGTH]
        if too_long:
            raise PublishError(f"{len(too_long)} paths longer than {MAX_PATH_LENGTH} characters, "
                               f"e.g. {original_path(output / rel(too_long[0], staging))}")

        failures = []
        for path in to_validate:
            issues = vr.validate_file(path)  # strict: errors and warnings both fail
            failures += [f"{rel(path, staging)}: {i}" for i in issues]
        if failures:
            raise PublishError("strict validation failed:\n  " + "\n  ".join(failures))

        provenance = {
            "provenance_version": PROVENANCE_VERSION,
            "description": ("Every published latency result: the suite it came from, its run, "
                            "repetition and attempt, where it was written and its SHA256. "
                            f"Each configuration has exactly {attempts} publishable attempts, "
                            "selected by each attempt's own publishability."),
            "attempts_per_configuration": attempts,
            "sources": sources,
            "configurations": configurations,
        }
        (staging / "provenance.json").write_text(
            json.dumps(provenance, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
            newline="\n")
        if output.exists():
            shutil.rmtree(output)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite_dirs", nargs="+", type=Path, metavar="SUITE_DIR")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args(argv)
    vr.make_output_safe()
    try:
        prov = publish(args.suite_dirs, args.output, args.attempts)
    except PublishError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    n = sum(len(c["attempts"]) for c in prov["configurations"])
    print(f"Published {len(prov['configurations'])} configurations x "
          f"{args.attempts} attempts = {n} results into {args.output}")
    for s in prov["sources"]:
        print(f"  {s['suite']}: {s['attempts_selected']} attempts selected of "
              f"{s['runs_publishable']} publishable / {s['runs']} runs"
              + (f"; corrected: {', '.join(c['field'] for c in s['corrections'])}"
                 if s["corrections"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
